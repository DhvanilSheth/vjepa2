# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import match, pointtrack, run
from tests.probes.test_hidden import sliding

GAPS = pointtrack.PAIR_FRAMES


def made(kind, n_videos=15, each=40, seed=0, looks=0.0):
    """Points that move evenly, and tokens that hold the size of the distance shown, or of the speed, in bumps along
    octaves, and the direction beside it.  `looks`: numbers that differ from point to point and say nothing."""
    draw = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_videos), each)
    way, octave = draw.uniform(-np.pi, np.pi, len(video)), draw.uniform(2, 6, len(video))  # of the move over 6 frames
    still = looks * draw.normal(size=(len(video), 40))
    x = {pointtrack.STATIC: np.concatenate([np.zeros((len(video), 18)), still], axis=1).astype(np.float32)}
    for gap in GAPS:
        shown = octave + (np.log2(gap / 6) if kind == "distance" else 0.0)
        bumps = np.exp(-((shown[:, None] - np.linspace(-1, 6.5, 16)) ** 2) / (2 * 0.6**2))
        held = np.concatenate([bumps, 0.5 * np.cos(way)[:, None], 0.5 * np.sin(way)[:, None]], axis=1)
        held = held + draw.normal(0, 0.02, held.shape)
        x[gap] = np.concatenate([held, still], axis=1).astype(np.float32)
    dx, dy = 2**octave * np.cos(way), 2**octave * np.sin(way)
    return {"x": x, "video": video, "dx": dx, "dy": dy}


def matched(kind, part="whole", **more):
    rows = made(kind, **more)
    found = match.match(rows, rows["video"] % 5, GAPS, part)
    return rows, found, match.read(found, rows["video"], n_boot=100)


class WhatIsRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.far, cls.far_found, cls.far_read = matched("distance")
        cls.fast, cls.fast_found, cls.fast_read = matched("speed")

    def test_a_state_of_distance_is_matched_to_the_wrong_speed(self):
        its = {key: one["value"] for key, one in self.far_read["plain"]["octaves"].items()}
        self.assertLess(its["same"], 0.35)
        self.assertGreater(its["cost"], 1.0)  # 1 frame against 6 are 2.6 octaves; the ends have nothing that far
        self.assertAlmostEqual(its["cost"], its["far"] - its["same"], places=9)
        self.assertLess(self.far_read["plain"]["degrees"]["cost"]["value"], 25)

    def test_a_state_of_speed_is_not(self):
        self.assertLess(self.fast_read["plain"]["octaves"]["far"]["value"], 0.35)
        self.assertLess(abs(self.fast_read["plain"]["octaves"]["cost"]["value"]), 0.05)

    def test_a_map_between_two_gaps_mends_a_state_of_distance(self):
        plain, aligned = (self.far_read[way]["octaves"] for way in match.WAYS)
        self.assertGreater(plain["far"]["value"], 1.0)
        self.assertLess(aligned["far"]["value"], 0.25)
        self.assertEqual(aligned["same"], plain["same"])  # at one gap there is nothing to map
        self.assertEqual(len(self.far_found["strengths"]), 12 * 5)
        self.assertLessEqual(set(self.far_found["strengths"]), set(match.RIDGES))

    def test_chance(self):
        chance = self.far_read["chance"]
        self.assertAlmostEqual(chance["degrees"]["value"], 90, delta=8)
        self.assertGreater(chance["octaves"]["value"], 0.9)
        rows = made("speed")  # every video at a speed of its own: by chance is by the points of others
        octave = rows["video"] / 3
        rows["dx"], rows["dy"] = 2**octave, 0 * octave
        found = match.match(rows, rows["video"] % 5, GAPS)["chance"]["octaves"]
        self.assertGreater(found.min(), 0.3)

    def test_who_knows_nothing_is_not_under_typical(self):
        over = {}
        for name, read in (("far", self.far_read), ("fast", self.fast_read)):
            over[name] = read["plain"]["octaves"]["over_typical"]
            self.assertAlmostEqual(
                over[name]["value"], read["plain"]["octaves"]["far"]["value"] - read["typical"]["value"], places=9
            )
        self.assertLess(over["fast"]["high"], 0)
        self.assertGreater(over["far"]["low"], 0)
        self.assertLess(self.fast_read["typical"]["value"], self.fast_read["chance"]["octaves"]["value"])
        rows, draw = made("speed"), np.random.default_rng(1)
        rows["x"] = {gap: draw.normal(size=(len(rows["video"]), 20)).astype(np.float32) for gap in rows["x"]}
        its = match.read(match.match(rows, rows["video"] % 5, GAPS), rows["video"], n_boot=100)["plain"]["octaves"]
        self.assertLess(abs(its["cost"]["value"]), 0.1)  # another frame rate costs nothing where nothing is known
        self.assertGreater(its["over_typical"]["low"], 0)

    def test_what_is_typical_by_hand(self):
        rows = {**made("speed", n_videos=4, each=2), "dy": np.zeros(8)}
        rows["dx"] = 2.0 ** np.array([2, 3, 4, 4, 5, 5, 6, 7])
        found = match.match(rows, rows["video"], GAPS, k=3)
        np.testing.assert_allclose(found["typical"], [3, 2, 1, 1, 1, 1, 2, 3])  # the middle of the other six
        near = match.nearest(*(match.features(rows["x"], GAPS)[gap] for gap in (1, 6)),
                             *[torch.from_numpy(rows["video"])] * 2, k=3)  # fmt: skip
        np.testing.assert_allclose(found["plain"]["said"][:, 0, 3], np.median(np.log2(rows["dx"])[near], axis=1))

    def test_what_a_frame_looks_like_is_taken_off(self):
        whole, motion = (matched("speed", part, looks=5.0)[2]["plain"]["octaves"]["same"]["value"]
                         for part in ("whole", "motion"))  # fmt: skip
        self.assertLess(motion, whole - 0.05)

    def test_two_held_together(self):
        one, other, video = self.far_found["plain"], self.fast_found["plain"], self.far["video"]
        its = match.against(one, other, video, n_boot=100)["octaves"]
        far = self.fast_read["plain"]["octaves"]["far"]["value"] - self.far_read["plain"]["octaves"]["far"]["value"]
        self.assertAlmostEqual(its["far"]["value"], far, places=9)  # under 0: the other is less far off
        self.assertLess(its["far"]["high"], 0)
        self.assertEqual(match.against(one, one, video, n_boot=100)["octaves"]["far"]["value"], 0)


class TheParts(unittest.TestCase):
    def test_none_of_its_own_video(self):
        draw = torch.Generator().manual_seed(0)
        x, video = torch.randn(60, 5, generator=draw), torch.arange(60) % 4
        found = match.nearest(x, x, video, video, k=7, chunk=11)
        unit = F.normalize(x, dim=1)
        for i in range(60):
            like = (unit @ unit[i]).masked_fill(video == video[i], -9)
            self.assertEqual(set(found[i].tolist()), set(like.topk(7).indices.tolist()))
        with self.assertRaisesRegex(ValueError, "fewer than 7"):
            match.nearest(x[:8], x[:8], video[:8], video[:8], k=7)

    def test_how_far_off_by_hand(self):
        octave, way = np.array([1.0, 2.0, 4.0, 1.5]), np.radians([170.0, -170.0, 80.0, 170.0])
        speed, turn = match.off(np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]), octave, way)
        np.testing.assert_allclose(speed, [1.0, 1.0, 2.5, 0.5])
        np.testing.assert_allclose(turn, [20, 20, 90, 20], atol=1e-9)  # across 180 degrees, not around

    def test_same_other_and_far(self):
        table = np.arange(16.0).reshape(1, 4, 4)
        its = {key: float(value[0]) for key, value in match.parts_of(table).items()}
        self.assertEqual(its, {"same": 7.5, "other": 7.5, "far": 7.5, "cost": 0.0})
        table[0, 0, 3], table[0, 3, 0], table[0, 1, 1], table[0, 2, 2] = 100, 50, 900, 900  # the two gaps of far alone
        its = {key: float(value[0]) for key, value in match.parts_of(table).items()}
        self.assertEqual((its["same"], its["far"], its["cost"]), (7.5, 75, 67.5))

    def test_one_scale_for_all_gaps(self):
        x = {1: np.array([[0.0, 5.0], [2.0, 5.0]]), 2: np.array([[4.0, 5.0], [6.0, 5.0]])}
        its = match.features(x, (1, 2))
        np.testing.assert_allclose(its[1][:, 0], [-3 / 5**0.5, -1 / 5**0.5], rtol=1e-6)  # what sets gaps apart stays
        np.testing.assert_allclose(its[2][:, 1], 0)

    def test_the_map(self):
        draw = torch.Generator().manual_seed(0)
        x, true = torch.randn(4000, 6, generator=draw), torch.randn(6, 6, generator=draw)
        (weight, add), (short, _) = match.map_between(x, x @ true + 3, (1e-6, 1.0))
        torch.testing.assert_close(weight, true, atol=1e-3, rtol=0)
        torch.testing.assert_close(add, torch.full((6,), 3.0), atol=1e-3, rtol=0)
        torch.testing.assert_close(short, true / 2, atol=0.05, rtol=0)  # 1 for numbers of spread 1, however many rows

    def test_the_strength_is_chosen_on_videos_held_out(self):
        draw = torch.Generator().manual_seed(0)
        x, true, fold = torch.randn(300, 100, generator=draw), torch.randn(100, 3, generator=draw), np.arange(300) % 3
        noise = 60 * torch.randn(300, 3, generator=draw)
        self.assertEqual(match.best_map(x, x @ true, fold)[2], 1e-3)
        weight, _, strength = match.best_map(x, x @ true + noise, fold)
        self.assertEqual(strength, 1.0)
        torch.testing.assert_close(weight, match.map_between(x, x @ true + noise, (1.0,))[0][0])  # then on all rows

    def test_no_point_is_mapped_by_its_own_video(self):
        rows, asked, real = made("distance", n_videos=10, each=12), [], match.map_between

        def kept(x, y, *more):
            asked.append(len(x))
            return real(x, y, *more)

        fold = np.where(rows["video"] < 1, 0, 1 + rows["video"] % 2)  # 12, 48 and 60 points
        with mock.patch.object(match, "map_between", kept):
            before = match.match(rows, fold, GAPS)
            # those of two folds, less one to choose the strength on; then the two
            self.assertEqual(asked, [60, 108, 60, 72, 48, 60] * 12)
        asked_for = {}

        def spoiled(x, y, *more):  # the maps of the folds that hold video 0 out are left as they are
            its = real(x, y, *more)
            return its if len(x) == 108 or len(more[0]) > 1 else [(weight * 0 + 1, add) for weight, add in its]

        with mock.patch.object(match, "map_between", spoiled):
            after = match.match(rows, fold, GAPS)
        for name, its in (("before", before), ("after", after)):
            asked_for[name] = its["aligned"]["octaves"]
        first = rows["video"] == 0
        np.testing.assert_array_equal(asked_for["before"][first], asked_for["after"][first])
        self.assertTrue((asked_for["before"][~first] != asked_for["after"][~first]).any())

    def test_a_part_that_is_not(self):
        with self.assertRaisesRegex(ValueError, "whole"):
            match.match(made("speed"), None, GAPS, "half")


class TheCommands(unittest.TestCase):
    def test_from_the_pixels_to_the_report(self):
        class Tokens(torch.nn.Module):
            takes_frame_times = True

            def forward(self, clip, frame_times=None):
                told.append(frame_times.clone())
                b, _, t, height, _ = clip.shape
                x = F.unfold(F.avg_pool2d(clip.transpose(1, 2).reshape(b * t, 3, height, height), 4), 4, stride=4)
                x = x.transpose(1, 2).reshape(b, t, (height // 16) ** 2, -1)
                return torch.cat([x, x - torch.cat([x[:, :1], x[:, :-1]], 1)], 3).flatten(1, 2)

        def load_encoder(args, resolution, frames_per_clip=16):
            loaded.append(1)
            return Tokens(), {"patch_size": 16, "tubelet_size": 1}, "made_up", torch.device("cpu")

        def kept(rows, fold, *more, **others):
            seen.append((rows, fold))
            return real(rows, fold, *more, **others)

        told, loaded, seen, real, data = [], [], [], match.match, sliding(6)
        for v, record in enumerate(data.values()):
            drift, pace = np.zeros_like(record["points"]), np.random.default_rng(v).uniform(0, 0.003, (4, 1))
            drift[3:, :, 0] = pace * np.arange(drift.shape[1])  # each point at a speed of its own
            drift[0, :, 0] = 3 / 256 / 6 * np.arange(drift.shape[1])  # 3 px in 6 frames: a label, and under the least
            record["points"] = record["points"] + drift
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, "load_encoder", load_encoder), \
                mock.patch.object(pointtrack, "MIN_LABELS", 5), mock.patch.object(match, "match", kept):
            path = Path(folder) / "tapvid.pkl"
            path.write_bytes(pickle.dumps(data))
            common = ["--run", folder, "--tapvid", str(path), "--out", folder, "--point-order", "xy", "--every", "6"]
            first = run.main(["pointtrack-match", *common, "--tag", "a"])
            its = str(Path(folder) / "g0_pointtrack_match_made_up_every6_a")
            again = run.main(["pointtrack-match", *common, "--tag", "b", "--tokens", its + "_tokens.npz"])
            self.assertEqual(len(loaded), 1)
            self.assertEqual(first["match"], again["match"])
            # the tokens that pointtrack-future keeps are of the same points, and give the same
            with mock.patch.object(run.future, "foretell", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run.main(["pointtrack-future", *common])
            future = str(Path(folder) / "g0_pointtrack_future_made_up_alone_every6_tokens.npz")
            theirs = run.main(["pointtrack-match", *common, "--tag", "c", "--tokens", future])
            self.assertEqual(first["match"], theirs["match"])
            other = str(Path(folder) / "g0_pointtrack_match_made_up_every6_b_rows.npz")
            held = run.main(["pointtrack-match-against", its + "_rows.npz", other])
            self.assertEqual(held["whole"]["plain"]["octaves"]["far"]["value"], 0)
            self.assertEqual(held["motion"]["one is aligned"]["degrees"]["same"]["value"], 0)
            far = {way: first["match"]["whole"][way]["octaves"]["far"]["value"] for way in match.WAYS}
            self.assertNotEqual(far["plain"], far["aligned"])
            self.assertAlmostEqual(
                held["whole"]["one is aligned"]["octaves"]["far"]["value"], far["plain"] - far["aligned"], places=5
            )
            with np.load(its + "_tokens.npz") as saved:
                self.assertGreater(len(saved["video"]), first["settings"]["points"])  # those of 3 px are left out
            # held the right way round, on the same points alone
            with np.load(other) as saved:
                more = {key: saved[key] for key in saved.files}
            worse, wide = str(Path(folder) / "worse.npz"), str(Path(folder) / "wide.npz")
            np.savez(worse, **{**more, "whole_plain_octaves": more["whole_plain_octaves"] + 1})
            np.savez(wide, **{**more, "dx": more["dx"] * 1.5})
            held = run.main(["pointtrack-match-against", its + "_rows.npz", worse])["whole"]["plain"]["octaves"]["far"]
            self.assertAlmostEqual(held["value"], 1, places=5)
            with self.assertRaisesRegex(SystemExit, "not of the same moves"):
                run.main(["pointtrack-match-against", its + "_rows.npz", wide])
            # kept tokens are taken as what they are
            with np.load(its + "_tokens.npz") as saved:
                ends = {**{key: saved[key] for key in saved.files}, "layout": "past"}
            np.savez(Path(folder) / "ends.npz", **ends)
            for given, said in (
                (["--every", "6", "--tokens", str(Path(folder) / "ends.npz")], "ends of clips"),
                (["--every", "3", "--tokens", its + "_tokens.npz"], "every 6th"),
                (["--every", "6", "--tokens", its + "_tokens.npz", "--max-videos", "3"], "goes with an encoder"),
            ):
                with self.assertRaisesRegex(SystemExit, said):
                    run.main(["pointtrack-match", *common, *given])
            small = run.main(["pointtrack-match", *common, "--tag", "a", "--size", "128"])
            self.assertEqual(small["settings"]["points"], first["settings"]["points"])
            for key in ("dx", "dy"):  # px of 256, whatever is shown
                np.testing.assert_allclose(seen[-1][0][key], seen[0][0][key], atol=1e-3)
            short = run.main(["pointtrack-match", *common, "--tag", "e", "--label-frames", "4"])
            self.assertLess(short["settings"]["points"], first["settings"]["points"] + 1)
            shown = seen[-1][0]
            self.check(shown, data, sorted(data), 4, Tokens())
            # another rate: other gaps, the times said by it, and no tokens of the one taken for the other's
            rate = ["--fps", "30", "--pairs", "1", "2", "4", "7", "--label-frames", "7"]
            for record in data.values():
                record["fps"] = np.array(30.0)
            path.write_bytes(pickle.dumps(data))
            told.clear()
            quick = run.main(["pointtrack-match", *common, "--tag", "a", *rate])  # and a name of its own
            spans = {round(float(t[0, -1] - t[0, 0]) * 30, 3) for t in told}
            self.assertEqual(quick["settings"]["gaps"], [1, 2, 4, 7])
            self.assertLessEqual({1.0, 2.0, 4.0, 7.0}, spans)
            with self.assertRaisesRegex(SystemExit, "tokens at 24"):
                run.main(["pointtrack-match", *common, *rate, "--tokens", its + "_tokens.npz"])
            with self.assertRaisesRegex(SystemExit, "tokens at 24"):  # at the same gaps too
                same = ["--fps", "30", "--pairs", "1", "2", "4", "6", "--label-frames", "6"]
                run.main(["pointtrack-match", *common, *same, "--tokens", its + "_tokens.npz"])
            with self.assertRaisesRegex(SystemExit, "needs --label-frames"):
                run.main(["pointtrack-match", *common, "--fps", "30"])
            with self.assertRaisesRegex(SystemExit, "not of the same points"):
                slow = str(Path(folder) / "g0_pointtrack_match_made_up_30fps_pairs1-2-4-7_label7_every6_a_rows.npz")
                run.main(["pointtrack-match-against", its + "_rows.npz", slow])
            self.assertEqual(pointtrack.PAIR_FRAMES, (1, 2, 4, 6))
            written = json.loads(Path(its + ".json").read_text())
        self.assertEqual(written["match"].keys(), {"whole", "motion"})
        self.assertEqual(written["match"]["whole"], json.loads(json.dumps(first["match"]["whole"])))
        self.assertEqual(written["settings"]["nearest"], 10)
        rows, fold = seen[0]
        self.assertEqual(written["settings"]["points"], len(rows["video"]))
        self.assertGreaterEqual(np.hypot(rows["dx"], rows["dy"]).min(), match.LEAST_MOVE)
        self.assertGreater(len(set(fold)), 2)
        for v in np.unique(rows["video"]):  # a video is of one fold
            self.assertEqual(len(set(fold[rows["video"] == v])), 1)
        self.check(rows, data, sorted(data), 6, Tokens())

    def check(self, rows, data, names, span, encoder):
        """The tokens of some rows, worked out again from the pictures, and their moves from the tracks."""
        for i in np.random.default_rng(0).choice(len(rows["video"]), 10):
            record, point, frame = data[names[int(rows["video"][i])]], rows["point"][i], rows["frame"][i]
            square = pointtrack.to_square(record["points"], 256, 256, 256, "xy")
            shown = pointtrack.square_frames(record["video"], 256)
            column, row = (square[point, frame] // 16).astype(int)
            for gap in (pointtrack.STATIC, *GAPS):
                pair = torch.stack([shown[frame - gap], shown[frame]], dim=1)[None]
                its = encoder(pair, torch.zeros(1, 2))[0, 256 + row * 16 + column]
                np.testing.assert_allclose(rows["x"][gap][i], its, atol=1e-5)
            moved = square[point, frame] - square[point, frame - span]
            np.testing.assert_allclose([rows["dx"][i], rows["dy"][i]], moved, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
