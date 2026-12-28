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

from evals.input_format_study import future, pointtrack, run
from tests.probes.test_hidden import sliding

GAPS = pointtrack.PAIR_FRAMES


def made(kind, n_videos=15, each=30, seed=0, noise=0.02):
    """Rows of points that move evenly: tokens that hold the distance shown, or the speed, beside numbers that say
    nothing; the still token holds nothing."""
    draw = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_videos), each)
    way, speed = draw.uniform(0, 2 * np.pi, len(video)), 2 ** draw.uniform(0, 3, len(video))  # px a frame
    pace = speed[:, None] * np.stack([np.cos(way), np.sin(way)], axis=1)
    x = {}
    for gap in (pointtrack.STATIC, *GAPS):
        held = pace * (gap if kind == "distance" else 4 * (gap != pointtrack.STATIC)) / 16
        x[gap] = np.concatenate([held, np.zeros((len(video), 4))], axis=1).astype(np.float32)
        x[gap] += draw.normal(0, noise, x[gap].shape).astype(np.float32)
    moves = pace[:, None] * np.array(future.HORIZONS)[None, :, None]
    past = pace * pointtrack.CANONICAL_FRAMES
    there = np.ones(moves.shape[:2], dtype=bool)
    rows = {"x": x, "video": video, "point": np.arange(len(video)), "frame": np.zeros(len(video), int)}
    return rows, moves, there, past


def scored(kind, steps=300, seeds=1, **more):
    rows, moves, there, past = made(kind, **more)
    found = future.foretell(rows, moves, there, rows["video"] % 5, steps=steps, seeds=seeds)
    its = future.errors(found, moves, there, past)
    return {**its, "gap": found["gap"], **{key: rows[key] for key in ("video", "point", "frame")}}, found


class WhatIsRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.far, cls.far_found = scored("distance")
        cls.fast, _ = scored("speed")
        cls.of = {name: future.read(rows, n_boot=100) for name, rows in (("far", cls.far), ("fast", cls.fast))}

    def test_a_state_of_distance_fails_where_the_gap_is_another(self):
        ways, cost = self.of["far"]["ways"], self.of["far"]["cost"]
        self.assertGreater(ways["one"]["4"]["skill"]["value"], 0.8)
        for gap in ("1", "2", "6"):
            self.assertAlmostEqual(ways["one"][gap]["length"] / (int(gap) / 4), 1.0, delta=0.2)
        self.assertLess(ways["one"]["1"]["skill"]["value"], 0.35)
        self.assertLess(ways["one"]["2"]["skill"]["value"], 0.6)
        self.assertGreater(cost["1"]["low"], 0.3)
        self.assertGreater(cost["2"]["low"], 0.15)
        self.assertLess(cost["4"]["value"], 0.1)
        for way in ("corrected", "told"):  # somebody who knows the gap puts it right
            for gap in ("1", "2", "4", "6", future.DRAWN):
                self.assertGreater(ways[way][gap]["skill"]["value"], 0.65, (way, gap))
        self.assertFalse(np.isfinite(ways["one"][future.DRAWN]["length"]))

    def test_a_state_of_speed_holds_at_every_gap(self):
        for gap in ("1", "2", "4", "6", future.DRAWN):
            entry = self.of["fast"]["ways"]["one"][gap]
            self.assertGreater(entry["skill"]["value"], 0.8, gap)
            self.assertLess(self.of["fast"]["cost"][gap]["value"], 0.08)
            self.assertEqual(set(entry["by_horizon"]), {"2", "4", "6"})
        self.assertLess(self.of["fast"]["ways"]["corrected"]["1"]["skill"]["value"], 0.0)

    def test_the_still_token_gives_no_more_than_standing_still(self):
        for its in self.of.values():
            skills = [one["skill"]["value"] for gap, one in its["ways"]["still"].items()]
            self.assertLess(max(skills), 0.1)
            self.assertAlmostEqual(min(skills), max(skills), places=9)  # it is shown no gap

    def test_the_references_of_the_tracks(self):
        found = self.of["far"]["references"]
        for gap in ("1", "2", "4", "6", future.DRAWN):
            self.assertAlmostEqual(found["speed"][gap]["value"], 1.0, places=9)
        for gap in GAPS:  # the move is gap / 4 of the right one
            self.assertAlmostEqual(found["distance"][str(gap)]["value"], 1 - abs(gap / 4 - 1), places=9)

    def test_the_two_held_together(self):
        found = future.against(self.far, self.fast, n_boot=100)
        self.assertGreater(found["one"]["1"]["low"], 0.35)
        self.assertGreater(found["cost"]["1"]["low"], 0.3)
        self.assertGreater(found["cost"][future.DRAWN]["low"], 0.05)
        self.assertLess(abs(found["cost"]["4"]["value"]), 0.1)
        self.assertLess(abs(found["one over told"]["2"]["value"]), 0.15)
        far, fast = (self.of[name]["cost"]["2"]["value"] for name in ("far", "fast"))
        self.assertAlmostEqual(found["cost"]["2"]["value"], far - fast, places=6)
        fast, far = (self.of[n]["ways"][way]["1"]["skill"]["value"] for n, way in (("fast", "one"), ("far", "told")))
        self.assertAlmostEqual(found["one over told"]["1"]["value"], fast - far, places=6)
        for key in ("video", "point", "frame", "gap"):
            with self.assertRaisesRegex(ValueError, key):
                future.against(self.far, {**self.fast, key: self.fast[key] + 1})
        with self.assertRaisesRegex(ValueError, "tracks"):
            future.against(self.far, {**self.fast, "stays": self.fast["stays"] + 1})
        self.assertIn("one over told", future.format_against(found))
        text = future.format_report(self.of["far"])
        for word in ("tracks, speed", "tracks, distance", "cost", "still", "drawn"):
            self.assertIn(word, text)

    def test_an_encoder_that_is_only_better_has_no_less_of_a_cost(self):
        blurred, _ = scored("distance", noise=0.15)
        found = future.against(blurred, self.far, n_boot=100)
        self.assertGreater(found["one"]["4"]["low"], 0.1)
        self.assertLess(found["cost"]["1"]["value"], 0.05)

    def test_the_gap_drawn_for_each_row(self):
        gap = self.far_found["gap"]
        self.assertEqual(set(gap), {0, 1, 2, 3})
        for row in (0, 7, 311, 402):
            np.testing.assert_allclose(self.far["error"][row, :, 4], self.far["error"][row, :, gap[row]])
            np.testing.assert_allclose(self.far["reference"][row, :, 4], self.far["reference"][row, :, gap[row]])

    def test_the_skill_by_hand(self):
        error, stays = np.array([[1.0, np.nan], [3.0, 1.0]]), np.array([[4.0, np.nan], [4.0, 2.0]])
        entry, _ = future._skill(error, stays, np.array([0, 1]), 50, 0)
        self.assertAlmostEqual(entry["value"], 1 - 5 / 10)
        nothing, _ = future._skill(error, stays * 0, np.array([0, 1]), 50, 0)
        self.assertFalse(np.isfinite(nothing["value"]))


class TheParts(unittest.TestCase):
    def test_what_comes(self):
        square = np.zeros((2, 10, 2))
        square[0, :, 0], square[1, :, 1] = np.arange(10) * 2.0, np.arange(10) * -3.0
        seen = np.ones((2, 10), dtype=bool)
        seen[1, 7] = False
        moves, there = future.what_comes(square, seen, [0, 1, 0], [3, 3, 5], (2, 4, 6))
        np.testing.assert_array_equal(there, [[True, True, True], [True, False, True], [True, True, False]])
        np.testing.assert_array_equal(moves[0], [[4, 0], [8, 0], [12, 0]])
        np.testing.assert_array_equal(moves[1], [[0, -6], [0, 0], [0, -18]])
        with self.assertRaisesRegex(ValueError, "1 or more"):
            future.what_comes(square, seen, [0], [3], (0,))

    def test_no_video_is_fitted_on_and_tested(self):
        rows, moves, there, _ = made("speed", n_videos=10, each=6)
        for tokens in rows["x"].values():
            tokens[:, -1] = rows["video"]  # so that a token says whose it is
        asked, real = [], future.fit

        def kept(x, gaps, moves, there, train, stop, *more, **others):
            say, its = real(x, gaps, moves, there, train, stop, *more, **others)
            one = (list(gaps), set(rows["video"][train]), set(rows["video"][stop]), set())
            asked.append(one)

            def spoken(tokens, h, gap):
                one[3].update(np.unique(tokens[:, -1]).astype(int))
                return say(tokens, h, gap)

            return spoken, its

        with mock.patch.object(future, "fit", kept):
            found = future.foretell(rows, moves, there, rows["video"] % 5, trained=2, steps=2, seeds=2)
        self.assertEqual([gaps for gaps, *_ in asked[:3]], [[2], list(GAPS), [pointtrack.STATIC]])
        self.assertEqual(len(asked), 5 * 2 * 3)
        for _, train, stop, tested in asked:
            self.assertEqual((len(train), len(stop), len(tested)), (6, 2, 2))
            self.assertFalse(train & stop or train & tested or stop & tested)
        self.assertTrue(np.isfinite(found["said"]).all())
        self.assertEqual({(one["fold"], one["start"], one["way"]) for one in found["fits"]},
                         {(k, start, way) for k in range(5) for start in range(2) for way in ("one", "told", "still")})
        self.assertFalse(np.allclose(found["said"][0], found["said"][1]))  # another start is another network
        with self.assertRaisesRegex(ValueError, "not among the gaps"):
            future.foretell(rows, moves, there, rows["video"] % 5, trained=3)
        rows["x"][2][3, 0] = np.nan
        with self.assertRaisesRegex(ValueError, r"not numbers, at gaps \[2\]"):
            future.foretell(rows, moves, there, rows["video"] % 5)

    def test_what_is_not_seen_is_never_asked_for(self):
        rows, moves, there, past = made("speed", n_videos=10)
        there[:, 2] = False
        moves = moves.copy()
        moves[:, 2] = 1e6  # would ruin the fit and the score
        del rows["x"][pointtrack.STATIC]
        found = future.foretell(rows, moves, there, rows["video"] % 5, steps=300, seeds=1)
        its = {**future.errors(found, moves, there, past), "video": rows["video"]}
        self.assertTrue(np.isnan(its["error"][..., 2]).all() and np.isnan(its["reference"][..., 2]).all())
        read = future.read(its, n_boot=20)
        self.assertGreater(read["ways"]["one"]["4"]["skill"]["value"], 0.6)
        self.assertNotIn("still", read["ways"])


class TheCommands(unittest.TestCase):
    def test_from_the_pixels_to_the_report(self):
        class Tokens(torch.nn.Module):
            def forward(self, clip, times=None):
                b, _, t, height, _ = clip.shape
                x = F.unfold(F.avg_pool2d(clip.transpose(1, 2).reshape(b * t, 3, height, height), 4), 4, stride=4)
                x = x.transpose(1, 2).reshape(b, t, 256, -1)
                return torch.cat([x, x - torch.cat([x[:, :1], x[:, :-1]], 1)], 3).reshape(b, t * 256, -1)

        def load_encoder(args, resolution, frames_per_clip=16):
            loaded.append(1)
            return Tokens(), {"patch_size": 16, "tubelet_size": 1}, "made_up", torch.device("cpu")

        data, loaded, seen, real = sliding(6), [], [], future.foretell
        checked, real_errors = [], future.errors
        for record in data.values():
            record["occluded"][::3, -20:] = True
            drift = 0.0015 * np.arange(record["points"].shape[1], dtype=np.float32)[None, :, None]
            record["points"] = record["points"] + drift  # so that the move of one frame is not that of six

        def kept(rows, moves, there, *more, **others):
            seen.append((rows, moves, there))
            return real(rows, moves, there, *more, steps=5, seeds=1, **others)

        def looked(found, moves, there, past, *more, **others):
            checked.append(past)
            return real_errors(found, moves, there, past, *more, **others)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, "load_encoder", load_encoder), \
                mock.patch.object(pointtrack, "MIN_LABELS", 5), mock.patch.object(future, "foretell", kept), \
                mock.patch.object(future, "errors", looked):
            path = Path(folder) / "tapvid.pkl"
            path.write_bytes(pickle.dumps(data))
            given = ["pointtrack-future", "--run", folder, "--tapvid", str(path), "--out", folder, "--point-order",
                     "xy", "--every", "6"]  # fmt: skip
            report = run.main([*given, "--tag", "a"])
            tokens = str(Path(folder) / "g0_pointtrack_future_made_up_alone_every6_a_tokens.npz")
            run.main([*given, "--layout", "past", "--past-stride", "0"])
            self.assertEqual(len(loaded), 2)
            run.main([*given, "--tag", "a", "--tokens", tokens, "--trained", "2", "--seed", "3"])
            again = run.main([*given, "--tag", "a", "--tokens", tokens])
            tracks = run.main([*given, "--tracks-only"])
            self.assertEqual(len(loaded), 2)  # neither loads an encoder
            with self.assertRaisesRegex(SystemExit, "not of past"):
                run.main([*given, "--tokens", tokens, "--layout", "past"])
            names = sorted(one.name for one in Path(folder).glob("*_rows.npz"))
            self.assertEqual(names, [
                "g0_pointtrack_future_made_up_alone_every6_a_fitted2_seed3_rows.npz",
                "g0_pointtrack_future_made_up_alone_every6_a_fitted4_rows.npz",
                "g0_pointtrack_future_made_up_past_tokens2stride0_every6_fitted4_rows.npz",
                "g0_pointtrack_future_tracks_alone_every6_fitted4_rows.npz",
            ])  # fmt: skip
            same = str(Path(folder) / names[1])
            self.assertEqual(run.main(["pointtrack-future-against", same, same])["cost"]["1"]["value"], 0.0)
            with self.assertRaisesRegex(SystemExit, "different gaps"):
                run.main(["pointtrack-future-against", same, str(Path(folder) / names[0])])
            with self.assertRaisesRegex(SystemExit, "one of the gaps"):
                run.main([*given, "--trained", "5"])
            written = json.loads((Path(folder) / names[1].replace("_rows.npz", ".json")).read_text())
        self.assertEqual(written["future"]["ways"].keys(), again["future"]["ways"].keys())
        self.assertEqual(len(written["fits"]), 5 * 3)
        self.assertEqual(report["future"]["references"], tracks["future"]["references"])
        self.assertEqual(tracks["future"]["ways"], {})
        # the tokens are those of the point's patch in the pair that ends at the row's frame, and the moves its track's
        rows, moves, there = seen[0]
        numbered, encoder = sorted(data), Tokens()
        for i in np.random.default_rng(0).choice(len(moves), 20):
            record, point, frame = data[numbered[int(rows["video"][i])]], rows["point"][i], rows["frame"][i]
            height, width = record["video"].shape[1:3]
            square = pointtrack.to_square(record["points"], width, height, 256, "xy")
            shown = pointtrack.square_frames(record["video"], 256)
            column, row = (square[point, frame] // 16).astype(int)
            for gap in GAPS:
                pair = torch.stack([shown[frame - gap], shown[frame]], dim=1)[None]
                np.testing.assert_allclose(rows["x"][gap][i], encoder(pair)[0, 256 + row * 16 + column], atol=1e-5)
            np.testing.assert_allclose(checked[0][i], square[point, frame] - square[point, frame - 6])
            inside = ((square >= 0) & (square < 256)).all(axis=2) & ~record["occluded"].astype(bool)
            for h, ahead in enumerate(future.HORIZONS):
                self.assertEqual(there[i, h], frame + ahead < inside.shape[1] and inside[point, frame + ahead])
                if there[i, h]:
                    np.testing.assert_allclose(moves[i, h], square[point, frame + ahead] - square[point, frame])
        self.assertTrue(there.any() and not there.all())


if __name__ == "__main__":
    unittest.main()
