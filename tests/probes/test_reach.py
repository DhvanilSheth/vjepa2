# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""evals/input_format_study/reach.py: how far a point can move between two frames
before a token loses which way it went, on tokens whose answer is known."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from evals.input_format_study import pointtrack, reach, run

PATCH = 16


def made_up(holds, n_videos=12, per_video=300, seed=0, appearance=0.0):
    """Rows whose tokens hold `holds(way, log2 of the distance, patches moved)`, and their moves.  With
    `appearance` a video's points mostly go one way, and one frame shown twice tells which."""
    random = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_videos), per_video)
    n = len(video)
    usual = random.uniform(0, 2 * np.pi, n)
    angle = usual + random.normal(0, 0.3, n) if appearance else random.uniform(0, 2 * np.pi, n)
    speed = 2.0 ** random.uniform(0, 7, n)  # pixels over 6 frames
    way = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    move = np.stack([way * (speed * pair / 6)[:, None] for pair in pointtrack.PAIR_FRAMES], axis=1)
    mix = random.normal(size=(9, 9))
    looks = appearance * np.stack([np.cos(usual), np.sin(usual)], axis=1)

    def token(k):
        far = np.linalg.norm(move[:, k], axis=1)
        held = holds(way, np.log2(far)[:, None], far[:, None] / PATCH)
        noise = 0.02 * random.normal(size=(n, 9 - held.shape[1] - 2))
        return (np.concatenate([held, looks, noise], axis=1) @ mix).astype(np.float32)

    x = {pair: token(k) for k, pair in enumerate(pointtrack.PAIR_FRAMES)}
    still = np.concatenate([np.zeros((n, 3)), looks, 0.02 * random.normal(size=(n, 4))], axis=1)
    x[pointtrack.STATIC] = (still @ mix).astype(np.float32)
    return {"video": video, "x": x}, move, video % pointtrack.N_FOLDS


def everything(way, log, patches):
    return np.concatenate([way, log], axis=1)


class WhatIsRead(unittest.TestCase):
    def read(self, holds, **how):
        rows, move, fold = made_up(holds, **how)
        return reach.read(rows, move, fold, PATCH, n_boot=50)

    def test_a_token_that_holds_it_all_ends_nowhere(self):
        report, each = self.read(everything)
        ends = [(r["from"], r["to"]) for r in report["by_move"]]
        self.assertEqual(ends, [*zip(reach.EDGES, reach.EDGES[1:-1]), (4.0, None)])
        for r in report["by_move"]:
            self.assertGreater(r["way"]["value"], 0.99)
            self.assertLess(abs(r["control"]["value"]), 0.15)
            self.assertAlmostEqual(r["over"]["value"], r["way"]["value"] - r["control"]["value"], places=6)
            self.assertGreater(r["over"]["low"], 0.5)
            self.assertTrue(all(value > 0.99 for value in r["by_pair"].values()))
            self.assertLess(r["off"], 0.1)
            self.assertLessEqual(r["way"]["low"], r["way"]["value"])
        self.assertEqual(sum(r["tokens"] for r in report["by_move"]), report["tokens"])
        self.assertEqual(len(each["way"]), report["tokens"])

    def test_a_way_lost_past_a_patch_is_seen_to_end_there(self):
        """As the small encoder's of the rendered world: the distance goes on, the way does not."""

        def lost(way, log, patches):
            return np.concatenate([np.where(patches > 1, 0.0, way), log], axis=1)

        for r in self.read(lost)[0]["by_move"]:
            if r["to"] is not None and r["to"] <= 1:
                self.assertGreater(r["way"]["value"], 0.95)
            else:
                self.assertLess(abs(r["way"]["value"]), 0.2)
            self.assertLess(r["off"], 0.3)

    def test_which_way_things_tend_to_go_is_seen_in_the_control(self):
        """Tokens that know nothing of the motion and all of the look."""
        report, _ = self.read(lambda way, log, patches: 0 * everything(way, log, patches), appearance=1.0)
        for r in report["by_move"]:
            self.assertGreater(r["way"]["value"], 0.8)
            self.assertAlmostEqual(r["way"]["value"], r["control"]["value"], delta=0.05)
            self.assertLess(r["over"]["low"], 0.02)  # nothing over what the look says
            self.assertLess(abs(r["over"]["value"]), 0.05)

    def test_moves_under_a_pixel_are_left_out_and_every_pair_is_there(self):
        rows, move, fold = made_up(everything)
        report, each = reach.read(rows, move, fold, PATCH, n_boot=5)
        length = np.linalg.norm(move, axis=2)
        self.assertEqual(report["tokens"], int((length >= 1).sum()))
        self.assertGreater(int((length < 1).sum()), 100)
        for k, pair in enumerate(pointtrack.PAIR_FRAMES):
            mine = each["pair"] == pair
            self.assertEqual(int(mine.sum()), int((length[:, k] >= 1).sum()))
            np.testing.assert_allclose(each["patches"][mine], length[length[:, k] >= 1, k] / PATCH)

    def test_no_video_is_answered_by_a_readout_fitted_on_it(self):
        rows, move, fold = made_up(everything)
        seen, real = [], pointtrack._readout

        def note(x, y, train, validation):
            seen.append(train | validation)
            return real(x, y, train, validation)

        with mock.patch.object(pointtrack, "_readout", note):
            _, each = reach.read(rows, move, fold, PATCH, n_boot=5)
        self.assertEqual(len(seen), 2 * pointtrack.N_FOLDS)  # the way and the control
        folds = each["video"] % pointtrack.N_FOLDS
        for k, fitted in enumerate(seen[: pointtrack.N_FOLDS]):
            self.assertEqual(set(folds[~fitted]), {k})

    def test_what_is_learned_by_heart_does_not_show(self):
        """Tokens of nothing but noise, with more numbers than there are to fit it from: a readout that answered the
        videos it was fitted on would seem to know the way."""
        rows, move, fold = made_up(everything, n_videos=10, per_video=12)
        random = np.random.default_rng(1)
        rows["x"] = {pair: random.normal(size=(120, 300)).astype(np.float32) for pair in rows["x"]}
        report, each = reach.read(rows, move, fold, PATCH, n_boot=5)
        self.assertLess(abs(float(each["way"].mean())), 0.2)
        self.assertLess(abs(float(each["control"].mean())), 0.2)

    def test_too_few_videos_are_refused_and_an_empty_distance_is_not_read(self):
        rows, move, fold = made_up(everything)
        with self.assertRaises(ValueError):
            reach.read(rows, move, fold % 2, PATCH)
        report, _ = reach.read(rows, np.minimum(np.abs(move), 3.0), fold, PATCH, n_boot=5)
        self.assertEqual(report["by_move"][-1]["tokens"], 0)
        self.assertTrue(np.isnan(report["by_move"][-1]["way"]["value"]))
        self.assertIn("not read", reach.format_report(report))

    def test_the_moves_are_those_of_the_track(self):
        random = np.random.default_rng(0)
        tracks = [random.normal(size=(3, 30, 2)), random.normal(size=(2, 30, 2))]
        rows = {"video": np.array([0, 1, 1]), "point": np.array([2, 0, 1]), "frame": np.array([10, 9, 20])}
        for sign in (1, -1):
            move = reach.moves(tracks, rows, sign)
            for i in range(3):
                track, s = tracks[rows["video"][i]][rows["point"][i]], rows["frame"][i]
                for k, pair in enumerate(pointtrack.PAIR_FRAMES):
                    first, last = (s, s + pair) if sign == 1 else (s - pair, s)
                    np.testing.assert_allclose(move[i, k], track[last] - track[first])


class Blob(torch.nn.Module):
    """Every token holds how the one bright blob moved between the two frames: across, down as a way, and log2."""

    takes_frame_times = False

    def forward(self, clip):
        b, _, t, height, width = clip.shape
        bright = (clip.mean(dim=1) > 0).float()
        area = bright.sum(dim=(2, 3)).clamp_min(1.0)
        y = (bright.sum(dim=3) * torch.arange(height)).sum(dim=2) / area
        x = (bright.sum(dim=2) * torch.arange(width)).sum(dim=2) / area
        across, down = x[:, 1::2] - x[:, 0::2], y[:, 1::2] - y[:, 0::2]
        far = torch.hypot(across, down)
        code = torch.stack([across / far.clamp_min(0.5), down / far.clamp_min(0.5), far.clamp_min(0.5).log2()], dim=-1)
        tokens = (height // PATCH) * (width // PATCH)
        return code[:, :, None].expand(b, t // 2, tokens, 3).reshape(b, -1, 3)


class EachFrame(Blob):
    """The same as a token per frame, as LeVJEPA's: the token of a pair's second frame."""

    def forward(self, clip):
        pair = super().forward(clip)
        return torch.cat([torch.zeros_like(pair), pair], dim=1)


class TheCommand(unittest.TestCase):
    WIDTH, HEIGHT = 340, 256  # the square is its middle

    def data(self, order="xy", n_videos=15, frames=40):
        """Videos of one blob on a straight line, its way another in each."""
        random, data = np.random.default_rng(0), {}
        for v in range(n_videos):
            angle = 2 * np.pi * v / n_videos + 0.1
            step = random.uniform(1.0, 5.0) * np.array([np.cos(angle), np.sin(angle)])
            centre = np.array([170.0, 128.0]) + (np.arange(frames)[:, None] - frames / 2) * step
            video = np.zeros((frames, self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
            for k, (x, y) in enumerate(np.rint(centre).astype(int)):
                video[k, max(0, y - 8) : max(0, y + 9), max(0, x - 8) : max(0, x + 9)] = 255
            points = (centre / np.array([self.WIDTH, self.HEIGHT]))[None].astype(np.float32)
            gone = ((centre < [52, 9]) | (centre > [288, 246])).any(axis=1)[None]
            shares = points if order == "xy" else points[..., ::-1]
            data[f"blob{v:02d}"] = {"points": shares.copy(), "occluded": gone, "video": video}
        return data

    def go(self, folder, *more, data=None, encoder=None, tubelet=2):
        path = Path(folder) / "tapvid.pkl"
        path.write_bytes(pickle.dumps(data if data is not None else self.data()))

        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder or Blob(), {"patch_size": 16, "tubelet_size": tubelet}, "made_up", torch.device("cpu")

        given = ["pointtrack-reach", "--run", folder, "--tapvid", str(path), "--out", folder, "--size", "256", *more]
        with mock.patch.object(run, "load_encoder", load_encoder), mock.patch.object(pointtrack, "MIN_LABELS", 10):
            return run.main(given)

    def test_from_the_pixels_to_the_report(self):
        for anchor, order in (("first", "xy"), ("last", "yx")):
            data = self.data(order)
            with tempfile.TemporaryDirectory() as folder:
                self.go(folder, "--anchor", anchor, "--tag", "blobs", "--point-order", order, data=data)
                name = "made_up_anchorlast_blobs" if anchor == "last" else "made_up_blobs"
                written = json.loads((Path(folder) / f"g0_pointtrack_reach_{name}.json").read_text())
                with np.load(Path(folder) / f"g0_pointtrack_reach_{name}_rows.npz") as saved:
                    each = {key: saved[key] for key in saved.files}
            read = {(r["from"], r["to"]): r for r in written["reach"]["by_move"]}
            self.assertIsNone(written["reach"]["by_move"][-1]["to"])
            self.assertEqual(written["reach"]["patch_pixels"], 16)
            self.assertEqual(written["settings"]["pairs_share_their"], f"{anchor} frame")
            self.assertEqual(written["settings"]["point_order"], order)
            for edges in ((0.25, 0.5), (0.5, 1.0), (1.0, 2.0)):
                self.assertGreater(read[edges]["tokens"], 50)
                self.assertGreater(read[edges]["way"]["value"], 0.95, (anchor, edges))
                self.assertLess(read[edges]["control"]["value"], 0.5)
                self.assertLess(read[edges]["off"], 0.2)
            # every move is the blob's own step times the frames apart, in patches of the square
            for v, name in enumerate(each["names"]):
                points = data[str(name)]["points"][0, :, :: 1 if order == "xy" else -1] * [self.WIDTH, self.HEIGHT]
                step, mine = np.linalg.norm(points[1] - points[0]), each["video"] == v
                np.testing.assert_allclose(each["patches"][mine], step * each["pair"][mine] / 16, rtol=2e-2)

    def test_a_video_is_in_one_fold_and_the_folds_are_the_test_s(self):
        real, given = reach.read, {}

        def note(rows, move, fold, patch, **more):
            given.update(video=rows["video"], fold=fold)
            return real(rows, move, fold, patch, n_boot=3, **more)

        data = self.data()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(reach, "read", note):
            self.go(folder, "--point-order", "xy", data=data)
        of_video = pointtrack.fold_of(data)
        for v, name in enumerate(sorted(data)):
            self.assertEqual(set(given["fold"][given["video"] == v]), {of_video[name]})

    def test_a_token_per_frame_is_read_at_its_own_frame_or_not_at_all(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "--anchor last"):
                self.go(folder, "--point-order", "xy", encoder=EachFrame(), tubelet=1)
            self.assertEqual(list(Path(folder).glob("g0_*")), [])
            report = self.go(folder, "--point-order", "xy", "--anchor", "last", encoder=EachFrame(), tubelet=1)
            self.assertGreater(report["reach"]["by_move"][3]["way"]["value"], 0.9)

    def test_a_quick_check_has_a_name_of_its_own(self):
        with tempfile.TemporaryDirectory() as folder:
            self.go(folder, "--point-order", "xy", "--max-videos", "12", "--every", "2")
            names = sorted(path.name for path in Path(folder).glob("g0_*"))
        stem = "g0_pointtrack_reach_made_up_every2_first12"
        self.assertEqual(names, [f"{stem}.json", f"{stem}_rows.npz"])

    def test_rows_and_tracks_that_do_not_match_are_refused(self):
        real = reach.moves
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(reach, "moves", lambda tracks, rows, sign: -real(tracks, rows, sign)):
                with self.assertRaisesRegex(RuntimeError, "do not match"):
                    self.go(folder, "--point-order", "xy")


if __name__ == "__main__":
    unittest.main()
