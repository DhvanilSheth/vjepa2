# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import future, pictures, pointtrack, run

GAPS = pointtrack.PAIR_FRAMES


def paced(n_videos=10, frames=48):
    """Videos of 256 px in two halves, the upper going to the right and the lower down, each at a pace of its own,
    with points on both.  The paces differ, so that a probe asked the wrong thing answers something else."""
    data = {}
    for v in range(n_videos):
        r = np.random.default_rng(v)
        wall = r.integers(20, 235, (32, 64, 3)).repeat(8, axis=0).repeat(8, axis=1).astype(np.uint8)
        video, tracks = np.zeros((frames, 256, 256, 3), dtype=np.uint8), []
        for top, pace in zip((0, 128), r.uniform(0.6, 3.0, 2)):
            gone = np.round(pace * np.arange(frames)).astype(int)
            still = np.zeros(frames, dtype=int)
            right, down = (still, gone // 3) if top else (gone, still)
            for t in range(frames):
                across = wall[:, 200 - right[t] : 456 - right[t]]
                video[t, top : top + 128] = across[top - down[t] : top - down[t] + 128]
            for x in (20, 50, 90):
                tracks.append(np.stack([x + right, top + 20 + x * (0.5 if top else 1) + down], axis=1) + 0.5)
        points = np.stack(tracks)
        data[f"paced{v}"] = {
            "points": (points / 256).astype(np.float32), "occluded": points.max(axis=2) >= 250, "video": video
        }  # fmt: skip
    return data


class TheParts(unittest.TestCase):
    def rows(self, kind, n=400, apart=False):
        """Tokens of points at even pace: a look, and in two directions of twelve the distance shown or the speed.
        apart: the look has no part in those two, so that a probe can read the motion alone."""
        draw = np.random.default_rng(0)
        pace, look = draw.normal(size=(n, 2)) * 3, draw.normal(size=(n, 12)) * 10
        turned = np.linalg.qr(draw.normal(size=(12, 12)))[0][:, :2]
        look = look - look @ turned @ turned.T if apart else look
        x = {pointtrack.STATIC: look}
        for gap in GAPS:
            x[gap] = look + pace @ turned.T * (gap if kind == "distance" else 4)
        return x, draw.integers(0, 9, n), pace

    def test_the_plane_shows_what_the_gap_does(self):
        for kind in ("distance", "speed"):
            x, video, pace = self.rows(kind)
            got = pictures.plane(x, video, points=100, keep=3)
            self.assertEqual(got["plane"].shape, (100, 4, 3))
            self.assertAlmostEqual(got["plane_share"][:2].sum(), 1.0, places=6)  # the look is gone
            self.assertLess(np.abs(got["plane"][:, :, 2]).max(), 1e-4)
            long = np.linalg.norm(got["plane"][:, :, :2] - got["plane"][:, :, :2].mean(axis=0), axis=2).mean(axis=0)
            wanted = np.array(GAPS) / 6 if kind == "distance" else np.ones(4)
            np.testing.assert_allclose(long / long[3], wanted, atol=0.02)
            np.testing.assert_allclose(got["plane_wide"] / got["plane_wide"][3], wanted, atol=0.02)
            self.assertEqual(len(set(got["plane_row"])), 100)

    def test_what_the_time_told_adds_to_every_token_changes_nothing(self):
        x, video, _ = self.rows("distance")
        told = np.random.default_rng(1).normal(size=12) * 50
        plain = pictures.plane(x, video, points=100)
        shifted = pictures.plane({gap: v + told / max(gap, 1) for gap, v in x.items()}, video, points=100)
        np.testing.assert_allclose(shifted["plane"], plain["plane"], atol=1e-3)
        np.testing.assert_allclose(shifted["plane_wide"], plain["plane_wide"], rtol=1e-6)
        wanted = np.linalg.norm(told) * np.array([5 / 6, 1 / 3, 1 / 12, 0])
        np.testing.assert_allclose(shifted["plane_shift"], wanted, atol=0.1 * wanted[0])

    def test_the_course_of_points_in_videos_not_fitted_on(self):
        for kind in ("distance", "speed"):
            x, video, pace = self.rows(kind, 1500, apart=True)
            row, true = np.arange(0, 1500, 3), pace * 4
            got = pictures.course(x, *true.T, video % 5, row)
            self.assertEqual(got.shape, (500, 4, 2))
            far = np.hypot(*true[row].T) > 4
            off = np.angle(np.exp(1j * (np.arctan2(*got[far, 3].T) - np.arctan2(*true[row][far].T))))
            self.assertLess(np.degrees(np.median(np.abs(off))), 5)
            long = np.median(np.linalg.norm(got, axis=2)[far], axis=0)
            wanted = np.array(GAPS) / 6 if kind == "distance" else np.ones(4)
            np.testing.assert_allclose(long / long[3], wanted, atol=0.05)
            # a straight line cannot be a logarithm; without the logarithm this is under 0.3
            self.assertAlmostEqual(long[3] / np.median(np.log2(1 + np.hypot(*true[row][far].T))), 1, delta=0.3)
        # videos that show their motion in numbers of their own: only a probe that has seen them reads it
        own, still = (video % 5 == 0)[:, None], x[pointtrack.STATIC]
        x = {k: np.concatenate([np.where(own, still, v), np.where(own, v - still, 0)], axis=1) for k, v in x.items()}
        got = pictures.course(x, *true.T, video % 5, row)[:, 3]
        along = (got * true[row]).sum(axis=1) / np.hypot(*true[row].T)
        self.assertLess(abs(along[own[row, 0] & far].mean()), 0.2)
        self.assertGreater(along[~own[row, 0] & far].mean(), 2)

    def test_other_tokens_are_refused(self):
        x = np.random.default_rng(0).normal(size=(20, 8))
        self.assertLess(pictures.same_tokens(x * 1.001, x), 0.01)
        with self.assertRaisesRegex(SystemExit, "not those of this encoder"):
            pictures.same_tokens(x[::-1], x)

    def test_as_many_points_of_each_video_as_there_are(self):
        x, _, _ = self.rows("speed")
        video = np.array([0] * 380 + [1] * 15 + [2] * 5)
        row = pictures.plane(x, video, points=60)["plane_row"]
        self.assertEqual(np.bincount(video[row]).tolist(), [40, 15, 5])
        np.testing.assert_array_equal(row, pictures.plane(x, video, points=60)["plane_row"])

    def test_the_directions(self):
        x = np.random.default_rng(0).normal(size=(500, 5)) * [1, 5, 2, 0.1, 0.1] + 7
        middle, along, share = pictures.directions(x, 3)
        np.testing.assert_allclose(along.T @ along, np.eye(3), atol=1e-9)
        self.assertEqual(np.abs(along).argmax(axis=0).tolist(), [1, 2, 0])
        self.assertTrue((along.max(axis=0) > 0.9).all())
        self.assertTrue(share[0] > share[1] > share[2])
        np.testing.assert_allclose(middle, x.mean(axis=0))

    def test_the_looks_tell_two_things_apart(self):
        tokens = np.random.default_rng(0).normal(size=(64, 8)) * 0.1
        tokens[:32] += 5
        got = pictures.looks(tokens)
        self.assertEqual(got.shape, (64, 3))
        self.assertGreater(abs(got[:32, 0].mean() - got[32:, 0].mean()), 0.8)
        self.assertTrue((got >= 0).all() and (got <= 1).all())


class TheCommand(unittest.TestCase):
    def test_the_speeds_are_those_of_the_test(self):
        class Tokens(torch.nn.Module):
            takes_frame_times = True

            def forward(self, clip, frame_times):
                b, _, t, height, _ = clip.shape
                x = F.unfold(F.avg_pool2d(clip.transpose(1, 2).reshape(b * t, 3, height, height), 4), 4, stride=4)
                x = x.transpose(1, 2).reshape(b, t, (height // 16) ** 2, -1)
                told = (frame_times[:, -1] - frame_times[:, 0]).reshape(b, 1, 1, 1).float()
                x = torch.cat([x, x - torch.cat([x[:, :1], x[:, :-1]], 1)], 3)
                return (x * (1 + told)).reshape(b, -1, x.shape[3])

        def load_encoder(args, resolution, frames_per_clip=16):
            loaded.append(resolution)
            return Tokens(), {"patch_size": 16, "tubelet_size": 1}, stem[0], torch.device("cpu")

        data, loaded, stem = paced(), [], ["made_up"]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, "load_encoder", load_encoder), \
                mock.patch.object(pointtrack, "MIN_LABELS", 5), \
                mock.patch.object(pictures, "plane", functools.partial(pictures.plane, points=20)), \
                mock.patch.object(future, "foretell", side_effect=KeyboardInterrupt):
            path = Path(folder) / "tapvid.pkl"
            path.write_bytes(pickle.dumps(data))
            its = ["--run", folder, "--tapvid", str(path), "--out", folder, "--point-order", "xy", "--every", "6"]
            with self.assertRaises(KeyboardInterrupt):  # the tokens are kept before anything is fitted
                run.main(["pointtrack-future", *its])
            tokens = next(Path(folder).glob("*_tokens.npz"))
            given = ["pointtrack-pictures", *its, "--tokens", str(tokens), "--scenes", "3", "--min-points", "2"]
            loaded.clear()
            report = run.main([*given, "--tag", "a", "--map-size", "320"])
            self.assertEqual(loaded, [256, 320])
            with np.load(report["path"], allow_pickle=False) as saved:
                got = {key: saved[key] for key in saved.files}
            self.assertTrue(report["path"].endswith("g0_pictures_made_up_seed0_every6_a.npz"))
            report = run.main(["pointtrack", *its, "--anchor", "last", "--layouts", "alone"])
            with np.load(next(Path(folder).glob("g0_pointtrack_made_up*_rows.npz"))) as saved:
                test = {key: saved[key] for key in saved.files}
            stem[0] = "another"
            with self.assertRaisesRegex(SystemExit, "the encoder is another"):
                run.main(given)
            stem[0] = "made_up"
            with np.load(tokens) as saved:
                kept = {key: saved[key] for key in saved.files}
            np.savez(tokens, **{**kept, "x2": kept["x2"][::-1]})
            with self.assertRaisesRegex(SystemExit, "not those of this encoder"):
                run.main(given)
        self.assertEqual(int(got["scenes"]), 3)
        self.assertEqual(len({str(got[f"video_{i}"]) for i in range(3)}), 3)
        names, checked, said = [str(name) for name in test["videos"]], 0, []
        for i in range(3):
            name, frame = str(got[f"video_{i}"]), int(got[f"frame_{i}"])
            self.assertEqual(got[f"pictures_{i}"].shape, (5, 256, 256, 3))
            for at, gap in enumerate((0, *GAPS)):
                shown = pointtrack.square_frames(data[name]["video"][[frame - gap]], 256)
                np.testing.assert_allclose(got[f"pictures_{i}"][at] / 255.0, self.bare(shown[0]), atol=0.01)
            large = pointtrack.square_frames(data[name]["video"][[frame, frame]], 320)
            still = Tokens()(large.transpose(0, 1)[None], torch.tensor([[0.0, 0.25]]))[0, 400:]
            np.testing.assert_allclose(got[f"looks_{i}"], pictures.looks(still.numpy()), atol=1e-3)
            np.testing.assert_allclose(got[f"points_{i}"], data[name]["points"] * 256, atol=0.01)
            for point, token, dx, dy in zip(*(got[f"label_{key}_{i}"] for key in ("point", "token", "dx", "dy"))):
                row = (test["alone_video"] == names.index(name)) & (test["alone_frame"] == frame)
                (row,) = np.flatnonzero(row & (test["alone_point"] == point))
                np.testing.assert_allclose(got[f"answers_{i}"][:, :, token], test["alone_prediction"][row], atol=2e-3)
                self.assertAlmostEqual(float(dx), float(test["alone_dx"][row]), places=4)
                self.assertAlmostEqual(float(dy), float(test["alone_dy"][row]), places=4)
                checked += 1
            said.append(got[f"answers_{i}"][:, :, got[f"label_token_{i}"]])
        self.assertGreater(checked, 5)
        self.assertGreater(np.concatenate(said, axis=2).std(axis=2).min(), 0.02)  # ten times what is let pass above
        for key in ("dx", "dy", "video"):
            np.testing.assert_allclose(got[f"plane_{key}"], test[f"alone_{key}"][got["plane_row"]], atol=1e-3)
        self.assertGreater(np.abs(got["plane_dy"]).max(), 1)
        self.assertEqual(len(got["plane"]), 20)
        x = {int(key[1:]): value for key, value in kept.items() if key[0] == "x" and key[1:].isdigit()}
        its = (test["alone_dx"], test["alone_dy"], test["alone_fold"], got["plane_row"])
        np.testing.assert_allclose(got["course"], pictures.course(x, *its), atol=1e-2)

    @staticmethod
    def bare(frame):
        from evals.input_format_study import realvideo

        mean, std = (torch.tensor(its).view(3, 1, 1) for its in (realvideo.IMAGENET_MEAN, realvideo.IMAGENET_STD))
        return (frame * std + mean).permute(1, 2, 0).numpy()


if __name__ == "__main__":
    unittest.main()
