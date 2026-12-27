# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The hidden-object test (evals/input_format_study/hidden.py), on encoders whose memory is known, and the reader of
Perception Test (perception.py) on files made up here."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import hidden, perception, pointtrack, run, tapvid

GRID, PATCH = 16, 16


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


class Remembers(torch.nn.Module):
    """A token a frame: a random map of its patch's colours, and its place.  A grey patch has, with a memory of
    `memory` frames, what one of them showed there: "copies" what was there when it was last clear; "carries" what is
    there now if the picture went on as between the last two clear frames (whole patches a step, to the right)."""

    def __init__(self, memory, tubelet=1, place=1.0):
        super().__init__()
        self.memory, self.tubelet = memory, tubelet
        self.register_buffer("map", torch.randn((12, 64), generator=generator(1)))
        self.register_buffer("where", place * torch.randn((GRID * GRID, 64), generator=generator(2)))

    def forward(self, clip, frame_times=None):
        b, _, t, height, _ = clip.shape
        if self.tubelet == 2:  # frames fed twice: one of each
            clip = clip[:, :, 1::2]
            t = clip.shape[2]
        each = clip.transpose(1, 2).reshape(b * t, 3, height, height)
        colours = F.unfold(F.avg_pool2d(each, 8), 2, stride=2).transpose(1, 2).reshape(b, t, GRID, GRID, 12)
        grey = (each == 0).all(dim=1).float()[:, None]
        grey = (F.avg_pool2d(grey, PATCH) == 1).reshape(b, t, GRID, GRID)
        out = colours.clone()
        if self.memory != "none" and t > 1:
            for frame in range(1, t):
                last = out[:, frame - 1]
                if self.memory == "carries":  # it has to have seen two clear frames to know that things move
                    last = torch.where((torch.ones(b) * frame >= 2).to(clip.device)[:, None, None, None],
                                       last.roll(1, dims=2), last)  # fmt: skip
                out[:, frame] = torch.where(grey[:, frame, :, :, None], last, out[:, frame])
        tokens = (out.reshape(b, t, GRID * GRID, 12) @ self.map) + self.where
        return tokens.reshape(b, t * GRID * GRID, 64)


def sliding(n_videos=8, frames=60, step=None):
    """Videos of 256 px whose left half stands still and whose right half goes one patch to the right in 6 frames,
    with points on both.  Colours differ from patch to patch."""
    data = {}
    for v in range(n_videos):
        r = np.random.default_rng(v)
        cells = r.integers(20, 235, (16, 40, 2, 2, 3))
        wall = cells.transpose(0, 2, 1, 3, 4).reshape(32, 80, 3).repeat(8, axis=0).repeat(8, axis=1).astype(np.uint8)
        video = np.zeros((frames, 256, 256, 3), dtype=np.uint8)
        gone = [int(16 * (t // 6)) for t in range(frames)]
        for t in range(frames):
            video[t, :, :128] = wall[:, :128]
            left = 400 - gone[t]
            video[t, :, 128:] = wall[:, left : left + 128]
        still = np.stack([np.full((frames, 2), (x, y)) for x, y in ((40.0, 72.0), (72.0, 136.0), (56.0, 200.0))])
        moving = np.stack([
            np.stack([start + np.array(gone), np.full(frames, y)], axis=1)
            for start, y in ((72.0, 56.0), (80.0, 120.0), (88.0, 184.0), (136.0, 88.0))  # the last is gone after 42
        ])  # fmt: skip
        points = np.concatenate([still, moving]) + 0.5
        occluded = np.zeros(points.shape[:2], dtype=bool)
        occluded[3:] = (points[3:, :, 0] < 128 + 16) | (points[3:, :, 0] >= 256 - 16)
        data[f"slide{v}"] = {"points": (points / 256).astype(np.float32), "occluded": occluded, "video": video}
    return data


class TheRows(unittest.TestCase):
    def test_where_the_block_lies(self):
        rng = np.random.default_rng(0)
        tracks = rng.uniform(0, 256, (40, 1, 2)) + np.cumsum(rng.normal(0, 1.0, (40, 70, 2)), axis=1)
        seen = ((tracks >= 0) & (tracks < 256)).all(axis=2) & (rng.uniform(size=(40, 70)) < 0.9)
        rows = hidden.pick_rows(tracks, seen, 6, 256, 16, 4, rng)
        self.assertEqual(set(rows["frame"]), {42, 46, 50, 54, 58, 62, 66})
        self.assertLessEqual(len(rows["frame"]), hidden.MOST)
        place = rows["at"] - rows["corner"]
        self.assertTrue((place >= 1).all() and (place <= hidden.SIDE - 2).all())  # never in the outer ring
        self.assertTrue((rows["corner"] >= 0).all() and (rows["corner"] <= 16 - hidden.SIDE).all())
        self.assertEqual({tuple(p) for p in place}, {(a, b) for a in range(1, 5) for b in range(1, 5)})
        for i, t, at, was, was2, moved, moved2 in zip(
            *(rows[key] for key in ("point", "frame", "at", "was", "was2", "moved", "moved2"))
        ):
            self.assertTrue(seen[i, t] and seen[i, t - 6] and seen[i, t - 12])
            for where, back in ((at, 0), (was, 6), (was2, 12)):
                self.assertEqual(tuple(where), tuple((tracks[i, t - back][::-1] // 16).astype(int)))
            self.assertAlmostEqual(moved, np.linalg.norm(tracks[i, t] - tracks[i, t - 6]) / 16)
            self.assertAlmostEqual(moved2, np.linalg.norm(tracks[i, t] - tracks[i, t - 12]) / 16)
        with mock.patch.object(hidden, "MOST", 9):
            self.assertEqual(len(hidden.pick_rows(tracks, seen, 6, 256, 16, 4, rng)["frame"]), 9)
        self.assertIsNone(hidden.pick_rows(tracks[:, :42], seen[:, :42], 6, 256, 16, 4, rng))

    def test_what_is_shown(self):
        frames = torch.arange(60.0)[:, None, None, None] + 1 + torch.zeros(60, 3, 256, 256)
        rows = {"frame": np.array([45, 50]), "corner": np.array([[2, 3], [9, 0]])}
        clip = hidden.covered_clips(frames, rows, np.arange(2), 4, 2, 6, 16)
        self.assertEqual(clip[0, 0, :, 0, 255].tolist(), [28, 34, 40, 46])
        grey = torch.zeros(2, 4, 256, 256, dtype=torch.bool)
        grey[0, 2:, 32:128, 48:144] = True
        grey[1, 2:, 144:240, 0:96] = True
        self.assertTrue(torch.equal(clip[:, 1] == 0, grey))
        numbers = hidden._numbers(rows["corner"], 16)
        self.assertEqual(numbers[0, :7].tolist(), [35, 36, 37, 38, 39, 40, 51])
        tokens = torch.arange(256.0)[None, :, None].expand(2, -1, 1)
        self.assertTrue(torch.equal(hidden._of_block(tokens, rows["corner"], 16)[:, :, 0].long(), numbers))


    def test_which_frames_every_token_is_of(self):
        """An encoder whose tokens say which frame, after which, and which patch."""
        def alone(some, back):
            which = torch.as_tensor(some)[:, None].float().expand(-1, 256)
            patches = torch.arange(256.0)[None].expand(len(some), -1)
            return torch.stack([which, torch.full_like(which, float(back)), patches], dim=2)

        def encode(clip, back):
            grey = (clip[:, 0, :, ::16, ::16] == 0).flatten(2).sum(dim=1).float()  # covered frames of every patch
            return torch.stack([grey, torch.full_like(grey, float(len(back)))], dim=2)

        tracks = np.zeros((3, 60, 2)) + np.array([[60.0, 70.0], [130.0, 90.0], [200.0, 200.0]])[:, None]
        tracks[1, :, 0] += np.arange(60)
        frames = torch.ones(60, 3, 256, 256)
        rows, tokens = hidden.of_video(encode, alone, frames, tracks, np.ones((3, 60), dtype=bool), 6, 16, 6, 8,
                                       np.random.default_rng(0))  # fmt: skip
        frame, at = torch.as_tensor(rows["frame"]).float(), torch.as_tensor(rows["at"][:, 0] * 16 + rows["at"][:, 1])
        for key, back in (("clear", 0), ("after", 6)):
            wanted = torch.stack([frame, torch.full_like(frame, float(back)), at.float()], dim=1)
            self.assertTrue(torch.equal(tokens[key].float(), wanted), key)
        self.assertEqual(tuple(tokens["place"].shape), (1, 256, 3))  # the mean clear token of every patch
        self.assertTrue(torch.equal(tokens["place"][0, :, 2], torch.arange(256.0)))
        self.assertAlmostEqual(float(tokens["place"][0, 7, 0]), np.unique(rows["frame"]).mean(), places=4)
        numbers = hidden._numbers(rows["corner"], 16)
        for kind, back in (("A", 6), ("B", 12)):  # the last clear frame, at the patches of the block
            got = tokens[f"copied_{kind}"].float()
            self.assertTrue(torch.equal(got[:, :, 0], (frame - back)[:, None].expand(-1, 36)), kind)
            self.assertTrue(torch.equal(got[:, :, 2], numbers.float()) and not got[:, :, 1].any())
        for kind, covered, length in hidden.KINDS:
            got = tokens[f"{kind}{length}"].float()
            self.assertTrue((got[:, :, 0] == covered).all() and (got[:, :, 1] == length).all())


class TheNumbers(unittest.TestCase):
    def test_the_mean_of_a_place_is_over_the_other_videos(self):
        tokens, video = torch.randn(9, 2, 5, generator=generator()), np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        numbers = torch.tensor([[0, 1], [0, 2], [1, 2], [0, 1], [0, 0], [2, 1], [1, 0], [3, 0], [0, 1]])
        got = hidden.of_others(tokens, numbers, video, 4)
        for i in range(9):
            for j in range(2):
                same = numbers == numbers[i, j]
                others = same & torch.as_tensor(video != video[i])[:, None]
                mean = tokens[others if others.any() else same].mean(dim=0)
                torch.testing.assert_close(got[i, j], tokens[i, j] - mean)

    def test_a_patch_that_no_other_video_has_loses_nothing(self):
        """Every row has a patch of its own: the mean of its place is that of the other videos' whole frames."""
        n, dim = 6, 32
        at = np.stack([np.arange(4, 10), np.arange(9, 3, -1)], axis=1)
        written, look = torch.randn(256, dim, generator=generator(1)), torch.randn(n, 256, dim, generator=generator(2))
        rows = {"video": np.arange(n), "corner": at - 2, "at": at, "was": at, "was2": at}
        numbers = hidden._numbers(rows["corner"], 16)
        spot = torch.as_tensor(at[:, 0] * 16 + at[:, 1])
        each = torch.arange(n)
        under = (written[None] + look)[each[:, None], numbers]
        tokens = {f"{kind}{length}": under for kind, _, length in hidden.KINDS}
        tokens.update(clear=(written[None] + look)[each, spot], copied_A=under, copied_B=under,
                      place=written[None] + 0.1 * torch.randn(n, 256, dim, generator=generator(3)))  # fmt: skip
        out = hidden.score(rows, tokens, 256)
        self.assertGreater(out["margin_copied_A"].min(), 0.7)  # it says all, in every row

    def scored(self, know, place=1.5, n=900):
        """Margin and shift of tokens under a block that know a share of what is there, a place written in each."""
        rng, video = np.random.default_rng(0), np.repeat(np.arange(18), n // 18)
        at = rng.integers(1, 15, (n, 2))
        corner = np.clip(at - rng.integers(1, 5, (n, 2)), 0, 10)
        was = np.clip(at + rng.integers(-1, 2, (n, 2)), 0, 15)
        numbers, k = hidden._numbers(corner, 16), 36
        written = place * torch.randn(256, 256, generator=generator(1))
        look, noise = (torch.randn(n, k, 256, generator=generator(s)) for s in (2, 3))
        inside = at - corner
        own = torch.arange(n), torch.as_tensor(inside[:, 0] * 6 + inside[:, 1])
        under = written[numbers] + know * look + (1 - know) * noise
        spot = torch.as_tensor(at[:, 0] * 16 + at[:, 1])
        clear = written[spot] + look[own]
        left_in = hidden.scores(under, clear, at, was, corner)
        clean_clear = hidden.of_others(clear[:, None], spot[:, None], video, 256)[:, 0]
        clean = hidden.scores(hidden.of_others(under, numbers, video, 256), clean_clear, at, was, corner)
        return [float(np.nanmean(one)) for one in (*clean, *left_in)], np.isnan(clean[1]), at, was, corner

    def test_tokens_that_know_nothing_score_nothing(self):
        (margin, shift, with_place, _), absent, at, was, corner = self.scored(0.0)
        self.assertLess(abs(margin), 0.03)
        self.assertLess(abs(shift), 0.03)
        self.assertGreater(with_place, 0.5)  # what it would be if a token's place were taken for a memory
        inside = ((was >= corner) & (was < corner + 6)).all(axis=1) & (was != at).any(axis=1)
        np.testing.assert_array_equal(absent, ~inside)
        same = torch.randn(1, 1, 8).expand(5, 36, 8)  # one look all over the block is no knowledge of where
        place = np.full((5, 2), 3)
        self.assertLess(np.abs(hidden.scores(same, same[:, 0], place, place, place - 2)[0]).max(), 1e-6)
        margins = [self.scored(know)[0][0] for know in (0.0, 0.3, 0.6, 1.0)]
        self.assertEqual(margins, sorted(margins))
        self.assertGreater(margins[-1], 0.85)

    def test_the_gain_and_its_intervals(self):
        rng = np.random.default_rng(0)
        video, values = np.repeat(np.arange(12), 20), rng.normal(0.05, 0.3, 240)
        values[5] = np.nan
        some = np.ones(240, dtype=bool)
        got = hidden.gain(values, some, video, 4000, 0)
        self.assertAlmostEqual(got["value"], np.nanmean(values))
        self.assertEqual((got["rows"], got["groups"]), (239, 12))
        self.assertTrue(got["low"] < got["low80"] < got["value"] < got["high80"] < got["high"])
        by_video = np.array([np.nanmean(values[video == v]) for v in range(12)])
        self.assertAlmostEqual(got["high80"] - got["low80"], 2 * 1.2816 * by_video.std() / 12**0.5, delta=0.015)
        self.assertTrue(np.isnan(hidden.gain(values, some & (np.arange(240) < 20), video, 10, 0)["low80"]))

    def test_moving_and_still_are_never_together(self):
        n = 400
        rng = np.random.default_rng(1)
        moved = rng.choice([0.1, 0.5, 1.5], n)
        rows = {"video": np.repeat(np.arange(10), 40), "moved": moved, "moved2": moved[::-1].copy()}
        for kind, _, length in hidden.KINDS:
            rows[f"margin_{kind}{length}"] = rng.normal(size=n) + length
            rows[f"shift_{kind}{length}"] = np.where(rng.uniform(size=n) < 0.5, np.nan, rng.normal(size=n))
        rows["margin_copied_A"], rows["margin_copied_B"] = rng.normal(size=n), rng.normal(size=n)
        found = hidden.read_hidden(rows, n_boot=50)
        for kind, short, its in (("A", 2, rows["moved"]), ("B", 3, rows["moved2"])):
            for name, some in (("moving", its >= 1), ("still", its < 0.25)):
                entry = found[kind][name]
                self.assertEqual(entry["rows"], some.sum())
                gain = (rows[f"margin_{kind}8"] - rows[f"margin_{kind}{short}"])[some].mean()
                self.assertAlmostEqual(entry["gain"]["value"], gain)
                self.assertAlmostEqual(entry["copied"]["value"], rows[f"margin_copied_{kind}"][some].mean())
                self.assertEqual("shift" in entry, name == "moving")
            shift = rows[f"shift_{kind}8"][its >= 1]
            self.assertAlmostEqual(found[kind]["moving"]["shift"]["8"]["value"], np.nanmean(shift))
            self.assertEqual(found[kind]["moving"]["shift"]["8"]["rows"], np.isfinite(shift).sum())
        text = hidden.format_report({**found, "motion": {"value": 0.1, "low": 0.0, "high": 0.2}})
        self.assertEqual(text.count("M5-A"), 2)
        self.assertIn("margin of 8 frames over 2: ", text)
        self.assertIn("margin of 8 frames over 3: ", text)

    def test_the_size_of_motion(self):
        real, moved = torch.randn(200, 16, generator=generator()), np.where(np.arange(200) < 100, 2.0, 0.0)
        stood = real + 0.5
        got = hidden.motion_size(real, stood, moved, np.arange(200) % 7, n_boot=20)
        self.assertAlmostEqual(got["value"], 16 * 0.25 / float(real[:100].var(dim=0).sum()), places=5)
        self.assertEqual(got["rows"], 100)


class TheHiddenCommand(unittest.TestCase):
    def go(self, encoder, *more, data=None):
        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder, {"patch_size": 16, "tubelet_size": encoder.tubelet}, "made_up", torch.device("cpu")

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tapvid.pkl"
            path.write_bytes(pickle.dumps(data or sliding()))
            # the least number of labels is left as it is: no readout is fitted, and DAVIS has few at every 4th frame
            with mock.patch.object(run, "load_encoder", load_encoder):
                report = run.main(["pointtrack-hidden", "--run", folder, "--tapvid", str(path), "--out", folder,
                                   "--point-order", "xy", "--every", "6", *more])  # fmt: skip
            (written,) = Path(folder).glob("*.json")
            with np.load(next(Path(folder).glob("*_rows.npz"))) as saved:
                rows = {key: saved[key] for key in saved.files}
        return report["hidden"], rows, written.name

    def test_encoders_whose_memory_is_known(self):
        for tubelet in (1, 2):
            none, rows, name = self.go(Remembers("none", tubelet))
            self.assertEqual(name, "g0_pointtrack_hidden_made_up_every6.json")
            self.assertGreater(none["A"]["moving"]["rows"], 40)
            self.assertGreater(none["A"]["still"]["rows"], 40)
            copies, _, _ = self.go(Remembers("copies", tubelet))
            carries, _, _ = self.go(Remembers("carries", tubelet))
            for kind in ("A", "B"):
                for state in ("moving", "still"):  # nothing under the block: nothing scored, whatever the clip
                    for one in none[kind][state]["margin"].values():
                        self.assertLess(abs(one["value"]), 0.1, (tubelet, kind, state))
                # copying gives what stands still, and nothing of what has moved on; a longer clip adds nothing
                self.assertGreater(copies[kind]["still"]["margin"]["8"]["value"], 0.6)
                self.assertGreater(copies[kind]["still"]["copied"]["value"], 0.6)
                self.assertAlmostEqual(copies[kind]["moving"]["gain"]["value"], 0.0, places=5)
                self.assertLess(copies[kind]["moving"]["shift"]["8"]["value"], -0.5)  # it stayed behind
            # one that carries needs two clear frames: 8 has them and 2 has not
            self.assertGreater(carries["A"]["moving"]["gain"]["low"], 0.4)
            self.assertGreater(carries["A"]["moving"]["shift"]["8"]["value"], 0.5)
            self.assertLess(carries["A"]["moving"]["margin"]["2"]["value"], 0.2)

    def test_the_frame_rate_is_that_of_the_videos(self):
        data = {name: {**record, "fps": np.array(30.0)} for name, record in sliding(3, frames=80).items()}
        with self.assertRaisesRegex(SystemExit, "wrong times"):
            self.go(Remembers("none"), data=data)
        told, real = [], Remembers.forward

        def forward(self, clip, frame_times=None):
            told.append((clip.shape[2], frame_times[0].tolist()))
            return real(self, clip)

        encoder = Remembers("none")
        encoder.takes_frame_times = True
        pairs, alone = [], pointtrack._alone

        def kept(student, frames, firsts, pair, *more):
            pairs.append((pair, int(np.min(firsts))))
            return alone(student, frames, firsts, pair, *more)

        with mock.patch.object(Remembers, "forward", forward), mock.patch.object(pointtrack, "_alone", kept):
            _, rows, name = self.go(encoder, "--fps", "30", data=data)
        # the frame alone; after the one a step before it; and the last clear frames, alone
        self.assertEqual(pairs[:4], [(0, 56), (8, 48), (0, 48), (0, 40)])
        self.assertEqual(name, "g0_pointtrack_hidden_made_up_30fps_every6.json")
        clips = [times for length, times in told if length == 8]
        np.testing.assert_allclose(clips[0], np.arange(8) * 8 / 30, rtol=1e-6)  # 8 frames of 30: 0.27 s
        self.assertEqual(int(rows["frame"].min()), 56)
        # a frame after itself and after the one before it are told the same time: the clock is not taken for motion
        two = {tuple(np.round(times, 4)) for length, times in told if length == 2}
        self.assertEqual(two, {(0.0, round(8 / 30, 4))})

    def test_two_models_on_the_same_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for memory, seed in (("carries", "0"), ("copies", "0"), ("copies", "1")):
                _, rows, _ = self.go(Remembers(memory), "--seed", seed)
                paths.append(str(Path(folder) / f"{memory}{seed}_rows.npz"))
                np.savez(paths[-1], **rows)
            found = run.main(["pointtrack-hidden-against", *paths[:2]])
            with np.load(paths[0]) as a, np.load(paths[1]) as b:
                some = a["moved"] >= 1
                more = (a["margin_A8"] - a["margin_A2"] - b["margin_A8"] + b["margin_A2"])[some]
            self.assertAlmostEqual(found["margin_A"]["value"], float(more.mean()), places=5)
            self.assertGreater(found["margin_A"]["low"], 0.3)
            self.assertGreater(found["shift_A"]["low"], 0.3)
            same = run.main(["pointtrack-hidden-against", paths[0], paths[0]])
            self.assertEqual({one["value"] for one in same.values()}, {0.0})
            with np.load(paths[0]) as a:
                rows = {key: a[key] for key in a.files}
            for key in ("names", "point", "frame", "corner", "at", "was", "was2"):
                with self.assertRaisesRegex(ValueError, f"rows: {key} differs"):
                    hidden.against(rows, {**rows, key: rows[key][::-1]}, n_boot=5)
            with self.assertRaisesRegex(SystemExit, "not read on the same rows"):
                run.main(["pointtrack-hidden-against", paths[0], paths[2]])


class OtherTimes(unittest.TestCase):
    def test_the_common_test_at_another_rate_for_as_long_as_it_lasts(self):
        was = pointtrack.FPS, pointtrack.PAIR_FRAMES, pointtrack.SHOWN, pointtrack.CANONICAL_FRAMES
        with pointtrack.timing(30, (1, 2, 4, 7), 7):
            self.assertEqual((pointtrack.FPS, pointtrack.PAIR_FRAMES, pointtrack.SHOWN, pointtrack.CANONICAL_FRAMES),
                             (30.0, (1, 2, 4, 7), (0, 1, 2, 4, 7), 7))  # fmt: skip
            np.testing.assert_allclose(pointtrack.realvideo.claimed_times([3, 10], 1.0), [0, 7 / 30], rtol=1e-6)
            tracks = np.zeros((1, 20, 2)) + np.arange(20)[None, :, None] * np.array([2.0, 0.0]) + 20
            occluded = np.zeros((1, 20), dtype=bool)
            labels = pointtrack.labels_of(tracks / 256, occluded, 256, 256, 256, 16, anchor="last")
            self.assertEqual((labels["frame"].min(), set(np.round(labels["dx"], 5))), (7, {14.0}))
        with self.assertRaises(RuntimeError), pointtrack.timing(pairs=(2, 4, 6, 9, 12)):
            self.assertEqual(pointtrack.SHOWN, (0, 2, 4, 6, 9, 12))
            raise RuntimeError
        self.assertEqual((pointtrack.FPS, pointtrack.PAIR_FRAMES, pointtrack.SHOWN, pointtrack.CANONICAL_FRAMES), was)
        self.assertEqual(pointtrack.realvideo.FPS, 24.0)
        for wrong in ((30, (1, 2), 6), (24, (4, 2, 6), 6), (0.0001 * -1, None, None)):
            with self.assertRaises(ValueError), pointtrack.timing(*wrong):
                pass

    def test_uneven_clips(self):
        gaps = []
        for s in range(40, 90):
            clips = {pair: pointtrack.past_frames(s - pair, pair, 3, pointtrack.UNEVEN) for pair in (1, 2, 4, 6)}
            for pair, frames in clips.items():
                self.assertEqual((len(frames), *frames[-2:]), (6, s - pair, s))
                self.assertTrue((np.diff(frames) > 0).all())
                self.assertGreaterEqual(frames[0], s - pair - pointtrack.past_reach(3, 0))
                np.testing.assert_array_equal(np.diff(frames)[:-1], np.diff(clips[1])[:-1])  # the pair alone differs
            gaps += list(np.diff(clips[1])[:-1])
        self.assertEqual(set(gaps), set(pointtrack.UNEVEN_GAPS))
        self.assertEqual(pointtrack.past_reach(2, 0), 24)

    def test_the_command(self):
        report, seen = {}, {}

        def body(args):
            seen.update(fps=pointtrack.FPS, pairs=pointtrack.PAIR_FRAMES, label=pointtrack.CANONICAL_FRAMES)
            return report

        with mock.patch.object(run, "_run_pointtrack", body):
            run.main(["pointtrack", "--run", "x", "--tapvid", "y", "--out", "z", "--pairs", "2", "4", "6", "9", "12"])
            self.assertEqual(seen, {"fps": 24.0, "pairs": (2, 4, 6, 9, 12), "label": 6})
            run.main(["pointtrack", "--run", "x", "--tapvid", "y", "--out", "z"])
            self.assertEqual(seen, {"fps": 24.0, "pairs": (1, 2, 4, 6), "label": 6})
            with self.assertRaisesRegex(SystemExit, "label-frames"):
                run.main(["pointtrack", "--run", "x", "--tapvid", "y", "--out", "z", "--pairs", "1", "2"])
        # the whole of it, on longer gaps and on uneven clips, under names of their own

        class Tokens(torch.nn.Module):
            def forward(self, clip, times=None):
                b, _, t, height, _ = clip.shape
                pooled = F.avg_pool2d(clip.transpose(1, 2).reshape(b * t, 3, height, height), 16)
                return pooled.flatten(2).transpose(1, 2).repeat(1, 1, 3).reshape(b, t * GRID * GRID, 9)

        def load_encoder(args, resolution, frames_per_clip=16):
            return Tokens(), {"patch_size": 16, "tubelet_size": 1}, "made_up", torch.device("cpu")

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tapvid.pkl"
            path.write_bytes(pickle.dumps(sliding(6)))
            given = ["pointtrack", "--run", folder, "--tapvid", str(path), "--out", folder, "--point-order", "xy",
                     "--anchor", "last", "--every", "3"]  # fmt: skip
            with mock.patch.object(run, "load_encoder", load_encoder), mock.patch.object(pointtrack, "MIN_LABELS", 5):
                long = run.main([*given, "--layouts", "alone", "--pairs", "2", "4", "6", "9", "12"])
                uneven = run.main([*given, "--layouts", "past", "--past-tokens", "2", "--past-stride", "0"])
                run.main([*given, "--layouts", "past", "--past-tokens", "2", "--from-frame", "30"])
                with self.assertRaisesRegex(SystemExit, "label-frames"):
                    run.main([*given, "--fps", "30"])
            rows = []
            for file in sorted(Path(folder).glob("*tokens2*_rows.npz")):
                with np.load(file) as saved:
                    rows.append([saved[f"past_{key}"].tolist() for key in ("video", "point", "frame")])
            names = sorted(path.name for path in Path(folder).glob("*.json"))
        self.assertEqual(names, [
            "g0_pointtrack_made_up_24fps_pairs2-4-6-9-12_label6_anchorlast_alone_every3.json",
            "g0_pointtrack_made_up_anchorlast_past_tokens2stride0_every3.json",
            "g0_pointtrack_made_up_anchorlast_past_tokens2stride2_every3_from30.json",
        ])  # fmt: skip
        self.assertEqual(rows[0], rows[1])  # uneven clips and even ones, on the same labels
        self.assertEqual(min(rows[0][2]), 30)
        self.assertEqual(set(long["alone"]["readout"]), {"2", "4", "6", "9", "12"})
        self.assertEqual(long["settings"]["pair_frames"], [2, 4, 6, 9, 12])
        self.assertEqual(set(uneven["past"]["readout"]), {"1", "2", "4", "6"})


class PerceptionTest(unittest.TestCase):
    def files(self, folder, rate=30.0, order="n2", **more):
        """Two videos of 40 frames of 120 x 200; one point seen throughout and one missing from 10 to 19."""
        videos = Path(folder) / "videos" / "inside"
        videos.mkdir(parents=True)
        entries = {}
        for v in range(2):
            (videos / f"video_{v}.mp4").write_bytes(b"")
            tracks = []
            for i, ids in enumerate((range(40), [*range(10), *range(20, 40)])):
                where = [[0.25 + 0.01 * i, t / 100 + 0.1 * v] for t in ids]  # (y, x)
                tracks.append({"id": i, "label": "cup", "parent_objects": [0], "frame_ids": list(ids),
                               "points": where if order == "n2" else np.array(where).T.tolist()})  # fmt: skip
            boxes = [{"id": 0, "frame_ids": [0], "bounding_boxes": []}]
            metadata = {"frame_rate": rate, "num_frames": 40}
            entries[f"video_{v}"] = {"metadata": metadata, "point_tracking": tracks, "object_tracking": boxes, **more}
        path = Path(folder) / "tracks.json"
        path.write_text(json.dumps(entries))
        return str(videos.parent), str(path)

    def opened(self, path):
        video = np.zeros((40, 120, 200, 3), dtype=np.uint8)
        video[:, :, 100:] = 200
        video[:, 0, 0, 0] = np.arange(40)
        return 40, 29.97, lambda n: video[:n]

    def test_what_is_written_is_what_the_tests_read(self):
        for order in ("n2", "2n"):
            with tempfile.TemporaryDirectory() as folder:
                out = os_path(folder, "out")
                names = perception.convert(*self.files(folder, order=order), out, most_frames=30, short_side=60,
                                           open_=self.opened, say=lambda line: None)  # fmt: skip
                data = tapvid.load(out)
                self.assertEqual((names, list(data)), (["video_0", "video_1"],) * 2)
                one = data["video_1"]
                self.assertEqual((one["points"].shape, one["video"].shape), ((2, 30, 2), (30, 60, 100, 3)))
                self.assertEqual(float(one["fps"]), 30.0)
                picture = os_path(folder, "look.png")
                self.assertEqual(perception.draw(out, picture, frames=3), "video_0")
                with perception_image(picture) as sheet:
                    self.assertEqual(sheet.size, (100, 180))
                    pixels = np.asarray(sheet)
                # its second point, (x, y) = (0.29, 0.26) of 100 x 60 at frame 29, is drawn there, over the first
                # beside it, and not at (y, x)
                colour = np.random.default_rng(1).integers(80, 256, 3)
                np.testing.assert_array_equal(pixels[120 + 15, 29], colour)
                self.assertFalse((pixels[120 + 17, 60:] == colour).all(axis=1).any())
                np.testing.assert_allclose(one["points"][0, 7], [0.17, 0.25], atol=1e-6)  # (x, y)
                self.assertFalse(one["occluded"][0].any())
                np.testing.assert_array_equal(np.flatnonzero(one["occluded"][1]), np.arange(10, 20))
                self.assertLess(one["video"][3, :, :45].mean(), 5)
                self.assertGreater(one["video"][3, :, 55:].mean(), 195)

    def test_what_does_not_fit_is_refused(self):
        def convert(folder, out="out", open_=None, **how):
            return perception.convert(*self.files(folder, **how), os_path(folder, out), open_=open_ or self.opened,
                                      say=lambda line: None)  # fmt: skip

        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "annotations say 25"):
            convert(folder, rate=25.0)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "no video was written"):
            convert(folder, rate=25.0, open_=lambda path: (40, 25.0, None))  # another rate: left out, both of them
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "has frames 0 to 38"):
            convert(folder, open_=lambda path: (39, 30.0, None))  # as with numbers that begin at 1
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "expected one list"):
            convert(folder, another=[{"frame_ids": [0], "points": [[0, 0]]}])
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "is not empty"):
            convert(folder, out="videos")
        track = {"frame_ids": [0, 1, 2], "points": [[0.5, 1.2], [0.5, 0.9], [-0.1, 0]]}
        _, occluded = perception.as_arrays([track], 4)
        self.assertEqual(occluded[0].tolist(), [True, False, True, True])  # out of the picture is out of sight
        with tempfile.TemporaryDirectory() as folder:
            said = []
            videos, tracks = self.files(folder)
            entries = json.loads(Path(tracks).read_text())
            for track in entries["video_0"]["point_tracking"]:
                track["frame_ids"], track["points"] = [35, 36], track["points"][:2]
            Path(tracks).write_text(json.dumps(entries))
            names = perception.convert(videos, tracks, os_path(folder, "out"), most_frames=30, open_=self.opened,
                                       say=said.append)  # fmt: skip
            self.assertEqual(names, ["video_1"])
            self.assertIn("left out: video_0 with no point in its first 30 frames", said[-1])
        for track, said in (({"frame_ids": [0, 0], "points": [[0, 0]] * 2}, "each once"),
                            ({"frame_ids": [0, 1, 2], "points": [[0, 0]] * 2}, "for 3 frames"),
                            ({"frame_ids": [0, 1, 2], "points": [[50, 90]] * 3}, "not shares")):  # fmt: skip
            with self.assertRaisesRegex(ValueError, said):
                perception.as_arrays([track], 5)

    def test_a_rate_for_every_video_or_for_none(self):
        with tempfile.TemporaryDirectory() as folder:
            perception.convert(*self.files(folder), os_path(folder, "out"), open_=self.opened, say=lambda line: None)
            (Path(folder) / "out" / "fps.json").write_text(json.dumps({"video_0": 30.0}))
            with self.assertRaisesRegex(ValueError, "rate for every video"):
                tapvid.load(os_path(folder, "out"))
            (Path(folder) / "out" / "fps.json").unlink()
            self.assertNotIn("fps", tapvid.load(os_path(folder, "out"))["video_0"])


def perception_image(path):
    from PIL import Image

    return Image.open(path)


def os_path(folder, name):
    return str(Path(folder) / name)


if __name__ == "__main__":
    unittest.main()
