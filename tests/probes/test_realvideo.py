# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests R1 and R2 of V3_STRING/EVAL_PROTOCOL.md (evals/input_format_study/
realvideo.py), on stand-in encoders whose answers are known."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evals.input_format_study import realvideo, run
from tests.probes.test_input_format_study import _PoolingEncoder, _smooth_image

PATCH = 16
DIRECTION = torch.tensor([1.0, -0.5, 0.25, 2.0])  # what a difference of 1 looks like as a feature


def _rates(seed, size=32):
    """(rate, base) per patch of `_world`: [grid, grid] each."""
    generator = torch.Generator().manual_seed(seed)
    grid = size // PATCH
    rate = torch.rand(grid, grid, generator=generator) * 2 - 1
    rate[torch.rand(grid, grid, generator=generator) < 0.25] = 0.0
    return rate, torch.rand(grid, grid, generator=generator)


def _world(n_frames, seed, curve=0.0, size=32):
    """Frames whose every patch changes at its own constant rate (plus
    `curve` x frame^2): [n, 3, size, size].  A quarter of the patches do not
    change at all."""
    rate, base = _rates(seed, size)
    k = torch.arange(n_frames, dtype=torch.float32)[:, None, None]
    frames = base + rate * k + curve * rate * k * k
    frames = frames.repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2)
    return frames[:, None].expand(-1, 3, -1, -1).contiguous()


def _difference(clip):
    """[B, 3, T, H, W] -> second minus first frame of every pair, per patch:
    [B, T / 2, P]."""
    gray = clip.mean(dim=1)
    change = gray[:, 1::2] - gray[:, 0::2]
    return F.avg_pool2d(change, PATCH).flatten(2)


def teacher(pairs):
    return _difference(pairs)[:, 0, :, None] * DIRECTION


def displacement_student(clip, times):
    """Knows only how much each patch changed between its two frames."""
    return (_difference(clip)[..., None] * DIRECTION).flatten(1, 2)


def speed_student(clip, times):
    """Divides the change by the interval it is told, and reports the change
    that rate makes in 0.25 s."""
    interval = (times[:, 1::2] - times[:, 0::2])[:, :, None]
    return (_difference(clip) / interval * 0.25 * realvideo.FPS)[..., None].mul(DIRECTION).flatten(1, 2)


def _collect(student, timed, curve=0.0, fit_frames=60, test_frames=60, n_fit=6, n_test=4):
    lengths = {f"fit{i}": fit_frames for i in range(n_fit)}
    lengths.update({f"test{i}": test_frames for i in range(n_test)})
    seeds = {name: i for i, name in enumerate(lengths)}
    return realvideo.collect(
        student,
        teacher,
        [name for name in lengths if name.startswith("fit")],
        [name for name in lengths if name.startswith("test")],
        lambda name: _world(lengths[name], seeds[name], curve),
        timed,
    )


class TestFrames(unittest.TestCase):
    def test_clips_need_every_student_frame(self):
        self.assertEqual(realvideo.clip_starts(48), [])
        self.assertEqual(realvideo.clip_starts(49), [0])  # 7 x 6 + 6 = frame 48 is the last one used
        self.assertEqual(realvideo.clip_starts(61), [0, 12])

    def test_student_frames(self):
        frames = realvideo.student_frames(12, 4)
        self.assertEqual(frames[:4].tolist(), [12, 16, 18, 22])
        self.assertEqual(len(frames), 16)
        self.assertEqual(frames[-1], 12 + 42 + 4)

    def test_scored_tokens_have_all_candidates(self):
        self.assertEqual(realvideo.scored_tokens(0, 49).tolist(), [True] * 7 + [False])
        self.assertTrue(realvideo.scored_tokens(0, 55).all())
        self.assertEqual(int(realvideo.scored_tokens(12, 61).sum()), 7)

    def test_claimed_times(self):
        times = realvideo.claimed_times([10, 12, 16, 18], 1.5)
        np.testing.assert_allclose(times, np.array([0, 2, 6, 8]) / 24 * 1.5, rtol=1e-6)
        self.assertEqual(times.dtype, np.float32)

    def test_settings_stay_inside_what_training_drew(self):
        cells = realvideo.settings(timed=True)
        self.assertEqual(len(cells), 15)
        self.assertEqual(len({(c["pair"], c["dial"]) for c in cells}), 15)
        off_grid = {(c["pair"], c["dial"]) for c in cells if not c["on_grid"]}
        self.assertEqual(off_grid, {(1, 1.5), (2, 0.75), (4, 0.75), (6, 0.75)})  # claim half frames
        for cell in cells:
            if cell["on_grid"]:
                for frames in (cell["dial"] * cell["pair"], cell["dial"] * realvideo.TOKEN_STRIDE):
                    self.assertAlmostEqual(frames, round(frames))
        for cell in cells:
            self.assertGreaterEqual(cell["dial"] * cell["pair"], 1 - 1e-9)
            self.assertLessEqual(cell["dial"] * cell["pair"], 6 + 1e-9)
            self.assertLessEqual(cell["dial"] * realvideo.TOKEN_STRIDE, 12 + 1e-9)
            self.assertGreaterEqual(realvideo.TOKEN_STRIDE, cell["pair"])  # tokens do not overlap
            self.assertIn(cell["expected"], realvideo.CANDIDATE_FRAMES)
            self.assertAlmostEqual(cell["expected"] * cell["dial"], realvideo.CANONICAL_FRAMES)
        self.assertNotIn((1, 0.5), {(c["pair"], c["dial"]) for c in cells})  # would claim half a frame
        self.assertNotIn((6, 2.0), {(c["pair"], c["dial"]) for c in cells})  # would claim 0.5 s

    def test_an_untimed_encoder_gets_the_true_clock_only(self):
        cells = realvideo.settings(timed=False)
        self.assertEqual([(c["pair"], c["dial"], c["expected"]) for c in cells], [(p, 1.0, 6) for p in (1, 2, 4, 6)])
        self.assertTrue(all(c["on_grid"] for c in cells))

    def test_load_square_takes_the_centre(self):
        with tempfile.TemporaryDirectory() as tmp:
            pixels = np.zeros((40, 80, 3), dtype=np.uint8)
            pixels[:, 20:60] = 255  # the centre square is white
            Image.fromarray(pixels).save(Path(tmp) / "a.png")
            frames = realvideo.load_square([Path(tmp) / "a.png"] * 2, 32)
        self.assertEqual(tuple(frames.shape), (2, 3, 32, 32))
        white = (1.0 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        self.assertTrue(torch.allclose(frames[0].mean(dim=(1, 2)), white, atol=0.05))


class TestMap(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(300, 5, generator=generator, dtype=torch.float64) + 3.0
        true = torch.randn(5, 3, generator=generator, dtype=torch.float64)
        self.y = self.x @ true + 0.7 + 0.01 * torch.randn(300, 3, generator=generator, dtype=torch.float64)

    def _sums(self, rows):
        sums = realvideo.NormalEquations(5, 3)
        for part in rows.split(64):
            sums.add(self.x[part], self.y[part])
        return sums

    def test_solve_is_centred_ridge(self):
        weight, bias = self._sums(torch.arange(300)).solve(0.1)
        xc, yc = self.x - self.x.mean(0), self.y - self.y.mean(0)
        gram = xc.T @ xc
        expected = torch.linalg.solve(gram + 0.1 * gram.diagonal().mean() * torch.eye(5, dtype=torch.float64), xc.T @ yc)
        self.assertTrue(torch.allclose(weight, expected, atol=1e-9))
        self.assertTrue(torch.allclose(bias, self.y.mean(0) - self.x.mean(0) @ expected, atol=1e-9))

    def test_mse_from_sums_equals_mse_from_data(self):
        sums = self._sums(torch.arange(300))
        weight, bias = sums.solve(1.0)
        direct = float(((self.x @ weight + bias - self.y) ** 2).mean())
        self.assertAlmostEqual(sums.mse(weight, bias), direct, places=9)

    def test_merged_is_the_sum(self):
        whole = self._sums(torch.arange(300))
        merged = self._sums(torch.arange(100)).merged(self._sums(torch.arange(100, 300)))
        for a, b in zip(whole.solve(0.01), merged.solve(0.01)):
            self.assertTrue(torch.allclose(a, b, atol=1e-10))
        self.assertEqual(merged.n, 300)

    def test_fit_picks_the_strength_that_predicts_held_out_data(self):
        train, validation = self._sums(torch.arange(240)), self._sums(torch.arange(240, 300))
        weight, bias, chosen = realvideo.fit_map(train, validation)
        self.assertEqual(chosen["strength"], min(realvideo.RIDGE_GRID))  # almost noiseless: least shrinkage
        refit = self._sums(torch.arange(300)).solve(chosen["strength"])
        self.assertTrue(torch.allclose(weight, refit[0], atol=1e-10))

    def test_nearest_candidate(self):
        candidates = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]], [[0.0, 0.0], [1.0, 1.0], [5.0, 5.0]]])
        index, distances = realvideo.nearest_candidate(torch.tensor([[0.9, 1.2], [4.0, 4.0]]), candidates)
        self.assertEqual(index.tolist(), [1, 2])
        self.assertEqual(tuple(distances.shape), (2, 3))
        self.assertAlmostEqual(float(distances[1, 2]), 2.0)

    def test_nearest_is_euclidean(self):
        # (3, 0) is nearer in summed absolute difference, (2, 2) in Euclidean distance
        candidates = torch.tensor([[[3.0, 0.0], [2.0, 2.0]]])
        index, _ = realvideo.nearest_candidate(torch.zeros(1, 2), candidates)
        self.assertEqual(index.tolist(), [1])

    def test_margin(self):
        distances = torch.tensor([[4.0, 1.0, 9.0], [2.0, 2.0, 5.0], [0.0, 3.0, 1.0]])
        np.testing.assert_allclose(realvideo.margin(distances).numpy(), [0.75, 0.0, 1.0], atol=1e-6)


class TestKnownAnswers(unittest.TestCase):
    """The two codes the protocol tells apart, as stand-in encoders."""

    def test_a_displacement_code_reads_the_pair_it_was_shown(self):
        report = realvideo.analyse(_collect(displacement_student, timed=False), n_boot=50)
        self.assertAlmostEqual(report["r1"]["value"], 1.0, places=6)
        self.assertIsNone(report["r2"])
        for cell in report["cells"]:
            self.assertEqual(cell["median_frames"], cell["pair"])
            self.assertEqual(cell["share_shown"], 1.0)

    def test_a_speed_code_reads_a_quarter_second_and_follows_the_clock(self):
        report = realvideo.analyse(_collect(speed_student, timed=True), n_boot=50)
        self.assertAlmostEqual(report["r1"]["value"], 0.0, places=6)
        self.assertAlmostEqual(report["r2"]["value"], 1.0, places=6)
        self.assertAlmostEqual(report["r2"]["low"], 1.0, places=6)
        self.assertEqual(len(report["cells"]), 15)
        for cell in report["cells"]:
            self.assertEqual(cell["median_frames"], cell["expected"])
            self.assertEqual(cell["share_expected"], 1.0)

    def test_a_timed_model_that_ignores_its_clock(self):
        report = realvideo.analyse(_collect(displacement_student, timed=True), n_boot=50)
        self.assertAlmostEqual(report["r1"]["value"], 1.0, places=6)
        self.assertAlmostEqual(report["r2"]["value"], 0.0, places=6)

    def test_tokens_are_compared_with_their_own_candidates(self):
        # with a curved world every token (time-step and patch) has its own
        # candidates: a reading is exact only if student and teacher tokens line up
        report = realvideo.analyse(_collect(displacement_student, timed=False, curve=0.02), n_boot=20)
        for cell in report["cells"]:
            self.assertEqual(cell["share_shown"], 1.0)

    def test_the_student_is_told_claimed_time(self):
        seen = []

        def student(clip, times):
            seen.append(times.clone())
            return speed_student(clip, times)

        data = _collect(student, timed=True, n_fit=5, n_test=1)
        fits = seen[:5]
        for times in fits:  # the map is fitted on 0.25 s pairs under the true clock
            np.testing.assert_allclose(times[0, :4].numpy(), [0, 0.25, 0.25, 0.5], rtol=1e-6)
        tests = seen[5:]
        self.assertEqual(len(tests), len(data["cells"]))
        for times, cell in zip(tests, data["cells"]):
            self.assertAlmostEqual(float(times[0, 1]), cell["dial"] * cell["pair"] / 24, places=6)
            self.assertAlmostEqual(float(times[0, 2]), cell["dial"] * 6 / 24, places=6)

    def test_an_untimed_student_is_given_no_times(self):
        seen = []

        def student(clip, times):
            seen.append(times)
            return displacement_student(clip, times)

        _collect(student, timed=False, n_fit=5, n_test=1)
        self.assertTrue(all(times is None for times in seen))

    def test_only_moving_tokens_are_counted(self):
        data = _collect(displacement_student, timed=False)
        report = realvideo.analyse(data, n_boot=20)
        self.assertEqual(report["tokens"], 4 * 8 * 4)
        self.assertEqual(report["moving_tokens"], int((data["motion"] > np.median(data["motion"])).sum()))
        self.assertLess(report["moving_tokens"], report["tokens"])
        # how much a token moves: its teacher features of the 1-frame and the 12-frame pair, apart
        rate = _rates(6)[0].flatten()  # the first test video is the seventh world
        expected = (11 * rate.abs() * DIRECTION.norm()).numpy()
        np.testing.assert_allclose(data["motion"][:4], expected, rtol=1e-4, atol=1e-5)
        self.assertEqual(data["videos"], [f"test{i}" for i in range(4)])
        self.assertEqual(sorted(report["tokens_per_video"]), data["videos"])
        self.assertEqual(sum(report["tokens_per_video"].values()), report["moving_tokens"])
        self.assertEqual(data["margin"].shape, data["choice"].shape)
        self.assertTrue((data["margin"][data["motion"] > 0] > 0.99).all())  # exact readings win clearly
        still = data["motion"] == 0
        self.assertTrue(still.any())
        self.assertFalse((still & (data["motion"] > np.median(data["motion"]))).any())

    def test_short_videos_are_skipped_and_named(self):
        data = realvideo.collect(
            displacement_student,
            teacher,
            [f"fit{i}" for i in range(6)],
            ["short", "edge"],
            lambda name: _world({"short": 40, "edge": 49}.get(name, 60), len(name) + ord(name[-1])),
            False,
        )
        self.assertEqual(data["skipped"], {"fit": [], "test": ["short"]})
        self.assertEqual(data["used"], {"fit": 6, "test": 1})
        self.assertEqual(len(data["choice"]), 7 * 4)  # the last token of a 49-frame video has no 0.5 s pair

    def test_no_usable_video_is_an_error(self):
        with self.assertRaises(ValueError):
            realvideo.collect(displacement_student, teacher, ["a"], ["b"], lambda name: _world(30, 0), False)


class TestAnalysis(unittest.TestCase):
    def _data(self, readings, motion=None):
        """readings(cell, video) -> candidate frames read by every token of
        that video (4 videos of 10 tokens)."""
        cells = realvideo.settings(timed=True)
        video = np.repeat(np.arange(4), 10)
        choice = np.zeros((40, len(cells)), dtype=np.int8)
        for c, cell in enumerate(cells):
            for v in range(4):
                choice[video == v, c] = realvideo.CANDIDATE_FRAMES.index(readings(cell, v))
        return {
            "cells": cells,
            "video": video,
            "videos": [f"v{i}" for i in range(4)],
            "motion": np.tile(np.arange(10.0), 4) if motion is None else motion,
            "choice": choice,
            "margin": np.full(choice.shape, 0.5, dtype=np.float16),
            "distance": np.zeros((len(cells), len(realvideo.CANDIDATE_FRAMES))),
        }

    def test_slopes(self):
        report = realvideo.analyse(self._data(lambda cell, v: cell["expected"]), n_boot=20)
        self.assertAlmostEqual(report["r1"]["value"], 0.0)
        self.assertAlmostEqual(report["r2"]["value"], 1.0)
        self.assertAlmostEqual(report["r2_all_cells"]["value"], 1.0)
        self.assertEqual(report["moving_tokens"], 20)
        self.assertTrue(report["valid"])
        self.assertEqual(report["share_at_fitted_cell"], 1.0)
        report = realvideo.analyse(self._data(lambda cell, v: cell["pair"]), n_boot=20)
        self.assertAlmostEqual(report["r1"]["value"], 1.0)
        self.assertAlmostEqual(report["r2"]["value"], 0.0)
        self.assertTrue(report["valid"])  # at the fitted cell the pair shown is 0.25 s

    def test_the_judged_clock_slope_leaves_out_cells_off_the_frame_grid(self):
        # follows the clock where the claimed times are whole frames, the content elsewhere
        data = self._data(lambda cell, v: cell["expected"] if cell["on_grid"] else cell["pair"])
        report = realvideo.analyse(data, n_boot=20)
        self.assertAlmostEqual(report["r2"]["value"], 1.0)
        self.assertLess(report["r2_all_cells"]["value"], 0.9)

    def test_readings_are_void_when_the_fitted_cell_cannot_be_read(self):
        def readings(cell, v):  # at the fitted cell, three videos in four read 0.5 s
            return 12 if (cell["pair"], cell["dial"], v > 0) == (6, 1.0, True) else cell["expected"]

        report = realvideo.analyse(self._data(readings), n_boot=20)
        self.assertFalse(report["valid"])
        self.assertAlmostEqual(report["share_at_fitted_cell"], 0.25)
        self.assertIn("TOO FEW", realvideo.format_table(report))

    def test_the_median_reading(self):
        # three videos in four read 1/3 s, one reads 1/24 s
        report = realvideo.analyse(self._data(lambda cell, v: 8 if v else 1), n_boot=20)
        self.assertEqual({cell["median_frames"] for cell in report["cells"]}, {8})
        report = realvideo.analyse(self._data(lambda cell, v: 8 if v == 3 else 1), n_boot=20)
        self.assertEqual({cell["median_frames"] for cell in report["cells"]}, {1})

    def test_the_interval_comes_from_resampling_videos(self):
        # one video in four reads the pair it is shown (slope 1), the others 0.25 s (slope 0)
        data = self._data(lambda cell, v: cell["pair"] if v == 0 else 6)
        r1 = realvideo.analyse(data, n_boot=2000)["r1"]
        self.assertAlmostEqual(r1["value"], 0.25)
        self.assertEqual(r1["videos"], 4)
        # of 4 draws, that video comes up 0 times with p = 0.32 and 4 times with p = 0.004
        self.assertAlmostEqual(r1["low"], 0.0)
        self.assertAlmostEqual(r1["high"], 0.75)
        same = realvideo.analyse(self._data(lambda cell, v: cell["pair"]), n_boot=50)["r1"]
        self.assertAlmostEqual(same["low"], same["high"])

    def test_a_token_at_the_median_does_not_move(self):
        motion = np.tile(np.array([0.0] * 7 + [1.0, 2.0, 3.0]), 4)  # most tokens are still
        report = realvideo.analyse(self._data(lambda cell, v: cell["expected"], motion), n_boot=20)
        self.assertEqual(report["moving_tokens"], 12)

    def test_the_clock_slope_is_taken_within_a_pair(self):
        # a reading that depends on the pair shown and not on the dial has no clock slope,
        # although pairs and dials are correlated over the cells that are run
        report = realvideo.analyse(self._data(lambda cell, v: {1: 1, 2: 3, 4: 6, 6: 12}[cell["pair"]]), n_boot=20)
        self.assertAlmostEqual(report["r2"]["value"], 0.0)

    def test_table_names_both_slopes(self):
        text = realvideo.format_table(realvideo.analyse(self._data(lambda cell, v: cell["expected"]), n_boot=20))
        self.assertIn("R1", text)
        self.assertIn("R2", text)
        self.assertIn("the readings can be used", text)
        self.assertEqual(text.count("off the frame grid"), 4 + 1)


def _write_panning_davis(root, splits, n_frames=50, h=64, w=96, speed=2):
    """A DAVIS-layout folder whose videos are a smooth texture panning at
    `speed` px per frame, so that every patch moves in every frame.
    splits: {split: [sequence names]}."""
    (root / "ImageSets" / "2017").mkdir(parents=True)
    for split, names in splits.items():
        (root / "ImageSets" / "2017" / f"{split}.txt").write_text("\n".join(names) + "\n")
    for number, name in enumerate(sorted({n for names in splits.values() for n in names})):
        frame_dir = root / "JPEGImages" / "480p" / name
        mask_dir = root / "Annotations" / "480p" / name
        frame_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        texture = (_smooth_image(h, w + speed * n_frames + 8, number).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        for t in range(n_frames):
            Image.fromarray(texture[:, speed * t : speed * t + w]).save(frame_dir / f"{t:05d}.jpg", quality=98)
            Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="P").save(mask_dir / f"{t:05d}.png")


class _TubeletMean(_PoolingEncoder):
    """An untimed stand-in for both encoders: a token is the mean pixel of its
    two frames, so the student's token for a pair equals the teacher's
    feature of that pair."""

    takes_frame_times = False


class TestCommandLine(unittest.TestCase):
    def test_realvideo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            _write_panning_davis(
                davis, {"train": [f"fit{i}" for i in range(6)], "val": [f"test{i}" for i in range(3)]}
            )
            geometry = {"patch_size": 16, "tubelet_size": 2}
            loaded = []

            def load_encoder(args, resolution, frames_per_clip=16):
                loaded.append((args.run, args.released))
                return _TubeletMean(), dict(geometry), "run_latest", torch.device("cpu")

            argv = [
                "realvideo", "--run", str(root / "run"), "--teacher", "/x/vjepa2_1_vitb_dist_vitG_384.pt",
                "--davis", str(davis), "--out", str(root / "out"), "--size", "32", "--batch-size", "5",
            ]  # fmt: skip
            with mock.patch.object(run, "load_encoder", load_encoder):
                report = run.main(argv)
            self.assertEqual(loaded, [(str(root / "run"), None), (None, "/x/vjepa2_1_vitb_dist_vitG_384.pt")])
            self.assertEqual(report["videos_used"], {"fit": 6, "test": 3})
            self.assertFalse(report["settings"]["takes_frame_times"])
            self.assertIsNone(report["r2"])
            self.assertGreater(report["r1"]["value"], 0.9)  # reads the pair it was shown
            written = json.loads((root / "out" / "g0_realvideo_run_latest.json").read_text())
            self.assertEqual(written["r1"], report["r1"])
            self.assertEqual(len(written["cells"]), 4)
            self.assertTrue(written["valid"])
            self.assertEqual(written["settings"]["dtype"], "float32")
            # what the report was computed from is kept, and gives the report back
            with np.load(root / "out" / "g0_realvideo_run_latest_tokens.npz") as saved:
                tokens = {name: saved[name] for name in saved.files}
            self.assertEqual(tokens["videos"].tolist(), ["test0", "test1", "test2"])
            self.assertEqual(tokens["choice"].shape, (len(tokens["motion"]), 4))
            self.assertEqual(tokens["pair"].tolist(), [1, 2, 4, 6])
            moving = tokens["motion"] > np.median(tokens["motion"])
            self.assertEqual(int(moving.sum()), written["moving_tokens"])
            histogram = np.bincount(tokens["choice"][moving, 0], minlength=7).tolist()
            self.assertEqual(histogram, written["cells"][0]["histogram"])
            # a quick check is written beside the full run, not over it
            with mock.patch.object(run, "load_encoder", load_encoder):
                run.main(argv + ["--max-videos", "5"])
            self.assertTrue((root / "out" / "g0_realvideo_run_latest_first5.json").exists())
            self.assertEqual(json.loads((root / "out" / "g0_realvideo_run_latest.json").read_text()), written)

    def test_teacher_must_be_untimed_and_of_the_same_geometry(self):
        class Timed(_TubeletMean):
            takes_frame_times = True

        def load_encoder(args, resolution, frames_per_clip=16):
            encoder = Timed() if args.released else _TubeletMean()
            return encoder, {"patch_size": 16, "tubelet_size": 2}, "x", torch.device("cpu")

        argv = ["realvideo", "--run", "r", "--teacher", "t.pt", "--davis", "d", "--out", "o"]
        with mock.patch.object(run, "load_encoder", load_encoder), self.assertRaises(SystemExit):
            run.main(argv)


if __name__ == "__main__":
    unittest.main()
