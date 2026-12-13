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
            "position": np.tile(np.arange(10) % realvideo.N_TOKENS, 4).astype(np.int8),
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


class TestSubsetOfVideos(TestAnalysis):
    """`analyse(only=...)` and what a saved per-token file gives back
    (`from_arrays`, subcommand `reanalyse`): the same tokens as the whole
    set counts, restricted to the videos named."""

    def _mixed(self):
        # videos 0 and 1 read as a speed code, 2 and 3 as a displacement code
        return self._data(lambda cell, v: cell["expected"] if v < 2 else cell["pair"])

    def test_a_subset_gives_its_own_slopes(self):
        data = self._mixed()
        whole = realvideo.analyse(data, n_boot=20)
        speed = realvideo.analyse(data, n_boot=20, only=["v0", "v1"])
        shown = realvideo.analyse(data, n_boot=20, only=["v2", "v3"])
        self.assertAlmostEqual(speed["r1"]["value"], 0.0)
        self.assertAlmostEqual(speed["r2"]["value"], 1.0)
        self.assertAlmostEqual(shown["r1"]["value"], 1.0)
        self.assertAlmostEqual(shown["r2"]["value"], 0.0)
        self.assertTrue(0.2 < whole["r1"]["value"] < 0.8)
        self.assertEqual(set(speed["tokens_per_video"]), {"v0", "v1"})
        self.assertEqual((speed["tokens"], speed["moving_tokens"]), (20, 10))
        self.assertEqual(speed["moving_tokens"] + shown["moving_tokens"], whole["moving_tokens"])

    def test_naming_every_video_is_the_whole_set(self):
        data = self._mixed()
        whole = realvideo.analyse(data, n_boot=20)
        named = realvideo.analyse(data, n_boot=20, only=["v0", "v1", "v2", "v3"])
        self.assertEqual(json.dumps(whole, sort_keys=True), json.dumps(named, sort_keys=True))

    def test_which_tokens_move_is_decided_over_all_videos(self):
        # video 0 moves little: by the rule of the whole set none of its tokens counts
        motion = np.concatenate([np.zeros(10), np.tile(np.arange(1.0, 11.0), 3)])
        data = self._data(lambda cell, v: cell["expected"], motion=motion)
        whole = realvideo.analyse(data, n_boot=20)
        part = realvideo.analyse(data, n_boot=20, only=["v0", "v1"])
        self.assertEqual(whole["tokens_per_video"]["v0"], 0)
        self.assertEqual(part["tokens_per_video"], {k: whole["tokens_per_video"][k] for k in ("v0", "v1")})
        self.assertEqual(part["tokens"], 20)

    def test_unknown_names_and_empty_subsets_are_refused(self):
        data = self._mixed()
        with self.assertRaisesRegex(ValueError, "not among the test videos"):
            realvideo.analyse(data, n_boot=20, only=["v0", "nope"])
        with self.assertRaisesRegex(ValueError, "no token left"):
            realvideo.analyse(data, n_boot=20, only=[])

    def test_a_saved_file_gives_the_report_back(self):
        data = self._mixed()
        arrays = realvideo.raw_arrays(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x_tokens.npz"
            np.savez_compressed(path, **arrays)
            with np.load(path, allow_pickle=False) as saved:
                back = realvideo.from_arrays({key: saved[key] for key in saved.files})
        self.assertEqual(back["cells"], data["cells"])
        first, again = realvideo.analyse(data, n_boot=20), realvideo.analyse(back, n_boot=20)
        for key in ("r1", "r2", "r2_all_cells", "tokens", "moving_tokens", "valid", "tokens_per_video"):
            self.assertEqual(first[key], again[key], key)
        for a, b in zip(first["cells"], again["cells"]):
            self.assertEqual(a["histogram"], b["histogram"])
            self.assertEqual(a["median_frames"], b["median_frames"])
        # an untimed model's file has the true-clock cells only
        untimed = dict(data, cells=realvideo.settings(False))
        keep = [i for i, cell in enumerate(data["cells"]) if cell["dial"] == 1.0]
        untimed["choice"], untimed["margin"] = data["choice"][:, keep], data["margin"][:, keep]
        untimed["distance"] = data["distance"][keep]
        back = realvideo.from_arrays(realvideo.raw_arrays(untimed))
        self.assertEqual(back["cells"], realvideo.settings(False))
        self.assertIsNone(realvideo.analyse(back, n_boot=20)["r2"])

    def test_a_file_from_other_settings_is_refused(self):
        arrays = realvideo.raw_arrays(self._mixed())
        with self.assertRaisesRegex(ValueError, "does not run"):
            realvideo.from_arrays(dict(arrays, dial=arrays["dial"] * 7))
        with self.assertRaisesRegex(ValueError, "other candidate pairs"):
            realvideo.from_arrays(dict(arrays, candidate_frames=arrays["candidate_frames"] + 1))

    def test_rows_are_counted_under_the_rule_of_the_whole_set(self):
        # tokens at an even place read as a speed code, the others as a displacement code
        data = self._data(lambda cell, v: cell["expected"])
        even = data["position"] % 2 == 0
        shown = np.array([realvideo.CANDIDATE_FRAMES.index(cell["pair"]) for cell in data["cells"]])
        data["choice"][~even] = shown
        whole = realvideo.analyse(data, n_boot=20)
        a = realvideo.analyse(data, n_boot=20, rows=even)
        b = realvideo.analyse(data, n_boot=20, rows=~even)
        self.assertAlmostEqual(a["r1"]["value"], 0.0)
        self.assertAlmostEqual(b["r1"]["value"], 1.0)
        self.assertAlmostEqual(a["r2"]["value"], 1.0)
        self.assertEqual(a["tokens"] + b["tokens"], whole["tokens"])
        self.assertEqual(a["moving_tokens"] + b["moving_tokens"], whole["moving_tokens"])
        both = realvideo.analyse(data, n_boot=20, rows=even, only=["v0"])
        self.assertEqual(both["tokens"], int(even[:10].sum()))
        with self.assertRaisesRegex(ValueError, "one entry per scored token"):
            realvideo.analyse(data, n_boot=20, rows=even[:5])
        with self.assertRaisesRegex(ValueError, "no token left"):
            realvideo.analyse(data, n_boot=20, rows=np.zeros(40, dtype=bool))

    def test_the_place_of_a_row_is_kept_and_can_be_rebuilt_from_frame_counts(self):
        lengths = {"test0": 49, "test1": 55, "test2": 61, "test3": 75, "test4": 100}
        data = realvideo.collect(
            displacement_student,
            teacher,
            [f"fit{i}" for i in range(6)],
            list(lengths),
            lambda name: _world(lengths.get(name, 60), sum(map(ord, name))),
            False,
        )
        position = data["position"]
        self.assertEqual(position.shape, data["motion"].shape)
        self.assertEqual((int(position.min()), int(position.max())), (0, realvideo.N_TOKENS - 1))
        # a clip of 49 frames: the last token's longest candidate pair does not exist
        self.assertEqual(int(position[data["video"] == 0].max()), realvideo.N_TOKENS - 2)
        rebuilt = realvideo.token_positions(data["video"], data["videos"], lengths)
        np.testing.assert_array_equal(rebuilt, position)
        # by hand, for one video: clips start every CLIP_STEP frames
        n = lengths["test3"]
        expected = []
        for start in range(0, n - (7 * realvideo.TOKEN_STRIDE + 6), realvideo.CLIP_STEP):
            for token in range(realvideo.N_TOKENS):
                if start + token * realvideo.TOKEN_STRIDE + 12 <= n - 1:
                    expected.append(token)
        rows = position[data["video"] == data["videos"].index("test3")]
        self.assertEqual(rows.reshape(len(expected), -1)[:, 0].tolist(), expected)
        self.assertTrue((rows.reshape(len(expected), -1) == np.array(expected)[:, None]).all())
        # the saved file holds it, and a file from before does not
        back = realvideo.from_arrays(realvideo.raw_arrays(data))
        np.testing.assert_array_equal(back["position"], position)
        old = {key: value for key, value in realvideo.raw_arrays(data).items() if key != "position"}
        self.assertIsNone(realvideo.from_arrays(old)["position"])
        # frame counts that do not fit the rows are refused
        for wrong in (dict(lengths, test3=100), dict(lengths, test4=64), dict(lengths, test0=55)):
            with self.assertRaisesRegex(ValueError, "do not fit|patches per token"):
                realvideo.token_positions(data["video"], data["videos"], wrong)
        # a count that gives the same clips and tokens gives the same places
        same = realvideo.token_positions(data["video"], data["videos"], dict(lengths, test3=76))
        np.testing.assert_array_equal(same, position)

    def test_the_command_scores_by_place_in_the_clip(self):
        data = self._data(lambda cell, v: cell["expected"])
        last = data["position"] == realvideo.N_TOKENS - 1
        shown = np.array([realvideo.CANDIDATE_FRAMES.index(cell["pair"]) for cell in data["cells"]])
        data["choice"][last] = shown  # only the last token reads the pair it was shown
        # moving: the first token, places 5 and 6, and the last token of every video
        data["motion"] = np.where(data["position"] == 0, 10.0, data["position"] + 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "g0_realvideo_m_latest_tokens.npz", **realvideo.raw_arrays(data))
            argv = ["reanalyse", "--tokens", str(root / "g0_realvideo_m_latest_tokens.npz"), "--out", str(root / "o")]
            report = run.main(argv + ["--tag", "place"])
            self.assertEqual(list(report["parts"]), ["all", "first token", "middle tokens", "last token"])
            self.assertEqual(report["settings"]["places_from"], "the file")
            self.assertAlmostEqual(report["parts"]["last token"]["r1"]["value"], 1.0)
            self.assertAlmostEqual(report["parts"]["first token"]["r1"]["value"], 0.0)
            self.assertAlmostEqual(report["parts"]["middle tokens"]["r1"]["value"], 0.0)
            counted = sum(report["parts"][name]["moving_tokens"] for name, _ in realvideo.PLACES)
            self.assertEqual(counted, report["parts"]["all"]["moving_tokens"])
            self.assertTrue((root / "o" / "g0_reanalyse_m_latest_place.json").exists())
            # a part with no moving token is left out, not scored
            still = dict(data, motion=np.where(last, 0.0, data["position"] + 1.0))
            np.savez_compressed(root / "g0_realvideo_still_latest_tokens.npz", **realvideo.raw_arrays(still))
            argv[2] = str(root / "g0_realvideo_still_latest_tokens.npz")
            self.assertNotIn("last token", run.main(argv + ["--tag", "place"])["parts"])
            # a file from before the place was saved: no parts by place without --davis
            old = {k: v for k, v in realvideo.raw_arrays(data).items() if k != "position"}
            np.savez_compressed(root / "g0_realvideo_old_latest_tokens.npz", **old)
            argv[2] = str(root / "g0_realvideo_old_latest_tokens.npz")
            report = run.main(argv + ["--tag", "place"])
            self.assertEqual(list(report["parts"]), ["all"])
            self.assertIsNone(report["settings"]["places_from"])

    def test_the_command_rebuilds_the_place_from_the_frames_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            splits = {"train": [f"fit{i}" for i in range(6)], "val": ["test0", "test1"]}
            _write_panning_davis(davis, splits, n_frames=62)

            def load_encoder(args, resolution, frames_per_clip=16):
                return _TubeletMean(), {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

            argv = [
                "realvideo", "--run", str(root / "run"), "--teacher", "/x/vjepa2_1_vitb_dist_vitG_384.pt",
                "--davis", str(davis), "--out", str(root / "out"), "--size", "32", "--batch-size", "5",
            ]  # fmt: skip
            with mock.patch.object(run, "load_encoder", load_encoder):
                run.main(argv)
            path = root / "out" / "g0_realvideo_run_latest_tokens.npz"
            with np.load(path) as saved:
                tokens = {name: saved[name] for name in saved.files}
            del tokens["position"]
            np.savez_compressed(root / "g0_realvideo_old_latest_tokens.npz", **tokens)
            new = run.main(["reanalyse", "--tokens", str(path), "--tag", "place", "--out", str(root / "o")])
            old = run.main(
                [
                    "reanalyse", "--tokens", str(root / "g0_realvideo_old_latest_tokens.npz"), "--davis", str(davis),
                    "--tag", "place", "--out", str(root / "o"),
                ]  # fmt: skip
            )
            self.assertEqual(old["settings"]["places_from"], "frame counts")
            self.assertEqual(list(old["parts"]), list(new["parts"]))
            for name in new["parts"]:
                self.assertEqual(old["parts"][name]["r1"], new["parts"][name]["r1"], name)
                self.assertEqual(old["parts"][name]["moving_tokens"], new["parts"][name]["moving_tokens"], name)

    def test_video_names_from_a_list_file(self):
        self.assertEqual(realvideo.video_names(["bear", " bmx-bumps ", "", "bear"]), ["bear", "bmx-bumps"])
        lines = [
            "/JPEGImages/480p/bear/00000.jpg /Annotations/480p/bear/00000.png",
            "/JPEGImages/480p/bear/00001.jpg /Annotations/480p/bear/00001.png",
            "/JPEGImages/480p/car-turn/00000.jpg /Annotations/480p/car-turn/00000.png",
        ]
        self.assertEqual(realvideo.video_names(lines), ["bear", "car-turn"])

    def test_the_command_scores_the_listed_videos_and_the_rest(self):
        data = self._mixed()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "g0_realvideo_m_latest_tokens.npz", **realvideo.raw_arrays(data))
            (root / "val.txt").write_text("v0\nv1\nnot-a-test-video\n")
            report = run.main(
                [
                    "reanalyse", "--tokens", str(root / "g0_realvideo_m_latest_tokens.npz"),
                    "--videos-file", str(root / "val.txt"), "--tag", "davis2016", "--out", str(root / "out"),
                ]  # fmt: skip
            )
            self.assertEqual((report["listed"], report["not_listed"]), (["v0", "v1"], ["v2", "v3"]))
            self.assertAlmostEqual(report["parts"]["listed"]["r1"]["value"], 0.0)
            self.assertAlmostEqual(report["parts"]["not listed"]["r1"]["value"], 1.0)
            self.assertEqual(report["parts"]["all"]["moving_tokens"], 20)
            written = json.loads((root / "out" / "g0_reanalyse_m_latest_davis2016.json").read_text())
            self.assertEqual(written["parts"]["listed"]["r1"], report["parts"]["listed"]["r1"])
            names = sorted(p.name for p in (root / "out").iterdir())
            self.assertEqual(names, ["g0_reanalyse_m_latest_davis2016.json"])


def lookup_student(clip, times):
    """Does not rescale: for every token it reports the change from its first
    frame to the frame it finds, by the times it is told, 0.25 s later among
    the frames it was given.  Where there is none, it reports the change of
    its own pair."""
    gray = clip.mean(dim=1)  # [B, T, H, W]
    out = []
    for b in range(len(clip)):
        for i in range(0, clip.shape[2], 2):
            found = ((times[b] - (times[b, i] + 0.25)).abs() < 1e-4).nonzero()
            j = int(found[0]) if len(found) else i + 1
            out.append(F.avg_pool2d((gray[b, j] - gray[b, i])[None], PATCH).flatten())
    return torch.stack(out).reshape(len(clip), -1)[..., None] * DIRECTION


STRIDE8 = realvideo.Layout(stride=8)
ALONE = realvideo.Layout(alone=True)


def _collect_layout(student, timed, layout, lengths=None):
    lengths = lengths or {"test0": 63, "test1": 67, "test2": 75, "test3": 100}
    return realvideo.collect(
        student,
        teacher,
        [f"fit{i}" for i in range(6)],
        list(lengths),
        lambda name: _world(lengths.get(name, 70), sum(map(ord, name))),
        timed,
        layout=layout,
    )


class TestLayouts(unittest.TestCase):
    """EVAL_PROTOCOL.md section 11, 2026-12-13: tokens fed alone, and tokens
    1/3 s apart, take away the frame a student could look up."""

    def test_names_and_refusals(self):
        self.assertEqual(realvideo.DEFAULT, realvideo.Layout(8, 6, False))
        self.assertEqual(realvideo.DEFAULT.name, "")
        self.assertEqual(ALONE.name, "alone")
        self.assertEqual(STRIDE8.name, "stride8")
        self.assertEqual(realvideo.Layout(6, 8, True).name, "alone_stride8_tokens6")
        with self.assertRaisesRegex(ValueError, "overlap"):
            realvideo.check_layout(realvideo.Layout(stride=5))
        with self.assertRaisesRegex(ValueError, "training drew"):
            realvideo.check_layout(realvideo.Layout(stride=13))
        with self.assertRaisesRegex(ValueError, "at least one"):
            realvideo.check_layout(realvideo.Layout(n_tokens=0))
        with self.assertRaisesRegex(ValueError, "overlap"):
            _collect_layout(displacement_student, False, realvideo.Layout(stride=4))

    def test_frames_of_a_clip_with_tokens_eight_frames_apart(self):
        self.assertEqual(realvideo.clip_starts(62, STRIDE8), [])
        self.assertEqual(realvideo.clip_starts(63, STRIDE8), [0])  # 7 x 8 + 6 = frame 62 is the last one used
        self.assertEqual(realvideo.clip_starts(75, STRIDE8), [0, 12])
        frames = realvideo.student_frames(12, 4, STRIDE8)
        self.assertEqual(frames[:6].tolist(), [12, 16, 20, 24, 28, 32])
        self.assertEqual(len(frames), 16)
        self.assertEqual(realvideo.scored_tokens(0, 63, STRIDE8).tolist(), [True] * 7 + [False])
        self.assertTrue(realvideo.scored_tokens(0, 69, STRIDE8).all())
        # the default layout is what it was
        self.assertEqual(realvideo.clip_starts(61), realvideo.clip_starts(61, realvideo.DEFAULT))
        self.assertEqual(realvideo.clip_starts(61, ALONE), [0, 12])
        short = realvideo.Layout(n_tokens=6, stride=8)
        self.assertEqual(realvideo.clip_starts(47, short), [0])
        self.assertEqual(len(realvideo.student_frames(0, 1, short)), 12)

    def test_where_the_frame_a_quarter_second_later_is_shown(self):
        for pair in (1, 2, 4):
            # in the clip of the protocol it is the first frame of the next token
            self.assertEqual(realvideo.wanted_frame_shown(pair).tolist(), [True] * 7 + [False])
            self.assertFalse(realvideo.wanted_frame_shown(pair, STRIDE8).any())
            self.assertFalse(realvideo.wanted_frame_shown(pair, ALONE).any())
            self.assertFalse(realvideo.wanted_frame_shown(pair, realvideo.Layout(stride=12)).any())
        # a token that shows 0.25 s itself needs no other frame
        self.assertFalse(realvideo.wanted_frame_shown(6).any())
        # by hand, for the layouts that take the frame away
        for layout in (STRIDE8, realvideo.Layout(6, 8), realvideo.Layout(stride=7)):
            for pair in (1, 2, 4):
                shown = set(realvideo.student_frames(0, pair, layout).tolist())
                firsts = layout.stride * np.arange(layout.n_tokens)
                self.assertFalse(shown & set((firsts + realvideo.CANONICAL_FRAMES).tolist()), (layout, pair))

    def test_cells_of_a_layout(self):
        self.assertEqual(realvideo.settings(True, ALONE), realvideo.settings(True))
        self.assertEqual(realvideo.settings(False, STRIDE8), realvideo.settings(False))
        cells = realvideo.settings(True, STRIDE8)
        self.assertFalse([cell for cell in cells if cell["dial"] == 2.0])  # tokens 16 frames apart: never drawn
        for cell in cells:
            self.assertLessEqual(cell["dial"] * 8, 12 + 1e-9)
            self.assertIn(cell["expected"], realvideo.CANDIDATE_FRAMES)
        on_grid = {(cell["pair"], cell["dial"]) for cell in cells if cell["on_grid"]}
        self.assertIn((4, 0.75), on_grid)  # pair 3 frames, spacing 6 frames
        self.assertNotIn((2, 0.75), on_grid)
        self.assertEqual({dial for _, dial in on_grid}, {0.5, 0.75, 1.0, 1.5})
        # enough cells off the true clock, in more than one pair, for a slope
        self.assertGreaterEqual(len([c for c in cells if c["on_grid"] and c["dial"] != 1.0]), 4)

    def test_tokens_fed_alone_are_two_frames_with_their_own_clock(self):
        seen = []

        def student(clip, times):
            seen.append((tuple(clip.shape), times.clone()))
            return speed_student(clip, times)

        lengths = {"test0": 49, "test1": 55, "test2": 61, "test3": 75}
        data = _collect_layout(student, True, ALONE, lengths)
        cells = realvideo.settings(True)
        self.assertEqual(data["cells"], cells)
        self.assertEqual(data["layout"], ALONE)
        for shape, times in seen:
            self.assertEqual(shape, (8, 3, 2, 32, 32))
            self.assertEqual(tuple(times.shape), (8, 2))
            self.assertTrue((times[:, 0] == 0).all())
            self.assertTrue((times[:, 1] == times[0, 1]).all())
        claimed = sorted({round(float(times[0, 1]) * realvideo.FPS, 4) for _, times in seen})
        self.assertEqual(claimed, sorted({round(cell["pair"] * cell["dial"], 4) for cell in cells}))
        # the rows are those of the clip layout: same tokens, same candidates
        clip = _collect_layout(speed_student, True, realvideo.DEFAULT, lengths)
        for key in ("video", "position", "clip", "motion"):
            np.testing.assert_array_equal(data[key], clip[key], key)
        self.assertEqual(data["videos"], clip["videos"])
        report = realvideo.analyse(data, n_boot=20)
        self.assertTrue(report["valid"])
        self.assertAlmostEqual(report["r1"]["value"], 0.0)  # a speed code needs no other frame
        self.assertAlmostEqual(report["r2"]["value"], 1.0)
        untimed = _collect_layout(displacement_student, False, ALONE, lengths)
        self.assertAlmostEqual(realvideo.analyse(untimed, n_boot=20)["r1"]["value"], 1.0)

    def test_an_untimed_student_fed_alone_gets_no_times(self):
        seen = []

        def student(clip, times):
            seen.append(times)
            return displacement_student(clip, times)

        _collect_layout(student, False, ALONE)
        self.assertTrue(seen and all(times is None for times in seen))

    def test_the_teacher_itself_fed_alone_reads_the_pair_shown_exactly(self):
        # the released model as its own student: the instrument's check
        data = _collect_layout(lambda clip, times: teacher(clip), False, ALONE)
        report = realvideo.analyse(data, n_boot=20)
        self.assertAlmostEqual(report["r1"]["value"], 1.0)
        for cell in report["cells"]:
            self.assertEqual(cell["share_shown"], 1.0)

    def test_a_student_that_looks_the_frame_up_is_told_from_one_that_rescales(self):
        lengths = {"test0": 55, "test1": 61, "test2": 75, "test3": 100}
        by_place = {name: choose for name, choose in realvideo.PLACES}

        def r1(data, rows=None):
            return realvideo.analyse(data, n_boot=20, rows=rows)["r1"]["value"]

        clip = _collect_layout(lookup_student, True, realvideo.DEFAULT, lengths)
        self.assertTrue(realvideo.analyse(clip, n_boot=20)["valid"])
        self.assertAlmostEqual(r1(clip, by_place["first token"](clip["position"])), 0.0)
        self.assertAlmostEqual(r1(clip, by_place["middle tokens"](clip["position"])), 0.0)
        self.assertAlmostEqual(r1(clip, by_place["last token"](clip["position"])), 1.0)
        self.assertLess(r1(clip), 0.3)  # over all tokens it passes for a speed code
        # with nothing to look up it is a displacement code, at every place
        alone = _collect_layout(lookup_student, True, ALONE, lengths)
        self.assertAlmostEqual(r1(alone), 1.0)
        for name, choose in realvideo.PLACES:
            self.assertAlmostEqual(r1(alone, choose(alone["position"])), 1.0, msg=name)
        apart = _collect_layout(lookup_student, True, STRIDE8, {"test0": 63, "test1": 75, "test2": 100})
        self.assertTrue(realvideo.analyse(apart, n_boot=20)["valid"])
        self.assertAlmostEqual(r1(apart), 1.0)
        # one that rescales reads 0.25 s in every layout
        for layout in (realvideo.DEFAULT, ALONE, STRIDE8):
            data = _collect_layout(speed_student, True, layout)
            self.assertAlmostEqual(r1(data), 0.0, msg=layout.name)
            self.assertAlmostEqual(realvideo.analyse(data, n_boot=20)["r2"]["value"], 1.0, msg=layout.name)

    def test_the_file_keeps_the_layout_and_the_clip_of_a_row(self):
        lengths = {"test0": 63, "test1": 67, "test2": 75, "test3": 100}
        data = _collect_layout(speed_student, True, STRIDE8, lengths)
        back = realvideo.from_arrays(realvideo.raw_arrays(data))
        self.assertEqual(back["layout"], STRIDE8)
        self.assertEqual(back["cells"], realvideo.settings(True, STRIDE8))
        np.testing.assert_array_equal(back["clip"], data["clip"])
        self.assertEqual(realvideo.analyse(back, n_boot=20)["r1"], realvideo.analyse(data, n_boot=20)["r1"])
        # clips are numbered over the test set, in order, and a clip is one video's
        clips = data["clip"]
        self.assertEqual(clips.min(), 0)
        self.assertTrue((np.diff(clips) >= 0).all() and (np.diff(clips) <= 1).all())
        for number in np.unique(clips):
            self.assertEqual(len(np.unique(data["video"][clips == number])), 1)
            places = data["position"][clips == number]
            self.assertTrue((np.diff(places) >= 0).all() and places[0] == 0)
        self.assertEqual(len(np.unique(clips)), sum(len(realvideo.clip_starts(n, STRIDE8)) for n in lengths.values()))
        # rebuilt from the frame counts, in the file's layout
        position, clip = realvideo.token_layout(data["video"], data["videos"], lengths, STRIDE8)
        np.testing.assert_array_equal(position, data["position"])
        np.testing.assert_array_equal(clip, data["clip"])
        with self.assertRaisesRegex(ValueError, "do not fit|patches per token"):
            realvideo.token_layout(data["video"], data["videos"], lengths)  # not the default layout's rows
        # a file from before layouts: the default one, and no clip numbers
        arrays = realvideo.raw_arrays(_collect(displacement_student, timed=False))
        old = {key: value for key, value in arrays.items() if key not in ("layout", "clip")}
        back = realvideo.from_arrays(old)
        self.assertEqual(back["layout"], realvideo.DEFAULT)
        self.assertIsNone(back["clip"])
        # the cells of one layout are not accepted as another's
        wrong = dict(realvideo.raw_arrays(_collect_layout(speed_student, True, realvideo.DEFAULT)))
        wrong["layout"] = np.array([8, 8, 0], dtype=np.int16)
        with self.assertRaisesRegex(ValueError, "does not run"):
            realvideo.from_arrays(wrong)

    def test_places_inside_the_clips_that_have_a_last_token(self):
        lengths = {"test0": 49, "test1": 55, "test2": 61, "test3": 100}
        data = _collect_layout(lookup_student, True, realvideo.DEFAULT, lengths)
        full = realvideo.in_clips_with_a_last_token(data["position"], data["clip"])
        # 49 frames: one clip, no last token; 61 frames: two clips, the first has one
        self.assertFalse(full[data["video"] == 0].any())
        self.assertTrue(full[data["video"] == 1].all())
        second = data["video"] == 2
        self.assertEqual(sorted(np.unique(data["clip"][second & full]).tolist()), [int(data["clip"][second].min())])
        for number in np.unique(data["clip"]):
            rows = data["clip"] == number
            self.assertEqual(bool(full[rows].all()), bool((data["position"][rows] == 7).any()))
            self.assertIn(int(full[rows].sum()), (0, int(rows.sum())))
        self.assertEqual(realvideo.places(2), ())
        self.assertEqual([name for name, _ in realvideo.places(3)], ["first token", "middle tokens", "last token"])
        self.assertEqual(realvideo.places(3)[1][1](np.arange(3)).tolist(), [False, True, False])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root / "g0_realvideo_m_latest_tokens.npz", **realvideo.raw_arrays(data))
            report = run.main(
                ["reanalyse", "--tokens", str(root / "g0_realvideo_m_latest_tokens.npz"), "--tag", "p",
                 "--out", str(root / "o")]  # fmt: skip
            )
        names = ["all", "first token", "middle tokens", "last token"]
        names += ["first token, clips with a last token", "middle tokens, clips with a last token"]
        self.assertEqual(list(report["parts"]), names)
        self.assertEqual(report["settings"]["layout"], {"n_tokens": 8, "stride": 6, "alone": False})
        inside, middle = report["parts"][names[5]], report["parts"]["middle tokens"]
        self.assertLess(inside["tokens"], middle["tokens"])
        self.assertEqual(inside["tokens"], int((full & (data["position"] > 0) & (data["position"] < 7)).sum()))
        self.assertEqual(inside["tokens"], 6 * report["parts"]["last token"]["tokens"])
        self.assertAlmostEqual(inside["r1"]["value"], 0.0)
        self.assertAlmostEqual(report["parts"]["last token"]["r1"]["value"], 1.0)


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
            self.assertEqual(tokens["position"].shape, tokens["motion"].shape)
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

    def test_realvideo_in_another_layout_is_written_beside_the_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            splits = {"train": [f"fit{i}" for i in range(6)], "val": [f"test{i}" for i in range(2)]}
            _write_panning_davis(davis, splits, n_frames=70)
            shapes = []

            class Encoder(_TubeletMean):
                def forward(self, clip):
                    shapes.append(tuple(clip.shape[:3]))
                    return super().forward(clip)

            def load_encoder(args, resolution, frames_per_clip=16):
                encoder = Encoder() if args.run else _TubeletMean()
                return encoder, {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

            argv = [
                "realvideo", "--run", str(root / "run"), "--teacher", "/x/vjepa2_1_vitb_dist_vitG_384.pt",
                "--davis", str(davis), "--out", str(root / "out"), "--size", "32", "--batch-size", "5",
            ]  # fmt: skip
            with mock.patch.object(run, "load_encoder", load_encoder):
                default = run.main(argv)
                self.assertEqual(set(shapes), {(1, 3, 16)})
                shapes.clear()
                alone = run.main(argv + ["--alone"])
                self.assertEqual(set(shapes), {(8, 3, 2)})
                apart = run.main(argv + ["--stride", "8"])
                short = run.main(argv + ["--stride", "8", "--tokens-per-clip", "6", "--tag", "x"])
                for bad in (["--stride", "5"], ["--stride", "13"], ["--tokens-per-clip", "0"]):
                    with self.assertRaises(SystemExit):
                        run.main(argv + bad)
            names = sorted(p.name for p in (root / "out").iterdir() if p.suffix == ".json")
            expected = ["", "_alone", "_stride8", "_x_stride8_tokens6"]
            self.assertEqual(names, [f"g0_realvideo_run_latest{suffix}.json" for suffix in expected])
            self.assertTrue((root / "out" / "g0_realvideo_run_latest_alone_tokens.npz").exists())
            self.assertFalse(default["settings"]["tokens_fed_alone"])
            self.assertTrue(alone["settings"]["tokens_fed_alone"])
            self.assertEqual(alone["tokens"], default["tokens"])  # the same tokens, fed another way
            self.assertEqual(alone["moving_tokens"], default["moving_tokens"])
            self.assertEqual(alone["r1"]["value"], 1.0)  # student and teacher are one encoder: exact
            self.assertEqual(apart["settings"]["token_stride_frames"], 8)
            self.assertEqual(short["settings"]["tokens_per_clip"], 6)
            self.assertGreater(apart["r1"]["value"], 0.9)
            # the saved file of a layout is reanalysed in that layout
            report = run.main(
                ["reanalyse", "--tokens", str(root / "out" / "g0_realvideo_run_latest_stride8_tokens.npz"),
                 "--tag", "p", "--out", str(root / "o")]  # fmt: skip
            )
            self.assertEqual(report["settings"]["layout"], {"n_tokens": 8, "stride": 8, "alone": False})
            self.assertEqual(report["parts"]["all"]["r1"], apart["r1"])
            self.assertTrue((root / "o" / "g0_reanalyse_run_latest_stride8_p.json").exists())
            # ... also when its places have to be rebuilt from the frames on disk
            path = root / "out" / "g0_realvideo_run_latest_x_stride8_tokens6_tokens.npz"
            with np.load(path) as saved:
                tokens = {name: saved[name] for name in saved.files if name not in ("position", "clip")}
            np.savez_compressed(root / "g0_realvideo_old_latest_tokens.npz", **tokens)
            new = run.main(["reanalyse", "--tokens", str(path), "--tag", "p", "--out", str(root / "o")])
            old = run.main(
                ["reanalyse", "--tokens", str(root / "g0_realvideo_old_latest_tokens.npz"), "--davis", str(davis),
                 "--tag", "p", "--out", str(root / "o")]  # fmt: skip
            )
            self.assertIn("last token", new["parts"])  # the sixth token of six
            self.assertIn("middle tokens, clips with a last token", new["parts"])
            self.assertEqual(new["parts"]["last token"]["tokens"], new["parts"]["first token"]["tokens"])
            self.assertEqual(list(old["parts"]), list(new["parts"]))
            for name in new["parts"]:
                self.assertEqual(old["parts"][name]["tokens"], new["parts"][name]["tokens"], name)
                self.assertEqual(old["parts"][name]["r1"], new["parts"][name]["r1"], name)

    def test_the_rendered_speed_test_on_two_frames_is_written_beside_the_one_on_sixteen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            _write_panning_davis(davis, {"train": [f"fit{i}" for i in range(6)], "val": ["t0"]}, n_frames=4)
            shapes = []

            class Encoder(_TubeletMean):
                def forward(self, clip):
                    shapes.append(clip.shape[2])
                    return super().forward(clip)

            def load_encoder(args, resolution, frames_per_clip=16):
                return Encoder(), {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

            argv = [
                "velocity", "--run", str(root / "run"), "--davis", str(davis), "--out", str(root / "out"),
                "--size", "32", "--scenes", "12", "--families", "pan", "--static", "1", "--batch-size", "4",
            ]  # fmt: skip
            with mock.patch.object(run, "load_encoder", load_encoder):
                run.main(argv)
                whole = (root / "out" / "g0_velocity_run_latest.json").read_text()
                self.assertEqual(set(shapes), {16})
                shapes.clear()
                report = run.main(argv + ["--frames", "2"])
            self.assertEqual(set(shapes), {2})  # one token in time: nothing else to use
            self.assertEqual(report["settings"]["frames"], 2)
            names = sorted(p.name for p in (root / "out").iterdir())
            self.assertEqual(names, ["g0_velocity_run_latest.json", "g0_velocity_run_latest_frames2.json"])
            self.assertEqual((root / "out" / "g0_velocity_run_latest.json").read_text(), whole)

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
