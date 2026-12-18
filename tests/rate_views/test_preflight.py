# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gate B3 of V3_STRING/TEACHER_FREE_DESIGN.md (app/rate_views/preflight.py):
the step that is timed is the step the design describes, on stand-in encoders
whose answers are known."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.rate_views import arms, preflight, terms, toy

SIZE, PATCH = 32, 8
GRID = SIZE // PATCH
P = GRID * GRID


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


class Telling(nn.Module):
    """One token per patch of every frame: the mean of the patch in its own
    frame and in the frame before (its own, for the first), times a weight
    that takes gradients.  A frame sees no later frame."""

    def __init__(self, refuses_one_frame=False, numbered=0.0):
        super().__init__()
        self.numbered = numbered  # added to a token for each frame before its own: a frame knows its place
        self.scale = nn.Parameter(torch.ones(2))
        self.unused = nn.Parameter(torch.ones(3))
        self.refuses_one_frame = refuses_one_frame
        self.fed = []

    def forward(self, clip):
        self.fed.append(tuple(clip.shape))
        if self.refuses_one_frame and clip.shape[2] == 1:
            raise RuntimeError("a clip of one frame")
        own = F.avg_pool2d(clip.mean(dim=1), PATCH)  # [b, T, g, g]
        before = torch.cat([own[:, :1], own[:, :-1]], dim=1)
        place = self.numbered * torch.arange(clip.shape[2], dtype=own.dtype)[None, :, None, None]
        return (torch.stack([own + place, before], dim=-1) * self.scale).reshape(len(clip), -1, 2)


class Deep(nn.Module):
    """A token per patch of every frame from the patch's mean in its frame and
    in the frame before, through linear layers that 16-bit autocast acts on,
    times `small`: the smaller, the smaller the gradients."""

    def __init__(self, small):
        super().__init__()
        torch.manual_seed(0)
        self.small = small
        self.layers = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, clip):
        own = F.avg_pool2d(clip.mean(dim=1), PATCH)
        before = torch.cat([own[:, :1], own[:, :-1]], dim=1)
        return self.layers(torch.stack([own, before], dim=-1).reshape(len(clip), -1, 2)) * self.small


def numbered_video(n_frames, number):
    """uint8 [n, 8, 8, 3]: every pixel of frame k holds k, and the video's number in the last channel."""
    video = np.zeros((n_frames, 8, 8, 3), dtype=np.uint8)
    video[..., 0] = np.arange(n_frames)[:, None, None]
    video[..., 2] = number
    return video


def as_floats(frames, size):
    return torch.as_tensor(frames).permute(0, 3, 1, 2).float()


class Views(unittest.TestCase):
    def test_noise_views_share_their_last_frame_and_nothing_else(self):
        drawn, reference, later, horizon = preflight.noise_views(5, SIZE, generator())
        self.assertEqual(tuple(drawn.shape), (5, 3, 2, SIZE, SIZE))
        self.assertEqual(tuple(reference.shape), (5, 3, 2, SIZE, SIZE))
        self.assertEqual(tuple(later.shape), (5, 3, 1, SIZE, SIZE))
        torch.testing.assert_close(drawn[:, :, 1], reference[:, :, 1])
        self.assertGreater((drawn[:, :, 0] - reference[:, :, 0]).abs().mean().item(), 0.5)
        self.assertGreater((later[:, :, 0] - drawn[:, :, 1]).abs().mean().item(), 0.5)
        low, high = preflight.HORIZON_FRAMES
        self.assertTrue(((horizon >= low / preflight.FPS) & (horizon <= high / preflight.FPS)).all())

    def test_views_of_a_video_are_the_frames_the_design_names(self):
        videos = [numbered_video(40, 1), numbered_video(60, 2), numbered_video(18, 3)]  # the third is too short
        seen_gaps, seen_videos, seen_horizons = set(), set(), set()
        drawn, reference, later, horizon = preflight.video_views(videos, 200, 8, generator(1), as_floats)
        anchor = drawn[:, 0, 1, 0, 0]
        torch.testing.assert_close(reference[:, 0, 1, 0, 0], anchor)  # the two views end on one frame
        torch.testing.assert_close(reference[:, 0, 0, 0, 0], anchor - preflight.REFERENCE_FRAMES)
        gap = anchor - drawn[:, 0, 0, 0, 0]
        ahead = later[:, 0, 0, 0, 0] - anchor
        torch.testing.assert_close(horizon, ahead / preflight.FPS)
        seen_gaps |= set(gap.tolist())
        seen_horizons |= set(ahead.tolist())
        seen_videos |= set(drawn[:, 2, 0, 0, 0].tolist())
        self.assertEqual(seen_gaps, {1.0, 2.0, 4.0, 6.0})
        self.assertEqual(seen_horizons, {float(h) for h in range(2, 13)})
        self.assertEqual(seen_videos, {1.0, 2.0})
        # one clip is of one video throughout
        for part in (drawn[:, 2, 1], reference[:, 2, 0], reference[:, 2, 1], later[:, 2, 0]):
            torch.testing.assert_close(part[:, 0, 0], drawn[:, 2, 0, 0, 0])
        self.assertGreaterEqual(float((anchor - gap).min()), 0.0)
        self.assertEqual(float(anchor.min()), 6.0)  # the earliest anchor leaves room for the widest gap
        for number, length in ((1.0, 40), (2.0, 60)):
            of = drawn[:, 2, 0, 0, 0] == number
            self.assertLessEqual(float((anchor + ahead)[of].max()), length - 1)
            self.assertEqual(float(anchor[of].max()), length - 13)  # the latest leaves room for the longest horizon
        with self.assertRaisesRegex(ValueError, "no video of more than 18 frames"):
            preflight.video_views([numbered_video(18, 3)], 4, 8, generator(), as_floats)


class Step(unittest.TestCase):
    def _parts(self, encoder, seed=0, batch=6):
        torch.manual_seed(0)
        head = preflight.Head(2, GRID, width=8, predictor_dim=16, heads=2)
        views = preflight.noise_views(batch, SIZE, generator(seed))
        return head, views, preflight.loss_parts(encoder, head, views, P, seed)

    def test_the_terms_are_the_design_s_on_the_later_frame_s_tokens(self):
        encoder = Telling()
        head, (drawn, reference, later, horizon), (parts, how) = self._parts(encoder)
        self.assertEqual(how, "alone")
        # two passes: both views of every moment in one, the single frame in the other
        self.assertEqual(encoder.fed, [(12, 3, 2, SIZE, SIZE), (6, 3, 1, SIZE, SIZE)])
        with torch.no_grad():
            at_drawn = head.map(encoder(drawn)[:, P:])
            at_reference = head.map(encoder(reference)[:, P:])
            target = head.map(encoder(later))
            torch.testing.assert_close(parts["rate"], terms.rate_term(at_drawn, at_reference))
            predicted = head.predictor(at_drawn, horizon)
            torch.testing.assert_close(parts["prediction"], terms.prediction_term(predicted, target))
            shown = (at_drawn, at_reference, target)
            regulariser = sum(terms.token_regulariser(view, 100 * i) for i, view in enumerate(shown)) / 3.0
            weighted = arms.REGULARISER_PER_FRAME * 6 * regulariser
            torch.testing.assert_close(parts["regulariser"], weighted, rtol=1e-4, atol=1e-6)
        # the later frame's tokens: the first frame of a pair alone would give a rate term of another size
        with torch.no_grad():
            first = terms.rate_term(head.map(encoder(drawn)[:, :P]), head.map(encoder(reference)[:, :P]))
        self.assertGreater(abs(first.item() - parts["rate"].item()), 1e-3)
        # nothing is detached: every term reaches the encoder
        for name, value in parts.items():
            found = torch.autograd.grad(value, encoder.scale, retain_graph=True)[0]
            self.assertGreater(found.abs().sum().item(), 0.0, name)

    def test_gradients_run_through_the_target_side_of_both_terms(self):
        encoder = Telling()
        torch.manual_seed(0)
        head = preflight.Head(2, GRID, width=8, predictor_dim=16, heads=2)
        drawn, reference, later, horizon = preflight.noise_views(6, SIZE, generator())
        reference, later = reference.clone().requires_grad_(), later.clone().requires_grad_()
        parts, _ = preflight.loss_parts(encoder, head, (drawn, reference, later, horizon), P, 0)
        # the reference view is the target of the rate term, the single frame that of the prediction term
        through_reference = torch.autograd.grad(parts["rate"], reference, retain_graph=True)[0]
        through_later = torch.autograd.grad(parts["prediction"], later, retain_graph=True)[0]
        self.assertGreater(through_reference.abs().sum().item(), 0.0)
        self.assertGreater(through_later.abs().sum().item(), 0.0)
        # and the single frame takes no part in the rate term
        self.assertIsNone(torch.autograd.grad(parts["rate"], later, retain_graph=True, allow_unused=True)[0])

    def test_the_predictor_is_told_the_horizon_and_not_the_gap(self):
        encoder = Telling()
        head, views, (parts, _) = self._parts(encoder)
        drawn, reference, later, horizon = views
        other, _ = preflight.loss_parts(encoder, head, (drawn, reference, later, horizon * 2.0), P, 0)
        self.assertNotAlmostEqual(other["prediction"].item(), parts["prediction"].item(), places=5)
        self.assertAlmostEqual(other["rate"].item(), parts["rate"].item(), places=6)

    def test_an_encoder_that_refuses_one_frame_is_fed_it_twice_and_read_at_the_first(self):
        # tokens that know their frame's place in the clip: the second of two equal frames is not the first
        encoder = Telling(refuses_one_frame=True, numbered=0.5)
        head, (drawn, reference, later, horizon), (parts, how) = self._parts(encoder)
        self.assertIn("twice, the first frame's tokens read", how)
        self.assertIn("a clip of one frame", how)
        self.assertEqual(encoder.fed[-1], (6, 3, 2, SIZE, SIZE))
        alone = Telling(numbered=0.5)
        torch.manual_seed(0)
        same_head = preflight.Head(2, GRID, width=8, predictor_dim=16, heads=2)
        wanted, _ = preflight.loss_parts(alone, same_head, (drawn, reference, later, horizon), P, 0)
        for name in parts:
            torch.testing.assert_close(parts[name], wanted[name])
        tokens, how = preflight.single_frame_tokens(alone, later, P)
        self.assertEqual((tuple(tokens.shape), how), ((6, P, 2), "alone"))

    def test_what_is_not_a_token_per_patch_of_every_frame_is_refused(self):
        class WithSummary(Telling):
            def forward(self, clip):
                out = super().forward(clip)
                return torch.cat([out[:, :1], out], dim=1)

        with self.assertRaisesRegex(ValueError, "expected one token per patch of each frame"):
            self._parts(WithSummary())
        with self.assertRaisesRegex(ValueError, "one frame alone: gave shape"):
            preflight.single_frame_tokens(WithSummary(), torch.zeros(2, 3, 1, SIZE, SIZE), P)

    def test_the_gradient_of_each_term_is_measured_and_weights_out_of_reach_are_counted(self):
        encoder = Telling()
        torch.manual_seed(0)
        head = preflight.Head(2, GRID, width=8, predictor_dim=16, heads=2)
        views = preflight.noise_views(6, SIZE, generator())
        found = preflight.gradient_sizes(encoder, head, views, P, None)
        self.assertEqual(found["encoder_weight_tensors"], 2)
        self.assertEqual(found["encoder_weight_tensors_no_term_reaches"], 1)  # `unused`
        parts, _ = preflight.loss_parts(encoder, head, views, P, 0)
        for name, value in parts.items():
            wanted = torch.autograd.grad(value, encoder.scale, retain_graph=True)[0].norm().item()
            self.assertAlmostEqual(found["gradient_norm_on_encoder"][name], wanted, places=5, msg=name)
        self.assertEqual(found["encoder_weights_no_term_reaches"], ["unused"])
        self.assertEqual(set(found["gradients_taken_at_scale"].values()), {1.0})  # not in 16-bit floats

    def test_in_16_bit_floats_a_small_gradient_is_not_rounded_away(self):
        # Found on the first run on LeVJEPA (2026-12-18): the rate term's gradient, taken unscaled under 16-bit
        # autocast, read 0.076, 0.019, 0.0011 at batches of 4, 8, 16 while the term itself did not change.
        def sizes(small, dtype):
            encoder = Deep(small)
            torch.manual_seed(0)
            head = preflight.Head(2, GRID, width=8, predictor_dim=16, heads=2)
            views = preflight.noise_views(6, SIZE, generator())
            return preflight.gradient_sizes(encoder, head, views, P, dtype)

        exact, half = sizes(0.1, None), sizes(0.1, torch.float16)
        for name, wanted in exact["gradient_norm_on_encoder"].items():
            self.assertLess(abs(half["gradient_norm_on_encoder"][name] / wanted - 1.0), 0.05, name)
        self.assertTrue(all(scale > 1.0 for scale in half["gradients_taken_at_scale"].values()))
        self.assertGreater(sizes(0.03, torch.float16)["gradient_norm_on_encoder"]["rate"], 0.0)
        with mock.patch.object(preflight, "GRADIENT_SCALE", 1.0):  # what the first run did
            unscaled = sizes(0.1, torch.float16)["gradient_norm_on_encoder"]["rate"]
            self.assertGreater(abs(unscaled / exact["gradient_norm_on_encoder"]["rate"] - 1.0), 0.2)
            self.assertEqual(sizes(0.03, torch.float16)["gradient_norm_on_encoder"]["rate"], 0.0)

    def test_the_scale_is_halved_until_every_gradient_is_finite(self):
        weight, other = nn.Parameter(torch.ones(4)), nn.Parameter(torch.ones(2))
        found, scale = preflight.scaled_gradients(1e35 * weight.sum(), [weight, other], 65536.0)
        self.assertLess(scale, 65536.0)
        self.assertGreater(scale, 1.0)
        torch.testing.assert_close(found[0], torch.full((4,), 1e35))
        self.assertIsNone(found[1])
        found, scale = preflight.scaled_gradients(3.0 * weight.sum(), [weight], 65536.0)
        self.assertEqual(scale, 65536.0)
        torch.testing.assert_close(found[0], torch.full((4,), 3.0))
        self.assertEqual(found[0].dtype, torch.float32)


class Measure(unittest.TestCase):
    def _measure(self, encoder, batches=(2, 4), updates=3, **kw):
        lines = []
        draw = lambda batch, gen: preflight.noise_views(batch, SIZE, gen)  # noqa: E731
        out = preflight.measure(
            encoder, 2, GRID, batches, updates, draw, torch.device("cpu"), width=8, log=lines.append, **kw
        )
        return out, lines

    def test_every_batch_size_is_timed_and_the_encoder_leaves_as_it_came(self):
        encoder = Telling()
        before = encoder.scale.detach().clone()
        out, lines = self._measure(encoder, batches=(4, 2))
        self.assertEqual([entry["batch"] for entry in out], [2, 4])  # smallest first
        for entry in out:
            self.assertGreater(entry["seconds_per_update"], 0.0)
            self.assertEqual(entry["updates"], 3)
            self.assertEqual(entry["frames_per_update"], 5 * entry["batch"])
            self.assertEqual(set(entry["terms_at_the_last_update"]), {"rate", "prediction", "regulariser"})
            self.assertEqual(entry["single_frame_fed"], "alone")
            self.assertEqual(entry["encoder_weight_tensors_no_term_reaches"], 1)
            self.assertNotIn("peak_memory_gb", entry)  # no GPU here
            self.assertAlmostEqual(preflight.hours_for(entry, 7200), entry["seconds_per_update"] * 2.0)
        torch.testing.assert_close(encoder.scale.detach(), before)  # learning rate 0
        self.assertTrue(encoder.training)
        self.assertEqual(len(lines), 2)
        self.assertIn("batch 2:", lines[0])
        # per batch size: one pass for the gradient sizes and three updates, each of two passes
        self.assertEqual(len(encoder.fed), 2 * (2 * (1 + 3)))

    def test_a_batch_that_does_not_fit_ends_the_list(self):
        class Small(Telling):
            def forward(self, clip):
                if len(clip) > 6:
                    raise preflight.OUT_OF_MEMORY("too large")
                return super().forward(clip)

        out, lines = self._measure(Small(), batches=(2, 4, 8))
        self.assertEqual([entry["batch"] for entry in out], [2, 4])
        self.assertNotIn("out_of_memory", out[0])
        self.assertTrue(out[1]["out_of_memory"])
        self.assertNotIn("seconds_per_update", out[1])
        self.assertIn("out of memory", lines[-1])

    def test_a_term_that_is_not_a_number_stops_the_measurement(self):
        class Broken(Telling):
            def forward(self, clip):
                return super().forward(clip) * float("nan")

        with self.assertRaises(FloatingPointError):
            self._measure(Broken(), batches=(2,))


class Command(unittest.TestCase):
    def test_the_command_writes_a_report_for_the_small_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            lines = []
            argv = ["--toy", "--size", "32", "--batch", "2", "4", "--updates", "2", "--out", tmp, "--plan", "100"]
            with mock.patch.object(torch.cuda, "is_available", lambda: False):
                report = preflight.main(argv + ["--tag", "check"], log=lines.append)
            with open(Path(tmp) / "preflight_toy_32px_check.json") as handle:
                self.assertEqual(json.load(handle), report)
            self.assertEqual(report["settings"]["frames"], "noise")
            self.assertEqual(report["settings"]["dtype"], "float32")  # no autocast off a GPU
            self.assertEqual(report["settings"]["token_width"], 128)
            self.assertEqual([entry["batch"] for entry in report["by_batch"]], [2, 4])
            for entry in report["by_batch"]:
                self.assertAlmostEqual(entry["hours_for_the_plan"], entry["seconds_per_update"] * 100 / 3600.0)
                self.assertEqual(entry["encoder_weight_tensors_no_term_reaches"], 0)
            self.assertTrue(any("100 updates would take" in line for line in lines))
            for bad in (["--batch", "1"], ["--updates", "0"]):
                with self.assertRaisesRegex(SystemExit, "--batch: 2 or more"):
                    preflight.main(["--toy", "--size", "32", "--out", tmp, *bad], log=lines.append)
            with self.assertRaisesRegex(SystemExit, "not a whole number of patches"):
                preflight.main(["--toy", "--size", "36", "--out", tmp], log=lines.append)

    def test_real_frames_come_through_the_restricted_loader(self):
        from evals.input_format_study import tapvid

        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(0)
            table = {
                f"v{k}": {
                    "points": np.zeros((1, 30, 2), dtype=np.float32),
                    "occluded": np.zeros((1, 30), dtype=bool),
                    "video": rng.integers(0, 255, (30, 40, 56, 3), dtype=np.uint8),
                }
                for k in range(3)
            }
            with mock.patch.object(tapvid, "load", lambda path: table) as _:
                lines = []
                argv = ["--toy", "--size", "32", "--batch", "2", "--updates", "1", "--out", tmp]
                argv += ["--tapvid", "/some/folder"]
                with mock.patch.object(torch.cuda, "is_available", lambda: False):
                    report = preflight.main(argv + ["--max-videos", "2"], log=lines.append)
            self.assertIn("2 videos of /some/folder", report["settings"]["frames"])
            self.assertTrue((Path(tmp) / "preflight_toy_32px_real.json").exists())
            self.assertIn("seconds_per_update", report["by_batch"][0])

    def test_an_encoder_with_tokens_of_two_frames_is_refused(self):
        from evals.video_tracking_frozen import external

        with tempfile.TemporaryDirectory() as tmp:
            loaded = (toy.FrameEncoder(frame=32, timed=False), {"patch_size": 8, "tubelet_size": 2})
            with mock.patch.object(external, "load_levjepa", lambda folder: loaded):
                with self.assertRaisesRegex(SystemExit, "this step is for a token per frame"):
                    preflight.main(["--levjepa", "/a/folder", "--size", "32", "--out", tmp], log=lambda *a: None)
            # one that is a token per frame runs under the folder's name
            loaded = (_NoTimes(toy.FrameEncoder(frame=32, timed=False)), {"patch_size": 8, "tubelet_size": 1})
            with mock.patch.object(external, "load_levjepa", lambda folder: loaded):
                with mock.patch.object(torch.cuda, "is_available", lambda: False):
                    argv = ["--levjepa", "/a/LeVJEPA-1.5-Large/", "--size", "32", "--batch", "2", "--updates", "1"]
                    report = preflight.main(argv + ["--out", tmp], log=lambda *a: None)
            self.assertEqual(report["settings"]["encoder"], "LeVJEPA-1.5-Large")
            self.assertTrue((Path(tmp) / "preflight_LeVJEPA-1.5-Large_32px.json").exists())


class _NoTimes(nn.Module):
    """An encoder called with the clip alone, as the released model's wrapper is."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, clip):
        return self.encoder(clip)


if __name__ == "__main__":
    unittest.main()
