# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""D15 (app/rate_views: timed.TimeInLayers, stage_d): one model and no copy of it.  Its released weights are never
trained; small parts beside its layers go by the time and are nothing at the model's own step.  What makes that true is
tested here on parts that are far from zero, as after any training."""

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from app.rate_views import kept, stage_d, timed, video
from evals.video_tracking_frozen import external
from tests.rate_views.test_kept import arguments, reading

STEP = timed.FRAME_S
D15 = stage_d.setting_of(SimpleNamespace(arm="D15", without=None))


def made(trained=True, dim=32, seed=0):
    torch.manual_seed(seed)
    encoder = timed.TimedPatchTokens(timed.SmallReleased(dim=dim, patch=8), dim, 8, in_layers=4)
    if trained:  # as after a long training: nothing in the parts is small
        with torch.no_grad():
            for p in timed.time_path(encoder):
                p.copy_(torch.randn_like(p) * 0.3)
    return encoder


def released(encoder, clip):
    return encoder.model(pixel_values=clip).last_hidden_state[:, 1:]


def ends(*gaps):
    """Times of frames these seconds apart, the last at 0, for three clips."""
    back = torch.tensor([0.0, *gaps]).cumsum(0)
    return (back - back[-1])[None].expand(3, -1)


class AtItsOwnStep(unittest.TestCase):
    @torch.no_grad()
    def test_it_is_the_released_model_however_it_was_trained(self):
        encoder, clips = made(), torch.randn(3, 3, 8, 32, 32)
        for n in (2, 3, 8):
            clip = clips[:, :, :n]
            for start in (0.0, 0.7, 37.125):  # videos do not begin at 0, and times are 32-bit numbers
                own = torch.arange(n)[None].expand(3, -1) * STEP + start
                self.assertTrue(torch.equal(encoder(clip, own), released(encoder, clip)), (n, start))
        one = clips[:, :, :1]
        self.assertTrue(torch.equal(encoder(one, torch.zeros(3, 1)), released(encoder, one)))
        twice = one.expand(-1, -1, 2, -1, -1)  # a frame fed twice at one time, as tracking may
        self.assertTrue(torch.equal(encoder(twice, torch.zeros(3, 2)), released(encoder, twice)))

    @torch.no_grad()
    def test_at_any_other_step_it_is_not(self):
        encoder, clip = made(), torch.randn(3, 3, 3, 32, 32)
        for gap in (1 / 24, 1 / 12, 1 / 6, 1 / 4, 1 / 2, 1.0):
            apart = (encoder(clip, ends(gap, gap)) - released(encoder, clip)).abs()
            self.assertGreater(float(apart[:, 32:].mean()), 0.01, gap)
            self.assertEqual(float(apart[:, :16].max()), 0.0)  # before the first frame there is no gap

    @torch.no_grad()
    def test_untrained_it_is_the_released_model_at_every_step(self):
        encoder, clip = made(trained=False), torch.randn(3, 3, 4, 32, 32)
        self.assertTrue(torch.equal(encoder(clip, ends(1 / 24, 1.0, 1 / 6)), released(encoder, clip)))

    def test_no_gradient_comes_from_there(self):
        """The view at the model's own step cannot be pulled at: with a graph kept, what it gives back is nothing."""
        encoder, clip = made(), torch.randn(3, 3, 2, 32, 32)
        encoder(clip, ends(STEP)).square().sum().backward()
        for p in timed.time_path(encoder):
            self.assertTrue(p.grad is None or float(p.grad.abs().max()) == 0.0)
        functions = encoder.in_layers.functions(torch.zeros(2, 3))
        self.assertEqual(float(functions.abs().max()), 0.0)

    def test_the_part_itself_gives_and_takes_nothing_at_that_step(self):
        """Not only because the encoder leaves it out there: near that step it goes to nothing by itself."""
        encoder, clip = made(), torch.randn(3, 3, 2, 32, 32)
        sizes = []
        with torch.no_grad():
            for octaves in (0.4, 0.04, 0.004):
                gave = encoder(clip, ends(STEP * 2**octaves)) - released(encoder, clip)
                sizes.append(float(gave[:, 16:].abs().mean()))
        self.assertTrue(sizes[0] > 5 * sizes[1] > 25 * sizes[2] > 0, sizes)


class WhatGoesWhere(unittest.TestCase):
    @torch.no_grad()
    def test_every_clip_goes_by_its_own_times_and_no_frame_by_later_ones(self):
        encoder, clip = made(), torch.randn(3, 3, 4, 32, 32)
        times = torch.cat([ends(1 / 24, 1 / 2, 1 / 4)[:1], ends(STEP, STEP, STEP)[:1], ends(1.0, 1 / 24, 1 / 12)[:1]])
        together = encoder(clip, times)
        for i in range(3):
            self.assertTrue(torch.allclose(together[i], encoder(clip[i : i + 1], times[i : i + 1])[0], atol=1e-5))
        self.assertTrue(torch.allclose(together[1], released(encoder, clip)[1], atol=1e-5))
        later = times.clone()
        later[:, 3] += 0.3  # the last gap, and nothing before it
        moved = (encoder(clip, later) - together).abs()
        self.assertEqual(float(moved[:, :48].max()), 0.0)
        self.assertGreater(float(moved[:, 48:].mean()), 0.001)

    def test_a_layer_whose_part_is_not_run_is_found(self):
        encoder, clip = made(), torch.randn(3, 3, 2, 32, 32)
        block = encoder.model.encoder.blocks[0]
        weight = block.proj.weight
        block.proj = torch.nn.Identity()  # as a layer whose weight is used behind the module's back would be
        self.assertIsNotNone(weight)
        with self.assertRaisesRegex(ValueError, "7 of the 8 layers"):
            encoder(clip, ends(1 / 24))
        self.assertIsNone(encoder._functions)  # and nothing of the clip is left behind
        self.assertTrue(torch.isfinite(encoder(clip, ends(STEP))).all())

    def test_what_is_refused(self):
        model = timed.SmallReleased(dim=32, patch=8)
        with self.assertRaisesRegex(ValueError, "goes by the time"):
            timed.TimedPatchTokens(model, 32, 8, timed=False, in_layers=4)
        with self.assertRaisesRegex(ValueError, "beside `rotary`"):
            timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=8, rotary=True), 32, 8, rotary=True, in_layers=4)

    @torch.no_grad()
    def test_a_copy_has_parts_of_its_own(self):
        encoder, clip = made(), torch.randn(3, 3, 2, 32, 32)
        other, before = copy.deepcopy(encoder), encoder(clip, ends(1 / 24))
        for p in timed.time_path(other):
            p.zero_()
        self.assertTrue(torch.equal(encoder(clip, ends(1 / 24)), before))
        self.assertTrue(torch.equal(other(clip, ends(1 / 24)), released(encoder, clip)))

    def test_in_16_bits(self):
        encoder, clip = made(), torch.randn(3, 3, 3, 32, 32)
        whole = encoder(clip, ends(1 / 24, 1.0))
        with torch.autocast("cpu", dtype=torch.float16):
            half = encoder(clip, ends(1 / 24, 1.0))
            own = encoder(clip, ends(STEP, STEP))
            bare = released(encoder, clip)
        self.assertTrue(torch.equal(own, bare))
        self.assertLess(float((half.float() - whole).square().mean() / whole.square().mean()), 1e-3)
        half.float().square().mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in encoder.in_layers.parameters()))


class TheLoss(unittest.TestCase):
    def parts(self, encoder, still=False, seed=0):
        head = stage_d.build_head(32, 8, 16, 64, 8, D15, small=True)
        batch = video.rendered(4, torch.Generator().manual_seed(seed), length=4, uneven=True)
        return stage_d.loss_parts(encoder, head, batch, 64, D15, 0, still=still, original=None), batch, head

    def test_it_is_held_to_the_model_s_own_answer_at_its_own_step(self):
        """What it is asked for, worked out by hand from the released weights alone."""
        encoder = made()
        for still in (False, True):
            parts, batch, head = self.parts(encoder, still)
            drawn, times, reference, _, later = video.views(batch)
            if still:
                drawn, reference, _ = kept.stood_still(drawn, reference, later)
            with torch.no_grad():
                theirs = released(encoder, reference)[:, -64:] / head.spread
                own = encoder(drawn, times)[:, -64:] / head.spread
                counts = None if still else kept.by_change(reference, 8)
            self.assertAlmostEqual(float(parts["rate"].detach()), float(kept.apart(own, theirs, counts)), places=5)
            self.assertNotIn("looks", parts)
            self.assertEqual("prediction" in parts, not still)

    def test_the_gradient_is_that_of_two_views_of_one_model_with_nothing_held_back(self):
        """No graph is kept of the view at the model's own step.  Kept, it would change no gradient."""
        encoder = made()
        parts, batch, head = self.parts(encoder)
        parts["rate"].backward()
        ours = [p.grad.clone() for p in encoder.in_layers.parameters()]
        encoder.zero_grad()
        drawn, times, reference, _, _ = video.views(batch)
        views = ((drawn, times), (reference, ends(STEP)[:1].expand(4, -1)))
        both = [encoder(clip, its)[:, -64:] / head.spread for clip, its in views]
        kept.apart(*both, kept.by_change(reference, 8)).backward()
        for a, p in zip(ours, encoder.in_layers.parameters()):
            self.assertTrue(torch.allclose(a, p.grad, atol=1e-7))
        self.assertGreater(max(float(a.abs().max()) for a in ours), 0.0)

    def test_a_teacher_is_not_taken_and_not_missed(self):
        encoder = made()
        head = stage_d.build_head(32, 8, 16, 64, 8, D15, small=True)
        batch = video.rendered(4, torch.Generator().manual_seed(0), length=4, uneven=True)
        with self.assertRaisesRegex(ValueError, "follows itself has none"):
            stage_d.loss_parts(encoder, head, batch, 64, D15, 0, original=copy.deepcopy(encoder))
        d13 = stage_d.setting_of(SimpleNamespace(arm="D13", without=None))
        with self.assertRaisesRegex(ValueError, "needs the released model"):
            stage_d.loss_parts(encoder, head, batch, 64, d13, 0, original=None)


class TheRun(unittest.TestCase):
    STEPS = dict(steps=10, save_every=5, keep_every=5, log_every=5)

    def go(self, folder, arm="D15", *more, **steps):
        lines = []
        argv = [*arguments(folder, arm, **{**self.STEPS, **steps}), *more]
        report = stage_d.main(argv, log=lines.append, read=lambda path, update: reading(0.8))
        return report, lines, Path(folder) / f"toy-{arm}-seed0"

    def test_one_model_and_only_its_time_path_is_trained(self):
        seen, real = [], stage_d.loss_parts

        def parts(encoder, *args, original=None, still=False, **how):
            seen.append((original, still, [p.requires_grad for p in timed.released_weights(encoder)]))
            return real(encoder, *args, original=original, still=still, **how)

        def no_copy(*a, **k):
            raise AssertionError("a second model was made")

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            with mock.patch.object(stage_d.copy, "deepcopy", no_copy):
                report, lines, where = self.go(folder)
            first, last = (torch.load(where / f"weights_{n:06d}.pt", weights_only=True)["encoder"] for n in (0, 10))
            clip = torch.randn(3, 3, 2, 64, 64)
            small, path = timed.SmallReleased(dim=64, patch=8), str(where / "weights_000010.pt")
            back = external.with_trained_weights(small, 64, 8, path)  # as every evaluation loads it
            with self.assertRaisesRegex(RuntimeError, "in_layers"):  # code that knows nothing of it does not score it
                timed.TimedPatchTokens(timed.SmallReleased(dim=64, patch=8), 64, 8).load_state_dict(last)
        self.assertTrue(all(one[0] is None for one in seen))
        self.assertFalse(any(any(one[2]) for one in seen))
        self.assertEqual({one[1] for one in seen}, {True, False})  # still clips are among them
        moved = {key for key in first if not torch.equal(first[key], last[key])}
        self.assertTrue(moved and all(key.startswith(("gap.", "in_layers.")) for key in moved), moved)
        for part in ("up", "down", "by_gap"):
            self.assertTrue(any(key.startswith(f"in_layers.{part}.") for key in moved), part)
        self.assertNotIn("pulls", report)
        self.assertTrue(any("beside 8 layers; the others are not" in line for line in lines))
        with torch.no_grad():
            self.assertTrue(torch.equal(back(clip, ends(STEP)), released(back, clip)))
            self.assertFalse(torch.equal(back(clip, ends(1 / 24)), released(back, clip)))
        self.assertEqual(back.in_layers.rank, 32)

    def test_the_size_of_motion_is_read_where_it_can_change(self):
        """Read on the view at the model's own step it would say 1.00 for ever."""
        given, real = [], kept.motion_size

        def size(encoder, tokens_of, views, *more):
            given.append(views[3].clone())
            return real(encoder, tokens_of, views, *more)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(kept, "motion_size", size):
            report, _, _ = self.go(folder, steps=60, save_every=60, keep_every=60)
        self.assertEqual(len(given), 2)
        for times in given:  # the last two frames of the drawn views, at the gaps drawn
            self.assertEqual(times.shape[1], 2)
            self.assertGreater(float((times[:, 1] - times[:, 0] - STEP).abs().max()), 0.01)
        first, last = (row["size"] for row in report["motion"])
        self.assertNotEqual(first, last)

    def test_an_answer_with_noise_in_it_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "noise in it"):
            with mock.patch.object(stage_d, "noise_of_training", lambda *a: 0.01):
                self.go(folder)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "noise_of_training", lambda *a: 0.01):
            ended = self.go(folder, "D13", steps=5)[0]["ended"]  # its copy is in evaluation and drops nothing
        self.assertEqual(ended, "ran its 5 updates")

    def test_paused_it_goes_on_as_if_it_had_not_been(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _, _, whole = self.go(a)
            half, _, _ = self.go(b, "D15", "--pause-at", "5")
            self.assertIsNone(half["ended"])
            _, _, rest = self.go(b, "D15", "--resume")
            x, y = (torch.load(at / "weights_000010.pt", weights_only=True)["encoder"] for at in (whole, rest))
        self.assertTrue(all(torch.equal(x[key], y[key]) for key in x))

    def test_videos_whose_reference_is_not_at_its_own_step_are_refused(self):
        real = video.rendered

        def at_30(*args, **how):
            batch = real(*args, **how)
            return {**batch, "reference_s": batch["reference_s"] * 4 / 30 * 8}

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(video, "rendered", at_30):
            with self.assertRaisesRegex(SystemExit, "0.09 octaves from the model's own step"):
                self.go(folder)
            self.assertEqual(self.go(folder, "D13", steps=5)[0]["ended"], "ran its 5 updates")

    def test_the_released_weights_have_no_learning_rate_and_the_scale_is_logged(self):
        rates, real = [], torch.optim.AdamW.step

        def step(self, *a, **k):
            rates.append([group["lr"] for group in self.param_groups])
            return real(self, *a, **k)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(torch.optim.AdamW, "step", step):
            report, lines, _ = self.go(folder)
        self.assertTrue(all(new > 0 and released == 0.0 for new, released in rates))
        self.assertTrue(all("loss_scale" in row for row in report["loss"]))
        self.assertTrue(any(line.startswith("  loss scale") for line in lines))

    def test_what_the_arm_is(self):
        self.assertEqual(D15["changes"], ("gaps", "moving"))
        d13 = {**stage_d.ARMS["D13"], "in_layers": 32, "changes": None}
        self.assertEqual({**D15, "follow": True, "changes": None}, d13)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(SystemExit, "D15 follows itself"):
            self.go(folder, "D15", "--looks", "own")

    def test_the_loss_comes_down(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _, _ = self.go(folder, steps=150, save_every=150, keep_every=150, log_every=50)
        rate = [row["rate_plain"] for row in report["loss"]]
        self.assertLess(rate[-1], 0.7 * rate[0], rate)


if __name__ == "__main__":
    unittest.main()
