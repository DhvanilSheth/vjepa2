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

import numpy as np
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


D16 = stage_d.setting_of(SimpleNamespace(arm="D16", without=None))


def at_once(folder, **steps):
    """The command of a short run of D16, which waits for nothing: no --freeze is given."""
    argv = arguments(folder, "D16", **steps)
    at = argv.index("--freeze")
    return argv[:at] + argv[at + 2 :]


class OneLiveModel(unittest.TestCase):
    """D16: LeVJEPA's own way.  Several views of one moment that differ in time, a clear one among them, are all given
    by the weights that are trained, and every one of them learns."""

    def parts(self, setting, still=False, more=2):
        encoder = made()
        head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)
        batch = video.rendered(4, torch.Generator().manual_seed(0), length=3, uneven=True, more=more)
        parts = stage_d.loss_parts(encoder, head, batch, 64, setting, 0, weighed_as=4, still=still)
        return parts, encoder, head, batch

    def seen(self, setting, still=False):
        """The parts, and the tokens of every pass with what comes back to them: drawn, clear, later, the others."""
        views, real = [], stage_d.tokens_of

        def tokens_of(encoder, clip, times=None, **how):
            out = real(encoder, clip, times, **how)
            out.retain_grad()
            views.append(out)
            return out

        with mock.patch.object(stage_d, "tokens_of", tokens_of):
            return self.parts(setting, still)[0], views

    def test_what_the_arm_is(self):
        self.assertEqual({key: D16[key] for key in stage_d.ARMS["D10"]}, stage_d.ARMS["D10"])
        self.assertEqual(D16["changes"], ("tokens", "gaps", "moving"))
        self.assertIs(D16["more_views"], False)
        self.assertEqual((D16["freeze"], D16["tokens_at_once"]), (0, True))
        for never in ("follow", "fixed", "rotary"):
            self.assertFalse(D16.get(never))

    def test_every_view_gets_a_gradient_and_nothing_is_stopped(self):
        for still in (False, True):
            parts, views = self.seen(D16, still)
            self.assertEqual([len(one) for one in views], [4, 4, 4, 8])  # two further views of four, in one pass
            for name in ("rate", "tokens") if still else ("rate", "tokens", "prediction", "difference"):
                for one in views:
                    one.grad = None
                parts[name].backward(retain_graph=True)
                back = [one.grad is not None and float(one.grad.abs().max()) > 0 for one in views]
                self.assertEqual(back, [True, True, name == "prediction", True], name)
                if name != "difference":
                    for its in views[3].grad.chunk(2):
                        self.assertGreater(float(its.abs().max()), 0, name)

    def test_the_clear_view_learns_from_the_first_update(self):
        """The time parts are nothing in it.  While the released weights wait, as they do in D10, it would be a fixed
        answer that the others are drawn to: a teacher in all but name."""
        given, real = [], stage_d.loss_parts

        def parts(encoder, head, batch, *args, **how):
            reference = video.views(batch)[2]
            with torch.no_grad():
                first = encoder(reference, ends(STEP)[:1].expand(len(reference), -1)).clone()
            given.append((reference, first, encoder))
            return real(encoder, head, batch, *args, **how)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            argv = at_once(folder, steps=2, save_every=2, keep_every=2, log_every=2)
            stage_d.main(argv, log=lambda line: None, read=lambda path, update: reading(0.8))
            with self.assertRaisesRegex(SystemExit, "would not learn"):
                stage_d.main([*argv, "--encoder-lr-scale", "0", "--overwrite"], log=lambda line: None)
            with self.assertRaisesRegex(SystemExit, "learns from the first update"):
                stage_d.main([*argv, "--freeze", "3", "--overwrite"], log=lambda line: None)
        reference, first, encoder = given[0]
        with torch.no_grad():
            now = encoder(reference, ends(STEP)[:1].expand(len(reference), -1))
        self.assertGreater(float((now - first).abs().max()), 0)

    def test_the_raw_tokens_agree_from_the_first_update_and_the_map_comes_in(self):
        parts = {name: torch.tensor(1.0) for name in ("rate", "tokens", "regulariser", "prediction", "difference")}
        parts["difference_regulariser"] = torch.tensor(0.0)
        for name, d16, other in (("tokens", kept.TOKENS_WEIGHT, 0.0), ("rate", 0.0, 0.0)):
            for setting, expected in ((D16, d16), ({**D16, "tokens_at_once": False}, other)):
                without = {**parts, name: torch.tensor(0.0)}
                its = stage_d.total_of(parts, setting, 0, 1000) - stage_d.total_of(without, setting, 0, 1000)
                self.assertAlmostEqual(float(its), expected, places=3, msg=name)

    def test_as_it_is_run_an_example_is_two_views_and_a_later_frame(self):
        shown, real = [], stage_d.tokens_of

        def tokens_of(encoder, clip, times=None, **how):
            shown.append((len(clip), clip.shape[2]))
            return real(encoder, clip, times, **how)

        with tempfile.TemporaryDirectory() as folder:
            argv = at_once(folder, steps=1, save_every=1, keep_every=1, log_every=1)
            argv[argv.index("--batch") + 1] = "32"
            seen, parts = [], stage_d.loss_parts

            def loss_parts(encoder, head, batch, *args, **how):
                shown.clear()
                with mock.patch.object(stage_d, "tokens_of", tokens_of):
                    out = parts(encoder, head, batch, *args, **how)
                seen.append(list(shown))
                return out

            with mock.patch.object(stage_d, "loss_parts", loss_parts):
                stage_d.main(argv, log=lambda line: None, read=lambda path, update: reading(0.8))
        self.assertEqual(seen, [[(32, 2), (32, 2), (32, 1)]])  # the batch of the most frames comes first: 160 of them

    def test_the_clear_view_is_pulled_as_hard_as_the_others_together(self):
        """Agreement is a distance: what comes back to the clear view is what comes back to the others, reversed."""
        parts, views = self.seen({**D16, "changes": ("tokens", "gaps")})
        parts["tokens"].backward()
        drawn, clear, _, others = (None if one.grad is None else one.grad[:, -64:] for one in views)
        a, b = others.chunk(2)
        self.assertTrue(torch.allclose(clear, -(drawn + a + b), atol=1e-6))
        self.assertGreater(float(clear.abs().max()), 0)

    def test_in_d10_the_clear_view_had_nothing_of_its_own_to_do(self):
        got = {}
        for name, setting in (("D10", {**D16, "all_foretell": False}), ("D16", D16)):
            parts, views = self.seen(setting)
            (parts["prediction"] + parts["difference"]).backward()
            got[name] = [one.grad is not None and float(one.grad.abs().max()) > 0 for one in views]
        self.assertEqual(got, {"D10": [True, False, True, False], "D16": [True, True, True, True]})

    def test_the_terms_worked_out_by_hand(self):
        parts, encoder, head, batch = self.parts(D16)
        drawn, times, reference, own, later = video.views(batch)
        shown = [(drawn, times), *video.more_views(batch)]
        raw = [encoder(clip, its)[:, -64:] for clip, its in shown]
        clear = encoder(reference, own)[:, -64:]
        target, counts = head.map(encoder(later, torch.zeros(4, 1))), kept.by_change(reference, 8)
        every = [head.map(one) for one in (*raw, clear)]
        for name, by_hand in {
            "rate": sum(kept.apart(head.map(one).float(), head.map(clear).float(), counts) for one in raw) / 3,
            "tokens": sum(kept.apart(one / head.spread, clear / head.spread, counts) for one in raw) / 3,
            "prediction": sum((head.predictor(one, batch["told"]) - target).square().mean() for one in every) / 4,
        }.items():
            self.assertAlmostEqual(float(parts[name].detach()), float(by_hand.detach()), places=5, msg=name)
        self.assertNotIn("looks", parts)

    def test_the_views_are_of_one_moment_and_each_at_its_own_times(self):
        asked = []

        def read(indices):
            asked.append(list(indices))
            return np.stack([np.full((40, 40, 3), i % 251, dtype=np.uint8) for i in indices])

        data = video.VideoMoments(["a"], 32, uneven=True, more={2: 3, 4: 1}, open_video=lambda path: (400, 24.0, read))
        for length, more in ((2, 3), (4, 1), (3, 0)):
            example = data[(0, length)]
            frames, mean, std = asked[-1], np.array(video.MEAN), np.array(video.STD)
            self.assertEqual(len(frames), length + 2 + more * (length - 1))
            s = frames[length]
            self.assertEqual("more" in example, more > 0)
            if not more:
                continue
            self.assertEqual(tuple(example["more"].shape), (more, length - 1, 3, 32, 32))
            batch = {key: value[None] for key, value in example.items()}
            self.assertEqual(len(video.more_views(batch)), more)
            for i, (clip, times) in enumerate(video.more_views(batch)):
                at = length + 2 + i * (length - 1)
                number = [*frames[at : at + length - 1], s]
                self.assertTrue(np.allclose(times[0].numpy(), (np.array(number) - s) / 24.0, atol=1e-6))
                self.assertTrue(all(a < b for a, b in zip(number, number[1:])))
                shown = clip[0, 0, :, 5, 5].numpy() * std[0] + mean[0]  # the picture is its own number
                self.assertTrue(np.allclose(shown * 255, [n % 251 for n in number], atol=0.6))

    def test_the_regulariser_looks_along_other_directions_for_every_view(self):
        seeds, real = [], stage_d.terms.token_regulariser

        def regulariser(tokens, seed, *more, **how):
            seeds.append(seed)
            return real(tokens, seed, *more, **how)

        with mock.patch.object(stage_d.terms, "token_regulariser", regulariser):
            self.parts(D16)
        self.assertEqual(len(seeds), 6)  # three drawn views, the clear one, the later frame, and the change of pixels
        for a in seeds:  # each draws with its seed and the 8 after it
            self.assertFalse([b for b in seeds if a < b <= a + 8])
        self.assertEqual(len(set(seeds)), 6)

    def test_an_update_holds_no_more_frames_than_before_and_examples_enough(self):
        for length in video.LENGTHS:
            n = video.batch_of(length, 32, video.MORE_VIEWS)
            self.assertLessEqual(n * video.frames_of(length, video.MORE_VIEWS), 160)
            self.assertGreaterEqual(n, 14)  # what D10 had for its longest views
            self.assertEqual(video.batch_of(length, 32), 160 // (length + 3))
        sizes = [video.batch_of(length, 32, video.MORE_VIEWS) for length in video.LENGTHS]
        self.assertEqual(sizes, [14, 17, 14, 17, 14])

    def test_no_frame_of_any_view_lies_outside_of_the_video(self):
        rng, some = np.random.default_rng(0), 0
        for n_frames in range(8, 90):
            for _ in range(40):
                picked = video.pick(n_frames, 24.0, rng, length=2, uneven=True, more=3)
                if picked is not None:
                    some += 1
                    every = video.every_frame(picked)
                    self.assertTrue(0 <= min(every) and max(every) < n_frames)
                    self.assertEqual(len(every), 4 + 3)
        self.assertGreater(some, 1000)

    def test_in_a_still_clip_every_view_is_one_picture_at_the_times_drawn(self):
        shown, real = [], stage_d.tokens_of

        def tokens_of(encoder, clip, times=None, **how):
            shown.append((clip, times))
            return real(encoder, clip, times, **how)

        with mock.patch.object(stage_d, "tokens_of", tokens_of):
            _, _, _, batch = self.parts(D16, still=True)
        anchor = video.views(batch)[2][:, :, -1]
        for clip, _ in shown:
            for frame in clip.unbind(dim=2):
                self.assertTrue(torch.equal(frame, anchor.repeat(len(clip) // 4, 1, 1, 1)))
        self.assertTrue(torch.equal(shown[3][1], torch.cat([times for _, times in video.more_views(batch)])))

    def test_paused_it_goes_on_as_if_it_had_not_been(self):
        steps = dict(steps=10, save_every=5, keep_every=5, log_every=5)
        read = lambda path, update: reading(0.8)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            stage_d.main(at_once(a, **steps), log=lambda line: None, read=read)
            for more in (["--pause-at", "5"], ["--resume"]):
                stage_d.main([*at_once(b, **steps), *more], log=lambda line: None, read=read)
            files = [Path(at) / "toy-D16-seed0" / "weights_000010.pt" for at in (a, b)]
            x, y = (torch.load(one, weights_only=True)["encoder"] for one in files)
        self.assertTrue(all(torch.equal(x[key], y[key]) for key in x))

    def test_a_run_of_it(self):
        seen, real = [], stage_d.loss_parts

        def parts(encoder, *args, original=None, still=False, **how):
            seen.append((original, still, all(p.requires_grad for p in timed.released_weights(encoder))))
            return real(encoder, *args, original=original, still=still, **how)

        def no_copy(*a, **k):
            raise AssertionError("a second model was made")

        rates, step = [], torch.optim.AdamW.step

        def stepped(optimizer, *a, **k):
            rates.append([group["lr"] for group in optimizer.param_groups])
            return step(optimizer, *a, **k)

        lines = []
        argv = at_once("", steps=10, save_every=5, keep_every=5, log_every=5)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            argv[argv.index("--out") + 1] = folder
            with mock.patch.object(torch.optim.AdamW, "step", stepped):
                with mock.patch.object(stage_d.copy, "deepcopy", no_copy):
                    stage_d.main(argv, log=lines.append, read=lambda path, update: reading(0.8))
            where = Path(folder) / "toy-D16-seed0"
            first, last = (torch.load(where / f"weights_{n:06d}.pt", weights_only=True)["encoder"] for n in (0, 10))
            small = timed.SmallReleased(dim=64, patch=8)
            back = external.with_trained_weights(small, 64, 8, str(where / "weights_000010.pt"))
        self.assertTrue(all(one[0] is None for one in seen))
        self.assertTrue(all(one[2] for one in seen))  # all are trained, from the first update on
        self.assertEqual({one[1] for one in seen}, {True, False})
        moved = {key for key in first if not torch.equal(first[key], last[key])}
        for its in ("model.", "in_layers."):
            self.assertTrue(any(key.startswith(its) for key in moved), its)
        new, released = rates[-1]
        self.assertTrue(all(one[1] > 0 for one in rates))
        self.assertTrue(0 < released < 0.05 * new, rates[-1])  # a fortieth of the new parts', a tenth in other arms
        self.assertEqual(back.in_layers.rank, 32)
        self.assertTrue(any("and so are the others, slowly" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
