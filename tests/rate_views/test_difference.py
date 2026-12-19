# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The difference term of arms A8 and A9 (app/rate_views): what its encoder
sees, which two frames it is over, what its predictor is given and told, how
it is weighed, and where its gradient goes."""

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from app.rate_views import arms, terms, toy, train, world


def generator(seed=0):
    return torch.Generator(device="cpu").manual_seed(seed)


def model_of(arm, kind="frame"):
    torch.manual_seed(0)
    setting = arms.ARMS[arm]
    return arms.Model(
        kind, setting["timed"], frame=world.FRAME, dim=32, depth=1, width=16, difference=setting.get("difference")
    )


def step(model, arm, n=8, seed=1):
    scenes = world.draw_scenes(n, generator())
    gap, told, later_at = arms.draw(arm, model.kind, n, generator(seed))
    out = arms.step_loss(model, arm, scenes, gap, told, later_at, 5, 0, "cpu", 0)
    return out, scenes, (gap, told, later_at)


def no_regulariser(tokens, seed, within_frame=True, parts=False, **more):
    zero = tokens.sum() * 0.0
    return (zero, {"across": zero.detach(), "within": zero.detach()}) if parts else zero


def only_this_arm(setting):
    return mock.patch.dict(arms.ARMS, {"only": setting})


def without_the_regulariser():
    return mock.patch.object(terms, "token_regulariser", no_regulariser)


def gradient_on(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


class Keeps(torch.nn.Module):
    """Stands in for a module of the model: keeps what it is called with and
    answers as the module it wraps."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []

    def forward(self, *given):
        self.calls.append(given)
        return self.inner(*given)


class TheDifferenceEncoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = toy.DifferenceEncoder(frame=32, patch=8, dim=32, depth=1, heads=4, width=12).eval()
        self.a, self.b, self.c = (torch.randn(3, 3, 32, 32, generator=generator(seed)) for seed in (1, 2, 3))

    def test_a_token_per_patch_of_the_second_frame_less_the_first(self):
        out = self.encoder(self.a, self.b)
        self.assertEqual(out.shape, (3, 16, 12))
        self.assertGreater((self.encoder(self.b, self.a) - out).abs().mean().item(), 1e-3)  # the order matters
        # row-major: a change inside one patch moves that patch's token most
        changed = self.b.clone()
        changed[:, :, 8:16, 16:24] += 3.0  # row 1, column 2 of the 4 x 4 patches
        moved = (self.encoder(self.a, changed) - out).abs().sum(dim=2)
        self.assertTrue((moved.argmax(dim=1) == 1 * 4 + 2).all())

    def test_the_difference_is_the_second_frame_less_the_first(self):
        seen = []
        self.encoder.embed.register_forward_pre_hook(lambda module, given: seen.append(given[0]))
        self.encoder(self.a, self.b)
        self.assertTrue(torch.equal(seen[0], self.b - self.a))

    def test_what_both_frames_share_does_not_reach_it(self):
        out = self.encoder(self.a, self.b)
        self.assertLess((self.encoder(self.a + self.c, self.b + self.c) - out).abs().max().item(), 1e-4)
        # a frame less itself is nothing, whatever the frame shows
        still = self.encoder(self.a, self.a)
        self.assertLess((self.encoder(self.b, self.b) - still).abs().max().item(), 1e-5)
        self.assertLess((still - still[:1]).abs().max().item(), 1e-5)
        self.assertGreater((out - still).abs().mean().item(), 1e-3)

    def test_it_is_given_two_frames_and_no_time(self):
        given = list(inspect.signature(toy.DifferenceEncoder.forward).parameters)
        self.assertEqual(given, ["self", "first", "second"])
        with self.assertRaises(ValueError):
            self.encoder(self.a, self.b[:, :, :16])
        with self.assertRaises(ValueError):
            self.encoder(self.a[:, :, None], self.b[:, :, None])  # a clip is not a frame


class ThePredictor(unittest.TestCase):
    def test_one_that_is_told_nothing_has_no_time_path_and_refuses_a_horizon(self):
        torch.manual_seed(0)
        untold = toy.Predictor(24, 4, dim=32, depth=1, width_out=12, told=False).eval()
        tokens = torch.randn(3, 16, 24)
        self.assertEqual(untold(tokens).shape, (3, 16, 12))
        self.assertIsNone(untold.horizon)
        with self.assertRaises(ValueError):
            untold(tokens, torch.full((3,), 0.1))
        told = toy.Predictor(24, 4, dim=32, depth=1, width_out=12).eval()
        self.assertEqual(told(tokens, torch.full((3,), 0.1)).shape, (3, 16, 12))
        with self.assertRaises(ValueError):
            told(tokens)
        self.assertEqual(toy.Predictor(24, 4, dim=32, depth=1)(tokens, torch.full((3,), 0.1)).shape, (3, 16, 24))


class TheFramesAndTheTokens(unittest.TestCase):
    def test_tokens_of_every_step_side_by_side(self):
        tokens = torch.arange(2 * 6 * 2, dtype=torch.float32).reshape(2, 6, 2)  # 2 steps of 3 patches, width 2
        out = arms.side_by_side(tokens, 3)
        self.assertEqual(out.shape, (2, 3, 4))
        for b in range(2):
            for p in range(3):
                self.assertTrue(torch.equal(out[b, p], torch.cat([tokens[b, p], tokens[b, 3 + p]])))
        self.assertTrue(torch.equal(arms.side_by_side(tokens[:, :3], 3), tokens[:, :3]))  # one step: as it is

    def test_which_two_frames(self):
        drawn = torch.stack([torch.full((2, 3, 4, 4), 1.0), torch.full((2, 3, 4, 4), 2.0)], dim=2)
        later = torch.full((2, 3, 1, 4, 4), 7.0)
        cases = (("frame", "horizon"), ("pair", "horizon"), ("frame", "shown"), ("pair", "shown"))
        value = [
            [float(f.mean()) for f in arms.difference_frames(kind, over, drawn, later)] for kind, over in cases
        ]
        self.assertEqual(value, [[2.0, 7.0], [1.0, 7.0], [1.0, 2.0], [1.0, 2.0]])
        self.assertEqual(arms.difference_frames("frame", "horizon", drawn, later)[0].shape, (2, 3, 4, 4))

    def test_over_the_horizon_the_frames_are_the_anchor_and_the_frame_a_horizon_later(self):
        for kind in ("frame", "pair"):
            model = model_of("A8", kind)
            model.difference_encoder = Keeps(model.difference_encoder)
            _, scenes, (gap, told, later_at) = step(model, "A8")
            (first, second), = model.difference_encoder.calls
            zero = torch.zeros(len(gap), 1)
            self.assertTrue(torch.equal(first, world.render(scenes, zero)[:, :, 0]), kind)
            self.assertTrue(torch.equal(second, world.render(scenes, later_at[:, None])[:, :, 0]), kind)
            self.assertTrue(torch.equal(told, later_at))  # so the move between them is speed x the horizon told
            self.assertFalse(torch.equal(first, second))

    def test_over_the_frames_shown_they_are_the_two_the_encoder_saw(self):
        for kind in ("frame", "pair"):
            model = model_of("A9", kind)
            model.difference_encoder = Keeps(model.difference_encoder)
            _, scenes, (gap, _, _) = step(model, "A9")
            (first, second), = model.difference_encoder.calls
            shown = world.render(scenes, arms.moment_times(kind, gap))
            self.assertTrue(torch.equal(first, shown[:, :, 0]), kind)
            self.assertTrue(torch.equal(second, shown[:, :, 1]), kind)

    def test_the_move_between_the_frames_is_speed_times_the_time_between_them(self):
        """A scene at twice the speed over half the horizon gives the same
        pair of frames once the anchor frame is the same: the difference
        over the horizon cannot be told from the displacement alone."""
        scenes = world.draw_scenes(4, generator(), p_object=0.0)
        faster = dict(scenes, ground_velocity=2.0 * scenes["ground_velocity"])
        h = torch.full((4, 1), 0.2)
        zero = torch.zeros(4, 1)
        self.assertLess((world.render(scenes, zero) - world.render(faster, zero)).abs().max().item(), 1e-5)
        self.assertLess((world.render(scenes, h) - world.render(faster, h / 2)).abs().max().item(), 1e-4)
        self.assertGreater((world.render(scenes, h) - world.render(faster, h)).abs().mean().item(), 1e-2)


class WhatThePredictorOfTheDifferenceGets(unittest.TestCase):
    def test_over_the_horizon_the_tokens_of_the_moment_and_the_horizon_never_the_gap(self):
        for kind in ("frame", "pair"):
            model = model_of("A8", kind)
            model.difference_predictor = Keeps(model.difference_predictor)
            model.predictor = Keeps(model.predictor)
            _, _, (gap, told, _) = step(model, "A8")
            (tokens, horizon), = model.difference_predictor.calls
            self.assertTrue(torch.equal(horizon, told))
            self.assertFalse(torch.equal(horizon, gap))
            self.assertEqual(tokens.shape, (8, model.tokens_per_step, 16))
            self.assertTrue(torch.equal(tokens, model.predictor.calls[0][0]))  # as the prediction term's
            self.assertIsNotNone(model.difference_predictor.inner.horizon)

    def test_over_the_frames_shown_the_tokens_of_both_frames_and_nothing_told(self):
        for kind, steps in (("frame", 2), ("pair", 1)):
            model = model_of("A9", kind)
            model.difference_predictor = Keeps(model.difference_predictor)
            model.predictor = Keeps(model.predictor)
            _, scenes, (gap, _, _) = step(model, "A9")
            (tokens,), = model.difference_predictor.calls  # one argument: no horizon, no gap
            self.assertEqual(tokens.shape, (8, model.tokens_per_step, steps * 16))
            self.assertIsNone(model.difference_predictor.inner.horizon)
            times = arms.moment_times(kind, gap)
            every = model.tokens(world.render(scenes, times), times, every_step=True)
            self.assertEqual(every.shape[1], steps * model.tokens_per_step)
            self.assertTrue(torch.allclose(tokens, arms.side_by_side(every, model.tokens_per_step), atol=1e-6))
            moment = model.tokens(world.render(scenes, times), times)
            self.assertTrue(torch.allclose(every[:, -model.tokens_per_step :], moment, atol=1e-6))
            # the other terms still act on the tokens of the moment: the last step's
            self.assertTrue(torch.allclose(model.predictor.calls[0][0], moment, atol=1e-6), kind)

    def test_the_design_with_the_published_form(self):
        """A10: every term of A1 as it was, the encoder told the times; the
        difference term over the two frames shown, from both frames' tokens,
        told nothing."""
        model = model_of("A10")
        self.assertTrue(arms.ARMS["A10"]["timed"])
        for name in ("difference_predictor", "difference_encoder", "predictor"):
            setattr(model, name, Keeps(getattr(model, name)))
        (_, parts), scenes, (gap, told, later_at) = step(model, "A10")
        (tokens,), = model.difference_predictor.calls
        self.assertEqual(tokens.shape, (8, model.tokens_per_step, 2 * 16))
        self.assertIsNone(model.difference_predictor.inner.horizon)
        (first, second), = model.difference_encoder.calls
        shown = world.render(scenes, arms.moment_times("frame", gap))
        self.assertTrue(torch.equal(first, shown[:, :, 0]))
        self.assertTrue(torch.equal(second, shown[:, :, 1]))
        self.assertTrue(torch.equal(model.predictor.calls[0][1], told))  # the prediction term is told the horizon
        self.assertTrue(torch.equal(told, later_at))  # in seconds
        plain = model_of("A1")  # the same seed: the encoder, map and predictor begin as A10's
        (_, without), _, _ = step(plain, "A1")
        for key in ("rate", "prediction", "across", "within"):
            self.assertAlmostEqual(parts[key], without[key], places=5, msg=key)
        self.assertGreater(parts["rate"], 0)

    def test_the_baseline_with_the_term_over_its_own_horizon(self):
        """A11: no clock, no rate term; the difference is of the anchor frame
        and the frame a whole number of the input's gaps later, from the
        tokens of the moment, the predictor told that count and never the
        gap or the seconds."""
        model = model_of("A11")
        setting = arms.ARMS["A11"]
        self.assertEqual((setting["timed"], setting["rate"], setting["horizon"]), (False, 0.0, "steps"))
        for name in ("difference_predictor", "difference_encoder", "predictor"):
            setattr(model, name, Keeps(getattr(model, name)))
        _, scenes, (gap, told, later_at) = step(model, "A11")
        (tokens, count), = model.difference_predictor.calls
        self.assertTrue(torch.equal(count, told))
        self.assertTrue(set(count.tolist()) <= {1.0, 2.0, 3.0, 4.0})
        self.assertTrue(torch.allclose(later_at, count * gap))
        self.assertFalse(torch.equal(count, later_at))
        self.assertTrue(torch.equal(tokens, model.predictor.calls[0][0]))
        self.assertEqual(tokens.shape, (8, model.tokens_per_step, 16))
        (first, second), = model.difference_encoder.calls
        self.assertTrue(torch.equal(first, world.render(scenes, torch.zeros(8, 1))[:, :, 0]))
        self.assertTrue(torch.equal(second, world.render(scenes, later_at[:, None])[:, :, 0]))

    def test_an_arm_without_the_term_has_neither_module_and_the_same_parts_as_before(self):
        model = model_of("A1")
        self.assertIsNone(model.difference_encoder)
        self.assertIsNone(model.difference_predictor)
        (_, parts), _, _ = step(model, "A1")
        self.assertEqual(sorted(parts), ["across", "prediction", "rate", "total", "within"])
        (_, parts), _, _ = step(model_of("A8"), "A8")
        self.assertEqual(
            sorted(parts),
            ["across", "difference", "difference_across", "difference_within"]
            + ["prediction", "rate", "total", "within"],
        )
        self.assertGreater(parts["difference_across"], 0)
        self.assertGreater(parts["difference_within"], 0)
        with self.assertRaises(ValueError):
            arms.Model("frame", True, dim=32, depth=1, width=16, difference="gap")


class WhereTheGradientGoes(unittest.TestCase):
    def only_the_difference(self, base, **changes):
        """An arm with the difference term alone: no rate term, no
        prediction term, the regulariser answered by zero."""
        setting = dict(arms.ARMS[base], rate=0.0, prediction=0.0, **changes)
        model = model_of(base)
        with only_this_arm(setting), without_the_regulariser():
            (total, parts), _, _ = step(model, "only")
        total.backward()
        return model, parts, total

    def test_the_term_trains_the_encoder_both_of_its_own_modules_and_not_the_other_predictor(self):
        for base in ("A8", "A9"):
            model, parts, total = self.only_the_difference(base)
            self.assertAlmostEqual(total.item(), arms.DIFFERENCE_WEIGHT * parts["difference"], places=5)
            self.assertGreater(parts["difference"], 0)
            self.assertGreater(gradient_on(model.encoder), 0, base)
            self.assertGreater(gradient_on(model.head), 0, base)
            self.assertGreater(gradient_on(model.difference_predictor), 0, base)
            self.assertGreater(gradient_on(model.difference_encoder), 0, base)  # the target side is not detached
            self.assertEqual(gradient_on(model.predictor), 0, base)

    def test_over_the_frames_shown_the_first_frames_tokens_are_trained_too(self):
        """The predictor has the tokens of both frames, so the term reaches
        the encoder through the first frame's tokens as well: with the later
        frame's tokens cut off from the graph the encoder still gets one."""
        model = model_of("A9")
        original = arms.side_by_side

        def first_only(tokens, per_step):
            return original(torch.cat([tokens[:, :per_step], tokens[:, per_step:].detach()], dim=1), per_step)

        setting = dict(arms.ARMS["A9"], rate=0.0, prediction=0.0)
        with only_this_arm(setting), without_the_regulariser():
            with mock.patch.object(arms, "side_by_side", first_only):
                (total, _), _, _ = step(model, "only")
        total.backward()
        self.assertGreater(gradient_on(model.encoder), 0)

    def test_with_targets_detached_the_difference_encoder_gets_nothing_from_the_term(self):
        model, _, _ = self.only_the_difference("A8", stop_gradient=True)
        self.assertEqual(gradient_on(model.difference_encoder), 0)
        self.assertGreater(gradient_on(model.encoder), 0)

    def test_its_weight_is_the_one_named(self):
        with mock.patch.object(arms, "DIFFERENCE_WEIGHT", 0.0):
            model, parts, total = self.only_the_difference("A8")
        self.assertEqual(total.item(), 0.0)
        self.assertGreater(parts["difference"], 0)
        self.assertEqual(gradient_on(model.difference_encoder), 0)

    def test_a_difference_encoder_that_says_one_thing_for_every_frame_is_caught_by_its_regulariser(self):
        """The regulariser is on what the difference encoder gives: an
        answer that is the same for every frame costs far more than one
        that is spread as a Gaussian over frames and patches."""

        class Answers(torch.nn.Module):
            def __init__(self, spread):
                super().__init__()
                self.spread = spread

            def forward(self, first, second):
                frame = torch.randn(len(first), 1, 16, generator=generator(5))
                inside = torch.randn(len(first), 64, 16, generator=generator(6))
                return frame + inside if self.spread else (frame + inside)[:1, :1].expand(len(first), 64, 16)

        def on_the_difference(spread):
            model = model_of("A8")
            model.difference_encoder = Answers(spread)
            (total, parts), _, _ = step(model, "A8", n=64)
            return parts["difference_across"], parts["difference_within"], total.item()

        one, spread = on_the_difference(False), on_the_difference(True)
        self.assertGreater(one[0], 5 * spread[0])
        self.assertGreater(one[1], 5 * spread[1])
        self.assertGreater(one[2], spread[2])  # and it is in the total


class TheCommand(unittest.TestCase):
    def test_a_run_of_each_arm_writes_the_term_into_its_report(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind, arm in (("frame", "A8"), ("frame", "A9"), ("pair", "A8"), ("frame", "A10"), ("frame", "A11")):
                lines = []
                train.main(
                    f"--arm {arm} --kind {kind} --seed 3 --steps 4 --batch 6 --dim 32 --depth 1 --width 8 "
                    f"--device cpu --log-every 2 --out {folder}".split(),
                    log=lines.append,
                )
                written = json.loads((Path(folder) / f"{kind}-{arm}-seed3" / "report.json").read_text())
                self.assertEqual(written["setting"], arms.ARMS[arm])
                form = {"A8": "horizon", "A9": "shown", "A10": "shown", "A11": "horizon"}[arm]
                self.assertEqual(written["setting"]["difference"], form)
                self.assertEqual(written["constants"]["difference_weight"], arms.DIFFERENCE_WEIGHT)
                for entry in written["loss"]:
                    self.assertGreater(entry["difference"], 0)
                    self.assertIn("difference_across", entry)
                self.assertTrue(any(" difference " in line for line in lines if line.startswith("update")))
                saved = torch.load(Path(folder) / f"{kind}-{arm}-seed3" / "model.pt", weights_only=True)
                self.assertTrue(any(key.startswith("difference_encoder.") for key in saved))
                self.assertTrue(any(key.startswith("difference_predictor.") for key in saved))

    def test_an_arm_without_the_term_logs_none(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            report = train.main(
                f"--arm A1 --seed 3 --steps 2 --batch 6 --dim 32 --depth 1 --width 8 --device cpu --log-every 1 "
                f"--out {folder}".split(),
                log=lines.append,
            )
        self.assertNotIn("difference", report["loss"][0])
        self.assertFalse(any("difference" in line for line in lines if line.startswith("update")))
        self.assertNotIn("difference", report["setting"])


if __name__ == "__main__":
    unittest.main()
