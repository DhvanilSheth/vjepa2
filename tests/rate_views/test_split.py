# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The state in two parts (app/rate_views/split.py), what its parts are read
to hold (state.py) and the set of runs (several.py --set split)."""

import inspect
import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms, gate, readings, several, split, start, state, terms, train, world

SMALL = dict(dim=32, depth=1, heads=2, width=8)
PATCHES = 64  # of a frame
FIRST = ("S1", "S2", "S3", "S4", "S5")  # S6 to S13 have tests of their own, test_split_repaired.py


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def model_of(arm, seed=0):
    """A model of random weights, those of its two fading terms too, which begin at 0."""
    torch.manual_seed(seed)
    model = split.Model(arm, **SMALL)
    for fade in (model.fades, model.difference_fades):
        torch.nn.init.normal_(fade.matrix[-1].weight, std=0.05)
    return model


def a_state(n=3, seed=0, width=8):
    g = generator(seed)
    return torch.randn((n, PATCHES, width), generator=g), torch.randn((n, PATCHES, split.MOTION), generator=g)


def silent(module):
    """`module` that answers nothing."""
    width = module.shape[0] if isinstance(module, split.Fade) else module.leave.out_features
    return mock.patch.object(module, "forward", lambda given, horizon=None: given.new_zeros(*given.shape[:2], width))


class TheStep(unittest.TestCase):
    H = torch.tensor([0.1, 0.4, 1.0])

    def test_seconds_as_they_are_told(self):
        told = split.clock(torch.tensor([0.0, 1 / 16, 3 / 16, 1.0]))
        self.assertTrue(torch.allclose(told, torch.tensor([0.0, 1.0, 2.0, np.log2(17)], dtype=torch.float32)))

    def test_no_time_changes_nothing_and_a_little_time_a_little(self):
        a, m = a_state()
        for arm in FIRST:
            model = model_of(arm)
            same = model.step(a, m, torch.zeros(3))
            self.assertTrue(torch.equal(same[0], a) and torch.equal(same[1], m), arm)
            for one, two in zip(model.step(a, m, torch.full((3,), 1e-4)), (a, m)):
                self.assertLess(float((one - two).detach().abs().max()), 1e-2)
            self.assertGreater(float((model.step(a, m, self.H)[0] - a).abs().mean()), 1e-2)

    def test_without_motion_only_the_look_changes_and_by_its_own_network(self):
        a, m = a_state()
        model = model_of("S1")
        moved = model.step(a, 0 * m, self.H)
        self.assertTrue(torch.equal(moved[1], 0 * m))
        with silent(model.moves):
            self.assertTrue(torch.allclose(model.step(a, 0 * m, self.H)[0], moved[0]))
        self.assertGreater(float((moved[0] - a).abs().mean()), 1e-2)

    def test_what_motion_does_is_told_the_product_alone(self):
        a, m = a_state()
        for arm, same in (("S1", True), ("S3", True), ("S4", True), ("S5", True), ("S2", False)):
            model = model_of(arm)
            with silent(model.fades):
                one, other = model.step(a, m, self.H), model.step(a, 2 * m, self.H / 2)
            changes = [(one[0] - a, other[0] - a), (one[1] - m, other[1] - 2 * m)]
            for x, y in changes:
                self.assertEqual(torch.allclose(x, y, atol=1e-5), same, arm)

    def test_the_look_fades_without_seeing_the_motion(self):
        a, m = a_state()
        for arm in FIRST:
            model = model_of(arm)
            with silent(model.moves):
                one, other = model.step(a, m, self.H), model.step(a, 5 * m, self.H)
            self.assertTrue(torch.equal(one[0], other[0]))
            self.assertTrue(torch.equal(one[1], m))
            self.assertGreater(float((one[0] - a).abs().mean()), 1e-2)

    def test_a_look_begins_by_not_fading(self):
        torch.manual_seed(0)
        model, (a, m) = split.Model("S1", **SMALL), a_state()
        self.assertTrue(torch.equal(model.step(a, 0 * m, self.H)[0], a))
        self.assertEqual(float(model.difference_fades(a, self.H).abs().max()), 0.0)

    def test_the_fading_is_linear_and_of_one_patch(self):
        """So nothing hidden in a look can say what becomes of the rest of it."""
        one, other = a_state(seed=1)[0], a_state(seed=2)[0]
        model = model_of("S1")
        for fade in (model.fades, model.difference_fades):
            nothing = fade(0 * one, self.H)
            together = fade(one + 3 * other, self.H) - nothing
            apart = fade(one, self.H) - nothing + 3 * (fade(other, self.H) - nothing)
            self.assertTrue(torch.allclose(together, apart, atol=1e-4))
            self.assertGreater(float(together.abs().mean()), 1e-2)
            self.assertFalse(torch.allclose(nothing[0], nothing[1]))  # an offset, that the horizon sets
            self.assertTrue(torch.allclose(nothing[:, 0], nothing[:, 9]))
            changed = one.clone()
            changed[:, 5] += 1.0
            moved = (fade(changed, self.H) != fade(one, self.H)).any(dim=2)
            self.assertEqual(moved.nonzero()[:, 1].unique().tolist(), [5])

    def test_the_difference_is_guessed_the_same_two_ways(self):
        a, m = a_state()
        model = model_of("S1")
        with silent(model.difference_fades):
            one, other = model.difference(a, m, self.H), model.difference(a, 2 * m, self.H / 2)
            self.assertTrue(torch.allclose(one, other, atol=1e-5))
        with silent(model.difference_moves):
            self.assertTrue(torch.equal(model.difference(a, m, self.H), model.difference(a, 3 * m, self.H)))
            self.assertFalse(torch.allclose(model.difference(a, m, self.H), model.difference(a, m, self.H / 2)))
        apart = model_of("S2")
        with silent(apart.difference_fades):
            one, other = apart.difference(a, m, self.H), apart.difference(a, 2 * m, self.H / 2)
        self.assertFalse(torch.allclose(one, other, atol=1e-5))

    def test_the_maps_of_the_state_are_linear_and_see_one_token(self):
        model, tokens = model_of("S1"), torch.randn((2, PATCHES, 32), generator=generator())
        a, m = model.split(tokens)
        self.assertEqual((a.shape[2], m.shape[2]), (8, 8))
        changed = tokens.clone()
        changed[:, 5] += 1.0
        for one, other in zip((a, m), model.split(changed)):
            self.assertEqual((one != other).any(dim=2).nonzero()[:, 1].unique().tolist(), [5])
        middle = model.split((tokens + changed) / 2)
        self.assertTrue(torch.allclose(middle[1], (m + model.split(changed)[1]) / 2, atol=1e-5))


class TheStillView(unittest.TestCase):
    def test_where_the_block_is(self):
        """Against the pixels: a patch and the ring of a patch around it all in the block, or none of it."""
        drawn = split.draw(300, generator(1))
        still, resting, moving = split.still_part(drawn["corner"], drawn["side"], drawn["turned"], 64, 8)
        turned = drawn["turned"]
        held = torch.where(turned[:, None, None], ~still, still)  # the block, whichever part is still
        inside, outside = (torch.where(turned[:, None], x, y) for x, y in ((moving, resting), (resting, moving)))
        self.assertEqual(held.sum(dim=(1, 2)).tolist(), drawn["side"].prod(dim=1).tolist())
        rows, columns = held.any(dim=2), held.any(dim=1)
        self.assertEqual(rows.float().argmax(dim=1).tolist(), drawn["corner"][:, 0].tolist())
        self.assertEqual(columns.float().argmax(dim=1).tolist(), drawn["corner"][:, 1].tolist())
        around = torch.nn.functional.pad(held.float(), (8, 8, 8, 8)).unfold(1, 24, 8).unfold(2, 24, 8)
        share = around.mean(dim=(3, 4)).flatten(1)
        self.assertTrue(torch.equal(inside, share == 1))
        self.assertTrue(torch.equal(outside, share == 0))
        self.assertTrue(inside.any(dim=1).all())
        self.assertGreater(float(outside.any(dim=1).float().mean()), 0.5)

    def test_every_place_is_read_still_and_moving_alike(self):
        """With the block always the still part a rule of place, "in an edited
        frame: 0 in the middle, m at the rim", met both terms."""
        drawn = split.draw(20000, generator(4))
        of = drawn["corner"], drawn["side"]
        turned, never = drawn["turned"], torch.zeros(20000, dtype=torch.bool)
        rest, moves = (x.double().mean(dim=0) for x in split.still_part(*of, turned, 64, 8)[1:])
        self.assertGreater(float(torch.minimum(rest, moves).min()), 0.04)
        self.assertLess(float((rest - moves).abs().max()), 0.02)
        paid = float(torch.minimum(rest, moves).sum() / rest.sum())  # by the best rule of place, of what one term asks
        self.assertGreater(paid, 0.95)
        rest, moves = (x.double().mean(dim=0) for x in split.still_part(*of, never, 64, 8)[1:])
        self.assertLess(float(torch.minimum(rest, moves).sum() / rest.sum()), 0.3)

    def test_its_first_frame(self):
        g = generator(2)
        earlier, anchor = torch.randn((3, 3, 64, 64), generator=g), torch.randn((3, 3, 64, 64), generator=g)
        held = torch.zeros((3, 64, 64), dtype=torch.bool)
        held[:, 10:50, 20:60] = True
        clean = split.partly_still(earlier, anchor, held, torch.zeros(3))
        self.assertTrue(torch.equal(clean[:, :, 10:50, 20:60], anchor[:, :, 10:50, 20:60]))
        self.assertTrue(torch.equal(clean[:, :, :10], earlier[:, :, :10]))
        faint = split.partly_still(earlier, anchor, held, torch.tensor([0.0, 0.1, 0.3]))
        self.assertTrue(torch.equal(faint[0], clean[0]))
        self.assertTrue(torch.allclose(faint[1], 0.9 * clean[1] + 0.1 * earlier[0]))
        self.assertTrue(torch.allclose(faint[2], 0.7 * clean[2] + 0.3 * earlier[1]))

    def test_what_is_drawn(self):
        drawn = split.draw(4000, generator(3))
        for key, low, high in (("gap", *arms.GAPS), ("horizon", *arms.HORIZONS), ("faint", 0, 0.3), ("cut", 0, 1)):
            self.assertGreaterEqual(float(drawn[key].min()), low * 0.999)
            self.assertLessEqual(float(drawn[key].max()), high * 1.001)
            self.assertLess(float(drawn[key].min()), low + 0.05 * (high - low))
            self.assertGreater(float(drawn[key].max()), high - 0.05 * (high - low))
        self.assertAlmostEqual(float(drawn["turned"].float().mean()), 0.5, delta=0.03)
        self.assertEqual((int(drawn["side"].min()), int(drawn["side"].max())), split.BLOCK)
        end = drawn["corner"] + drawn["side"]
        self.assertEqual((int(drawn["corner"].min()), int(end.max())), (0, 64))
        self.assertLess(abs(float(np.corrcoef(drawn["gap"], drawn["horizon"])[0, 1])), 0.05)


class Table:
    """A model whose state is given: row i of the views it is shown, in order, has the state table[i]."""

    def __init__(self, arm, look, motion):
        self.real, self.arm, self.table = model_of(arm), arm, (look, motion)
        self.encoder, self.seen = self.real.encoder, {}
        for name in ("step", "difference", "difference_encoder"):
            setattr(self, name, partial(self._note, name))

    def _note(self, name, *given):
        self.seen.setdefault(name, []).append(given)
        return getattr(self.real, name)(*given)

    def features(self, clips, told):
        self.clips, self.told = clips, told
        return torch.zeros(())

    def split(self, tokens):
        return self.table


def no_regulariser(tokens, seed, within_frame=True, parts=False, **more):
    nothing = {"across": torch.zeros(()), "within": torch.zeros(())}
    return (tokens.new_zeros(()), nothing) if parts else tokens.new_zeros(())


class TheLoss(unittest.TestCase):
    N = 4

    def setUp(self):
        self.drawn = split.draw(self.N, generator(5))
        self.drawn["turned"] = torch.tensor([False, True, True, False])
        scenes = world.draw_scenes(self.N, generator(6))
        self.scenes = world.draw_flicker(scenes, split.times_shown(self.drawn), 0.5, 0.0625, generator(7))
        g = generator(8)
        self.look = torch.randn((4 * self.N, PATCHES, 8), generator=g)
        self.motion = 0.7 * torch.randn((4 * self.N, PATCHES, 8), generator=g) + 0.2

    def table(self, arm):
        views = 3 if split.ARMS[arm]["still"] is None else 4
        return Table(arm, self.look[: views * self.N], self.motion[: views * self.N])

    def loss(self, model, step=10, ramp=0):
        return split.step_loss(model, self.scenes, self.drawn, step, ramp, "cpu", 3)

    def test_the_views_shown_and_the_times_told(self):
        n, gap, horizon = self.N, self.drawn["gap"], self.drawn["horizon"]
        model = self.table("S1")
        self.loss(model)
        zero, reference = torch.zeros(n), torch.full((n,), arms.REFERENCE_GAP)
        wanted = [(-gap, zero), (-reference, zero), (horizon - reference, horizon), (-gap, zero)]
        for view, times in enumerate(wanted):
            here = slice(view * n, (view + 1) * n)
            self.assertTrue(torch.allclose(model.told[here], torch.stack(times, dim=1)))
            if view < 3:
                shown = world.render(self.scenes, torch.stack(times, dim=1))
                self.assertTrue(torch.allclose(model.clips[here], shown, atol=1e-6))
        earlier, anchor = model.clips[:n, :, 0], model.clips[:n, :, 1]
        held = split.still_part(*(self.drawn[key] for key in ("corner", "side", "turned")), 64, 8)[0]
        edited = split.partly_still(earlier, anchor, held, self.drawn["faint"])
        self.assertTrue(torch.equal(model.clips[3 * n :], torch.stack([edited, anchor], dim=2)))
        plain = self.table("S5")
        self.loss(plain)
        self.assertTrue(torch.equal(plain.clips[3 * n :], torch.stack([anchor, anchor], dim=2)))
        self.assertTrue(torch.equal(plain.told[3 * n :], model.told[3 * n :]))
        without = self.table("S3")
        self.loss(without)
        self.assertTrue(torch.equal(without.clips, model.clips[: 3 * n]))

    def test_every_term_by_hand(self):
        n, h = self.N, self.drawn["horizon"]
        a, m = (part.double().numpy().reshape(4, n, PATCHES, 8) for part in (self.look, self.motion))
        part = split.still_part(*(self.drawn[key] for key in ("corner", "side", "turned")), 64, 8)
        _, resting, moving = (x.numpy() for x in part)
        size = np.mean([[m[view, ..., k].var() for k in range(8)] for view in (0, 1)])

        def over(squares, where):
            return np.mean([squares[i, p] for i in range(n) for p in range(PATCHES) if where[i, p]])

        for arm in FIRST:
            model = self.table(arm)
            with mock.patch.object(terms, "token_regulariser", no_regulariser):
                total, parts = self.loss(model)
            real = model.real
            state = self.look[:n], self.motion[:n]
            stepped = [x.detach().double().numpy() for x in real.step(*state, h)]
            wanted = {
                "agree": np.square(m[0] - m[1]).mean() / size,
                "look": np.square(a[0] - a[1]).mean(),
                "step_a": np.square(stepped[0] - a[2]).mean(),
                "step_m": np.square(stepped[1] - m[2]).mean() / size,
                "held": (np.sqrt(size) - 1) ** 2,
            }
            if arm != "S3":
                wanted["rest"] = over(np.square(m[3]), resting) / size
                wanted["look_still"] = over(np.square(a[0] - a[3]), resting)
            if arm not in ("S3", "S5"):
                wanted["elsewhere"] = over(np.square(m[3] - m[0]), moving) / size
            if arm == "S4":
                first = self.drawn["cut"] * h
                twice = [x.detach().double().numpy() for x in real.step(*real.step(*state, first), h - first)]
                missed = np.square(twice[0] - a[2]).mean() + np.square(twice[1] - m[2]).mean() / size
                wanted["two_steps"] = missed
            frames = world.render(self.scenes, torch.stack([torch.zeros(n), h], dim=1))
            changed = real.difference_encoder(frames[:, :, 0], frames[:, :, 1])
            wanted["difference"] = float((real.difference(*state, h) - changed).square().mean())
            for key, value in wanted.items():
                self.assertAlmostEqual(parts[key], value, delta=1e-4 * max(1, value), msg=f"{arm} {key}")
            halved = sum(wanted[key] for key in ("step_a", "step_m", "two_steps")) / 2 if arm == "S4" else 0.0
            self.assertAlmostEqual(float(total), sum(wanted.values()) - halved, delta=1e-3, msg=arm)
            self.assertAlmostEqual(parts["spread"], size, places=5)
            held = {"spread", "total", "across", "within", "difference_across", "difference_within"}
            self.assertEqual(set(parts) - held, set(wanted), arm)  # and no term beside these

    def test_which_terms_are_brought_in_slowly(self):
        with mock.patch.object(terms, "token_regulariser", no_regulariser):
            for step, weight in ((0, 0.0), (5, 0.25), (20, 1.0), (50, 1.0)):
                total, parts = self.loss(self.table("S4"), step=step, ramp=20)
                slow = sum(parts[key] for key in ("agree", "rest", "elsewhere", "look", "look_still"))
                fast = sum(parts[key] for key in ("step_a", "step_m", "two_steps")) / 2
                fast += parts["difference"] + parts["held"]
                self.assertAlmostEqual(float(total), weight * slow + fast, delta=1e-3)

    def test_the_regulariser_is_on_the_look_of_three_views_and_on_the_difference(self):
        seen = []

        def note(tokens, seed, within_frame=True, parts=False, **more):
            seen.append(tokens)
            return tokens.new_ones(()), {"across": torch.ones(()), "within": torch.zeros(())}

        with mock.patch.object(terms, "token_regulariser", note):
            total, parts = self.loss(self.table("S1"))
        for view in range(3):
            self.assertTrue(torch.equal(seen[view], self.look[view * self.N : (view + 1) * self.N]))
        self.assertEqual(len(seen), 4)
        with mock.patch.object(terms, "token_regulariser", no_regulariser):
            bare, _ = self.loss(self.table("S1"))
        weight = arms.REGULARISER_PER_FRAME * self.N
        self.assertAlmostEqual(float(total - bare), 2 * weight, delta=1e-4)
        self.assertAlmostEqual(parts["across"], 1.0, places=5)

    def test_making_motion_small_lowers_no_term_and_has_no_pull(self):
        def terms_at(scale):
            motion = (scale * self.motion).requires_grad_()
            size = split.spread(motion[: self.N], motion[self.N : 2 * self.N])
            agree = terms.rate_term(motion[: self.N], motion[self.N : 2 * self.N]) / size
            agree.backward()
            return float(agree), float((motion.grad * motion.detach()).sum())

        for scale in (1.0, 0.1):
            value, pull = terms_at(scale)
            self.assertAlmostEqual(value, terms_at(1.0)[0], places=4)
            self.assertAlmostEqual(pull, 0.0, places=4)  # the gradient along "all of m larger" is nothing

    def test_the_gradient_is_that_of_the_whole_loss(self):
        """Against the loss itself at all of m a little larger and smaller:
        with V held fixed in the gradient the two would not agree."""

        def total_at(scale):
            motion = (scale * self.motion).requires_grad_()
            with mock.patch.object(terms, "token_regulariser", no_regulariser):
                total = self.loss(Table("S3", self.look[: 3 * self.N], motion[: 3 * self.N]))[0]
            total.backward()
            return float(total.detach()), float((motion.grad * self.motion).sum())

        rise = (total_at(1.01)[0] - total_at(0.99)[0]) / 0.02
        self.assertAlmostEqual(total_at(1.0)[1], rise, delta=0.02 * abs(rise) + 5e-3)

    def test_a_motion_part_that_is_the_same_everywhere_breaks_nothing(self):
        for value in (0.0, 0.3):
            motion = torch.full_like(self.motion, value).requires_grad_()
            total, parts = self.loss(Table("S4", self.look, motion))
            total.backward()
            self.assertTrue(all(np.isfinite(number) for number in parts.values()), value)
            self.assertTrue(bool(motion.grad.isfinite().all()), value)
            self.assertGreater(parts["held"], 0.99)

    def test_an_encoder_that_only_knows_an_edited_frame_pays(self):
        """m = 0 all over an edited view is perfect rest in the still part, and
        without the term on the rest of it would cost nothing."""
        self.motion[3 * self.N :] = 0.0
        _, parts = self.loss(self.table("S1"))
        self.assertEqual(parts["rest"], 0.0)
        self.assertGreater(parts["elsewhere"], 0.5)

    def test_every_network_is_trained_in_every_arm(self):
        for arm in FIRST:
            model = model_of(arm)
            total, parts = split.step_loss(model, self.scenes, self.drawn, 10, 0, "cpu", 3)
            total.backward()
            for name, module in model.named_children():
                size = sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                self.assertGreater(size, 0, f"{arm} {name}")
            self.assertTrue(all(np.isfinite(value) for value in parts.values()), arm)

    def test_no_side_is_detached(self):
        """The later view's state is trained by the step, not only aimed at."""
        look, motion = self.look.clone().requires_grad_(), self.motion.clone().requires_grad_()
        with mock.patch.object(terms, "token_regulariser", no_regulariser):
            self.loss(Table("S1", look, motion))[0].backward()
        for grad in (look.grad, motion.grad):
            for view in range(3):
                self.assertGreater(float(grad[view * self.N : (view + 1) * self.N].abs().sum()), 0)

    def test_arms_of_one_seed_see_the_same(self):
        args = dict(kind="frame", seed=1, steps=2, batch=4, lr=1e-3, ramp=0.5, dim=16, depth=1, width=8)
        args.update(device="cpu", log_every=1, start=None, flicker=(0.5, 0.0625))
        seen = {}

        def note(model, scenes, drawn, *rest):
            seen.setdefault(model.arm, []).append((scenes["flicker"], drawn["corner"], drawn["cut"]))
            return real(model, scenes, drawn, *rest)

        real = split.step_loss
        quiet = [
            mock.patch.object(train.readings, "read"),
            mock.patch.object(train.readings, "headline", lambda r: {}),
        ]
        with mock.patch.object(split, "step_loss", note), quiet[0], quiet[1]:
            with mock.patch.object(train, "format_headline", lambda short: ""):
                for arm in FIRST:
                    train.train(train.argparse.Namespace(arm=arm, **args), lambda line: None)
        for arm in FIRST:
            for one, other in zip(seen["S1"], seen[arm]):
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(one, other)), arm)


class MadeUp:
    """A model whose tokens are what is on each patch: [velocity, colour, gap
    in units of 6 frames], and whose parts are read off them."""

    kind, training = "frame", False

    def __init__(self, motion, look, step=None):
        self.encoder = mock.Mock(patch_size=8, takes_frame_times=True)
        self.parts, self.step = (look, motion), step or (lambda a, m, h: (a, m))

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def split(self, tokens):
        return tuple(part(tokens) for part in self.parts)


def encode(model, kind, scenes, shown, told, device, batch=200):
    velocity, holds = world.patch_labels(scenes, torch.zeros(len(scenes["radius"])), 8)
    colour = world.patch_colours(scenes, holds)
    gap = torch.full(holds.shape + (1,), shown / 6)
    noise = torch.randn(holds.shape + (6,), generator=generator(shown))
    return torch.cat([velocity / 40, colour / world.COLOUR, gap], dim=2) + 1e-3 * noise


def velocity_of(tokens):
    return tokens[..., :2]


def colour_of(tokens):
    return tokens[..., 2:5]


def read_made_up(motion, look=colour_of, step=None, flicker=None):
    with mock.patch.object(readings, "_encode", encode):
        return state.read(MadeUp(motion, look, step), flicker, n_scenes=200, n_boot=60)


class WhatTheStateHolds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read_made_up(velocity_of)
        cls.short = state.headline(cls.report)

    def assertSpan(self, span, low, high):
        self.assertGreaterEqual(span[0], low)
        self.assertLessEqual(span[1], high)

    def test_a_velocity_beside_a_colour_meets_every_line(self):
        short = self.short
        self.assertSpan(short["vector_share"], -0.05, 0.05)
        self.assertTrue(short["vector_readable"])
        self.assertSpan(short["degree"], 0.95, 1.05)
        self.assertSpan(short["directions"], 0.9, 1.0)
        self.assertEqual(short["present_share"], "nowhere readable")  # a logarithm is not read from a velocity
        self.assertLess(short["colour_m"], 0.05)
        self.assertGreater(short["colour_a"], 0.95)
        self.assertSpan(short["look_swap"], 0.0, 0.01)
        self.assertSpan(short["speed_in_a"], -0.2, 0.2)
        self.assertSpan(short["velocity_in_a"], -0.05, 0.05)
        self.assertSpan(short["still"], 0.0, 0.02)
        self.assertLess(self.report["m"]["constant"], 0.1)
        for gain in self.report["m"]["gain_on"].values():
            self.assertAlmostEqual(gain["object"], 1.0, delta=0.05)
            self.assertAlmostEqual(gain["ground"], 1.0, delta=0.05)

    def test_the_near_ones_and_the_ceiling(self):
        short, m = self.short, self.report["m"]
        self.assertSpan(short["near_degree"], 0.95, 1.05)
        self.assertSpan(short["near_share"], -0.05, 0.05)
        self.assertSpan(short["near_ceiling_degree"], 0.95, 1.05)
        self.assertSpan(short["near_look_swap"], 0.0, 0.01)
        self.assertTrue(short["near_readable"])
        near, whole = m["near"]["rows"]
        self.assertTrue(0.4 * whole < near < 0.7 * whole)  # 2 of the 3.6 octaves the speeds are drawn over

    def test_which_ones_are_near(self):
        speeds = np.array([8.0, 31.9, 32.0, 32.1, 96.0])
        found = {
            "move": np.stack([speeds, 0 * speeds], axis=1) * readings.LABEL_SECONDS,
            "object": np.arange(5) > 2, "colour": np.arange(15.0).reshape(5, 3),
            "moving": (torch.arange(5) * 10, torch.arange(5) + 1), "still": "as it was",
        }  # fmt: skip
        keep = state.near(found, 8)
        self.assertEqual(keep.tolist(), [True, True, True, False, False])
        some = state.only(found, np.array([True, False, False, True, False]))
        self.assertEqual([part.tolist() for part in some["moving"]], [[0, 30], [1, 4]])
        self.assertEqual((some["object"].tolist(), some["still"]), ([False, True], "as it was"))
        self.assertEqual(some["colour"][:, 0].tolist(), [0.0, 9.0])
        self.assertEqual((some["move"][:, 0] / readings.LABEL_SECONDS).round(1).tolist(), [8.0, 32.1])

    def test_a_velocity_seen_only_while_it_stays_near(self):
        """As the encoder of the arms: past a patch the way is lost.  Over all speeds that hides a true velocity, and
        no pace could mend it, as the ceiling shows; on the near ones it is seen."""

        def lost(tokens):
            v, gap = tokens[..., :2], tokens[..., 5:6] / 4  # 40 px/s, seconds
            far = (40 * v.norm(dim=-1, keepdim=True) * gap > 8).float()
            return v * (1 - 1.6 * far)  # it points backwards

        report = read_made_up(lost)
        short, best = state.headline(report), report["m"]["ceiling"]["all"]
        self.assertIsNone(short["degree"])
        self.assertFalse(np.isfinite(best["6"]["degree"]["value"]) and best["6"]["degree"]["value"] > 0.5)
        self.assertSpan(short["near_degree"], 0.95, 1.05)
        self.assertSpan(short["near_share"], -0.05, 0.05)
        self.assertSpan(short["near_ceiling_degree"], 0.95, 1.05)  # of the near ones too, not of all
        self.assertIn("moves of a patch at most: vector share", state.format_headline(short))

    def test_a_way_without_its_speed_has_a_ceiling_it_does_not_reach(self):
        report = read_made_up(lambda t: t[..., :2] / t[..., :2].norm(dim=-1, keepdim=True).clamp_min(0.05))
        short = state.headline(report)
        self.assertSpan(short["near_degree"], -0.1, 0.1)
        self.assertSpan(short["near_ceiling_degree"], 0.95, 1.05)

    def test_m_of_more_than_a_way_has_no_ceiling(self):
        report = read_made_up(lambda tokens: tokens[..., [0, 1, 0]])
        self.assertIsNone(report["m"]["ceiling"]["near"])
        self.assertIsNone(state.headline(report)["near_ceiling_degree"])
        self.assertIn("near_degree", state.headline(report))

    def test_the_failures_show_where_they_should(self):
        displacement = state.headline(read_made_up(lambda t: t[..., :2] * t[..., 5:6].round(decimals=2)))
        self.assertSpan(displacement["vector_share"], 0.9, 1.1)
        coloured = state.headline(read_made_up(lambda t: torch.cat([t[..., :2], t[..., 2:5]], dim=-1)))
        self.assertGreater(coloured["colour_m"], 0.9)
        self.assertGreater(coloured["look_swap"][0], 0.3)
        self.assertGreater(coloured["still"][0], 0.3)

        def twice(numbers):  # a part of two numbers alike: `rank` is of more than one
            return torch.cat([numbers, numbers], dim=-1)

        spoken = state.headline(
            read_made_up(velocity_of, look=lambda t: twice(t[..., :2].norm(dim=-1, keepdim=True).log2()))
        )
        self.assertGreater(spoken["speed_in_a"][0], 0.9)
        self.assertLess(spoken["colour_a"], 0.05)
        hidden = state.headline(read_made_up(velocity_of, look=lambda t: t[..., :5]))  # the velocity beside the colour
        self.assertLess(hidden["speed_in_a"][1], 0.25)  # which the reading of its logarithm cannot see
        self.assertGreater(hidden["velocity_in_a"][0], 0.9)
        beside = read_made_up(
            lambda t: torch.cat([t[..., :2], (t[..., :2].norm(dim=-1, keepdim=True) > 0.05) + 0.0], -1)
        )
        self.assertGreater(beside["m"]["constant"], 0.99)
        log_of = read_made_up(
            lambda t: twice((t[..., :2].norm(dim=-1, keepdim=True) * t[..., 5:6]).clamp_min(1e-3).log2())
        )
        self.assertSpan(state.headline(log_of)["present_share"], 0.9, 1.1)
        self.assertIsNone(state.headline(log_of)["vector_share"])

    def test_object_and_ground_are_told_apart(self):
        found = {
            "moving": (torch.arange(400), torch.zeros(400)),
            "move": np.random.default_rng(0).normal(size=(400, 2)),
            "object": np.arange(400) % 2 == 0,
        }
        x = {gap: np.concatenate([found["move"] * found["object"][:, None], np.eye(2)[found["object"] * 1]], axis=1)
             for gap in readings.PAIRS}  # fmt: skip
        for gain in state.gain_on(x, found).values():
            self.assertAlmostEqual(gain["object"], 1.0, delta=0.05)
            self.assertAlmostEqual(gain["ground"], 0.0, delta=0.05)

    def test_two_half_steps_against_one(self):
        def moved_by(power):
            return lambda a, m, h: (a + m[..., :1] * h[:, None, None] ** power, m)

        for power, wanted in ((1, 0.0), (2, 0.5), (3, 0.75)):  # 2 (h / 2)^p is h^p less 1 - 2^(1 - p) of it
            report = read_made_up(velocity_of, step=moved_by(power))
            found = report["two_steps"]
            self.assertEqual(state.headline(report)["two_steps"], found["mean"]["both"])
            for seconds in ("0.125", "0.25", "0.5", "1", "mean"):
                self.assertAlmostEqual(found[seconds]["a"], wanted, delta=2e-3)
                self.assertAlmostEqual(found[seconds]["both"], wanted, delta=2e-3)
                self.assertTrue(np.isnan(found[seconds]["m"]))  # it is not moved, so there is no size to go by

    def test_the_two_parts_have_an_equal_say_in_the_steps(self):
        """a three times as wide and ten times as large as m, both moved by their
        own spread in a second, a without fault and m half of the way short."""

        def step(a, m, h):
            by = h[:, None, None]
            return a + by * a.std(), m + by**2 * m.std()

        model = MadeUp(velocity_of, lambda t: 10 * t[..., 2:5].repeat(1, 1, 2), step)
        tokens = torch.randn((40, PATCHES, 12), generator=generator(3))
        found = state.two_steps(model, tokens, "cpu")["1"]
        self.assertAlmostEqual(found["a"], 0.0, delta=0.01)
        self.assertAlmostEqual(found["m"], 0.5, delta=0.01)
        self.assertAlmostEqual(found["both"], 0.5 / np.sqrt(2), delta=0.01)

    def test_the_steps_begin_from_the_look_of_the_frame_alone_where_there_is_one(self):
        torch.manual_seed(0)
        model, begun = split.Model("S8", **SMALL), []
        real = model.step

        def note(a, m, horizon):
            begun.append((a, m))
            return real(a, m, horizon)

        pair, alone = torch.randn((3, PATCHES, 32)), torch.randn((3, PATCHES, 32))
        with mock.patch.object(model, "step", note):
            state.two_steps(model, pair, "cpu", alone=alone)
            state.two_steps(model, pair, "cpu")
        with torch.no_grad():
            self.assertTrue(torch.allclose(begun[0][0], model.look(alone)))
            self.assertTrue(torch.allclose(begun[0][1], model.motion(pair)))
            self.assertTrue(torch.allclose(begun[len(begun) // 2][0], model.look(pair)))

    def test_a_motion_part_that_is_one_number_everywhere_gives_no_number_and_no_error(self):
        torch.manual_seed(0)
        model = split.Model("S1", **SMALL)
        torch.nn.init.zeros_(model.motion.weight)
        with mock.patch.object(model, "step", lambda a, m, horizon: (a + horizon[:, None, None], m)):
            found = state.two_steps(model, torch.randn((3, PATCHES, 32)), "cpu")
        self.assertFalse(np.isfinite(found["mean"]["m"]))

    def test_still_over_moving_by_hand(self):
        moving, still = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 1.0]]), np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 9.0]])
        found = state.still_over_moving(moving, still, np.arange(3), np.arange(3), n_boot=200)
        self.assertAlmostEqual(found["value"], 2.0 / 5.0)
        self.assertLess(found["low"], found["value"])
        self.assertGreater(found["high"], found["value"])

    def test_the_constant(self):
        x = np.random.default_rng(0).normal(size=(500, 3))
        self.assertLess(state.constant(x), 0.05)
        self.assertAlmostEqual(state.constant(np.concatenate([x, np.full((500, 1), 2.0)], axis=1)), 1.0)

    def test_a_gap_that_gives_no_number_gives_no_span(self):
        report = json.loads(json.dumps(train.without_nan(self.report)))
        nan = json.loads(json.dumps(self.report))
        nan["m"]["vector"]["2"]["share"]["value"] = float("nan")
        self.assertIsNone(state.headline(nan)["vector_share"])
        self.assertIn("vector share not given", state.format_headline(state.headline(nan)))
        self.assertEqual(state.headline(report), self.short)  # and a report read back says the same

    def test_an_arm_without_parts(self):
        class Whole(MadeUp):
            split = property()  # raises AttributeError: it has none

        with mock.patch.object(readings, "_encode", encode):
            report = state.read(Whole(None, None), None, n_scenes=60, n_boot=20)
        self.assertEqual(set(report), {"tokens"})
        self.assertIsNone(state.headline(report))

    def test_the_scenes_read_flicker_and_are_the_gates(self):
        seen = []

        def note(model, kind, scenes, *rest, **more):
            seen.append(scenes)
            return encode(model, kind, scenes, *rest)

        with mock.patch.object(readings, "_encode", note):
            state.read(MadeUp(velocity_of, colour_of), (0.5, 0.0625), n_scenes=60, n_boot=20)
        self.assertEqual(len(seen), 8)
        self.assertTrue(all("flicker" in scenes for scenes in seen))
        self.assertAlmostEqual(float(seen[0]["flicker"].std()), 0.5, delta=0.01)
        self.assertTrue(torch.equal(seen[0]["object_velocity"], seen[4]["object_velocity"]))
        self.assertFalse(torch.equal(seen[0]["object"], seen[4]["object"]))


def few(function, flickers, **fixed):
    """`function` on few scenes, whatever the caller asked for; the flicker it was given is noted."""

    def read(*given, **named):
        asked = inspect.signature(function).bind(*given, **named).arguments
        flickers.append((function.__module__.rsplit(".", 1)[1], asked.get("flicker")))
        return function(*given, **{**named, **fixed})

    return read


class TheCommand(unittest.TestCase):
    FLICKER = ["--flicker", "0.5", "0.0625"]

    def run_arm(self, folder, arm, *more):
        lines, self.read_in = [], []
        size = ["--steps", "4", "--batch", "6", "--dim", "16", "--depth", "1", "--width", "8", "--log-every", "2"]
        with (
            mock.patch.object(readings, "read", few(readings.read, self.read_in, n_scenes=60, n_boot=10)),
            mock.patch.object(state, "read", few(state.read, self.read_in, n_scenes=60, n_boot=10)),
        ):
            given = ["--arm", arm, "--device", "cpu", "--out", folder, *size, *more]
            return train.main(given, log=lines.append), lines

    def test_a_run_of_a_state_in_parts(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines = self.run_arm(folder, "S4", *self.FLICKER)
            written = Path(folder) / "frame-S4-flicker0.5-memory62.5ms-seed0"
            saved = json.loads((written / "report.json").read_text())
            weights = torch.load(written / "model.pt", weights_only=True)
        self.assertEqual(saved["setting"], {**split.ARMS["S4"]})
        self.assertEqual(saved["purpose"], split.PURPOSE["S4"])
        self.assertEqual(set(saved["state"]), {"tokens", "a", "m", "two_steps"})
        self.assertEqual(set(saved["state_headline"]), set(report["state_headline"]))
        self.assertIn("two_steps", saved["loss"][0])
        self.assertIn("moves.enter.weight", weights)
        self.assertEqual(saved["constants"]["motion"], 8)
        self.assertTrue(any("elsewhere" in line and "two_steps" in line for line in lines))
        self.assertTrue(any("motion part" in line for line in lines))
        self.assertEqual({name for name, _ in self.read_in}, {"readings", "state"})
        self.assertTrue(all(tuple(flicker) == (0.5, 0.0625) for _, flicker in self.read_in))

    def test_the_arms_added_after_it_go_all_the_way(self):
        """With every view they show drawn in the flicker, or the first update stops."""
        with tempfile.TemporaryDirectory() as folder:
            report, lines = self.run_arm(folder, "S8", *self.FLICKER)
            written = Path(folder) / "frame-S8-flicker0.5-memory62.5ms-seed0"
            self.assertEqual(report["constants"]["motion"], 2)
            self.assertTrue(any("motion part" in line and "rank" in line for line in lines))
            self.assertTrue((written / "report.json").exists())
            model, saved = train.saved_model(written)
            self.assertEqual((model.motion.out_features, saved["arm"], model.alone), (2, "S8", True))
            short, ranks = saved["state_headline"], [saved["state"][part]["rank"] for part in ("m", "a")]
            self.assertEqual(short["rank_m"], ranks[0])
            self.assertNotEqual(*ranks)

    def test_the_reading_of_the_step_is_given_the_frame_alone(self):
        shown, real = [], world.render

        def note(scenes, times):
            shown.append((scenes, times))
            return real(scenes, times)

        for arm in ("S8", "S1"):
            torch.manual_seed(0)
            model, given = split.Model(arm, **SMALL), []
            with (
                mock.patch.object(state, "two_steps", lambda *a, alone=None: given.append(alone)),
                mock.patch.object(world, "render", note),
            ):
                shown.clear()
                state.read(model, (0.5, 0.0625), "cpu", n_scenes=60, n_boot=5)
            if arm == "S1":
                self.assertEqual((given, [t for _, t in shown if t.shape[1] == 1]), ([None], []))
                continue
            (scenes, times), = [item for item in shown if item[1].shape[1] == 1]
            self.assertEqual(float(times.abs().max()), 0.0)  # the anchor frame
            with torch.no_grad():
                wanted = model.eval().features(real(scenes, times), times)
            self.assertTrue(torch.allclose(given[0], wanted, atol=1e-5))

    def test_a_run_with_a_way_and_a_pace(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines = self.run_arm(folder, "S10", *self.FLICKER)
            model, saved = train.saved_model(Path(folder) / "frame-S10-flicker0.5-memory62.5ms-seed0")
        self.assertEqual((report["constants"]["motion"], model.motion.out_features), (3, 3))
        self.assertEqual(set(saved["state"]), {"tokens", "a", "m", "way_and_speed", "two_steps"})
        read = saved["state"]["way_and_speed"]["present"].values()
        spans = saved["state_headline"]["speed_sensitivity"]
        self.assertEqual(spans, [pick(r["sensitivity"]["value"] for r in read) for pick in (min, max)])
        shares = saved["state_headline"]["speed_share"]
        self.assertEqual(shares, [pick(r["share"]["value"] for r in read) for pick in (min, max)])
        self.assertTrue(any("motion part" in line and "its speed: sensitivity" in line for line in lines))

    def test_the_motion_read_is_the_velocity(self):
        torch.manual_seed(0)
        model, given = split.Model("S10", **SMALL), []
        real = state.read_part

        def note(x, other, found, n_boot):
            given.append((x[4], found["tokens"][4][found["moving"]]))
            return real(x, other, found, n_boot)

        with mock.patch.object(state, "read_part", note):
            state.read(model, (0.5, 0.0625), "cpu", n_scenes=60, n_boot=5)
        tokens, _, m, both, _ = given  # the last: m on the near ones
        with torch.no_grad():
            whole = model.motion(m[1])
            self.assertTrue(np.allclose(m[0], model.velocity(whole).numpy()))
            self.assertTrue(np.allclose(both[0], model.way_and_speed(whole).numpy()))
            length = np.log2(np.linalg.norm(m[0], axis=1))
        self.assertTrue(np.allclose(both[0][:, 2], length, atol=0.05))  # the third is the length of the velocity
        self.assertEqual((m[0].shape[1], both[0].shape[1]), (2, 3))

    def test_rest_is_read_from_the_velocity_and_not_from_the_pace(self):
        """A pace is not trained where nothing moves: large there it is no motion, if the way is 0."""

        class Paced(MadeUp):
            pace = True

            def velocity(self, m):
                return m[..., :2] * 2.0 ** m[..., 2:]

            def way_and_speed(self, m):
                return m

        def motion(tokens):
            v = tokens[..., :2]
            return torch.cat([v, 5.0 * (v.norm(dim=-1, keepdim=True) < 0.05)], dim=-1)

        with mock.patch.object(readings, "_encode", encode):
            report = state.read(Paced(motion, colour_of), None, n_scenes=200, n_boot=10)
        self.assertSpan(state.headline(report)["still"], 0.0, 0.4)  # 2^5 times a noise of 0.001, and not 5

    def assertSpan(self, span, low, high):
        self.assertGreaterEqual(span[0], low)
        self.assertLessEqual(span[1], high)

    def test_a_saved_run_can_be_read_again(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _ = self.run_arm(folder, "S8", *self.FLICKER)
            written, lines = Path(folder) / "frame-S8-flicker0.5-memory62.5ms-seed0", []
            before = (written / "report.json").read_text()
            broken = Path(folder) / "frame-S8-broken"
            broken.mkdir()
            (broken / "model.pt").write_bytes(b"")
            with mock.patch.object(state, "read", few(state.read, [], n_scenes=60, n_boot=10)):
                given = ["--runs", folder, "--device", "cpu"]
                self.assertEqual(state.main([*given, "--arm", "S8"], log=lines.append), 1)
                other = []
                self.assertEqual(state.main([*given, "--arm", "S1"], log=other.append), 1)
                self.assertFalse(any("frame-S8-flicker" in line for line in other))
            again = json.loads((written / "state_again.json").read_text())
            self.assertEqual((written / "report.json").read_text(), before)
        self.assertEqual(again["state_headline"], json.loads(json.dumps(train.without_nan(report["state_headline"]))))
        self.assertTrue(any("frame-S8-broken: FAILED" in line for line in lines))
        self.assertEqual(sum("moves of a patch at most" in line for line in lines), 1)

    def test_the_others_train_and_are_saved(self):
        size = ["--steps", "1", "--batch", "4", "--dim", "16", "--depth", "1", "--width", "8", "--device", "cpu"]
        unread = [
            mock.patch.object(readings, "read", return_value={}),
            mock.patch.object(readings, "headline", return_value={}),
            mock.patch.object(state, "read", return_value={}),
            mock.patch.object(state, "headline", return_value=None),
            mock.patch.object(state, "format_headline", return_value=""),
            mock.patch.object(train, "format_headline", return_value=""),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for patch in unread:
                patch.start()
                self.addCleanup(patch.stop)
            for arm in ("S6", "S7", "S9", "S11", "S12", "S13", "A12"):
                train.main(["--arm", arm, "--out", folder, *size, *self.FLICKER], log=lambda line: None)
                model, _ = train.saved_model(Path(folder) / f"frame-{arm}-flicker0.5-memory62.5ms-seed0")
                if arm in split.ARMS:
                    self.assertEqual(model.motion.out_features, {"S6": 8, "S7": 2, "S9": 8}.get(arm, 3))

    def test_a_reading_that_fails_does_not_lose_the_model(self):
        """The state is read after the last update and not before."""
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(state, "collect", side_effect=RuntimeError("no reading")):
                with self.assertRaisesRegex(RuntimeError, "no reading"):
                    self.run_arm(folder, "S1", *self.FLICKER)
            written = Path(folder) / "frame-S1-flicker0.5-memory62.5ms-seed0"
            self.assertTrue((written / "model.pt").exists())
            self.assertFalse((written / "report.json").exists())  # which is what says that a run is done

    def test_an_older_arm_in_the_world_that_flickers(self):
        drawn = []
        real = world.draw_flicker

        def note(scenes, times, strength, memory, g):
            drawn.append((len(times), times.shape[1], strength, memory))
            return real(scenes, times, strength, memory, g)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(world, "draw_flicker", note):
            report, _ = self.run_arm(folder, "A8", *self.FLICKER)
            self.assertTrue((Path(folder) / "frame-A8-flicker0.5-memory62.5ms-seed0" / "report.json").exists())
        # every update, at the five times its frames are drawn at
        self.assertEqual(drawn.count((6, 5, 0.5, 0.0625)), 4)
        self.assertGreater(len(drawn), 4)  # and where it is read
        self.assertTrue(all(entry[2:] == (0.5, 0.0625) for entry in drawn))
        self.assertEqual(set(report["state"]), {"tokens"})
        self.assertIsNone(report["state_headline"])

    def test_without_a_flicker_an_older_arm_is_as_it_was(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(world, "draw_flicker", side_effect=AssertionError):
                report, _ = self.run_arm(folder, "A1")
            self.assertTrue((Path(folder) / "frame-A1-seed0" / "report.json").exists())
        self.assertNotIn("state", report)

    def test_tokens_of_two_frames_are_refused(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.run_arm(folder, "S1", "--kind", "pair")

    def test_the_times_an_older_arm_shows(self):
        gap, later = torch.tensor([0.1, 0.2]), torch.tensor([0.5, 0.9])
        frame, pair = (arms.times_shown(kind, gap, later) for kind in ("frame", "pair"))
        self.assertTrue(torch.allclose(frame[1], torch.tensor([-0.2, 0.0, -0.125, 0.0, 0.9])))
        self.assertTrue(torch.allclose(pair[1], torch.tensor([0.0, 0.2, 0.0, 0.125, 0.9, 0.9])))

    def test_it_learns(self):
        """A few updates on scenes of one draw lower the loss of every arm's own terms."""
        scenes, drawn = world.draw_scenes(8, generator(1)), split.draw(8, generator(2))
        model = model_of("S4")
        optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3)
        seen = []
        for _ in range(25):
            total, parts = split.step_loss(model, scenes, drawn, 1, 0, "cpu", 0)
            optimiser.zero_grad()
            total.backward()
            optimiser.step()
            seen.append(parts)
        self.assertLess(seen[-1]["total"], 0.8 * seen[0]["total"])
        for key in ("rest", "step_a", "step_m", "difference"):
            self.assertLess(seen[-1][key], seen[0][key], key)


GATE = {"pairs": {name: {"ratio": 0.9} for name in gate.LEVJEPA}}
SHORT = {"share": [0.98, 1.28], "sensitivity": [0.76, 0.9], "clock_share": [None, None], "readable": True}


class TheSet(unittest.TestCase):
    WORLD = several.SETS["split"]["world"]

    def test_what_is_run(self):
        runs = several.SETS["split"]["runs"]
        self.assertEqual(len(runs), 18)
        self.assertEqual({arm for _, arm, _, started in runs if started}, {"A1", "A8", *FIRST})
        self.assertEqual({arm for _, arm, _, started in runs if not started}, {"A8", "S1"})
        self.assertEqual({(kind, seed) for kind, _, seed, _ in runs}, {("frame", 0), ("frame", 1)})
        hold, memory = self.WORLD["hold"], self.WORLD["flicker"][1]
        self.assertIn((hold, memory), gate.GRID)
        self.assertEqual((self.WORLD["flicker"][0], self.WORLD["steps"]), (gate.STRENGTH, gate.STEPS))

    def test_what_the_sets_after_it_run(self):
        repair, reference, keeps = (several.SETS[name] for name in ("repair", "reference", "keeps"))
        self.assertEqual(several.SETS["pace"]["runs"], [("frame", "S10", 0, True), ("frame", "S10", 1, True)])
        self.assertEqual({**several.SETS["pace"], "runs": None}, {**repair, "runs": None})
        self.assertEqual(repair["runs"], [("frame", "S8", 0, True), ("frame", "S8", 1, True)])
        self.assertEqual(repair["starts"], several.SETS["split"]["starts"])
        self.assertEqual(reference["runs"], [("frame", "S3", 0, False), ("frame", "S3", 1, False)])
        self.assertEqual((reference["starts"], keeps["starts"]), ([], []))
        both = [(arm, seed) for arm in ("S6", "S9", "A12") for seed in (0, 1)]
        self.assertEqual(keeps["runs"], [("frame", *item, False) for item in both])
        for chosen in (repair, reference, keeps):
            self.assertEqual(chosen["world"], self.WORLD)
            self.assertFalse(set(chosen["runs"]) & set(several.SETS["split"]["runs"]))  # nothing is run twice

    def test_the_repair_from_the_starts_made_before_and_the_rest_from_none(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_set(folder, "--starts", f"{folder}/starts")  # makes the starts, and the split set
            lines, seen = [], []
            go = self.go(f"{folder}/starts", seen=seen)
            for which in ("repair", "reference", "keeps"):
                given = ["--set", which, "--out", f"{folder}/runs", "--at-once", "1", "--starts", f"{folder}/starts"]
                self.assertEqual(several.main(given, go=go, log=lines.append), 0)
            self.assertEqual(len(seen), 10)
            self.assertEqual(sum("--start" in command for command in seen), 2)
            self.assertTrue(all("--flicker" in command for command in seen))
            for name in ("random/frame-A12-flicker0.5-memory62.5ms-seed1", "frame-S8-flicker0.5-memory62.5ms-seed0"):
                self.assertTrue((Path(folder) / "runs" / name / "report.json").exists(), name)

    def test_the_folders_are_those_the_modules_write(self):
        flicker = self.WORLD["flicker"]
        self.assertEqual(
            several.start_folder("x", "frame", 1, self.WORLD).name, gate.folder_name("frame", 1, flicker, 2.0)
        )
        self.assertEqual(
            several.run_folder("x", "frame", "S1", 1, False, self.WORLD),
            Path("x/random") / train.folder_name("frame", "S1", 1, flicker),
        )
        self.assertEqual(several.run_folder("x", "frame", "A1", 0, True).name, train.folder_name("frame", "A1", 0))

    def go(self, starts, gates=None, seen=None):
        """Stands in for a run: writes the report the command would."""

        def go(command, log_path):
            seen.append(command)
            parser_of = {"app.rate_views.start": start, "app.rate_views.train": train}[command[2]]
            with mock.patch.object(parser_of, "train", side_effect=InterruptedError) as called:
                with self.assertRaises(InterruptedError):  # the command is one the module takes
                    parser_of.main(command[3:], log=lambda line: None)
            args = called.call_args.args[0]
            if parser_of is start:
                folder = Path(args.out) / gate.folder_name(args.kind, args.seed, args.flicker, args.hold)
                report = {"headline": SHORT, "gate": (gates or {}).get(args.seed, GATE), "arguments": vars(args)}
            else:
                if args.start:
                    self.assertEqual(Path(args.start).parent.parent, Path(starts))
                folder = Path(args.out) / train.folder_name(args.kind, args.arm, args.seed, args.flicker)
                report = {"headline": SHORT, "state_headline": None}
                if args.arm in split.ARMS:
                    report["state_headline"] = WhatTheStateHolds.short_of_a_velocity()
            number = {"value": 0.8}
            report["reading"] = {"readout": {"6": {"sensitivity": number, "share": number}}}
            folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps(train.without_nan(report)))
            return 0

        return go

    def run_set(self, folder, *more, **how):
        lines, seen = [], []
        given = ["--set", "split", "--out", f"{folder}/runs", "--at-once", "1", *more]
        starts = f"{folder}/starts" if more else f"{folder}/runs"
        return several.main(given, go=self.go(starts, seen=seen, **how), log=lines.append), lines, seen

    def test_the_whole_set_from_starts_made_before(self):
        with tempfile.TemporaryDirectory() as folder:
            failed, lines, seen = self.run_set(folder, "--starts", f"{folder}/starts")
            again, _, none = self.run_set(folder, "--starts", f"{folder}/starts")
        self.assertEqual((failed, len(seen)), (0, 20))
        self.assertEqual((again, none), (0, []))  # what is there is not run again
        for command in seen:
            at = command.index("--flicker")
            self.assertEqual(command[at + 1 : at + 3], ["0.5", "0.0625"])
        self.assertEqual(sum("--start" in command for command in seen), 14)
        text = "\n".join(lines)
        self.assertEqual(text.count("motion part: vector share"), 12)
        self.assertEqual(text.count("a state in one part"), 6)
        self.assertIn("meets its line (gate W, share 0.7 to 1.3 and sensitivity 0.5 or more): True", text)

    def test_a_start_that_misses_the_gate_is_not_begun_from(self):
        low = {"pairs": {**GATE["pairs"], "1-6": {"ratio": 0.79}}}
        with tempfile.TemporaryDirectory() as folder:
            _, lines, seen = self.run_set(folder, gates={1: low})
        begun = [command for command in seen if "--start" in command]
        self.assertEqual({command[command.index("--seed") + 1] for command in begun}, {"0"})
        self.assertEqual(sum("not run, its start is missing or missed its line" in line for line in lines), 7)

    def test_starts_elsewhere_are_for_this_set_only(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            several.main(["--set", "difference", "--out", folder, "--starts", folder], go=None, log=print)


def _short_of_a_velocity():
    if not hasattr(WhatTheStateHolds, "short"):
        WhatTheStateHolds.setUpClass()
    return WhatTheStateHolds.short


WhatTheStateHolds.short_of_a_velocity = staticmethod(_short_of_a_velocity)


if __name__ == "__main__":
    unittest.main()
