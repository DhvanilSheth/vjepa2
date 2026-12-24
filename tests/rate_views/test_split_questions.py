# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The arms added on 2026-12-24, S11 to S13 of app/rate_views/split.py (S10 with
one thing changed in each), and app/rate_views/limits.py, which reads where such
a motion part ends."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms, limits, several, split, state, terms, train, whichway, world

SMALL = dict(dim=32, depth=1, heads=2, width=8)
PATCHES, FLICKER = 64, (0.5, 0.0625)


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def model_of(arm, seed=0):
    """Random weights, those too that begin at 0."""
    torch.manual_seed(seed)
    model = split.Model(arm, **SMALL)
    for fade in (model.fades, model.difference_fades):
        torch.nn.init.normal_(fade.matrix[-1].weight, std=0.05)
    for carry in getattr(model, "carries", []):
        torch.nn.init.normal_(carry.weights, std=0.1)
    return model


def a_state(n=3, seed=1):
    g = generator(seed)
    return torch.randn((n, PATCHES, 8), generator=g), torch.randn((n, PATCHES, 3), generator=g)


def no_regulariser(tokens, seed, within_frame=True, parts=False, **more):
    nothing = {"across": torch.zeros(()), "within": torch.zeros(())}
    return (tokens.new_zeros(()), nothing) if parts else tokens.new_zeros(())


class WhatDiffers(unittest.TestCase):
    def test_one_thing_each_from_s10(self):
        def differs(arm):
            return {key: value for key, value in split.ARMS[arm].items() if value != split.ARMS["S10"].get(key)}

        self.assertEqual(differs("S11"), {"carry": True})
        self.assertEqual(differs("S12"), {"clock": False, "formula": True})
        self.assertEqual(differs("S13"), {"back_most": 1 / 16})
        for arm in ("S11", "S12", "S13"):
            self.assertIn(arm, split.PURPOSE)


class Carrying(unittest.TestCase):
    def carry(self, given=5, out=4, seed=0):
        torch.manual_seed(seed)
        carry = split.Carry(given, out, 8, rank=6)
        torch.nn.init.normal_(carry.weights)
        return carry

    def by_hand(self, carry, x, move):
        """The definition, a patch and a cell at a time."""
        out = np.zeros((len(x), 64, carry.out))
        matrices, weights = carry.matrices.detach().double().numpy(), carry.weights.detach().double().numpy()

        def waves(r):
            each = [1.0] + [f(math.pi * k * r / 2) for k in range(1, 5) for f in (math.sin, math.cos)]
            return np.array(each) * math.cos(math.pi * r / 4) ** 2

        for b in range(len(x)):
            for j in range(64):
                q = np.array([j % 8, j // 8]) + np.clip(move[b, j].double().numpy(), -20, 20)
                for across in range(math.floor(q[0]) - 1, math.floor(q[0]) + 3):
                    for down in range(math.floor(q[1]) - 1, math.floor(q[1]) + 3):
                        if 0 <= across < 8 and 0 <= down < 8:
                            w = np.outer(waves(across - q[0]), waves(down - q[1])).reshape(-1) @ weights
                            out[b, 8 * down + across] += np.tensordot(w, matrices, 1) @ x[b, j].double().numpy()
        return out

    def test_it_is_its_definition(self):
        carry, g = self.carry(), generator(1)
        x, move = torch.randn((2, 64, 5), generator=g), 3 * torch.randn((2, 64, 2), generator=g)
        with torch.no_grad():
            self.assertTrue(np.allclose(carry(x, move).numpy(), self.by_hand(carry, x, move), atol=1e-3))

    def test_a_move_by_whole_patches_is_the_same_put_further_on(self):
        carry, x = self.carry(), torch.zeros(1, 64, 5)
        x[0, 8 * 3 + 2] = torch.randn(5, generator=generator(2))  # across 2, down 3
        part = torch.tensor([0.3, -0.4])
        with torch.no_grad():
            here = carry(x, part.expand(1, 64, 2)).view(8, 8, 4)
            there = carry(x, (part + torch.tensor([2.0, 1.0])).expand(1, 64, 2)).view(8, 8, 4)
        self.assertTrue(torch.allclose(there[1:, 2:], here[:-1, :-2], atol=1e-4))
        self.assertEqual(int((here.abs().sum(dim=2) > 0).sum()), 16)
        self.assertTrue(bool((here[1:5, 1:5].abs().sum(dim=2) > 0).all()))  # about where it landed

    def test_it_is_linear_and_begins_at_nothing(self):
        g = generator(3)
        carry, move = self.carry(), 2 * torch.randn((1, 64, 2), generator=g)
        x, y = torch.randn((2, 1, 64, 5), generator=g)
        with torch.no_grad():
            self.assertTrue(torch.allclose(carry(x + 3 * y, move), carry(x, move) + 3 * carry(y, move), atol=1e-4))
            self.assertEqual(float(split.Carry(5, 4, 8)(x, move).abs().max()), 0.0)

    def test_what_leaves_the_picture_is_lost_and_far_is_finite(self):
        carry, x = self.carry(), torch.ones(1, 64, 5)
        with torch.no_grad():
            for far in (15.0, -15.0, 1e9, float("inf")):
                self.assertEqual(float(carry(x, torch.full((1, 64, 2), far)).abs().max()), 0.0)


class TheStepThatCarries(unittest.TestCase):
    H = torch.tensor([0.1, 0.4, 0.5])

    def test_no_time_or_no_motion_moves_nothing(self):
        model, (a, m) = model_of("S11"), a_state()
        self.assertIsNone(model.moves)
        with torch.no_grad():
            same = model.step(a, m, 0 * self.H)
            self.assertTrue(torch.allclose(same[0], a, atol=1e-5) and torch.allclose(same[1], m, atol=1e-5))
            still = m * torch.tensor([0.0, 0.0, 1.0])
            after = model.step(a, still, self.H)
            faded = a + model.fades(a, self.H) - model.fades(a, 0 * self.H)
            self.assertTrue(torch.allclose(after[0], faded, atol=1e-5) and torch.allclose(after[1], still, atol=1e-5))
            self.assertGreater(float((model.step(a, m, self.H)[0] - faded).abs().max()), 1e-2)
            self.assertGreater(float((model.step(a, m, self.H)[1] - m).abs().max()), 1e-2)

    def test_it_is_told_the_velocity_times_the_time_through_w(self):
        model, (a, m) = model_of("S11"), a_state()
        with torch.no_grad():
            faster = m + torch.tensor([0.0, 0.0, 1.0])
            nothing = lambda x, h: 0 * x  # noqa: E731
            with mock.patch.object(model.fades, "forward", nothing):
                one, other = model.step(a, m, 2 * self.H)[0], model.step(a, faster, self.H)[0]
                self.assertTrue(torch.allclose(one, other, atol=1e-4))
                model.where.data = torch.tensor([[0.0, 2.0], [-1.0, 0.0]])
                turned = model.step(a, m, self.H)[0]
                move = (model.velocity(m) * self.H[:, None, None])[..., [1, 0]] * torch.tensor([2.0, -1.0])
                wanted = a + model.carries[0](a, move) - model.carries[0](a, 0 * move)
                self.assertTrue(torch.allclose(turned, wanted, atol=1e-5))

    def test_nothing_in_the_look_says_where_to(self):
        """Given m the step is linear in a, so a way hidden in a cannot be used."""
        model, (a, m), (b, _) = model_of("S11"), a_state(), a_state(seed=2)
        with torch.no_grad():
            at = lambda x: model.step(x, m, self.H)[0]  # noqa: E731
            nothing = at(0 * a)
            both = at(a) - nothing + 3 * (at(b) - nothing)
            self.assertTrue(torch.allclose(at(a + 3 * b) - nothing, both, atol=1e-3))

    def test_what_is_carried_is_trained_through_the_carry(self):
        model, (a, m) = model_of("S11"), a_state()
        a, m = a.requires_grad_(), m.requires_grad_()
        by = torch.randn((3, PATCHES, 8), generator=generator(5))
        with mock.patch.object(model.fades, "forward", lambda x, h: 0 * x.detach()):
            look, motion = model.step(a, m, self.H)
        pull = torch.autograd.grad((look * by).sum(), a, retain_graph=True)[0]
        self.assertGreater(float((pull - by).abs().max()), 1e-2)  # more than what stays where it is
        of_motion = torch.autograd.grad(motion.sum(), [m, model.where], retain_graph=True)
        self.assertGreater(float((of_motion[0] - 1).abs().max()), 1e-2)
        self.assertGreater(float(of_motion[1].abs().max()), 1e-3)  # where m goes trains the velocity too

    def test_what_it_misses_trains_w_the_way_and_the_pace(self):
        model, (a, m) = model_of("S11"), a_state()
        m = m.requires_grad_()
        model.step(a, m, self.H)[0].square().sum().backward()
        self.assertGreater(float(model.where.grad.abs().min()), 1e-4)
        for number in range(3):
            self.assertGreater(float(m.grad[..., number].abs().sum()), 1e-3)


class WhichHandTheWayHas(unittest.TestCase):
    """No term says which numbers of a way are across and down, and W cannot be trained from one hand to the other."""

    def scenes(self, n=40):
        g = generator(1)
        scenes, times = world.draw_scenes(n, g), torch.tensor([[-1 / 8, 0.0]]).expand(n, -1)
        scenes = world.draw_flicker(scenes, times, *FLICKER, g)
        velocity, kind = world.patch_labels(scenes, torch.zeros(n), 8)
        return world.render(scenes, times), velocity, (kind >= 0) & (velocity.norm(dim=2) > 0), kind == 0

    def test_a_shift_is_seen(self):
        g = generator(2)
        picture = torch.randn((2, 3, 96, 96), generator=g)
        for x, y in ((0, 0), (3, -5), (-12, 7)):
            earlier, now = picture[:, :, 16:80, 16:80], picture[:, :, 16 - y : 80 - y, 16 - x : 80 - x]
            seen = split.seen_to_move(earlier, now, 8).view(2, 8, 8, 2)
            inner = seen[:, 2:6, 2:6]  # what came from outside the picture cannot be seen to
            self.assertTrue(bool((inner == torch.tensor([float(x), float(y)])).all()), (x, y))

    def test_most_moves_are_seen_through_the_flicker(self):
        frames, velocity, moves, ground = self.scenes()
        seen = split.seen_to_move(frames[:, :, 0], frames[:, :, 1], 8)
        off = (seen - velocity / 8).norm(dim=2)
        self.assertGreater(float((off[moves] < 1.5).float().mean()), 0.75)
        self.assertGreater(float((off[ground & ~moves] < 1).float().mean()), 0.9)

    def test_w_takes_the_axes_the_hand_and_the_unit_from_it(self):
        frames, velocity, moves, _ = self.scenes()
        seen = split.seen_to_move(frames[:, :, 0], frames[:, :, 1], 8)
        speed = velocity.norm(dim=2, keepdim=True).clamp_min(1e-6)
        way = velocity / speed * moves[..., None]
        for axes in ([[1.0, 0.0], [0.0, 1.0]], [[0.0, 3.0], [2.0, 0.0]], [[-1.0, 0.5], [0.0, 1.0]]):
            axes, model = torch.tensor(axes), split.Model("S11", **SMALL)
            m = torch.cat([way @ axes.T, torch.log2(speed)], dim=2)
            model.set_where(m, seen / 8, moves[..., None].float(), torch.full((len(m),), 1 / 8))
            back = model.where.detach() @ axes * 8  # pixels for pixels, less what is not seen rightly
            self.assertEqual(float(torch.linalg.det(model.where)) > 0, float(torch.linalg.det(axes)) > 0)
            self.assertGreater(float(back.diagonal().min()), 0.5)
            self.assertLess(float(back.diagonal().max()), 1.1)
            self.assertLess(float((back - torch.diag(back.diagonal())).abs().max()), 0.15)

    def test_what_does_not_count_is_not_fitted(self):
        g, model, other = generator(3), split.Model("S11", **SMALL), split.Model("S11", **SMALL)
        m, seen = torch.randn((2, 64, 3), generator=g), torch.randn((2, 64, 2), generator=g)
        much = (torch.rand((2, 64, 1), generator=g) < 0.5).float()
        model.set_where(m, seen, much, torch.ones(2))
        other.set_where(m, seen + 100 * (1 - much), much, torch.ones(2))
        self.assertTrue(torch.allclose(model.where, other.where, atol=1e-5))

    def test_when_it_is_set(self):
        drawn = split.draw(6, generator(5))
        for arm, step, ramp, wanted in (
            ("S11", 0, 20, True), ("S11", 15, 20, True), ("S11", 16, 20, False), ("S11", 20, 20, False),
            ("S11", 0, 0, False), ("S10", 0, 20, False),
        ):  # fmt: skip
            scenes = world.draw_scenes(6, generator(6))
            model, seen = model_of(arm), []
            real = split.seen_to_move

            def note(earlier, now, patch):
                seen.append((earlier, now))
                return real(earlier, now, patch)

            before = model.where.detach().clone() if arm == "S11" else None
            with (
                mock.patch.object(split, "seen_to_move", note),
                mock.patch.object(world, "patch_labels", side_effect=AssertionError("a label")),
                mock.patch.object(terms, "token_regulariser", no_regulariser),
            ):
                split.step_loss(model, scenes, drawn, step, ramp, "cpu", 3)[0].backward()
            self.assertEqual(len(seen), int(wanted), (arm, step))
            if wanted:
                times = torch.tensor([[-1 / 8, 0.0]]).expand(6, -1)
                shown = world.render(scenes, times)
                self.assertTrue(torch.allclose(seen[0][0], shown[:, :, 0], atol=1e-6))
                self.assertTrue(torch.allclose(seen[0][1], shown[:, :, 1], atol=1e-6))
            if arm == "S11":
                self.assertEqual(torch.equal(model.where, before), not wanted)

    def test_what_it_is_set_from(self):
        """The reference view's own motion, over its own gap, and moves in patches."""
        model, drawn, given = model_of("S11"), split.draw(6, generator(5)), []
        scenes = world.draw_scenes(6, generator(6))
        tokens = []
        real = model.features

        def features(clips, told):
            out = real(clips, told)
            tokens.append(out)
            return out

        with (
            mock.patch.object(model, "features", features),
            mock.patch.object(model, "set_where", lambda *what: given.append(what)),
            mock.patch.object(split, "seen_to_move", lambda earlier, now, patch: torch.full((6, 64, 2), 24.0)),
            mock.patch.object(terms, "token_regulariser", no_regulariser),
        ):
            split.step_loss(model, scenes, drawn, 0, 20, "cpu", 3)
        (m, seen, much, gap), = given
        self.assertTrue(torch.allclose(m, model.motion(tokens[0][6:12]), atol=1e-5))  # the second view
        self.assertEqual(set(seen.flatten().tolist()), {3.0})  # 24 pixels are 3 patches
        self.assertEqual(gap.tolist(), [0.125] * 6)
        self.assertEqual((much.shape, float(much.max()) <= 1.0, float(much.min()) >= 0.0), ((6, 64, 1), True, True))

    def test_a_model_saved_and_loaded_keeps_it(self):
        model = split.Model("S11", **SMALL)
        model.where.data = torch.tensor([[0.1, -2.0], [3.0, 0.2]])
        self.assertNotIn("met", model.state_dict())
        other = split.Model("S11", **SMALL)
        other.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(other.where, model.where))


class TimeByAFormula(unittest.TestCase):
    def test_the_encoder_is_told_no_time_and_the_state_takes_it_off(self):
        model, clip = model_of("S12"), torch.randn((3, 3, 2, 64, 64), generator=generator(1))
        self.assertFalse(model.encoder.takes_frame_times)
        gaps = torch.tensor([1 / 48, 1 / 8, 1 / 4])
        told = torch.stack([-gaps, 0 * gaps], dim=1)
        with torch.no_grad():
            one, m = model.of_one_token(clip, told)
            other, longer = model.of_one_token(clip, 3 * told)
            self.assertTrue(torch.equal(one, other) and torch.equal(m[..., :2], longer[..., :2]))
            self.assertTrue(torch.allclose(m[..., 2] - longer[..., 2], torch.tensor(math.log2(3)), atol=1e-5))
            raw = model.motion(model.features(clip, told))
            self.assertTrue(torch.allclose(raw[..., 2] - m[..., 2], torch.log2(gaps)[:, None], atol=1e-5))
        with self.assertRaises(ValueError):
            model.split(torch.zeros(1, 64, 32))
        with torch.no_grad():  # the look of the state, which has one frame, needs no gap
            look, _ = model.state(clip, told)
            self.assertTrue(torch.equal(look, model.look(model.features(clip[:, :, 1:], told[:, 1:]))))

    def test_the_others_are_told_it_and_take_nothing_off(self):
        model, clip = model_of("S10"), torch.randn((2, 3, 2, 64, 64), generator=generator(1))
        told = torch.tensor([[-0.1, 0.0], [-0.2, 0.0]])
        self.assertTrue(model.encoder.takes_frame_times)
        with torch.no_grad():
            tokens = model.features(clip, told)
            self.assertTrue(torch.equal(model.of_one_token(clip, told)[1], model.motion(tokens)))

    def test_the_readings_take_the_gap_off_too(self):
        model, tokens = model_of("S12").eval(), torch.randn((5, 32), generator=generator(1))
        with torch.no_grad():
            for frames in (1, 6):
                m = state.split_at(model, tokens, frames)[1]
                wanted = model.motion(tokens)[:, 2] - math.log2(frames / 24)
                self.assertTrue(torch.allclose(m[:, 2], wanted, atol=1e-5))
            plain = model_of("S10")
            self.assertTrue(torch.equal(state.split_at(plain, tokens, 6)[1], plain.motion(tokens)))

    def test_every_token_the_readings_take_is_told_its_own_gap(self):
        """Moving, still and with another look: each token says the gap it was shown at."""
        model, told = model_of("S12").eval(), []

        def encode(model, kind, scenes, shown, frames, device, batch=200):
            tokens = torch.randn((len(scenes["radius"]), PATCHES, 32), generator=generator(frames))
            tokens[..., 0] = frames
            return tokens

        real = state.split_at

        def note(model, tokens, frames):
            self.assertTrue(bool((tokens[..., 0] == frames).all()), frames)
            told.append((len(tokens), frames))
            return real(model, tokens, frames)

        with mock.patch.object(state.readings, "_encode", encode), mock.patch.object(state, "split_at", note):
            state.read(model, None, "cpu", n_scenes=60, n_boot=3)
        self.assertGreater(len(told), 4 * 6)  # a, m and way_and_speed, each here and with another look, and still ones
        self.assertEqual({frames for _, frames in told}, {1, 2, 4, 6})

    def test_the_state_and_the_leak_test_are_told_the_true_gap(self):
        model, clip = model_of("S12").eval(), torch.randn((2, 3, 2, 64, 64), generator=generator(1))
        told, asked = torch.tensor([[-0.1, 0.0], [-0.2, 0.0]]), []
        with torch.no_grad():
            self.assertTrue(torch.equal(model.state(clip, told)[1], model.of_one_token(clip, told)[1]))
        real = model.of_one_token

        def note(clip, times):
            asked.append(times[0].tolist())
            return real(clip, times)

        with mock.patch.object(model, "of_one_token", note):
            whichway.read(model, None, "cpu", 6, n_boot=2, one_token=True)
        wanted = {(round(-1 / 6, 4), 0.0)} | {(round(h - 1 / 8, 4), round(h, 4)) for h in whichway.HORIZONS}
        self.assertEqual({(round(a, 4), round(b, 4)) for a, b in asked}, wanted)

    def test_the_motion_read_at_each_gap_is_the_state_s(self):
        """What `state.read` hands on, against the clips shown and told by hand."""
        model, seen = model_of("S12").eval(), {}

        def note(x, other, found, n_boot):
            seen[len(seen)] = (x, found)
            return {"vector": {}, "present": {}, "swapped": {}, "colour": 0.0, "rank": 0.0}

        with (
            mock.patch.object(state, "read_part", note),
            mock.patch.object(state, "two_steps", lambda *a, **k: {}),
            mock.patch.object(state, "ceiling", lambda *a: None),
        ):
            state.read(model, None, "cpu", n_scenes=30, n_boot=2)
        m, found = seen[2]
        scenes = world.draw_scenes(30, generator(state.readings.SCENES_SEED))
        scene, place = found["moving"]
        for frames in (1, 4):
            told = torch.tensor([[-frames / 24, 0.0]]).expand(30, -1)
            with torch.no_grad():
                wanted = model.velocity(model.of_one_token(world.render(scenes, told), told)[1])[scene, place]
            self.assertTrue(np.allclose(m[frames], wanted.numpy(), rtol=1e-3, atol=1e-4), frames)


class Made(unittest.TestCase):
    N = 6

    def setUp(self):
        self.drawn = split.draw(self.N, generator(5))
        self.drawn["gap"] = torch.tensor([1 / 40, 1 / 5, 1 / 20, 1 / 6, 1 / 4, 1 / 9])  # two are short
        scenes = world.draw_scenes(self.N, generator(6))
        self.scenes = world.draw_flicker(scenes, split.times_shown(self.drawn, back=True), *FLICKER, generator(7))

    def loss(self, model, step=10, ramp=0):
        with mock.patch.object(terms, "token_regulariser", no_regulariser):
            return split.step_loss(model, self.scenes, self.drawn, step, ramp, "cpu", 3)

    def given(self, model, motion, look=None):
        """`model` with the raw numbers of m given for its views of two frames."""
        if look is None:
            look = torch.randn((len(motion), PATCHES, 8), generator=generator(4))
        shown = []

        def features(clips, told):
            shown.append((clips, told))
            return torch.zeros(len(clips), PATCHES, 32)

        patches = [
            mock.patch.object(model, "features", features),
            mock.patch.object(model.motion, "forward", lambda tokens: motion),
            mock.patch.object(model.look, "forward", lambda tokens: look[: len(tokens)]),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return shown


class TheTermsOfTheFormula(Made):
    def test_the_views_and_the_terms(self):
        model = model_of("S12")
        g = generator(9)
        motion = torch.randn((4 * self.N, PATCHES, 3), generator=g)
        shown = self.given(model, motion)
        total, parts = self.loss(model)
        n, gap = self.N, self.drawn["gap"]
        self.assertEqual([len(clips) for clips, _ in shown], [4 * n, 2 * n])  # no view of another told gap
        self.assertFalse({"clock", "clock_pace", "look_clock"} & set(parts))
        way, raw = motion[..., :2].view(4, n, PATCHES, 2).double(), motion[..., 2].view(4, n, PATCHES).double()
        told = torch.stack([gap, torch.full_like(gap, 1 / 8), torch.full_like(gap, 1 / 8), gap]).double()
        speed = raw - torch.log2(told)[:, :, None] + torch.log2(way.square().sum(dim=3) + 1e-4) / 2
        odd = ((way[0] - way[3]) / 2).reshape(-1, 2)
        inverse = torch.linalg.inv(odd.T @ odd / len(odd) + 1e-4 * torch.eye(2).double())
        square = lambda x: torch.einsum("npi,ij,npj->np", x, inverse, x) / 2  # noqa: E731
        here = square((way[0] - way[3]) / 2).clamp(max=1)
        paced = lambda x: float(0.07 * (here * x.square()).sum() / here.sum())  # noqa: E731
        self.assertAlmostEqual(parts["agree"], float(square(way[0] - way[1]).mean()), delta=1e-3)
        self.assertAlmostEqual(parts["agree_pace"], paced(speed[0] - speed[1]), delta=1e-4)
        self.assertAlmostEqual(parts["back_pace"], paced(speed[0] - speed[3]), delta=1e-4)
        names = ("agree", "look", "back", "look_back", "agree_pace", "back_pace", "step_a", "step_m", "step_pace")
        self.assertAlmostEqual(
            float(total), sum(parts[key] for key in (*names, "difference", "held")), delta=1e-2 * float(total)
        )

    def test_the_later_view_is_told_the_reference_gap(self):
        """Through the one term that sees it: a step that leaves m as it is, against the later view's speed."""
        model, n = model_of("S12"), self.N
        motion = torch.randn((4 * n, PATCHES, 3), generator=generator(9))
        self.given(model, motion)
        with mock.patch.object(model, "step", lambda a, m, h: (a, m)):
            parts = self.loss(model)[1]
        way, raw = motion[..., :2].view(4, n, PATCHES, 2).double(), motion[..., 2].view(4, n, PATCHES).double()
        length = torch.log2(way.square().sum(dim=3) + 1e-4) / 2
        now = raw[0] - torch.log2(self.drawn["gap"]).double()[:, None] + length[0]
        later = raw[2] + 3 + length[2]
        odd = ((way[0] - way[3]) / 2).reshape(-1, 2)
        inverse = torch.linalg.inv(odd.T @ odd / len(odd) + 1e-4 * torch.eye(2).double())
        there = (torch.einsum("npi,ij,npj->np", way[2], inverse, way[2]) / 2).clamp(max=1)
        wanted = 0.07 * (there * (now - later).square()).sum() / there.sum()
        self.assertAlmostEqual(parts["step_pace"], float(wanted), delta=1e-4)

    def test_a_distance_pays_nothing_and_a_speed_pays(self):
        """What is asked of the number read from the token: the distance, which goes up with the gap."""
        n, gap = self.N, self.drawn["gap"][:, None, None]
        v = torch.randn((n, PATCHES, 2), generator=generator(3))
        way, speed = v / v.norm(dim=2, keepdim=True), torch.randn((n, PATCHES, 1), generator=generator(4))
        gaps = [gap, torch.full_like(gap, 1 / 8), torch.full_like(gap, 1 / 8), gap]

        def cost(number):
            motion = torch.cat([torch.cat([s * way, number(speed, g)], 2) for s, g in zip((1, 1, 1, -1), gaps)])
            model = model_of("S12")
            self.given(model, motion)
            return self.loss(model)[1]["agree_pace"]

        self.assertLess(cost(lambda speed, g: speed + torch.log2(g)), 1e-8)
        self.assertGreater(cost(lambda speed, g: speed), 0.02)


class TheShortReversedView(Made):
    def motion(self, seed=9):
        return torch.randn((5 * self.N, PATCHES, 3), generator=generator(seed))

    def parts(self, motion, look=None, arm="S13"):
        model = model_of(arm)
        self.given(model, motion, look)
        return self.loss(model)[1]

    def test_long_gaps_count_for_nothing_in_it(self):
        short = [0, 2]
        motion = self.motion()
        look = torch.randn((5 * self.N, PATCHES, 8), generator=generator(4))
        base = self.parts(motion, look)
        other, seen = motion.clone(), look.clone()
        for scene in set(range(self.N)) - set(short):
            other[3 * self.N + scene] += 5.0
            seen[3 * self.N + scene] += 5.0
        after = self.parts(other, seen)
        for key in base:
            self.assertAlmostEqual(base[key], after[key], delta=1e-4 * max(1, abs(base[key])), msg=key)
        self.assertNotAlmostEqual(self.parts(other, seen, "S10")["back"], self.parts(motion, look, "S10")["back"], 2)
        for scene in short:
            other = motion.clone()
            other[3 * self.N + scene] += 5.0
            self.assertGreater(abs(self.parts(other, look)["back"] - base["back"]), 0.03)

    def test_all_the_rest_is_over_every_scene(self):
        """What is asked across gaps and of the clock stays at the long ones, or the arm would be another."""
        motion, look = self.motion(), torch.randn((5 * self.N, PATCHES, 8), generator=generator(4))
        base = self.parts(motion, look)
        for view, keys in ((1, ("agree", "agree_pace")), (4, ("clock", "clock_pace"))):
            for scene in (1, 4):  # long gaps
                other = motion.clone()
                other[view * self.N + scene] += 3.0
                after = self.parts(other, look)
                for key in keys:
                    self.assertGreater(abs(after[key] - base[key]), 1e-3 * base[key], (view, scene, key))
        for view, key in ((1, "look"), (4, "look_clock")):
            seen = look.clone()
            seen[view * self.N + 1] += 3.0
            self.assertGreater(self.parts(motion, seen)[key], base[key] + 0.1)

    def test_its_terms_by_hand(self):
        motion, n, short = self.motion().double(), self.N, [0, 2]
        parts = self.parts(motion.float())
        way, pace = motion[..., :2].view(5, n, PATCHES, 2), motion[..., 2].view(5, n, PATCHES)
        speed = pace + torch.log2(way.square().sum(dim=3) + 1e-4) / 2
        odd = ((way[0] - way[3]) / 2)[short].reshape(-1, 2)
        inverse = torch.linalg.inv(odd.T @ odd / len(odd) + 1e-4 * torch.eye(2).double())
        square = lambda x: torch.einsum("npi,ij,npj->np", x, inverse, x) / 2  # noqa: E731
        here = square((way[0] + way[1]) / 2).clamp(max=1)
        self.assertAlmostEqual(parts["back"], float(square((way[0] + way[3]) / 2)[short].mean()), delta=1e-3)
        missed = (speed[0] - speed[3])[short]
        wanted = 0.07 * (here[short] * missed.square()).sum() / here[short].sum()
        self.assertAlmostEqual(parts["back_pace"], float(wanted), delta=1e-4)
        wanted = 0.07 * (here * (speed[0] - speed[1]).square()).sum() / here.sum()
        self.assertAlmostEqual(parts["agree_pace"], float(wanted), delta=1e-4)

    def test_there_is_always_one(self):
        self.drawn["gap"] = torch.tensor([1 / 5, 1 / 6, 1 / 4, 1 / 5, 1 / 6.5, 1 / 4])
        scenes = world.draw_scenes(self.N, generator(6))
        self.scenes = world.draw_flicker(scenes, split.times_shown(self.drawn, back=True), *FLICKER, generator(7))
        motion = self.motion()
        base, other = self.parts(motion), motion.clone()
        other[3 * self.N + 4] += 5.0
        self.assertTrue(all(np.isfinite(value) for value in base.values()))
        self.assertGreater(abs(self.parts(other)["back"] - base["back"]), 0.03)


class EveryNetwork(Made):
    def test_is_trained(self):
        for arm in ("S11", "S12", "S13"):
            model = model_of(arm)
            total, parts = self.loss(model)
            total.backward()
            for name, module in model.named_children():
                size = sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                self.assertGreater(size, 0, f"{arm} {name}")
            self.assertTrue(all(np.isfinite(value) for value in parts.values()), arm)
            found = whichway.read(model, FLICKER, "cpu", 12, n_boot=3)["reversed"]["all"]
            self.assertAlmostEqual(found["crossed"]["value"], -found["follows"]["value"], places=5, msg=arm)

    def test_the_difference_term_trains_the_motion(self):
        for arm in ("S11", "S12", "S13"):
            model, (a, m) = model_of(arm), a_state()
            m = m.requires_grad_()
            model.difference(a, m, torch.ones(3)).square().sum().backward()
            for number in range(3):
                self.assertGreater(float(m.grad[..., number].abs().sum()), 1e-3, arm)


class Known:
    """A motion part that is told the truth: `way` and `speed` of the velocity and the gap told."""

    pace, training = True, False

    def __init__(self, speed=lambda s, gap: s, way=lambda v, pixels: v):
        self.asked, self.way, self.speed, self.calls = [], way, speed, 0

    def eval(self):
        return self

    def train(self, mode):
        return self

    def of_one_token(self, clip, told):
        velocity, first = self.scenes
        n = len(clip)
        velocity = velocity[self.at : self.at + n]
        self.at += n
        if not torch.equal(clip[:, :, 0], first[self.at - n : self.at]):  # the frame after: turned round
            velocity = -velocity
        gap = float(told[0, 1] - told[0, 0])
        size = velocity.norm(dim=2, keepdim=True).clamp_min(1e-6)
        turn = torch.tensor([[0.0, -2.0], [2.0, 0.0]])
        way = self.way(velocity / size, size * gap) @ turn
        return None, torch.cat([way, self.speed(torch.log2(size), gap) + 5], dim=2)

    def way_and_speed(self, m):
        return m


def read_known(model, n_scenes=40):
    real = limits.motion

    def motion(model, frames, gap, device):
        model.at = 0
        return real(model, frames, gap, device)

    drawn = limits.shown

    def shown(*given):
        frames, velocity, moves = drawn(*given)
        model.scenes = velocity, frames[:, :, 0]
        return frames, velocity, moves

    with mock.patch.object(limits, "motion", motion), mock.patch.object(limits, "shown", shown):
        return limits.read(model, FLICKER, "cpu", n_scenes)


class WhereItEnds(unittest.TestCase):
    def test_a_true_velocity_ends_nowhere_whatever_its_axes_and_its_zero(self):
        report = read_known(Known())
        every = [*report["by the move"].values(), *report["outside"].values(), report["inside"]]
        self.assertEqual((len(report["by the move"]), len(report["outside"])), (5, 4))
        for found in every:
            self.assertAlmostEqual(found["way"], 1.0, places=3)
            self.assertLess(found["off"], 1e-3)
        self.assertTrue(all(found["even"] < 1e-3 for found in report["by the move"].values()))

    def test_a_way_lost_past_a_patch_is_seen_there(self):
        lost = lambda way, pixels: torch.where(pixels > 8, way.flip(-1) * 0 + 1, way)  # noqa: E731
        found = read_known(Known(way=lost))["by the move"]
        for name in ("0 to 4 px", "4 to 8 px"):
            self.assertGreater(found[name]["way"], 0.999)
            self.assertLess(found[name]["even"], 1e-3)
        for name in ("8 to 12 px", "16 to 25 px"):
            self.assertLess(found[name]["way"], 0.6)
            self.assertGreater(found[name]["even"], 10)

    def test_a_clock_learned_over_the_range_and_no_further_is_seen_outside_it(self):
        """As S10's: a gap it was never told is taken for the nearest it was."""
        held = lambda s, gap: s + math.log2(gap) - math.log2(min(max(gap, 1 / 48), 1 / 4))  # noqa: E731
        report = read_known(Known(speed=held))
        self.assertLess(report["inside"]["off"], 1e-3)
        wide, short, slow, fast = report["outside"].values()
        self.assertAlmostEqual(wide["bias"], math.log2(4 / 3), places=3)
        self.assertAlmostEqual(short["bias"], math.log2(48 / 64), places=3)
        self.assertLess(max(slow["off"], fast["off"]), 1e-3)

    def test_the_axes_and_their_hand(self):
        report = read_known(Known())
        self.assertTrue(np.allclose(report["axes"]["matrix"], [[0.0, 0.5], [-0.5, 0.0]], atol=1e-3))
        self.assertAlmostEqual(report["axes"]["determinant"], 0.25, places=3)
        self.assertIn("as the picture's", limits.format_read(report))
        mirrored = read_known(Known(way=lambda way, pixels: way * torch.tensor([1.0, -1.0])))
        self.assertAlmostEqual(mirrored["axes"]["determinant"], -0.25, places=3)
        self.assertGreater(mirrored["inside"]["way"], 0.999)  # a mirrored way is as good a way
        self.assertIn("mirrored", limits.format_read(mirrored))

    def test_the_scenes_flicker_and_are_labelled_at_the_anchor(self):
        asked, real = [], world.patch_labels

        def note(scenes, time, patch):
            asked.append((time, patch, "flicker" in scenes))
            return real(scenes, time, patch)

        with mock.patch.object(world, "patch_labels", note):
            frames, velocity, moves = limits.shown(1 / 6, world.SPEEDS, FLICKER, 5, generator(1))
            limits.shown(1 / 6, world.SPEEDS, None, 5, generator(1))
        asked = [(float(time.abs().max()), patch, on) for time, patch, on in asked]
        self.assertEqual(asked, [(0.0, 8, True), (0.0, 8, False)])
        self.assertEqual((frames.shape, velocity.shape), ((5, 3, 3, 64, 64), (5, PATCHES, 2)))
        self.assertTrue(bool((velocity[moves].norm(dim=1) > 0).all()))

    def test_what_is_outside_is_outside_and_within_a_patch(self):
        for gap, (low, high) in limits.OUTSIDE.values():
            self.assertLessEqual(gap * high, limits.PATCH + 1e-6)
            new_gap = not arms.GAPS[0] <= gap <= arms.GAPS[1]
            new_speed = high <= world.SPEEDS[0] or low >= world.SPEEDS[1]
            self.assertEqual(new_gap + new_speed, 1)

    def test_saved_runs_are_read_and_those_without_a_pace_passed_by(self):
        size = ["--steps", "1", "--batch", "4", "--dim", "16", "--depth", "1", "--width", "8", "--device", "cpu"]
        unread = [
            mock.patch.object(train.readings, "read", return_value={}),
            mock.patch.object(train.readings, "headline", return_value={}),
            mock.patch.object(train.state, "read", return_value={}),
            mock.patch.object(train.state, "headline", return_value=None),
            mock.patch.object(train.state, "format_headline", return_value=""),
            mock.patch.object(train, "format_headline", return_value=""),
        ]
        for patch in unread:
            patch.start()
            self.addCleanup(patch.stop)
        with tempfile.TemporaryDirectory() as folder:
            for arm in ("S12", "S8"):
                train.main(["--arm", arm, "--out", folder, "--flicker", "0.5", "0.0625", *size], log=lambda line: None)
            broken = Path(folder) / "frame-broken"
            broken.mkdir()
            (broken / "model.pt").write_bytes(b"")
            lines, real, asked = [], limits.read, []

            def few(model, flicker, device):
                asked.append(flicker)
                return real(model, flicker, device, n_scenes=6)

            with mock.patch.object(limits, "read", few):
                failed = limits.main(["--runs", folder, "--device", "cpu"], log=lines.append)
            self.assertEqual((failed, len(lines), asked), (1, 3, [[0.5, 0.0625]]))
            written = json.loads((Path(folder) / "frame-S12-flicker0.5-memory62.5ms-seed0/limits.json").read_text())
            self.assertEqual(set(written), {"by the move", "outside", "inside", "axes"})
            self.assertFalse((Path(folder) / "frame-S8-flicker0.5-memory62.5ms-seed0/limits.json").exists())


class TheSet(unittest.TestCase):
    def test_what_is_run(self):
        chosen = several.SETS["questions"]
        runs = [("frame", arm, seed, True) for arm in ("S11", "S12", "S13") for seed in (0, 1)]
        self.assertEqual(chosen["runs"], runs + [("frame", "S10", 0, False), ("frame", "S10", 1, False)])
        for key in ("starts", "world"):
            self.assertEqual(chosen[key], several.SETS["split"][key])

    def test_some_of_a_set(self):
        seen = []

        def go(command, log):
            seen.append(command[command.index("--arm") + 1] if "--arm" in command else "start")
            return 1

        with tempfile.TemporaryDirectory() as folder:
            given = ["--set", "questions", "--out", folder, "--at-once", "1"]
            several.main([*given, "--arm", "S10"], go=go, log=lambda line: None)
            self.assertEqual(seen, ["start", "start", "S10", "S10"])
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                several.main([*given, "--arm", "S8"], go=go, log=lambda line: None)


if __name__ == "__main__":
    unittest.main()
