# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The arms added on 2026-12-23: S7, S8 and S10 of app/rate_views/split.py (the
split repaired, and with a way and a pace), and three that ask which part of its loss keeps motion, S6 and
S9 there and A12 of arms.py."""

import unittest
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms, split, terms, whichway, world

SMALL = dict(dim=32, depth=1, heads=2, width=8)
PATCHES, N, FLICKER = 64, 4, (0.5, 0.0625)


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def model_of(arm, seed=0):
    torch.manual_seed(seed)
    model = split.Model(arm, **SMALL)
    for fade in (model.fades, model.difference_fades):
        torch.nn.init.normal_(fade.matrix[-1].weight, std=0.05)
    return model


def no_regulariser(tokens, seed, within_frame=True, parts=False, **more):
    nothing = {"across": torch.zeros(()), "within": torch.zeros(())}
    return (tokens.new_zeros(()), nothing) if parts else tokens.new_zeros(())


class Table:
    """A model whose state is given: `look` and `motion` for the views of two
    frames, in order, and `alone` for the frames shown by themselves."""

    def __init__(self, arm, look, motion, alone=None):
        self.real, self.arm, self.alone = model_of(arm), arm, alone
        self.pairs, self.encoder, self.shown, self.begun = (look, motion), self.real.encoder, [], []
        self.difference_encoder = self.real.difference_encoder

    def features(self, clips, told):
        self.shown.append((clips, told))
        return torch.zeros(len(clips))

    def split(self, tokens):
        return self.pairs

    def look(self, tokens):
        return self.alone[-len(tokens) :]  # S9 shows the later frame only

    def step(self, *state):
        self.begun.append(state)
        return self.real.step(*state)

    def difference(self, *state):
        self.begun.append(state)
        return self.real.difference(*state)


class Made(unittest.TestCase):
    def setUp(self):
        self.drawn = split.draw(N, generator(5))
        scenes = world.draw_scenes(N, generator(6))
        self.scenes = world.draw_flicker(scenes, split.times_shown(self.drawn, back=True), *FLICKER, generator(7))
        g = generator(8)
        self.look = torch.randn((5 * N, PATCHES, 8), generator=g)
        self.motion = 0.7 * torch.randn((5 * N, PATCHES, 8), generator=g) + 0.2
        self.alone = torch.randn((2 * N, PATCHES, 8), generator=g)

    def table(self, arm, motion=None):
        setting = split.ARMS[arm]
        views = 5 if setting.get("back") else 2 if setting.get("later") else 3
        numbers = setting.get("numbers", 8)
        motion = self.motion if motion is None else motion
        return Table(arm, self.look[: views * N], motion[: views * N, :, :numbers], self.alone)

    def loss(self, model, step=10, ramp=0, regulariser=no_regulariser):
        with mock.patch.object(terms, "token_regulariser", regulariser):
            return split.step_loss(model, self.scenes, self.drawn, step, ramp, "cpu", 3)


class WhatDiffers(unittest.TestCase):
    def test_from_which_arm_and_in_what(self):
        def differs(arm, base):
            return {key: value for key, value in split.ARMS[arm].items() if value != split.ARMS[base].get(key)}

        self.assertEqual(sorted(split.ARMS, key=lambda arm: int(arm[1:])), [f"S{i}" for i in range(1, 11)])
        self.assertEqual(set(split.ARMS), set(split.PURPOSE))
        self.assertEqual(differs("S6", "S3"), {"on_motion": False})
        self.assertEqual(differs("S7", "S3"), {"back": True, "clock": True, "each": True, "numbers": 2})
        self.assertEqual(differs("S9", "S6"), {"later": "frame"})
        self.assertEqual(differs("S8", "S7"), {"alone": True})
        self.assertEqual(differs("S10", "S8"), {"numbers": 3, "pace": True})
        for arm in ("S1", "S2", "S3", "S4", "S5"):  # the arms that have run are as they were
            self.assertEqual(set(split.ARMS[arm]), {"told", "still", "two_steps"})


class TheStep(unittest.TestCase):
    def test_with_two_numbers_of_motion(self):
        g, h = generator(1), torch.tensor([0.1, 0.4, 1.0])
        a, m = torch.randn((3, PATCHES, 8), generator=g), torch.randn((3, PATCHES, 2), generator=g)
        for arm in ("S7", "S8"):
            model = model_of(arm)
            one, other = model.step(a, m, 0 * h)
            self.assertTrue(torch.equal(one, a) and torch.equal(other, m))
            moved = model.step(a, m, h)
            self.assertEqual((moved[0].shape, moved[1].shape), (a.shape, m.shape))
            with mock.patch.object(model.fades, "forward", lambda x, t: 0 * x):
                same = [model.step(a, m, h)[0], model.step(a, 2 * m, h / 2)[0]]
            self.assertTrue(torch.allclose(*same, atol=1e-5))  # the product of motion and time alone


class TheVelocity(unittest.TestCase):
    """What S10 makes of its way and its pace."""

    def test_the_formula(self):
        model = model_of("S10")
        m = torch.tensor([[[3.0, 4.0, 1.0], [3.0, 4.0, -2.0], [0.0, 0.0, 5.0], [1.0, 0.0, 12.0], [1.0, 0.0, -12.0]]])
        wanted = torch.tensor([[[6.0, 8.0], [0.75, 1.0], [0.0, 0.0], [1024.0, 0.0], [1 / 1024, 0.0]]])
        self.assertTrue(torch.allclose(model.velocity(m), wanted))
        for arm in ("S1", "S8"):
            self.assertIs(model_of(arm).velocity(m), m)
        way, speed = model.way_and_speed(m[:, :2]).split([2, 1], dim=2)
        self.assertTrue(torch.equal(way, m[:, :2, :2]))
        self.assertTrue(torch.allclose(speed[0, :, 0], torch.log2(torch.tensor([10.0, 1.25])), atol=1e-4))
        self.assertTrue(bool(torch.isfinite(model.way_and_speed(m)).all()))  # of a way of 0 too

    def test_the_networks_are_told_it_times_the_horizon_and_nothing_else_of_m(self):
        model, g, h = model_of("S10"), generator(1), torch.tensor([0.1, 0.4, 0.5])
        a, m = torch.randn((3, PATCHES, 8), generator=g), torch.randn((3, PATCHES, 3), generator=g)
        twice = m + torch.tensor([0.0, 0.0, 1.0])  # one octave faster
        other = torch.cat([2 * m[..., :2], m[..., 2:] - 1], dim=2)  # the same velocity made otherwise
        silent = lambda x, t: 0 * x  # noqa: E731
        with mock.patch.object(model.fades, "forward", silent), \
             mock.patch.object(model.difference_fades, "forward", silent):  # fmt: skip
            one = model.step(a, m, 2 * h)[0], model.difference(a, m, 2 * h)
            for changed, seconds in ((twice, h), (other, 2 * h)):
                same = model.step(a, changed, seconds)[0], model.difference(a, changed, seconds)
                self.assertTrue(all(torch.allclose(x, y, atol=1e-5) for x, y in zip(one, same)))
        still = model.step(a, m, 0 * h)
        self.assertTrue(torch.equal(still[0], a) and torch.equal(still[1], m))
        after = model.step(a, m, h)[1]
        self.assertEqual(after.shape, m.shape)
        for number in range(3):  # the step can change the way and the pace
            self.assertGreater(float((after - m)[..., number].abs().max()), 1e-3)

    def test_what_the_step_misses_trains_the_way_and_the_pace(self):
        model, g = model_of("S10"), generator(1)
        a, m = torch.randn((3, PATCHES, 8), generator=g), torch.randn((3, PATCHES, 3), generator=g).requires_grad_()
        for guess in (model.step(a, m, torch.ones(3))[0], model.difference(a, m, torch.ones(3))):
            pull = torch.autograd.grad(guess.square().sum(), m, retain_graph=True)[0]
            self.assertGreater(float(pull[..., :2].abs().sum()), 1e-3)
            self.assertGreater(float(pull[..., 2].abs().sum()), 1e-3)


class TheViews(Made):
    def test_the_motion_the_other_way(self):
        gap, zero = self.drawn["gap"], torch.zeros(N)
        for arm in ("S7", "S8", "S10"):
            model = self.table(arm)
            self.loss(model)
            clips, told = model.shown[0]
            self.assertEqual(len(clips), 5 * N)
            here = slice(3 * N, 4 * N)
            self.assertTrue(torch.allclose(told[here], torch.stack([-gap, zero], dim=1)))  # told as the drawn one
            self.assertTrue(torch.equal(told[here], told[:N]))
            seen = world.render(self.scenes, torch.stack([gap, zero], dim=1))
            self.assertTrue(torch.allclose(clips[here], seen, atol=1e-6))
            self.assertTrue(torch.equal(clips[here][:, :, 1], clips[:N, :, 1]))  # one anchor frame
        plain = self.table("S6")
        self.loss(plain)
        self.assertEqual((len(plain.shown), len(plain.shown[0][0])), (1, 3 * N))

    def test_that_view_is_the_twin_of_the_drawn_one(self):
        """What makes m(back) = -m(drawn) true: it is the drawn view of the scene with every velocity turned round."""
        scenes = world.draw_scenes(N, generator(6))
        gap, zero = self.drawn["gap"], torch.zeros(N)
        back = world.render(scenes, torch.stack([gap, zero], dim=1))
        twin = world.render(whichway.turned_round(scenes), torch.stack([-gap, zero], dim=1))
        self.assertLess(float((back - twin).abs().max()), 1e-4)

    def test_the_same_frames_told_another_gap(self):
        gap, zero = self.drawn["gap"], torch.zeros(N)
        for arm in ("S7", "S8"):
            model = self.table(arm)
            self.loss(model)
            clips, told = model.shown[0]
            self.assertTrue(torch.equal(clips[4 * N :], clips[:N]))
            self.assertTrue(torch.allclose(told[4 * N :], torch.stack([-gap.roll(1), zero], dim=1)))
            self.assertGreater(float((told[4 * N :, 0] / told[:N, 0]).log().abs().min()), 1e-3)

    def test_they_are_the_frames_of_a_slower_scene(self):
        """What makes m(clock) = m(drawn) / c true."""
        scenes = world.draw_scenes(N, generator(6))
        gap, zero = self.drawn["gap"], torch.zeros(N)
        other = gap.roll(1)
        names = ("ground_velocity", "object_velocity")
        slower = {**scenes, **{name: scenes[name] / (other / gap)[:, None] for name in names}}
        one = world.render(scenes, torch.stack([-gap, zero], dim=1))
        two = world.render(slower, torch.stack([-other, zero], dim=1))
        self.assertLess(float((one - two).abs().max()), 1e-3)

    def test_a_later_view_of_one_frame(self):
        model = self.table("S9")
        self.loss(model)
        (pairs, _), (clip, told) = model.shown
        self.assertEqual((len(pairs), clip.shape[2]), (2 * N, 1))
        horizon = self.drawn["horizon"][:, None]
        self.assertTrue(torch.allclose(told, horizon))
        self.assertTrue(torch.allclose(clip, world.render(self.scenes, horizon), atol=1e-6))
        whole = self.table("S6")
        self.loss(whole)
        self.assertTrue(torch.equal(whole.shown[0][0][: 2 * N], pairs))

    def test_the_frames_shown_alone(self):
        model = self.table("S8")
        self.loss(model)
        self.assertEqual(len(model.shown), 2)
        clips, told = model.shown[1]
        horizon = self.drawn["horizon"]
        wanted = torch.cat([torch.zeros(N), horizon])[:, None]
        self.assertTrue(torch.allclose(told, wanted))
        seen = torch.cat([world.render(self.scenes, wanted[:N]), world.render(self.scenes, wanted[N:])])
        self.assertTrue(torch.allclose(clips, seen, atol=1e-6))
        self.assertEqual(clips.shape[2], 1)

    def test_the_times_a_flicker_is_drawn_at(self):
        plain, more = split.times_shown(self.drawn), split.times_shown(self.drawn, back=True)
        self.assertEqual((plain.shape[1], more.shape[1]), (5, 6))
        self.assertTrue(torch.equal(more[:, :5], plain))
        self.assertTrue(torch.equal(more[:, 5], self.drawn["gap"]))


class TheTerms(Made):
    def test_every_term_by_hand(self):
        h = self.drawn["horizon"]
        frames = world.render(self.scenes, torch.stack([torch.zeros(N), h], dim=1))
        slower = (self.drawn["gap"].roll(1) / self.drawn["gap"]).double().numpy()[:, None, None]
        for arm in ("S6", "S7", "S8", "S9", "S10"):
            setting, model = split.ARMS[arm], self.table(arm)
            total, parts = self.loss(model)
            a, m = (part.double().numpy().reshape(-1, N, PATCHES, part.shape[2]) for part in model.pairs)
            whole, pace = m, None
            if arm == "S10":
                m, pace = m[..., :2], m[..., 2]
                speed = pace + np.log2(np.square(m).sum(axis=3) + 1e-4) / 2
            alone = self.alone.double().numpy().reshape(2, N, PATCHES, 8)
            now, then = alone if arm in ("S8", "S10") else (a[0], alone[1] if arm == "S9" else a[2])
            size = np.mean([m[view].reshape(-1, m.shape[3]).var(axis=0).mean() for view in (0, 1)])
            if setting.get("each"):
                odd = ((m[0] - m[3]) / 2).reshape(-1, 2)
                raw = np.mean([np.outer(row, row) for row in odd], axis=0)
                C = raw + 1e-4 * np.eye(2)

                def over(x):
                    return np.einsum("npi,ij,npj->np", x, np.linalg.inv(C), x).mean() / 2

                held = (np.trace(raw) - 2 - np.log(np.linalg.det(raw + 1e-6 * np.eye(2)))) / 2
            else:

                def over(x):
                    return np.square(x).mean() / size

                held = (np.sqrt(size) - 1) ** 2
            state = torch.tensor(now).float(), torch.tensor(whole[0]).float()
            stepped = [x.detach().double().numpy() for x in model.real.step(*state, h)]
            changed = model.real.difference_encoder(frames[:, :, 0], frames[:, :, 1])
            wanted = {
                "agree": over(m[0] - m[1]),
                "look": np.square(a[0] - a[1]).mean(),
                "step_a": np.square(stepped[0] - then).mean(),
                "held": held,
                "difference": float((model.real.difference(*state, h) - changed).square().mean()),
            }
            if arm != "S9":
                wanted["step_m"] = over(stepped[1][..., : m.shape[3]] - m[2])
            if arm in ("S8", "S10"):
                wanted["look"] = (np.square(a[0] - now).mean() + np.square(a[1] - now).mean()) / 2
            if setting.get("back"):
                wanted["back"] = over((m[0] + m[3]) / 2)
                wanted["look_back"] = np.square(now - a[3]).mean()
                wanted["clock"] = over((m[4] - m[0] / slower) * np.minimum(slower, 1))
                wanted["look_clock"] = np.square(now - a[4]).mean()
            if arm == "S10":
                wanted["clock"] = over(m[4] - m[0])

                def much(way):
                    return np.minimum(np.einsum("npi,ij,npj->np", way, np.linalg.inv(C), way) / 2, 1)

                def paced(missed, by):
                    return 0.07 * (by * missed**2).sum() / by.sum()

                here = much((m[0] - m[3]) / 2)
                wanted["agree_pace"] = paced(speed[0] - speed[1], here)
                wanted["back_pace"] = paced(speed[0] - speed[3], here)
                wanted["clock_pace"] = paced(speed[4] - speed[0] + np.log2(slower[..., 0]), here)
                said = stepped[1][..., 2] + np.log2(np.square(stepped[1][..., :2]).sum(axis=2) + 1e-4) / 2
                wanted["step_pace"] = paced(said - speed[2], much(m[2]))
            for key, value in wanted.items():
                self.assertAlmostEqual(parts[key], value, delta=2e-4 * max(1, value), msg=f"{arm} {key}")
            counts = ("look", "step_a", "difference") if arm in ("S6", "S9") else wanted
            self.assertAlmostEqual(float(total), sum(wanted[key] for key in counts), delta=2e-3, msg=arm)
            beside = {"spread", "total", "across", "within", "difference_across", "difference_within"}
            if setting.get("each"):
                beside |= {"odd_least", "odd_most"}
                deviations = np.sqrt(np.linalg.eigvalsh(raw))
                self.assertAlmostEqual(parts["odd_least"], deviations[0], places=4)
                self.assertAlmostEqual(parts["odd_most"], deviations[1], places=4)
            self.assertEqual(set(parts) - beside, set(wanted), arm)

    def test_the_new_terms_are_brought_in_slowly(self):
        for arm in ("S8", "S10"):
            for step, weight in ((0, 0.0), (5, 0.25), (20, 1.0)):
                total, parts = self.loss(self.table(arm), step=step, ramp=20)
                slow = ["agree", "look", "back", "look_back", "clock", "look_clock"]
                fast = ["step_a", "step_m", "difference", "held"]
                if arm == "S10":
                    slow, fast = slow + ["agree_pace", "back_pace", "clock_pace"], fast + ["step_pace"]
                wanted = weight * sum(parts[key] for key in slow) + sum(parts[key] for key in fast)
                self.assertAlmostEqual(float(total), wanted, delta=1e-3)

    def test_the_regulariser_is_on_the_state_s_looks(self):
        seen = []

        def note(tokens, seed, within_frame=True, parts=False, **more):
            seen.append(tokens)
            return tokens.new_ones(()), {"across": torch.ones(()), "within": torch.zeros(())}

        of_s9 = [*self.look[: 2 * N].split(N), self.alone[N:]]
        for arm, looks in (("S7", self.look[: 3 * N].split(N)), ("S8", self.alone.split(N)), ("S9", of_s9)):
            seen.clear()
            total, parts = self.loss(self.table(arm), regulariser=note)
            bare, _ = self.loss(self.table(arm))
            self.assertEqual(len(seen), len(looks) + 1)  # and the difference
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(seen, looks)), arm)
            self.assertAlmostEqual(float(total - bare), 2 * arms.REGULARISER_PER_FRAME * N, delta=1e-4)
            self.assertAlmostEqual(parts["across"], 1.0, places=5)


class WhatTheRepairForbids(Made):
    """Each is a way S1 to S5 were seen to fail, or a way round one half of the repair."""

    def views(self, v, power=1.0):
        """What a code of [N, P, k] velocity gives in the five views of S7; it goes as speed ** power."""
        slower = (self.drawn["gap"].roll(1) / self.drawn["gap"])[:, None, None]
        return torch.cat([v, v, v, -v, v / slower**power])

    def velocity(self):
        """A true velocity in the five views of S7: [5 N, P, 2]."""
        v = torch.randn((N, PATCHES, 2), generator=generator(9))
        v = (v - v.mean(dim=(0, 1))) * (torch.rand((N, PATCHES, 1), generator=generator(10)) < 0.7)
        return self.views(v)

    def parts(self, motion):
        return self.loss(self.table("S7", motion))[1]

    def test_a_velocity_pays_nothing(self):
        found = self.parts(self.velocity())
        self.assertLess(found["back"] + found["agree"] + found["clock"], 1e-9)

    def test_a_way_without_its_speed_pays(self):
        """It meets every other term on m: the hole the review of 2026-12-23 found."""
        v = self.velocity()[:N]
        way = v / v.norm(dim=2, keepdim=True).clamp_min(1e-6)
        paid = [self.parts(self.views(way * v.norm(dim=2, keepdim=True) ** p, p)) for p in (0.0, 0.3, 1.0)]
        self.assertTrue(all(found["back"] + found["agree"] < 1e-9 for found in paid))
        costs = [found["clock"] for found in paid]
        self.assertGreater(costs[0], 1.5 * costs[1])
        self.assertGreater(costs[1], 0.02)
        self.assertLess(costs[2], 1e-9)

    def test_a_move_in_the_place_of_a_speed_pays(self):
        """A displacement code: the told gap changes nothing in it, and the clock asks that it does."""
        v = self.velocity()[:N]
        self.assertGreater(self.parts(torch.cat([v, v, v, -v, v]))["clock"], 0.1)

    def test_a_moving_flag_pays_and_with_a_velocity_beside_it_too(self):
        """And it gets no credit for varying, which is what training could rest at."""
        v = self.velocity()
        v = v / v[:N].flatten(0, 1).square().mean(dim=0).sqrt()
        flag = (v.norm(dim=2, keepdim=True) > 0).float()
        found = self.parts(torch.cat([flag, v[..., :1]], dim=2))
        self.assertGreater(found["back"], 10.0)
        self.assertGreater(found["held"], 0.35)
        self.assertLess(self.parts(v)["held"], 0.05)

    def test_a_speed_pays_even_about_its_mean(self):
        v = self.velocity()
        speed = v.norm(dim=2, keepdim=True)
        about = torch.where(speed > 0, speed - speed[speed > 0].mean(), 0 * speed)
        self.assertGreater(self.parts(torch.cat([about, v[..., :1]], dim=2))["back"], 5.0)

    def test_one_direction_twice_or_one_and_nothing_pays(self):
        v = self.velocity()
        v = v / v[:N].flatten(0, 1).square().mean(dim=0).sqrt()
        fine = self.parts(v)["held"]
        self.assertLess(fine, 0.05)
        self.assertGreater(self.parts(v[..., :1].expand(-1, -1, 2))["held"], 0.9)
        self.assertGreater(self.parts(torch.cat([v[..., :1], 0 * v[..., :1]], dim=2))["held"], 0.35)

    def test_a_look_that_says_which_way_pays(self):
        look = self.look.clone()
        look[3 * N : 4 * N] = look[:N]
        self.look = look
        self.assertEqual(self.loss(self.table("S7"))[1]["look_back"], 0.0)
        way = self.velocity()[..., :1]
        self.look = look + torch.cat([way, torch.zeros(5 * N, PATCHES, 7)], dim=2)
        self.assertGreater(self.loss(self.table("S7"))[1]["look_back"], 0.1)

    def test_a_look_that_says_how_fast_pays(self):
        self.look[4 * N :] = self.look[:N]
        self.assertEqual(self.loss(self.table("S7"))[1]["look_clock"], 0.0)
        speed = torch.log2(self.velocity().norm(dim=2, keepdim=True).clamp_min(0.05))
        self.look = self.look + torch.cat([speed, torch.zeros(5 * N, PATCHES, 7)], dim=2)
        self.assertGreater(self.loss(self.table("S7"))[1]["look_clock"], 0.1)

    def test_all_of_m_larger_or_turned_changes_none_of_its_terms(self):
        turn = torch.tensor([[0.6, 0.8], [-0.8, 0.6]])
        motion = 5 * self.motion[..., :2]  # large beside the floor under C
        base = self.parts(motion)
        for other in (motion * 3, motion @ turn, motion * torch.tensor([1.0, 4.0])):
            found = self.parts(other)
            for key in ("agree", "back", "clock"):
                self.assertAlmostEqual(found[key], base[key], delta=5e-3 * base[key], msg=key)

    def test_the_gradient_is_that_of_the_whole_loss(self):
        """With C held fixed in the gradient the two would not agree."""
        way = torch.randn_like(self.motion[..., :2])

        def total_at(by):
            motion = (self.motion[..., :2] + by * way).requires_grad_()
            total = self.loss(self.table("S7", motion))[0]
            total.backward()
            return float(total.detach()), float((motion.grad * way).sum())

        rise = (total_at(0.01)[0] - total_at(-0.01)[0]) / 0.02
        self.assertAlmostEqual(total_at(0.0)[1], rise, delta=0.02 * abs(rise) + 5e-3)

    def test_a_number_that_shrinks_does_not_pay_less(self):
        """With a floor under C of 0.01 it did, and m fell to one number (tokens made by hand, both seeds).
        And what `held` asks grows without bound, past all that the number could save."""
        v = self.velocity()
        v = v / v[:N].flatten(0, 1).square().mean(dim=0).sqrt()
        rough = v + 0.3 * torch.randn_like(v)
        whole, small = (self.parts(rough * torch.tensor([1.0, by])) for by in (1.0, 0.05))
        for key in ("agree", "back", "clock"):
            self.assertGreater(small[key], 0.95 * whole[key], key)
        self.assertGreater(small["held"], whole["held"] + 2.0)
        dying = [self.parts(rough * torch.tensor([1.0, by]))["held"] for by in (0.3, 0.1, 0.03, 0.01)]
        self.assertTrue(all(after > before + 0.9 for before, after in zip(dying, dying[1:])), dying)

    def test_two_numbers_that_are_one_to_the_last_bit_give_no_nan(self):
        v = self.velocity()[..., :1].expand(-1, -1, 2) * 1.7
        motion = v.clone().requires_grad_()
        total, parts = self.loss(self.table("S7", motion))
        total.backward()
        self.assertTrue(all(np.isfinite(number) for number in parts.values()))
        self.assertTrue(bool(motion.grad.isfinite().all()))
        self.assertGreater(parts["held"], 4.0)

    def test_a_motion_part_that_is_the_same_everywhere_breaks_nothing(self):
        for value in (0.0, 0.3):
            motion = torch.full((5 * N, PATCHES, 2), value).requires_grad_()
            total, parts = self.loss(self.table("S7", motion))
            total.backward()
            self.assertTrue(all(np.isfinite(number) for number in parts.values()), value)
            self.assertTrue(bool(motion.grad.isfinite().all()), value)
            self.assertGreater(parts["held"], 0.9)


class WhatThePaceIsAskedFor(Made):
    """S10's logarithm of the speed: what is free, and what pays."""

    def setUp(self):
        super().setUp()
        g = generator(9)
        v = torch.randn((N, PATCHES, 2), generator=g)
        self.on = (torch.rand((N, PATCHES, 1), generator=g) < 0.7).float()
        self.way = v / v.norm(dim=2, keepdim=True)
        self.way = self.way / (self.way * self.on).flatten(0, 1).square().mean(dim=0).sqrt() * self.on
        self.speed = 3.6 * torch.rand((N, PATCHES, 1), generator=g) - 1.8  # octaves
        gap = self.drawn["gap"][:, None, None]
        self.shown = {"drawn": gap, "reference": torch.full_like(gap, arms.REFERENCE_GAP), "other": gap.roll(1)}

    def code(self, pace, clock_way=1.0):
        """pace(log2 distance moved, log2 gap told) -> octaves, in the five views; the way is the true one."""
        log = {key: torch.log2(value) for key, value in self.shown.items()}
        drawn = pace(self.speed + log["drawn"], log["drawn"])
        paces = [
            drawn,
            pace(self.speed + log["reference"], log["reference"]),
            pace(self.speed + log["reference"], log["reference"]),
            drawn,
            pace(self.speed + log["drawn"], log["other"]),
        ]
        ways = [self.way, self.way, self.way, -self.way, clock_way * self.way]
        return torch.cat([torch.cat(pair, dim=2) for pair in zip(ways, paces)])

    def parts(self, motion):
        """The four terms on the speed without their weight."""
        found = self.loss(self.table("S10", motion))[1]
        return {key: value / split.PACE_WEIGHT if key.endswith("_pace") else value for key, value in found.items()}

    ASKED = ("agree", "back", "clock", "agree_pace", "back_pace", "clock_pace")

    def test_the_logarithm_of_the_speed_pays_nothing(self):
        found = self.parts(self.code(lambda moved, told: moved - told + 0.7))  # whatever its zero
        self.assertLess(sum(found[key] for key in self.ASKED), 1e-8)

    def test_the_way_out_that_s8_took_pays(self):
        """To shrink with the gap that is told, and not to see how far it went."""
        found = self.parts(self.code(lambda moved, told: 0 * moved - told))
        self.assertLess(found["clock_pace"], 1e-8)
        self.assertGreater(found["agree_pace"], 0.5)

    def test_a_move_in_the_place_of_a_speed_pays(self):
        found = self.parts(self.code(lambda moved, told: moved))
        self.assertGreater(found["agree_pace"], 0.5)
        self.assertGreater(found["clock_pace"], 0.5)

    def test_half_of_an_octave_for_one_pays_and_so_does_none(self):
        def cost(k):
            return self.parts(self.code(lambda moved, told: k * (moved - told)))["clock_pace"]

        costs = [cost(k) for k in (0, 0.5, 1)]
        self.assertAlmostEqual(costs[1], costs[0] / 4, delta=1e-4)  # a square of what is missed
        self.assertGreater(costs[0], 0.5)
        self.assertLess(costs[2], 1e-8)

    def test_the_pace_makes_up_for_a_way_that_is_short_where_it_is_not_sure(self):
        """Seen with pictures: ways shorter by 0.4 of an octave for each that the speed goes up. What is asked is asked
        of the velocity, so a pace that knows nothing of this pays, and one that makes up for it does not."""
        short = 2.0 ** (-0.4 * (self.speed + 1.8))

        def cost(makes_up):
            motion = self.code(lambda moved, told: moved - told)
            gaps = [self.shown[key] for key in ("drawn", "reference", "reference", "drawn", "drawn")]
            lost = [torch.log2(gap / self.shown["drawn"]) * 0.4 for gap in gaps]  # and with the distance shown
            motion[..., :2] *= torch.cat([short * 2.0**-x for x in lost])
            motion[..., 2:] += makes_up * torch.cat([0.4 * (self.speed + 1.8) + x for x in lost])
            return self.parts(motion)["agree_pace"]

        self.assertGreater(cost(0.0), 0.1)
        self.assertLess(cost(1.0), 1e-4)

    def test_a_pace_that_changes_sign_with_the_motion_pays(self):
        motion = self.code(lambda moved, told: moved - told)
        motion[3 * N : 4 * N, :, 2] *= -1
        self.assertGreater(self.parts(motion)["back_pace"], 0.5)

    def test_a_way_that_follows_the_clock_pays(self):
        found = self.parts(self.code(lambda moved, told: moved - told, clock_way=0.5))
        self.assertGreater(found["clock"], 0.1)

    def test_where_nothing_moves_the_pace_is_not_read(self):
        motion = self.code(lambda moved, told: moved - told)
        wild = motion.clone()
        wild[..., 2:] += 50 * torch.randn_like(wild[..., 2:]) * (1 - self.on).repeat(5, 1, 1)
        for key in ("agree_pace", "back_pace", "clock_pace"):
            self.assertLess(self.parts(wild)[key], 1e-6, key)

    def test_the_way_is_not_trained_to_look_still_where_the_pace_is_hard(self):
        motion = self.code(lambda moved, told: 0 * moved).requires_grad_()
        model = self.table("S10", motion)
        with mock.patch.object(model.real, "step", lambda a, m, h: (a, m.detach())):
            with mock.patch.object(model.real, "difference", lambda a, m, h: 0 * a):
                before = torch.autograd.grad(self.loss(model)[0], motion)[0]
        other = self.code(lambda moved, told: 9 * moved).requires_grad_()  # far worse paces, the same ways
        model = self.table("S10", other)
        with mock.patch.object(model.real, "step", lambda a, m, h: (a, m.detach())):
            with mock.patch.object(model.real, "difference", lambda a, m, h: 0 * a):
                after = torch.autograd.grad(self.loss(model)[0], other)[0]
        self.assertTrue(torch.allclose(before[..., :2], after[..., :2], atol=1e-6))
        self.assertFalse(torch.allclose(before[..., 2], after[..., 2]))

    def test_every_side_of_the_four_terms_is_trained_and_the_way_by_none(self):
        """Each alone, by the pull of its own weight: the total at twice the weight less the total at once."""
        motion = self.code(lambda moved, told: 0.3 * moved + 0.2 * told).requires_grad_()
        lengths = 0.3 + torch.rand((5 * N, PATCHES, 1), generator=generator(3))  # some ways are short: counted in part
        given = torch.cat([motion[..., :2] * lengths, motion[..., 2:]], dim=2)

        def pull(weight):
            model = self.table("S10", given)
            with mock.patch.object(split, "PACE_WEIGHT", weight), \
                 mock.patch.object(model.real, "step", lambda a, m, h: (a, m.detach() + 0.1)):  # fmt: skip
                return torch.autograd.grad(self.loss(model)[0], motion, retain_graph=True)[0]

        of_the_four = pull(2.0) - pull(1.0)
        self.assertLess(float(of_the_four[..., :2].abs().max()), 1e-6)
        for view in range(5):  # drawn, reference, later, back, clock
            self.assertGreater(float(of_the_four[view * N : (view + 1) * N, :, 2].abs().sum()), 1e-3, view)

    def test_the_step_s_own_pace_is_trained_and_not_its_way(self):
        motion = self.code(lambda moved, told: moved - told)
        for number, trained in ((0, False), (1, False), (2, True)):
            by = torch.zeros(3, requires_grad=True)

            def pull(weight):
                model = self.table("S10", motion)
                with mock.patch.object(split, "PACE_WEIGHT", weight), \
                     mock.patch.object(model.real, "step", lambda a, m, h: (a, m + 0.3 + by)):  # fmt: skip
                    return torch.autograd.grad(self.loss(model)[0], by)[0]

            found = float((pull(2.0) - pull(1.0))[number].abs())
            self.assertEqual(found > 1e-4, trained, number)

    def test_nothing_moving_at_all_breaks_nothing(self):
        motion = torch.zeros((5 * N, PATCHES, 3)).requires_grad_()
        total, parts = self.loss(self.table("S10", motion))
        total.backward()
        self.assertTrue(all(np.isfinite(number) for number in parts.values()))
        self.assertTrue(bool(motion.grad.isfinite().all()))


class TheLookOfOneFrame(Made):
    def test_the_step_and_the_difference_begin_from_it(self):
        model = self.table("S8")
        self.loss(model)
        self.assertEqual(len(model.begun), 2)
        for a, m, _ in model.begun:
            self.assertTrue(torch.equal(a, self.alone[:N]))
            self.assertTrue(torch.equal(m, self.motion[:N, :, :2]))
        other = self.table("S7")
        self.loss(other)
        self.assertTrue(all(torch.equal(a, self.look[:N]) for a, _, _ in other.begun))

    def test_it_cannot_say_which_way(self):
        """Whatever the weights: a scene and its twin have one look, and S7 has two."""
        times = torch.tensor([-0.125, 0.0]).expand(N, -1)
        scenes = world.draw_flicker(world.draw_scenes(N, generator(6)), times, *FLICKER, generator(7))
        pair, twin = world.render(scenes, times), world.render(whichway.turned_round(scenes), times)
        for arm, same in (("S8", True), ("S10", True), ("S7", False)):
            model = model_of(arm).eval()
            with torch.no_grad():
                one, other = model.state(pair, times), model.state(twin, times)
            self.assertEqual(torch.equal(one[0], other[0]), same, arm)
            self.assertFalse(torch.allclose(one[1], other[1]), arm)

    def test_the_leak_test_reads_it_as_none_from_the_look(self):
        for name, found in whichway.read(model_of("S8"), FLICKER, "cpu", 12, n_boot=5).items():
            found = found["all"]
            self.assertAlmostEqual(found["crossed"]["value"], -found["follows"]["value"], places=9, msg=name)

    def test_the_leak_test_can_take_both_parts_from_one_token(self):
        model = model_of("S8")
        apart = whichway.read(model, FLICKER, "cpu", 12, n_boot=5)["reversed"]["all"]
        whole = whichway.read(model, FLICKER, "cpu", 12, n_boot=5, one_token=True)["reversed"]["all"]
        self.assertNotAlmostEqual(whole["crossed"]["value"], -whole["follows"]["value"], places=9)
        model.alone = False  # the state is then that of S7, one token for both
        same = whichway.read(model, FLICKER, "cpu", 12, n_boot=5)["reversed"]["all"]
        self.assertEqual(same["follows"], whole["follows"])
        self.assertNotEqual(same["follows"], apart["follows"])

    def test_every_network_is_trained(self):
        for arm in ("S6", "S7", "S8", "S9", "S10"):
            model = model_of(arm)
            total, parts = split.step_loss(model, self.scenes, self.drawn, 10, 0, "cpu", 3)
            total.backward()
            for name, module in model.named_children():
                size = sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                self.assertGreater(size, 0, f"{arm} {name}")
            self.assertTrue(all(np.isfinite(value) for value in parts.values()), arm)


class OneThingOfTheSplit(unittest.TestCase):
    """A12."""

    def go(self, arm, n=6):
        torch.manual_seed(0)
        model = arms.Model("frame", True, dim=32, depth=1, width=16, difference="horizon")
        scenes, seen = world.draw_scenes(n, generator()), {"encoder": [], "difference": [], "predictor": []}
        gap, told, later_at = arms.draw(arm, "frame", n, generator(1))
        for name, module in (
            ("encoder", model.encoder), ("difference", model.difference_encoder), ("predictor", model.predictor)
        ):  # fmt: skip
            module.register_forward_hook(lambda _, given, out, name=name: seen[name].append((given, out)))
        _, parts = arms.step_loss(model, arm, scenes, gap, told, later_at, 5, 0, "cpu", 0)
        return model, scenes, later_at, seen, parts

    def test_the_later_view_of_two_frames(self):
        for arm, frames in (("A12", 2), ("A8", 1)):
            model, scenes, at, seen, parts = self.go(arm)
            (clip, told), tokens = seen["encoder"][2]
            times = torch.stack([at - arms.REFERENCE_GAP, at], dim=1)[:, -frames:]
            self.assertTrue(torch.allclose(told, times))
            self.assertTrue(torch.allclose(clip, world.render(scenes, times)))
            first, second = seen["difference"][0][0]  # of the anchor and the later frame itself in both arms
            self.assertTrue(torch.allclose(first, world.render(scenes, torch.zeros(6, 1))[:, :, 0]))
            self.assertTrue(torch.allclose(second, world.render(scenes, at[:, None])[:, :, 0]))
            target = model.head(tokens[:, -PATCHES:])
            wanted = float((seen["predictor"][0][1] - target).square().mean())
            self.assertAlmostEqual(parts["prediction"], wanted, places=5)

    def test_a_later_view_of_two_frames_needs_a_token_per_frame(self):
        with self.assertRaises(ValueError):
            arms.later_times("pair", torch.ones(2), moment=True)


if __name__ == "__main__":
    unittest.main()
