# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage A of V3_STRING/TEACHER_FREE_DESIGN.md (app/rate_views): the rendered
world, the three terms, the small encoders, the arms and the reading, each
on cases whose answer is known."""

import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms, readings, start, terms, toy, train, world
from evals.input_format_study import pointtrack


def generator(seed=0):
    return torch.Generator(device="cpu").manual_seed(seed)


def scenes_of(n, seed=0, **changes):
    scenes = world.draw_scenes(n, generator(seed))
    scenes.update(changes)
    return scenes


class World(unittest.TestCase):
    def test_a_whole_pixel_move_is_a_roll_and_moves_add(self):
        spectrum = torch.fft.rfft2(world.textures(3, generator()))
        picture = torch.fft.irfft2(spectrum, s=(world.CANVAS, world.CANVAS))
        by = torch.tensor([[5.0, -3.0]] * 3)
        rolled = torch.roll(picture, shifts=(-3, 5), dims=(2, 3))  # content 5 to the right, 3 up
        self.assertLess((world.moved(spectrum, by) - rolled).abs().max().item(), 1e-4)
        first, second = torch.tensor([[0.3, 1.7]] * 3), torch.tensor([[2.45, -0.9]] * 3)
        twice = world.moved(torch.fft.rfft2(world.moved(spectrum, first)), second)
        self.assertLess((twice - world.moved(spectrum, first + second)).abs().max().item(), 1e-4)

    def test_a_texture_has_nothing_finer_than_the_cutoff_and_unit_spread_before_its_colour(self):
        spectrum = torch.fft.rfft2(world.textures(4, generator()))
        fy = torch.fft.fftfreq(world.CANVAS)[:, None]
        fx = torch.fft.rfftfreq(world.CANVAS)[None, :]
        radius = torch.sqrt(fx**2 + fy**2)
        outside = (radius > world.CUTOFF) | ((radius < world.COARSEST) & (radius > 0))
        self.assertLess(spectrum[..., outside].abs().max().item(), 1e-2)
        self.assertGreater(spectrum[..., ~outside & (radius > 0)].abs().min().item(), 1e-2)
        # what a move cannot change is the colour alone: the mean of a texture
        self.assertGreater(spectrum[..., 0, 0].abs().max().item(), 1.0)

    def test_frames_depend_on_velocity_times_time_only(self):
        scenes = scenes_of(6)
        times = torch.tensor([[0.0, 0.05, -0.2]] * 6)
        twice = {key: 2 * scenes[key] for key in ("ground_velocity", "object_velocity")}
        fast = dict(scenes, **twice)
        self.assertLess((world.render(scenes, times) - world.render(fast, times / 2)).abs().max().item(), 1e-4)
        # and they do move: the frame at another time is another picture
        clip = world.render(scenes, times)
        self.assertGreater((clip[:, :, 0] - clip[:, :, 2]).abs().mean().item(), 0.05)

    def test_a_still_scene_without_an_object_does_not_change(self):
        n = 4
        scenes = scenes_of(n, ground_velocity=torch.zeros(n, 2), has_object=torch.zeros(n, dtype=torch.bool))
        clip = world.render(scenes, torch.tensor([[0.0, 0.3]] * n))
        self.assertLess((clip[:, :, 0] - clip[:, :, 1]).abs().max().item(), 1e-5)

    def test_a_seed_gives_the_same_scenes_and_every_drawn_speed_is_in_range(self):
        one, two = scenes_of(50, seed=3), scenes_of(50, seed=3)
        for key in ("ground", "object_velocity", "centre", "radius", "has_object"):
            self.assertTrue(torch.equal(one[key], two[key]), key)
        low, high = world.SPEEDS
        speed = one["object_velocity"].norm(dim=1)
        self.assertTrue(((speed >= low - 1e-4) & (speed <= high + 1e-4)).all())
        ground = one["ground_velocity"].norm(dim=1)
        self.assertTrue((ground[~one["has_object"]] > 0).all())  # no object: the ground always moves
        self.assertTrue(((ground == 0) | (ground >= low - 1e-4)).all())
        self.assertTrue((ground[one["has_object"]] == 0).any() and (ground[one["has_object"]] > 0).any())

    def test_a_patch_is_labelled_by_what_covers_it(self):
        n = 2
        scenes = scenes_of(
            n,
            has_object=torch.tensor([True, False]),
            centre=torch.tensor([[20.0, 44.0], [20.0, 44.0]]),
            radius=torch.tensor([12.0, 12.0]),
            ground_velocity=torch.tensor([[3.0, 0.0], [0.0, 9.0]]),
            object_velocity=torch.tensor([[0.0, -40.0], [5.0, 5.0]]),
        )
        velocity, kind = world.patch_labels(scenes, torch.zeros(n), 8)
        grid = world.FRAME // 8
        middle = (44 // 8) * grid + 20 // 8  # the patch that holds the centre: row from y, column from x
        self.assertEqual(kind[0, middle].item(), 1)
        self.assertTrue(torch.equal(velocity[0, middle], torch.tensor([0.0, -40.0])))
        self.assertEqual(kind[0, 0].item(), 0)  # far corner: ground
        self.assertTrue(torch.equal(velocity[0, 0], torch.tensor([3.0, 0.0])))
        self.assertTrue((kind[0] == -1).any())  # the rim: some of both, left out
        self.assertTrue((velocity[0][kind[0] == -1] == 0).all())
        self.assertTrue((kind[1] == 0).all())  # no object in the second scene
        self.assertTrue((velocity[1] == torch.tensor([0.0, 9.0])).all())
        # the object is where its velocity has taken it
        later, kind_later = world.patch_labels(scenes, torch.full((n,), 0.5), 8)
        moved_to = ((44 - 20) // 8) * grid + 20 // 8
        self.assertEqual(kind_later[0, moved_to].item(), 1)
        self.assertEqual(kind_later[0, middle].item(), 0)

    def test_the_object_is_drawn_over_the_ground_where_it_covers(self):
        n = 1
        scenes = scenes_of(n, has_object=torch.tensor([True]), centre=torch.tensor([[32.0, 32.0]]))
        bare = dict(scenes, has_object=torch.tensor([False]))
        both, ground = world.render(scenes, torch.zeros(n, 1)), world.render(bare, torch.zeros(n, 1))
        self.assertLess((both[..., 0, 0] - ground[..., 0, 0]).abs().max().item(), 1e-3)  # corner: ground
        self.assertGreater((both[..., 32, 32] - ground[..., 32, 32]).abs().max().item(), 1e-3)  # centre: object


class Terms(unittest.TestCase):
    def test_the_rate_and_prediction_terms_are_mean_squares_with_gradients_on_both_sides(self):
        for term in (terms.rate_term, terms.prediction_term):
            a = torch.randn(4, 6, 5, requires_grad=True)
            b = torch.randn(4, 6, 5, requires_grad=True)
            self.assertEqual(term(a, a).item(), 0.0)
            value = term(a, b)
            self.assertAlmostEqual(value.item(), ((a - b) ** 2).mean().item(), places=6)
            value.backward()
            self.assertGreater(a.grad.abs().sum().item(), 0)
            self.assertTrue(torch.allclose(a.grad, -b.grad))
            a.grad, b.grad = None, None
            term(a, b, stop_gradient=True).backward()
            self.assertGreater(a.grad.abs().sum().item(), 0)
            self.assertIsNone(b.grad)  # the control arm: nothing reaches the target side
            with self.assertRaisesRegex(ValueError, "one shape"):
                term(a, b[:, :3])

    def test_the_regulariser_sees_collapse_over_frames_and_collapse_inside_a_frame(self):
        torch.manual_seed(0)
        b, p, d = 512, 16, 8
        mean, rest = torch.randn(b, 1, d), torch.randn(b, p, d)
        rest = rest - rest.mean(dim=1, keepdim=True)
        healthy = mean + rest

        def parts(tokens, **how):
            total, both = terms.token_regulariser(tokens, seed=1, parts=True, **how)
            return total.item(), both["across"].item(), both["within"].item()

        total, across, within = parts(healthy)
        self.assertLess(across, 0.02)
        self.assertLess(within, 0.02)
        self.assertAlmostEqual(total, across + within, places=6)
        # every frame the same tokens: seen by the first part
        self.assertGreater(parts(healthy[:1].expand(b, p, d))[1], 0.3)
        # failure F3, one code per frame: the first part is content, the second is not
        code = mean.expand(b, p, d)
        _, across, within = parts(code)
        self.assertLess(across, 0.02)
        self.assertGreater(within, 0.3)
        # the control arm leaves the second part out and does not see it
        total, across, within = parts(code, within_frame=False)
        self.assertEqual(within, 0.0)
        self.assertLess(total, 0.02)
        # a pattern over positions that is the same in every frame does not pass either
        pattern = mean + torch.randn(1, p, d)
        self.assertGreater(parts(pattern)[2], 0.3)

    def test_the_regulariser_draws_its_positions_from_the_seed_and_has_a_gradient(self):
        self.assertTrue(torch.equal(terms.picked_positions(64, 8, 5), terms.picked_positions(64, 8, 5)))
        self.assertFalse(torch.equal(terms.picked_positions(64, 8, 5), terms.picked_positions(64, 8, 6)))
        self.assertEqual(len(set(terms.picked_positions(64, 8, 5).tolist())), 8)
        self.assertEqual(len(terms.picked_positions(4, 8, 5)), 4)
        tokens = torch.zeros(32, 16, 8, requires_grad=True)  # collapsed
        terms.token_regulariser(tokens + 1e-3 * torch.randn(32, 16, 8), seed=0).backward()
        self.assertGreater(tokens.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, r"\[B, P, D\]"):
            terms.token_regulariser(torch.zeros(32, 8), seed=0)

    def test_the_ramp(self):
        self.assertEqual([terms.ramp(s, 10) for s in (0, 5, 10, 50)], [0.0, 0.5, 1.0, 1.0])
        self.assertEqual(terms.ramp(0, 0), 1.0)


def small(kind, timed, **more):
    torch.manual_seed(0)
    return toy.ENCODERS[kind](frame=32, patch=8, dim=32, depth=2, heads=4, timed=timed, **more).eval()


def wake(encoder):
    """Give the time path weights, as training would: it starts at zero."""
    torch.manual_seed(1)
    torch.nn.init.normal_(encoder.gap.net[-1].weight, std=0.5)
    torch.nn.init.normal_(encoder.gap.none, std=0.5)
    return encoder


class Encoders(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.clip = torch.randn(3, 3, 2, 32, 32)
        self.times = torch.tensor([[0.0, 0.1]] * 3)

    def test_shapes_and_the_order_of_tokens(self):
        self.assertEqual(small("frame", True)(self.clip, self.times).shape, (3, 2 * 16, 32))
        self.assertEqual(small("pair", True)(self.clip, self.times).shape, (3, 16, 32))
        self.assertEqual((toy.FrameEncoder.tubelet_size, toy.PairEncoder.tubelet_size), (1, 2))

    def test_a_frame_sees_itself_and_earlier_frames_only(self):
        encoder = wake(small("frame", True))
        other = self.clip.clone()
        other[:, :, 1] = torch.randn(3, 3, 32, 32)
        a, b = encoder(self.clip, self.times), encoder(other, self.times)
        self.assertTrue(torch.allclose(a[:, :16], b[:, :16], atol=1e-6))  # the first frame's tokens
        self.assertGreater((a[:, 16:] - b[:, 16:]).abs().mean().item(), 1e-2)
        changed_first = self.clip.clone()
        changed_first[:, :, 0] = torch.randn(3, 3, 32, 32)
        self.assertGreater((encoder(changed_first, self.times)[:, 16:] - a[:, 16:]).abs().mean().item(), 1e-3)
        # the first frame of a clip is the frame alone
        alone = encoder(self.clip[:, :, :1], self.times[:, :1])
        self.assertTrue(torch.allclose(alone, a[:, :16], atol=1e-5))

    def test_a_token_of_a_frame_starts_by_looking_near(self):
        encoder = small("frame", False)
        grid = encoder.grid
        self.assertEqual(encoder.near.shape, (2,))  # one for each block, trained
        self.assertTrue(encoder.near.requires_grad)
        self.assertTrue((encoder.near > 0).all())
        apart = encoder.apart  # squared distance between patches, in patches
        self.assertEqual((apart[0, 0].item(), apart[0, 1].item(), apart[0, grid].item()), (0.0, 1.0, 1.0))
        self.assertAlmostEqual(apart[0, grid + 1].item(), 2.0, places=5)
        self.assertTrue(torch.allclose(apart, apart.T))
        # a change in the earlier frame moves the later frame's token at that patch more than one far away
        other = self.clip.clone()
        other[:, :, 0, :8, :8] = torch.randn(3, 3, 8, 8)  # the first patch of the first frame
        moved = (encoder(other) - encoder(self.clip))[:, 16:].norm(dim=2).mean(dim=0)
        self.assertGreater(moved[0].item(), 5 * moved[1].item())
        self.assertGreater(moved[1].item(), 5 * moved[2].item())
        # and the preference is used: without it the tokens are others
        with torch.no_grad():
            before = encoder(self.clip)
            encoder.near.zero_()
            self.assertGreater((encoder(self.clip) - before).abs().mean().item(), 1e-3)

    def test_a_timed_encoder_starts_as_the_untimed_one(self):
        for kind in ("frame", "pair"):
            timed, untimed = small(kind, True), small(kind, False)
            missing = untimed.load_state_dict(timed.state_dict(), strict=False)
            self.assertTrue(all(key.startswith("gap.") for key in missing.unexpected_keys))
            self.assertEqual(missing.missing_keys, [])
            self.assertTrue(torch.allclose(timed(self.clip, self.times), untimed(self.clip), atol=1e-6), kind)

    def test_once_trained_the_gap_told_changes_the_tokens_it_should(self):
        slow = torch.tensor([[0.0, 0.2]] * 3)
        frame = wake(small("frame", True))
        a, b = frame(self.clip, self.times), frame(self.clip, slow)
        self.assertTrue(torch.allclose(a[:, :16], b[:, :16], atol=1e-6))  # no gap before the first frame
        self.assertGreater((a[:, 16:] - b[:, 16:]).abs().mean().item(), 1e-3)
        # only the gap counts, not where the clip sits in time
        self.assertTrue(torch.allclose(a, frame(self.clip, self.times + 7.0), atol=1e-5))
        pair = wake(small("pair", True))
        self.assertGreater((pair(self.clip, self.times) - pair(self.clip, slow)).abs().mean().item(), 1e-3)
        # a frame shown twice, told that no time passed, has a vector of its own
        twice = torch.tensor([[0.3, 0.3]] * 3)
        self.assertGreater((pair(self.clip, twice) - pair(self.clip, self.times)).abs().mean().item(), 1e-3)

    def test_a_length_of_zero_has_the_vector_kept_for_it(self):
        gap = toy.Gap(8, start_at_zero=False)
        torch.nn.init.normal_(gap.none, std=1.0)
        out = gap(torch.tensor([0.0, 0.1, 0.0]))
        self.assertTrue(torch.equal(out[0], gap.none) and torch.equal(out[2], gap.none))
        self.assertFalse(torch.allclose(out[1], gap.none))
        self.assertEqual(toy.Gap(8)(torch.tensor([0.0, 0.2])).abs().sum().item(), 0.0)  # zero until trained
        # read on a logarithmic scale: doubling the length is the same step anywhere
        self.assertFalse(torch.allclose(gap(torch.tensor([0.05])), gap(torch.tensor([0.1]))))

    def test_times_are_asked_for_or_refused(self):
        for kind in ("frame", "pair"):
            with self.assertRaisesRegex(ValueError, "without the times"):
                small(kind, True)(self.clip)
            with self.assertRaisesRegex(ValueError, "given no times"):
                small(kind, False)(self.clip, self.times)
            with self.assertRaisesRegex(ValueError, r"\[B, T\]"):
                small(kind, True)(self.clip, self.times[:, :1])
        with self.assertRaisesRegex(ValueError, "even number"):
            small("pair", False)(self.clip[:, :, :1])
        with self.assertRaisesRegex(ValueError, "negative"):
            wake(small("frame", True))(self.clip, torch.tensor([[0.1, 0.0]] * 3))

    def test_the_tokens_of_a_moment_are_those_of_the_last_step(self):
        features = small("frame", False)(self.clip)
        mine = toy.moment_tokens(features, 16)
        self.assertTrue(torch.equal(mine, pointtrack.later_frame_tokens(features, 2, 16)))
        pair = small("pair", False)(self.clip)
        self.assertTrue(torch.equal(toy.moment_tokens(pair, 16), pair))
        with self.assertRaisesRegex(ValueError, "steps x 16"):
            toy.moment_tokens(features[:, :17], 16)

    def test_the_predictor_is_told_a_horizon_and_has_no_argument_for_the_gap(self):
        self.assertEqual(list(inspect.signature(toy.Predictor.forward).parameters), ["self", "tokens", "horizon"])
        torch.manual_seed(0)
        predictor = toy.Predictor(12, 4, dim=32, depth=1).eval()
        tokens = torch.randn(3, 16, 12)
        near, far = predictor(tokens, torch.full((3,), 0.05)), predictor(tokens, torch.full((3,), 0.4))
        self.assertEqual(near.shape, (3, 16, 12))
        self.assertGreater((near - far).abs().mean().item(), 1e-3)


class Recorder(torch.nn.Module):
    """A predictor that keeps what it is told and answers zeros."""

    def __init__(self):
        super().__init__()
        self.told = None

    def forward(self, tokens, horizon):
        self.told = horizon.detach().cpu()
        return tokens * 0.0


class Arms(unittest.TestCase):
    def model(self, arm, kind="frame"):
        torch.manual_seed(0)
        setting = arms.ARMS[arm]
        return arms.Model(
            kind, setting["timed"], frame=world.FRAME, dim=32, depth=1, width=16, difference=setting.get("difference")
        )

    def loss(self, model, arm, n=8, step=5, ramp_steps=0):
        scenes = scenes_of(n)
        gap, told, later_at = arms.draw(arm, model.kind, n, generator(1))
        drawn = (gap, told, later_at)
        return arms.step_loss(model, arm, scenes, gap, told, later_at, step, ramp_steps, "cpu", 0), drawn

    def test_the_table_of_arms(self):
        self.assertEqual(set(arms.ARMS), set(arms.PURPOSE))
        self.assertEqual(sorted(arms.ARMS, key=lambda arm: int(arm[1:])), [f"A{i}" for i in range(1, 13)])
        full = arms.ARMS["A1"]
        self.assertEqual(
            full, dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True)
        )

        def differs(arm):
            return {key: value for key, value in arms.ARMS[arm].items() if value != full.get(key)}

        self.assertEqual(differs("A2"), {"timed": False})
        self.assertEqual(differs("A3"), {"prediction": 0.0})
        self.assertEqual(differs("A4"), {"rate": 0.0})
        self.assertEqual(differs("A5"), {"timed": False, "rate": 0.0, "horizon": "steps"})
        self.assertEqual(differs("A6"), {"stop_gradient": True})
        self.assertEqual(differs("A7"), {"within_frame": False})
        # the two arms with a difference term: A1 and the baseline, with that term and nothing else changed
        self.assertEqual(differs("A8"), {"difference": "horizon"})
        self.assertEqual(differs("A9"), {**differs("A5"), "difference": "shown"})
        self.assertEqual(differs("A10"), {"difference": "shown"})
        self.assertEqual(differs("A11"), {**differs("A5"), "difference": "horizon"})
        with_the_term = sorted(arm for arm in arms.ARMS if "difference" in arms.ARMS[arm])
        self.assertEqual(with_the_term, ["A10", "A11", "A12", "A8", "A9"])
        self.assertEqual(differs("A12"), {**differs("A8"), "later": "moment"})

    def test_where_a_moment_and_the_later_frame_sit_in_time(self):
        gap = torch.tensor([0.1, 0.2])
        self.assertTrue(torch.equal(arms.moment_times("frame", gap), torch.tensor([[-0.1, 0.0], [-0.2, 0.0]])))
        self.assertTrue(torch.equal(arms.moment_times("pair", gap), torch.tensor([[0.0, 0.1], [0.0, 0.2]])))
        self.assertEqual(arms.later_times("frame", gap).shape, (2, 1))
        self.assertTrue(torch.equal(arms.later_times("pair", gap), torch.tensor([[0.1, 0.1], [0.2, 0.2]])))

    def test_what_is_drawn(self):
        n = 4000
        gap, told, later_at = arms.draw("A1", "frame", n, generator())
        self.assertTrue(((gap >= arms.GAPS[0]) & (gap <= arms.GAPS[1])).all())
        self.assertTrue(((told >= arms.HORIZONS[0]) & (told <= arms.HORIZONS[1])).all())
        self.assertTrue(torch.equal(told, later_at))  # the predictor is told the true horizon, in seconds
        correlation = np.corrcoef(gap.log().numpy(), told.log().numpy())[0, 1]
        self.assertLess(abs(correlation), 0.05)  # drawn independently of the gap
        self.assertLess(abs(gap.log().mean().item() - 0.5 * (math.log(arms.GAPS[0]) + math.log(arms.GAPS[1]))), 0.05)
        self.assertEqual(arms.GAPS[0] < arms.REFERENCE_GAP < arms.GAPS[1], True)
        # the baseline: the later frame is a whole number of the input's own gaps after the last frame shown
        for kind, last in (("frame", 0.0), ("pair", 1.0)):
            gap, count, later_at = arms.draw("A5", kind, n, generator())
            self.assertEqual(sorted(set(count.tolist())), [1.0, 2.0, 3.0, 4.0])
            self.assertTrue(torch.allclose(later_at, (last + count) * gap))

    def test_the_predictor_is_told_the_horizon_and_never_the_gap(self):
        for arm in ("A1", "A5"):
            model = self.model(arm)
            model.predictor = Recorder()
            _, (gap, told, _) = self.loss(model, arm)
            self.assertTrue(torch.equal(model.predictor.told, told))
            self.assertFalse(torch.equal(model.predictor.told, gap))

    def test_each_arm_trains_what_it_says(self):
        def gradients(arm, kind="frame", **how):
            model = self.model(arm, kind)
            (total, parts), _ = self.loss(model, arm, **how)
            total.backward()

            def size(module):
                return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)

            return model, parts, size(model.encoder), size(model.predictor)

        for kind in ("frame", "pair"):
            model, parts, encoder, predictor = gradients("A1", kind)
            self.assertGreater(encoder, 0)
            self.assertGreater(predictor, 0)
            self.assertTrue(model.encoder.takes_frame_times)
            self.assertEqual(sorted(parts), ["across", "prediction", "rate", "total", "within"])
            self.assertGreater(parts["within"], 0)
        self.assertEqual(gradients("A3")[3], 0)  # no prediction term: the predictor is not trained
        for arm in ("A2", "A5"):
            self.assertFalse(gradients(arm)[0].encoder.takes_frame_times)
            self.assertIsNone(gradients(arm)[0].encoder.gap)
        self.assertEqual(gradients("A7")[1]["within"], 0.0)

    def test_the_weights_of_the_terms(self):
        """The total is the sum the design gives, arm by arm; found by taking
        the arm's terms away one at a time."""
        n = 8
        fixed = {
            "rate_term": lambda a, b, stop=False: a.sum() * 0 + 3.0,
            "prediction_term": lambda a, b, stop=False: a.sum() * 0 + 5.0,
        }
        for arm in sorted(arms.ARMS):
            model = self.model(arm)
            with mock.patch.multiple(terms, **fixed):
                (total, parts), _ = self.loss(model, arm, n=n)
            setting = arms.ARMS[arm]
            self.assertEqual((parts["rate"], parts["prediction"]), (3.0, 5.0))
            regulariser = arms.REGULARISER_PER_FRAME * n * (parts["across"] + parts["within"])
            expected = setting["rate"] * 3.0 + setting["prediction"] * 5.0 + regulariser
            self.assertEqual("difference" in parts, "difference" in setting, arm)
            if "difference" in setting:  # the same function measures it, so the stand-in answers 5 here too
                self.assertEqual(parts["difference"], 5.0)
                on_the_difference = parts["difference_across"] + parts["difference_within"]
                self.assertGreater(on_the_difference, 0)
                expected += arms.DIFFERENCE_WEIGHT * 5.0 + arms.REGULARISER_PER_FRAME * n * on_the_difference
            self.assertAlmostEqual(total.item(), expected, places=4, msg=arm)
            self.assertAlmostEqual(parts["total"], total.item(), places=5)
        # the rate term is brought in by the ramp and nothing else is
        model = self.model("A1")
        (start, parts), _ = self.loss(model, "A1", step=0, ramp_steps=10)
        (half, _), _ = self.loss(model, "A1", step=5, ramp_steps=10)
        (full, _), _ = self.loss(model, "A1", step=10, ramp_steps=10)
        self.assertAlmostEqual(full.item() - start.item(), parts["rate"], places=5)
        self.assertAlmostEqual(half.item() - start.item(), 0.5 * parts["rate"], places=5)

    def test_a_step_shows_the_drawn_gap_the_reference_gap_and_the_later_frame(self):
        for kind in ("frame", "pair"):
            for arm in ("A1", "A5"):
                model = self.model(arm, kind)
                seen, original = [], model.tokens

                def tokens(clip, times, original=original, seen=seen):
                    seen.append((clip, times))
                    return original(clip, times)

                model.tokens = tokens
                n = 8
                scenes = scenes_of(n)
                gap, told, later_at = arms.draw(arm, kind, n, generator(1))
                arms.step_loss(model, arm, scenes, gap, told, later_at, 5, 0, "cpu", 0)
                wanted = (
                    arms.moment_times(kind, gap),
                    arms.moment_times(kind, torch.full((n,), arms.REFERENCE_GAP)),
                    arms.later_times(kind, later_at),
                )
                self.assertEqual(len(seen), 3)
                for (clip, times), expected in zip(seen, wanted):
                    self.assertTrue(torch.equal(times, expected), (kind, arm))
                    self.assertTrue(torch.equal(clip, world.render(scenes, expected)), (kind, arm))
                self.assertFalse(torch.equal(wanted[0], wanted[1]))

    def test_targets_detached_in_the_control_arm_only(self):
        """With the regulariser out of the way, the reference view and the
        later frame get a gradient from the two terms in A1 and none in A6."""

        def nothing(tokens, seed, within_frame=True, parts=False, **more):
            zero = tokens.sum() * 0.0
            return (zero, {"across": zero.detach(), "within": zero.detach()}) if parts else zero

        for arm, reaches_the_target in (("A1", True), ("A6", False)):
            model = self.model(arm)
            seen, original = [], model.tokens

            def tokens(clip, times, original=original, seen=seen):
                out = original(clip, times)
                out.retain_grad()
                seen.append(out)
                return out

            model.tokens = tokens
            with mock.patch.object(terms, "token_regulariser", nothing):
                (total, _), _ = self.loss(model, arm)
            total.backward()
            drawn, reference, later = (view.grad.abs().sum().item() for view in seen)
            self.assertGreater(drawn, 0, arm)
            self.assertEqual(reference > 0, reaches_the_target, arm)
            self.assertEqual(later > 0, reaches_the_target, arm)

    def test_the_views_shown(self):
        """The drawn view and the reference view show one moment: they share
        the frame the kind of encoder anchors on, and differ in the other."""
        scenes = scenes_of(4)
        gap = torch.tensor([0.05, 0.1, 0.2, 0.04])
        reference = torch.full_like(gap, arms.REFERENCE_GAP)
        for kind, shared in (("frame", 1), ("pair", 0)):
            drawn = world.render(scenes, arms.moment_times(kind, gap))
            fixed = world.render(scenes, arms.moment_times(kind, reference))
            self.assertLess((drawn[:, :, shared] - fixed[:, :, shared]).abs().max().item(), 1e-5)
            self.assertGreater((drawn[:, :, 1 - shared] - fixed[:, :, 1 - shared]).abs().mean().item(), 1e-2)


class Oracle:
    """Stands in for `readings._encode`: tokens written from the scenes'
    velocities, so the reading's answer is known.

      displacement  the token holds how far its patch moves between the two
                    frames SHOWN, whatever the encoder is told;
      speed         it holds how far it moves in the time the encoder is TOLD
                    lies between them, rescaled to 0.25 s: the frames shown
                    over the time told.
    """

    def __init__(self, code):
        self.code = code

    def __call__(self, model, kind, scenes, shown_frames, told_frames, device, batch=200):
        velocity, _ = world.patch_labels(scenes, torch.zeros(len(scenes["radius"])), model.encoder.patch_size)
        between = velocity * (shown_frames / readings.FPS)  # the move between the two frames shown
        if self.code == "speed":
            between = between * (pointtrack.CANONICAL_FRAMES / told_frames)
        length = between.norm(dim=2, keepdim=True).clamp_min(1e-3)
        noise = 0.05 * torch.randn(length.shape[:2] + (3,), generator=generator(shown_frames + 10 * told_frames))
        return torch.cat([torch.log2(length), between / length, noise], dim=2)


class Standin:
    kind = "frame"
    training = False

    def __init__(self, timed):
        self.encoder = type("E", (), {"patch_size": 8, "takes_frame_times": timed})()

    def eval(self):
        return self

    def train(self, mode=True):
        return self


class Readings(unittest.TestCase):
    def read(self, code, timed=True):
        with mock.patch.object(readings, "_encode", Oracle(code)):
            return readings.read(Standin(timed), n_scenes=200, n_boot=50)

    def test_a_displacement_code_reads_as_one(self):
        reading = self.read("displacement")
        short = readings.headline(reading)
        self.assertTrue(short["readable"])
        for low_or_high in short["share"]:
            self.assertAlmostEqual(low_or_high, 1.0, delta=0.05)
        for low_or_high in short["sensitivity"]:
            self.assertGreater(low_or_high, 0.9)
        for low_or_high in short["clock_share"]:
            self.assertAlmostEqual(low_or_high, 0.0, delta=0.05)  # the clock is ignored
        self.assertEqual(reading["pairs"], [1, 2, 4, 6])
        self.assertEqual(reading["scenes"], 200)

    def test_a_speed_code_reads_as_one(self):
        short = readings.headline(self.read("speed"))
        self.assertTrue(short["readable"])
        for low_or_high in short["share"]:
            self.assertAlmostEqual(low_or_high, 0.0, delta=0.05)
        for low_or_high in short["clock_share"]:
            self.assertAlmostEqual(low_or_high, 1.0, delta=0.05)  # the clock is followed

    def test_an_untimed_encoder_is_told_no_false_clock(self):
        reading = self.read("displacement", timed=False)
        self.assertEqual(reading["clock"], {})
        self.assertTrue(all(math.isnan(v) for v in readings.headline(reading)["clock_share"]))

    def test_the_encoder_is_shown_one_gap_and_told_another(self):
        class Keeps(Standin):
            def __init__(self):
                super().__init__(True)
                self.seen = []

            def features(self, clip, times):
                self.seen.append((clip, times))
                return clip.mean(dim=(1, 3, 4))[:, :, None].expand(-1, -1, 5)

        scenes = scenes_of(7, seed=3)
        for kind in ("frame", "pair"):
            model = Keeps()
            out = readings._encode(model, kind, scenes, 2, 6, "cpu", batch=4)
            self.assertEqual(out.shape[0], 7)
            self.assertEqual(len(model.seen), 2)  # in batches of 4
            clip = torch.cat([c for c, _ in model.seen])
            times = torch.cat([t for _, t in model.seen])
            shown = arms.moment_times(kind, torch.full((7,), 2 / 24.0))
            self.assertTrue(torch.allclose(clip, world.render(scenes, shown), atol=1e-5))
            self.assertTrue(torch.allclose(times, arms.moment_times(kind, torch.full((7,), 6 / 24.0))))
            self.assertFalse(torch.allclose(times, shown))

    def test_the_rows_handed_to_the_test(self):
        n = 40
        with mock.patch.object(readings, "_encode", Oracle("displacement")):
            rows, fold, frames = readings.collect(Standin(True), n_scenes=n, per_scene=3)
        scenes = world.draw_scenes(n, generator(readings.SCENES_SEED))
        velocity, holds = world.patch_labels(scenes, torch.zeros(n), 8)
        at = velocity[torch.from_numpy(rows["video"]), torch.from_numpy(rows["point"])]
        # the label is the move in 0.25 s, 6 frames at 24 a second
        self.assertTrue(np.allclose(rows["dx"], 0.25 * at[:, 0].numpy()))
        self.assertTrue(np.allclose(rows["dy"], 0.25 * at[:, 1].numpy()))
        self.assertEqual(readings.LABEL_SECONDS, 0.25)
        self.assertTrue(np.array_equal(fold, rows["video"] % 5))  # a scene is in one fold
        self.assertEqual(sorted(rows["x"]), [1, 2, 4, 6])
        self.assertEqual({p: sorted(rows["x_told"][p]) for p in (1, 6)}, {1: [2, 4, 6], 6: [1, 2, 4]})
        # the oracle writes the move between the frames shown: at 6 frames apart, the label itself
        self.assertTrue(np.allclose(rows["x"][6][:, 0], np.log2(np.hypot(rows["dx"], rows["dy"])), atol=1e-4))
        self.assertTrue(np.allclose(rows["x"][2][:, 0], rows["x"][6][:, 0] - np.log2(3.0), atol=1e-4))
        self.assertTrue(np.array_equal(frames["holds"], holds.numpy()))
        self.assertEqual(frames["tokens"].shape[:2], (n, 64))
        with mock.patch.object(readings, "_encode", Oracle("displacement")):
            untimed, _, _ = readings.collect(Standin(False), n_scenes=n, per_scene=3)
        self.assertNotIn("x_told", untimed)

    def test_rows_are_patches_of_one_kind_that_move(self):
        scenes = scenes_of(60, seed=4)
        scene, place, velocity = readings.picked_rows(scenes, 8, 4, generator())
        all_velocity, kind = world.patch_labels(scenes, torch.zeros(60), 8)
        self.assertTrue((kind[scene, place] >= 0).all())
        self.assertTrue((velocity.norm(dim=1) > 0).all())
        self.assertTrue(torch.equal(velocity, all_velocity[scene, place]))
        self.assertLessEqual(np.bincount(scene.numpy()).max(), 4)
        self.assertEqual(len(set(zip(scene.tolist(), place.tolist()))), len(scene))  # no row twice

    def test_space(self):
        torch.manual_seed(0)
        scenes = scenes_of(100, seed=2)
        _, holds = world.patch_labels(scenes, torch.zeros(100), 8)
        holds = holds.numpy()
        code = np.repeat(np.random.default_rng(0).normal(size=(100, 1, 6)), holds.shape[1], axis=1)
        collapsed = readings.space(code, holds)  # one code per frame: F3
        self.assertLess(collapsed["spread_inside_a_frame_over_spread_overall"], 1e-6)
        self.assertAlmostEqual(collapsed["object_against_ground_auc"], 0.5, delta=0.1)
        local = code + np.random.default_rng(1).normal(size=code.shape) + 3.0 * (holds == 1)[..., None]
        healthy = readings.space(local, holds)
        self.assertGreater(healthy["spread_inside_a_frame_over_spread_overall"], 0.3)
        self.assertGreater(healthy["object_against_ground_auc"], 0.95)

    def test_rank(self):
        rng = np.random.default_rng(0)
        self.assertGreater(readings.rank(rng.normal(size=(5000, 12))), 11.0)
        one = rng.normal(size=(5000, 1)) * np.ones((1, 12))
        self.assertAlmostEqual(readings.rank(one), 1.0, places=3)
        self.assertEqual(readings.rank(np.zeros((50, 4))), 0.0)


class Command(unittest.TestCase):
    def test_the_learning_rate(self):
        rates = [train.learning_rate(s, 100, 1.0, 10) for s in range(100)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(rates[9], 1.0)
        self.assertAlmostEqual(rates[10], 1.0)
        self.assertTrue(all(a >= b for a, b in zip(rates[10:], rates[11:])))
        self.assertAlmostEqual(train.learning_rate(100, 100, 1.0, 10), 0.1)

    def test_a_run_writes_its_report(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            for kind, arm in (("frame", "A1"), ("pair", "A5")):
                report = train.main(
                    f"--arm {arm} --kind {kind} --seed 3 --steps 4 --batch 6 --dim 32 --depth 1 --width 8 "
                    f"--device cpu --log-every 2 --out {folder}".split(),
                    log=lines.append,
                )
                written = json.loads((Path(folder) / f"{kind}-{arm}-seed3" / "report.json").read_text())
                self.assertEqual(written["arm"], arm)
                self.assertEqual(written["setting"], arms.ARMS[arm])
                self.assertEqual([entry["update"] for entry in written["loss"]], [2, 4])
                self.assertEqual([entry["update"] for entry in written["along"]], [1, 2, 3])
                self.assertEqual(written["reading"]["pairs"], [1, 2, 4, 6])
                self.assertEqual(sorted(written["reading"]["readout"]), ["1", "2", "4", "6"])
                self.assertEqual(bool(written["reading"]["clock"]), arms.ARMS[arm]["timed"])
                self.assertEqual(written["constants"]["reference_gap_s"], arms.REFERENCE_GAP)
                self.assertTrue((Path(folder) / f"{kind}-{arm}-seed3" / "model.pt").exists())
                self.assertEqual(report["headline"]["rank"], written["headline"]["rank"])
            self.assertTrue(any(line.startswith("end: share") for line in lines))

    def test_the_same_seed_gives_the_same_run(self):
        def losses():
            with tempfile.TemporaryDirectory() as folder:
                report = train.main(
                    f"--arm A1 --seed 5 --steps 3 --batch 6 --dim 32 --depth 1 --width 8 --device cpu "
                    f"--log-every 1 --out {folder}".split(),
                    log=lambda line: None,
                )
            return [entry["total"] for entry in report["loss"]]

        first = losses()
        self.assertEqual(first, losses())
        self.assertEqual(len(first), 3)

    def test_a_report_is_valid_json_whatever_it_holds(self):
        mixed = {"a": float("nan"), 1: [np.float32(2.0), np.int64(3), (float("inf"),)], "b": np.bool_(True)}
        cleaned = train.without_nan(mixed)
        self.assertEqual(cleaned, {"a": None, "1": [2.0, 3, [None]], "b": True})
        json.dumps(cleaned)


class Start(unittest.TestCase):
    """The stand-in for a released encoder: a small displacement code."""

    def test_the_label_is_the_move_between_the_two_frames_shown(self):
        n = 3
        scenes = scenes_of(
            n,
            has_object=torch.tensor([False, False, True]),
            ground_velocity=torch.tensor([[30.0, 40.0], [0.0, -8.0], [0.0, 0.0]]),
            object_velocity=torch.tensor([[1.0, 1.0], [1.0, 1.0], [-64.0, 0.0]]),
            centre=torch.tensor([[32.0, 32.0]] * n),
            radius=torch.tensor([14.0] * n),
        )
        gap = torch.tensor([0.1, 0.25, 0.125])
        for kind in ("frame", "pair"):
            wanted, used = start.targets(scenes, gap, kind, 8)
            low, high = world.SPEEDS[0] * arms.GAPS[0], world.SPEEDS[1] * arms.GAPS[1]
            middle = 0.5 * (math.log2(low) + math.log2(high))
            # 50 px/s for 0.1 s is 5 px, along (0.6, 0.8), at every patch of the first scene
            self.assertTrue(used[0].all())
            self.assertTrue(torch.allclose(wanted[0, :, 0], torch.full((64,), math.log2(5.0) - middle), atol=1e-5))
            self.assertTrue(torch.allclose(wanted[0, :, 1:], torch.tensor([0.6, 0.8]).expand(64, 2), atol=1e-5))
            # 8 px/s for 0.25 s is 2 px, straight up
            self.assertTrue(torch.allclose(wanted[1, 0], torch.tensor([1.0 - middle, 0.0, -1.0]), atol=1e-5))
            # a still ground is left out, and so is the rim of the object; the object is fitted: 8 px to the left
            on_object = used[2]
            self.assertTrue(0 < on_object.sum().item() < 64)
            self.assertTrue(torch.allclose(wanted[2][on_object][:, 0], torch.tensor(3.0 - middle), atol=1e-5))
            self.assertTrue(torch.allclose(wanted[2][on_object][:, 1], torch.tensor(-1.0), atol=1e-5))
        # where the object is taken to be: at the frame the token of that kind is read at
        at_last, _ = world.patch_labels(scenes, torch.zeros(n), 8)
        self.assertTrue(torch.equal(start.targets(scenes, gap, "frame", 8)[1][2], at_last[2].norm(dim=1) > 0))

    def test_the_label_does_not_depend_on_speed_and_gap_apart_from_their_product(self):
        scenes = scenes_of(5, seed=2, has_object=torch.zeros(5, dtype=torch.bool))
        scenes["ground_velocity"] = world._velocity(5, generator(3), world.SPEEDS)
        gap = torch.full((5,), 0.1)
        fast = dict(scenes, ground_velocity=2 * scenes["ground_velocity"])
        one, _ = start.targets(scenes, gap, "pair", 8)
        two, _ = start.targets(fast, gap / 2, "pair", 8)
        self.assertTrue(torch.allclose(one, two, atol=1e-5))

    def test_an_arm_begins_from_the_start_as_the_same_function(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            small_model = "--dim 32 --depth 1 --device cpu"
            report = start.main(
                f"--kind frame --seed 3 --steps 3 --batch 6 --log-every 1 {small_model} --out {folder}".split(),
                log=lines.append,
            )
            made = Path(folder) / "frame-start-seed3"
            self.assertEqual([entry["update"] for entry in report["loss"]], [1, 2, 3])
            self.assertEqual(json.loads((made / "report.json").read_text())["reading"]["pairs"], [1, 2, 4, 6])
            state = torch.load(made / "encoder.pt", weights_only=True)
            self.assertFalse(any(key.startswith("gap.") for key in state))  # trained without times
            # a timed encoder takes it and is the same function; its time path is as built
            torch.manual_seed(0)
            timed = toy.FrameEncoder(frame=world.FRAME, patch=8, dim=32, depth=1, heads=4, timed=True).eval()
            untimed = toy.FrameEncoder(frame=world.FRAME, patch=8, dim=32, depth=1, heads=4, timed=False).eval()
            train.begin_from(timed, made / "encoder.pt")
            train.begin_from(untimed, made / "encoder.pt")
            clip, times = torch.randn(2, 3, 2, world.FRAME, world.FRAME), torch.tensor([[0.0, 0.1]] * 2)
            self.assertTrue(torch.allclose(timed(clip, times), untimed(clip), atol=1e-6))
            for key, value in state.items():
                self.assertTrue(torch.equal(timed.state_dict()[key], value), key)
            # another encoder is refused
            other = toy.PairEncoder(frame=world.FRAME, patch=8, dim=32, depth=1, heads=4, timed=False)
            with self.assertRaises((ValueError, RuntimeError)):
                train.begin_from(other, made / "encoder.pt")
            # nor is one with a weight missing, or one too many
            short = {key: value for key, value in state.items() if key != "norm.weight"}
            torch.save(short, Path(folder) / "short.pt")
            torch.save(dict(state, extra=torch.zeros(1)), Path(folder) / "long.pt")
            for name, word in (("short.pt", "missing"), ("long.pt", "unexpected")):
                with self.assertRaisesRegex(ValueError, word):
                    train.begin_from(untimed, Path(folder) / name)
            # and the arm's report holds the reading before any update
            with mock.patch.object(train, "begin_from", wraps=train.begin_from) as loaded:
                out = train.main(
                    f"--arm A1 --seed 3 --steps 4 --batch 6 --width 8 --log-every 2 {small_model} "
                    f"--start {made / 'encoder.pt'} --out {folder}".split(),
                    log=lines.append,
                )
            self.assertEqual(loaded.call_count, 1)
            self.assertIsInstance(loaded.call_args.args[0], toy.FrameEncoder)
            self.assertEqual(str(loaded.call_args.args[1]), str(made / "encoder.pt"))
            self.assertEqual([entry["update"] for entry in out["along"]], [0, 1, 2, 3])
            self.assertTrue(any(line.startswith("  at the start:") for line in lines))
            self.assertEqual(out["arguments"]["start"], str(made / "encoder.pt"))


if __name__ == "__main__":
    unittest.main()
