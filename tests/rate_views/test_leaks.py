# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""app/rate_views/leaks.py: where the step loses what the state knows, read by
putting the truth in the place of one part at a time."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from app.rate_views import leaks, readings, split, train, whichway, world

leaks_judge = leaks.judge
SMALL = dict(dim=32, depth=1, heads=2, width=8)
FLICKER = (0.5, 0.0625)


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def model_of(arm="S10", seed=0):
    torch.manual_seed(seed)
    model = split.Model(arm, **SMALL).eval()
    for fade in (model.fades, model.difference_fades):
        torch.nn.init.normal_(fade.matrix[-1].weight, std=0.05)
    return model


class WhatIsPutIn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = model_of()
        cls.data = leaks.pool(cls.model, 60, FLICKER, "cpu", 5, batch=25)

    def test_what_the_frozen_model_and_the_scene_give(self):
        g = generator(1)
        scenes, gap, horizon = world.draw_scenes(6, g), torch.full((6,), 1 / 6), torch.linspace(0.1, 0.9, 6)
        found = leaks.seen(self.model, scenes, gap, horizon, "cpu")
        times = torch.stack([-gap, 0 * gap], dim=1)
        with torch.no_grad():
            look, m = self.model.state(world.render(scenes, times), times)
            shown = world.render(scenes, horizon[:, None])
            later = self.model.look(self.model.features(shown, horizon[:, None]))
        self.assertTrue(torch.allclose(found["look"], look, atol=1e-6))
        self.assertTrue(torch.allclose(found["own"], self.model.velocity(m), atol=1e-6))
        self.assertTrue(torch.allclose(found["later"], later, atol=1e-6))
        velocity, _ = world.patch_labels(scenes, torch.zeros(6), 8)
        self.assertTrue(torch.allclose(found["true"], velocity / 8))
        self.assertTrue(torch.equal(found["far"][..., 0], velocity.norm(dim=2) / 6 > 8))
        self.assertTrue(torch.allclose(found["pixels"], world.patches(world.render(scenes, times)[:, :, 1], 8)))

    def test_the_pool_is_of_new_scenes_over_the_range_trained_on(self):
        self.assertEqual(len(self.data["look"]), 60)
        self.assertTrue(0.05 < float(self.data["horizon"].min()) and float(self.data["horizon"].max()) <= 1.0)
        self.assertFalse(torch.equal(self.data["look"][0], self.data["look"][25]))
        self.assertTrue(0.0 < float(self.data["far"].float().mean()) < 0.5)

    def test_the_axes_are_fitted_on_near_moves_alone(self):
        turn = torch.tensor([[0.0, 3.0], [-2.0, 0.0]])
        data = {**self.data, "own": self.data["true"] @ torch.linalg.inv(turn)}
        self.assertTrue(torch.allclose(leaks.axes(data), turn, atol=1e-3))
        data["own"] = torch.where(data["far"], 100 * torch.ones_like(data["own"]), data["own"])
        self.assertTrue(torch.allclose(leaks.axes(data), turn, atol=1e-3))

    def test_each_case_gets_what_it_says(self):
        turn, data = torch.tensor([[2.0, 0.5], [0.0, 1.0]]), self.data
        first, second = data["own"].unbind(dim=2)
        own = torch.stack([2.0 * first, 0.5 * first + second], dim=2)
        x, moves = leaks.put_in(data, "look", "own", turn)
        self.assertTrue(torch.equal(x, data["look"]) and torch.allclose(moves, own))
        self.assertTrue(torch.equal(leaks.put_in(data, "look", "true", turn)[1], data["true"]))
        far, moves = data["far"][..., 0], leaks.put_in(data, "look", "far true", turn)[1]
        self.assertTrue(torch.equal(moves[far], data["true"][far]) and torch.allclose(moves[~far], own[~far]))
        x, _ = leaks.put_in(data, "picture", "true", turn)
        self.assertTrue(torch.equal(x[..., :8], data["look"]) and torch.equal(x[..., 8:], data["pixels"]))

    def test_the_cases_are_the_questions(self):
        short = {case[:3] for case in leaks.CASES if not case[3] and case[4] == leaks.RATE}
        carried = {("carry", "look", "own"), ("carry", "look", "far true"), ("carry", "look", "true")}
        seen_whole = {("carry", "picture", "own"), ("carry", "picture", "true")}
        self.assertEqual(short, carried | seen_whole | {("network", "look", "own"), ("network", "look", "true")})
        self.assertIn(("network", "look", "own", False, 5e-4), leaks.CASES)  # the control: trained as the arms were
        long = {case[:3] for case in leaks.CASES if case[3]}
        self.assertEqual(long, {("carry", "look", "own"), ("network", "look", "own"), ("carry", "look", "true")})
        self.assertEqual(len(leaks.CASES), len(set(leaks.CASES)))

    def test_the_pool_flickers(self):
        still = leaks.pool(self.model, 25, None, "cpu", 5, batch=25)
        self.assertTrue(torch.equal(still["true"], self.data["true"][:25]))
        self.assertGreater(float((still["pixels"] - self.data["pixels"][:25]).abs().max()), 0.1)

    def test_how_much_of_the_true_velocity_its_own_says(self):
        turn = torch.tensor([[0.0, 3.0], [-2.0, 0.0]])
        data = {**self.data, "own": self.data["true"] @ torch.linalg.inv(turn)}
        data["own"] = torch.where(data["far"], 0 * data["own"], data["own"])
        said = leaks.explained(data, turn)
        self.assertAlmostEqual(said["within a patch"], 1.0, places=4)
        self.assertAlmostEqual(said["past a patch"], 0.0, places=4)


class TheSteps(unittest.TestCase):
    def test_they_say_a_change_from_the_velocity_times_the_time(self):
        g = generator(2)
        x, v = torch.randn((3, 64, 11), generator=g), torch.randn((3, 64, 2), generator=g)
        h = torch.tensor([0.1, 0.4, 1.0])
        for kind in ("carry", "network"):
            torch.manual_seed(0)
            step = leaks.Step(kind, 11, 8, 8).eval()
            if kind == "carry":
                torch.nn.init.normal_(step.net.weights, std=0.1)
            with torch.no_grad():
                self.assertEqual(step(x, v, h).shape, (3, 64, 8))
                self.assertLess(float(step(x, v, 0 * h).abs().max()), 1e-5)
                self.assertLess(float(step(x, 0 * v, h).abs().max()), 1e-5)  # nothing fades before it is trained
                self.assertTrue(torch.allclose(step(x, 2 * v, h / 2), step(x, v, h), atol=1e-4), kind)
                self.assertGreater(float(step(x, v, h).abs().max()), 1e-2)

    def test_it_learns_what_moves_and_is_judged_on_other_scenes(self):
        """Looks that are what is on the patch, moved by whole patches: all of it can be said."""
        g, n = generator(3), 600
        look = torch.randn((n, 8, 8, 4), generator=g)
        across = torch.randint(-1, 2, (n,), generator=g)
        horizon = torch.tensor([0.25, 0.5, 1.0])[torch.randint(0, 3, (n,), generator=g)]
        later = torch.stack([torch.roll(x, int(k), dims=1) for x, k in zip(look, across)])
        data = {
            "look": look.view(n, 64, 4), "later": later.view(n, 64, 4), "horizon": horizon,
            "true": torch.stack([across / horizon, 0 * across], dim=1)[:, None].expand(-1, 64, -1).float(),
            "own": torch.zeros(n, 64, 2), "far": torch.zeros(n, 64, 1, dtype=torch.bool),
            "pixels": torch.zeros(n, 64, 192),
        }  # fmt: skip
        old, new = ({key: value[part] for key, value in data.items()} for part in (slice(0, 500), slice(500, n)))
        errors = {}
        for velocity in ("true", "own"):
            torch.manual_seed(0)
            step = leaks.fit(leaks.Step("carry", 4, 4, 8), old, "look", velocity, torch.eye(2), 150, lr=5e-3)
            errors[velocity] = leaks.error(leaks.said(step, new, "look", velocity, torch.eye(2)), new)
        self.assertLess(errors["true"], 0.4)
        self.assertGreater(errors["own"], 0.6)  # told nothing: 0.67, since a third of the scenes stay


    def test_what_a_scene_is_trained_on_is_its_own(self):
        """Every scene carries its number in all it holds: they have to come to the step together."""
        number = torch.arange(1.0, 301.0)
        each = number[:, None, None].expand(300, 64, 2)
        data = {
            "look": each, "later": 3 * each, "horizon": number, "true": each, "own": 0 * each,
            "far": torch.zeros(300, 64, 1, dtype=torch.bool), "pixels": each,
        }  # fmt: skip
        seen = []

        class Watch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x, velocity, seconds):
                seen.append((x[:, 0, 0], velocity[:, 0, 0], seconds))
                return self.scale * x

        step = leaks.fit(Watch(), data, "look", "true", torch.eye(2), 60, lr=0.1)
        for x, velocity, seconds in seen:
            self.assertTrue(torch.equal(x, seconds) and torch.equal(x, velocity))
        self.assertGreater(len({float(x) for x, _, _ in seen for x in x}), 250)  # drawn from all of them
        self.assertGreater(float(step.scale), 1.0)  # later less now is twice the number


class WhatIsRead(unittest.TestCase):
    def test_error(self):
        data = {"look": torch.zeros(2, 64, 3), "later": torch.ones(2, 64, 3)}
        self.assertEqual(leaks.error(torch.zeros(2, 64, 3), data), 1.0)
        self.assertEqual(leaks.error(torch.ones(2, 64, 3), data), 0.0)
        self.assertEqual(leaks.error(torch.full((2, 64, 3), 0.5), data), 0.25)

    def test_it_is_the_leak_test_s_number(self):
        """The step a model was trained with, read here and there on the same scenes."""
        for arm in ("S10", "S11", "S12"):
            model = model_of(arm)
            if arm == "S11":
                for carry in model.carries:
                    torch.nn.init.normal_(carry.weights, std=0.05)
            there = whichway.read(model, FLICKER, "cpu", 40, n_boot=3)
            found = leaks.judge(model, FLICKER, "cpu", 40)

            def its_own(data, model=model):
                with torch.no_grad():
                    return model.step(data["look"], data["m"], data["horizon"])[0] - data["look"]

            for twin in ("reversed", "speed"):
                wanted = there[twin]["all"]["reaches"]["value"]
                share, _ = leaks.reaches(its_own, found, twin)
                self.assertAlmostEqual(share, wanted, delta=2e-3 + 0.05 * abs(wanted))
            nothing, _ = leaks.reaches(lambda data: 0 * data["look"], found, "reversed")
            all_of_it, by_kind = leaks.reaches(lambda data: data["later"] - data["look"], found, "reversed")
            self.assertEqual(nothing, 0.0)
            self.assertAlmostEqual(all_of_it, 1.0, places=4)
            self.assertEqual(set(by_kind), set(leaks.KINDS))
            self.assertAlmostEqual(by_kind["inside"], 1.0, places=4)

    def test_what_the_later_picture_owes_to_the_anchor_frame(self):
        """By hand: a ground that moves across by 8 px a second, and an object that stands still or moves."""
        scenes = world.draw_scenes(2, generator(1))
        scenes.update(
            ground_velocity=torch.tensor([[8.0, 0.0], [0.0, 0.0]]),
            object_velocity=torch.tensor([[0.0, 0.0], [0.0, 16.0]]),
            has_object=torch.tensor([False, True]), centre=torch.full((2, 2), 32.0), radius=torch.full((2,), 10.0),
        )  # fmt: skip
        was_there, on = leaks.known(scenes, 1.0)
        self.assertFalse(bool(was_there[0, :, :8].any()))  # came in from the left
        self.assertTrue(bool(was_there[0, :, 8:].all()))
        self.assertFalse(bool(on[0].any()))
        self.assertTrue(bool(on[1, 48, 32]) and bool(was_there[1, 48, 32]))  # the object, 16 px further down
        self.assertFalse(bool(was_there[1, 28, 32]))  # what it stood on, never seen
        self.assertTrue(bool(was_there[1, 5, 5]))

    def test_the_ceiling_and_the_kinds(self):
        found = leaks.judge(model_of(), FLICKER, "cpu", 60)
        for twin in ("reversed", "speed"):
            most, on = leaks.ceiling(found, twin)
            self.assertTrue(0.75 < most < 0.95, (twin, most))
            self.assertAlmostEqual(sum(on.values()), 1.0, places=6)
            self.assertGreater(on["inside"], on["object"])
        each = leaks.kinds(found["itself"][2], found["reversed"][2])
        self.assertTrue(bool((sum(some.int() for some in each.values()) == 1).all()))


class WhatAWrongLineWouldChange(unittest.TestCase):
    def test_the_fading_is_of_the_look_alone_and_needs_no_motion(self):
        g = generator(4)
        x, still, h = torch.randn((3, 64, 11), generator=g), torch.zeros(3, 64, 2), torch.tensor([0.1, 0.4, 1.0])
        for kind in ("carry", "network"):
            torch.manual_seed(0)
            step = leaks.Step(kind, 11, 8, 8).eval()
            torch.nn.init.normal_(step.fade.matrix[-1].weight, std=0.1)
            other = torch.cat([x[..., :8], torch.randn((3, 64, 3), generator=g)], dim=2)
            with torch.no_grad():
                faded = step(x, still, h)
                self.assertGreater(float(faded.abs().max()), 1e-2, kind)
                self.assertTrue(torch.allclose(step(other, still, h), faded, atol=1e-6), kind)
                own = step.fade(x[..., :8], h) - step.fade(x[..., :8], 0 * h)
                self.assertTrue(torch.allclose(faded, own, atol=1e-5), kind)

    def test_an_error_is_over_that_of_no_change(self):
        data = {"look": torch.ones(2, 64, 3), "later": torch.full((2, 64, 3), 4.0)}
        self.assertEqual(leaks.error(torch.zeros(2, 64, 3), data), 1.0)
        self.assertAlmostEqual(leaks.error(torch.full((2, 64, 3), 1.5), data), 0.25)

    def test_an_object_that_was_outside_is_new(self):
        scenes = world.draw_scenes(1, generator(1))
        scenes.update(
            ground_velocity=torch.zeros(1, 2), object_velocity=torch.tensor([[40.0, 0.0]]),
            has_object=torch.tensor([True]), centre=torch.tensor([[-8.0, 32.0]]), radius=torch.tensor([10.0]),
        )  # fmt: skip
        was_there, on = leaks.known(scenes, 1.0)  # its middle is at 32 then; from 40 on it was in the picture
        self.assertTrue(bool(on[0, 32, 30]) and not bool(was_there[0, 32, 30]))
        self.assertTrue(bool(on[0, 32, 41]) and bool(was_there[0, 32, 41]))

    def test_the_kinds_by_hand(self):
        here = {"new": torch.tensor([[0.0, 0.3, 0.2, 0.0]]), "object": torch.tensor([[False, True, True, False]])}
        there = {"new": torch.tensor([[0.0, 0.0, 0.1, 0.25]]), "object": torch.tensor([[False, False, False, False]])}
        each = {kind: some[0].tolist() for kind, some in leaks.kinds(here, there).items()}
        self.assertEqual(each["inside"], [True, False, False, False])
        self.assertEqual(each["object"], [False, False, True, False])
        self.assertEqual(each["new"], [False, True, False, True])

    def test_a_scene_is_read_with_the_map_fitted_on_the_others(self):
        """Even scenes hold ones and odd ones threes, and the map is made that number: evens have to be read by 3."""
        look = torch.tensor([1.0, 3.0]).repeat(2)[:, None, None].expand(4, 64, 2).clone()
        even = torch.tensor([1.0, 0.0]).repeat(2)[:, None, None].expand(4, 64, 2)
        part = {
            "look": look, "pixels": look, "new": torch.zeros(4, 64), "object": torch.zeros(4, 64, dtype=torch.bool),
        }  # fmt: skip
        one = {**part, "shown": torch.ones(4, 64, 2), "later": torch.ones(4, 64, 2), "say": even}
        two = {**part, "shown": torch.zeros(4, 64, 2), "later": torch.zeros(4, 64, 2), "say": 0 * even}
        with mock.patch.object(whichway, "readout", lambda x, y: float(x.mean()) * torch.eye(2).double()):
            share, by_kind = leaks.reaches(lambda data: data["say"], {"itself": [one], "reversed": [two]}, "reversed")
        self.assertAlmostEqual(share, 3.0 / 4.0)  # the evens' 3 over the evens' 3 and the odds' 1
        self.assertAlmostEqual(by_kind["inside"], 3.0 / 4.0)

    def test_what_is_fitted_on_is_not_what_is_read(self):
        model, seeds, real = model_of(), [], leaks.pool

        def pool(model, n, flicker, device, seed, batch=500):
            seeds.append(seed)
            return real(model, 30, flicker, device, seed, batch)

        judged = []
        with (
            mock.patch.object(leaks, "pool", pool),
            mock.patch.object(leaks, "judge", lambda *given: judged.append(1) or leaks_judge(*given, n_scenes=12)),
        ):
            found = leaks.read(model, FLICKER, "cpu", (1, 2), 30, cases=())
        self.assertEqual(len({*seeds, readings.SCENES_SEED, readings.SCENES_SEED + 1}), 4)
        new = real(model, 30, FLICKER, "cpu", seeds[1])
        with torch.no_grad():
            change = model.step(new["look"], new["m"], new["horizon"])[0] - new["look"]
        self.assertAlmostEqual(found["as trained"]["error"], leaks.error(change, new), places=4)


class TheCommand(unittest.TestCase):
    def test_a_saved_run_is_read_and_nothing_of_it_is_trained(self):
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
            for arm in ("S10", "S8"):
                train.main(["--arm", arm, "--out", folder, "--flicker", "0.5", "0.0625", *size], log=lambda line: None)
            where = Path(folder) / "frame-S10-flicker0.5-memory62.5ms-seed0"
            before = (where / "model.pt").read_bytes()
            lines, real = [], leaks.judge
            with (
                mock.patch.object(leaks, "judge", lambda *given: real(*given, n_scenes=12)),
                mock.patch.object(leaks, "BATCH", 8),
            ):
                given = ["--runs", folder, "--arm", "S10", "--updates", "2", "3", "--scenes", "20", "--device", "cpu"]
                self.assertEqual(leaks.main(given, log=lines.append), 0)
            self.assertEqual((where / "model.pt").read_bytes(), before)
            written = json.loads((where / "leaks_20_2_3.json").read_text())
            self.assertEqual(len(written["cases"]), len(leaks.CASES))
            self.assertEqual([case["updates"] for case in written["cases"]], [3 if c[3] else 2 for c in leaks.CASES])
            self.assertEqual((written["complete"], written["scenes"], written["updates"]), (True, 20, [2, 3]))
            self.assertEqual(set(written["as trained"]), {"error", "reversed", "speed", "kinds"})
            self.assertEqual(set(written["ceiling"]), {"reversed", "speed"})
            self.assertEqual(list((Path(folder) / "frame-S8-flicker0.5-memory62.5ms-seed0").glob("leaks*")), [])
            self.assertIn("LEAKS DONE, 1 runs, 0 failed", lines[-1])

            with mock.patch.object(leaks, "read", side_effect=AssertionError("made again")):
                self.assertEqual(leaks.main(given, log=lines.append), 0)
            self.assertIn("not made again", lines[-2])
            for wrong in (["--runs", folder, "--arm", "S99"], ["--runs", folder + "/none", "--arm", "S10"]):
                self.assertEqual(leaks.main(wrong, log=lines.append), 1)
                self.assertIn("NOTHING READ", lines[-2])

    def test_what_was_read_before_a_crash_is_kept(self):
        kept, real, calls = [], leaks.fit, []

        def fit(*given, **how):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("the machine stopped")
            return real(*given, **how)

        with (
            mock.patch.object(leaks, "fit", fit),
            mock.patch.object(leaks, "judge", lambda *given: leaks_judge(*given, n_scenes=12)),
            mock.patch.object(leaks, "BATCH", 8),
            self.assertRaises(RuntimeError),
        ):
            leaks.read(model_of(), FLICKER, "cpu", (1, 2), 20, keep=lambda found: kept.append(json.dumps(found)))
        last = json.loads(kept[-1])
        self.assertEqual((len(last["cases"]), last["complete"]), (2, False))

    def test_every_case_is_trained_and_read_as_it_is_named(self):
        model, fitted, read, real, pools = model_of(), [], [], leaks.pool, []

        def pool(model, n, *rest):
            pools.append(real(model, 30, *rest))
            return pools[-1]

        def fit(step, data, given, velocity, turn, updates, lr):
            fitted.append((step.kind, given, velocity, updates, lr))
            self.assertIs(data, pools[0])
            self.assertTrue(torch.equal(turn, leaks.axes(pools[0])))

        def said(step, data, given, velocity, turn):
            self.assertIsNot(data, pools[0])  # never read on what it was fitted on
            self.assertTrue(torch.equal(turn, leaks.axes(pools[0])))
            read.append((step.kind, given, velocity))
            return 0 * data["look"]

        with (
            mock.patch.object(leaks, "pool", pool),
            mock.patch.object(leaks, "fit", fit),
            mock.patch.object(leaks, "said", said),
            mock.patch.object(leaks, "judge", lambda *given: leaks_judge(*given, n_scenes=12)),
        ):
            found = leaks.read(model, FLICKER, "cpu", (7, 9), 30)
        self.assertEqual(fitted, [(k, x, v, 9 if long else 7, lr) for k, x, v, long, lr in leaks.CASES])
        self.assertEqual(list(dict.fromkeys(read)), list(dict.fromkeys(case[:3] for case in leaks.CASES)))
        named = [(c["step"], c["given"], c["velocity"], c["updates"], c["rate"]) for c in found["cases"]]
        self.assertEqual(named, fitted)
        self.assertEqual({case["error"] for case in found["cases"]}, {1.0})


if __name__ == "__main__":
    unittest.main()
