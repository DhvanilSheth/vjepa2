# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""app/rate_views/whichway.py: from which part of a split state the step takes
the way things move.  Read on states whose answer is known."""

import json
import tempfile
import types
import unittest
import unittest.mock
from functools import partial
from pathlib import Path

import numpy as np
import torch

from app.rate_views import split, train, whichway, world

FLICKER = (0.5, 0.0625)
PIXELS = 3 * 8 * 8


class Known:
    """The look holds the picture now.  How it has changed since the frame
    before, as a rate, is held by the look for `share` of it and by m for the
    rest; the step carries on in a straight line, `says` times as far."""

    training = False
    encoder = types.SimpleNamespace(patch_size=8)

    def __init__(self, share, says=1.0, blank=False):
        self.share, self.says, self.blank, self.told = share, says, blank, []

    def eval(self):
        return self

    def train(self, mode):
        self.training = mode
        return self

    def features(self, clip, times):
        self.told.append(times)
        earlier, now = (world.patches(clip[:, :, k], 8) for k in (0, 1))
        return torch.cat([now, (now - earlier) / (times[:, 1] - times[:, 0])[:, None, None]], dim=2)

    def split(self, tokens):
        now, rate = tokens.split(PIXELS, dim=2)
        if self.blank:
            now = torch.zeros_like(now)
        return torch.cat([now, self.share * rate], dim=2), (1 - self.share) * rate

    def state(self, clip, times):
        return self.split(self.features(clip, times))

    def step(self, a, m, horizon):
        now, rate = a.split(PIXELS, dim=2)
        return torch.cat([now + self.says * (rate + m) * horizon[:, None, None], rate], dim=2), m


class Shifts:
    """A step without fault on scenes of a ground alone.  The look holds the
    picture now and how fast it moves, m which way."""

    training = False
    encoder = types.SimpleNamespace(patch_size=8)

    def eval(self):
        return self

    def train(self, mode):
        return self

    def render(self, scenes, times):
        self.scenes = {key: value for key, value in scenes.items() if not key.startswith("flicker")}
        self.velocity = scenes["ground_velocity"]
        return REAL(scenes, times)

    def picture(self, velocity, seconds):
        return world.patches(REAL({**self.scenes, "ground_velocity": velocity}, seconds[:, None])[:, :, 0], 8)

    def state(self, clip, times):
        speed = self.velocity.norm(dim=1)[:, None, None].expand(-1, 64, 1)
        way = self.velocity[:, None].expand(-1, 64, 2) / speed
        return torch.cat([world.patches(clip[:, :, 1], 8), speed], dim=2), way

    def step(self, a, m, horizon):
        moved = self.picture(a[:, 0, PIXELS:] * m[:, 0], horizon) - self.picture(self.velocity, 0 * horizon)
        return torch.cat([a[..., :PIXELS] + moved, a[..., PIXELS:]], dim=2), m


REAL = world.render


def read(model, n_scenes=80):
    return whichway.read(model, FLICKER, "cpu", n_scenes, n_boot=50)


class TheTwin(unittest.TestCase):
    def test_it_is_the_same_picture_at_time_0_only(self):
        generator = torch.Generator().manual_seed(1)
        scenes = world.draw_scenes(12, generator)
        times = torch.tensor([-0.125, 0.0, 0.125]).expand(12, -1)
        scenes = world.draw_flicker(scenes, times, *FLICKER, generator)
        one, two = world.render(scenes, times), world.render(whichway.turned_round(scenes), times)
        self.assertTrue(torch.equal(one[:, :, 1], two[:, :, 1]))
        for k in (0, 2):
            self.assertGreater(float((one[:, :, k] - two[:, :, k]).abs().mean()), 0.1)

    def test_so_are_the_other_two(self):
        generator = torch.Generator().manual_seed(1)
        scenes = world.draw_scenes(200, generator)
        times = torch.tensor([-0.125, 0.0, 0.125]).expand(200, -1)
        scenes = world.draw_flicker(scenes, times, *FLICKER, generator)
        one = world.render(scenes, times)
        self.assertEqual(list(whichway.TWINS), ["reversed", "turned", "speed"])
        for name in ("turned", "speed"):
            twin = whichway.TWINS[name](scenes)
            two = world.render(twin, times)
            self.assertTrue(torch.equal(one[:, :, 1], two[:, :, 1]), name)
            self.assertGreater(float((one[:, :, 2] - two[:, :, 2]).abs().mean()), 0.1, name)
            for part in ("ground_velocity", "object_velocity"):
                before, after = scenes[part], twin[part]
                self.assertTrue(torch.equal(before.norm(dim=1) == 0, after.norm(dim=1) == 0))
                before, after = (v[before.norm(dim=1) > 0] for v in (before, after))
                sizes, along = (before.norm(dim=1), after.norm(dim=1)), (before * after).sum(dim=1)
                if name == "turned":
                    self.assertTrue(torch.allclose(*sizes, rtol=1e-4))
                    self.assertLess(float((along / sizes[0] ** 2).abs().max()), 1e-5)
                else:
                    self.assertTrue(torch.allclose(sizes[0] * sizes[1], torch.tensor(8.0 * 96.0), rtol=1e-4))
                    self.assertTrue(torch.allclose(along, sizes[0] * sizes[1], rtol=1e-4))

    def test_it_goes_back_the_way_the_scene_came(self):
        scenes = world.draw_scenes(12, torch.Generator().manual_seed(1))
        before, after = (torch.full((12, 1), at) for at in (-0.1, 0.1))
        one, two = world.render(scenes, after), world.render(whichway.turned_round(scenes), before)
        self.assertLess(float((one - two).abs().max()), 1e-4)


class WhereTheWayIs(unittest.TestCase):
    def test_the_look_the_motion_or_half_of_each(self):
        for share in (1.0, 0.0, 0.5):
            report = read(Known(share))
            for twin in ("reversed", "turned"):  # going on in a straight line is no good at another speed
                found = report[twin]["all"]
                self.assertAlmostEqual(found["from_look"]["value"], share, places=3, msg=twin)
                self.assertGreater(found["reaches"]["value"], whichway.LEAST, twin)
                self.assertAlmostEqual(found["could"]["value"], 1.0, delta=0.05)

    def test_how_fast_in_the_look_and_which_way_in_the_motion(self):
        """The reversed twin alone would call this state clean, which is why there are three."""
        model = Shifts()
        grounds = partial(world.draw_scenes, p_object=0.0)
        with (
            unittest.mock.patch.object(world, "render", model.render),
            unittest.mock.patch.object(world, "draw_scenes", grounds),
        ):
            report = read(model, 100)
        for twin, share in (("reversed", 0.0), ("turned", 0.0), ("speed", 1.0)):
            found = report[twin]["all"]
            self.assertAlmostEqual(found["reaches"]["value"], 1.0, delta=0.05, msg=twin)
            self.assertAlmostEqual(found["from_look"]["value"], share, delta=0.02, msg=twin)

    def test_a_step_that_knows_no_way_has_none_to_trace(self):
        for name, found in read(Known(0.5, says=0.0))["reversed"].items():
            self.assertEqual(found["follows"]["value"], 0.0, name)
            self.assertTrue(np.isnan(found["from_look"]["value"]), name)

    def test_a_weak_step_is_held_against_what_it_could_reach(self):
        """It says little and all of it from the look: 0.05 of the true difference itself asked too much."""
        found = read(Known(1.0, says=0.12))["reversed"]["all"]
        self.assertGreater(found["reaches"]["value"], whichway.LEAST)
        self.assertAlmostEqual(found["from_look"]["value"], 1.0, places=3)
        self.assertAlmostEqual(found["reaches"]["value"], found["follows"]["value"] / found["could"]["value"])
        self.assertTrue(np.isnan(read(Known(1.0, says=0.03))["reversed"]["all"]["from_look"]["value"]))

    def test_a_step_that_goes_the_wrong_way_is_not_called_one_that_knows_it(self):
        found = read(Known(1.0, says=-1.0))["reversed"]["all"]
        self.assertLess(found["follows"]["value"], 0)
        self.assertTrue(np.isnan(found["from_look"]["value"]))

    def test_a_look_that_holds_no_picture_could_not(self):
        found = read(Known(0.0, blank=True))["reversed"]["all"]
        self.assertAlmostEqual(found["could"]["value"], 0.0, places=6)

    def test_every_horizon_and_the_true_times_are_used(self):
        model = Known(1.0)
        report = read(model, 20)
        self.assertEqual(list(report), list(whichway.TWINS))
        for found in report.values():
            self.assertEqual(list(found), ["0.0625", "0.125", "0.25", "all"])
        told = torch.unique(torch.cat(model.told), dim=0)
        wanted = [(-1 / 6, 0.0)] + [(h - 1 / 8, h) for h in whichway.HORIZONS]
        self.assertTrue(torch.allclose(told, torch.tensor(sorted(wanted))))
        self.assertFalse(model.training)

    def test_the_summary_is_of_sums_and_not_of_scenes(self):
        same, cross, own, size = (np.array(x, dtype=float) for x in ([4, 0], [2, 0], [6, 0], [8, 2]))
        found = whichway.summary(same, cross, own, size, n_boot=20)
        self.assertAlmostEqual(found["follows"]["value"], 0.4)
        self.assertAlmostEqual(found["crossed"]["value"], 0.2)
        self.assertAlmostEqual(found["could"]["value"], 0.6)

    def test_the_readout_is_the_map_it_was_made_with(self):
        look = torch.randn((400, 5), generator=torch.Generator().manual_seed(0))
        by = torch.randn((5, 3), generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.allclose(whichway.readout(look, look @ by + 7).float(), by, atol=0.01))


class OnARun(unittest.TestCase):
    ARGS = "--steps 2 --batch 4 --dim 32 --depth 1 --width 8 --device cpu --flicker 0.5 0.0625".split()

    def test_a_saved_run_is_read_and_one_that_cannot_be_is_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            small = dict(n_scenes=8, n_boot=5)
            with unittest.mock.patch.object(train.readings, "read", return_value={}), \
                 unittest.mock.patch.object(train.readings, "headline", return_value={}), \
                 unittest.mock.patch.object(train.state, "read", return_value={}), \
                 unittest.mock.patch.object(train.state, "headline", return_value=None), \
                 unittest.mock.patch.object(train.state, "format_headline", return_value=""), \
                 unittest.mock.patch.object(train, "format_headline", return_value=""):  # fmt: skip
                for arm in ("S1", "A8", "S8"):
                    train.main(["--arm", arm, "--out", folder, *self.ARGS], log=lambda line: None)
            where = Path(folder) / "frame-S1-flicker0.5-memory62.5ms-seed0"
            model, report = train.saved_model(where)
            saved = torch.load(where / "model.pt", weights_only=True)
            self.assertIsInstance(model, split.Model)
            self.assertTrue(all(torch.equal(value, saved[key]) for key, value in model.state_dict().items()))
            self.assertEqual((report["arm"], model.training), ("S1", False))
            broken = Path(folder) / "frame-S2-broken"
            broken.mkdir()
            (broken / "model.pt").write_bytes(b"")
            lines, real = [], whichway.read
            with unittest.mock.patch.object(whichway, "read", lambda *given, **more: real(*given, **more, **small)):
                failed = whichway.main(["--runs", folder, "--device", "cpu"], log=lines.append)
            self.assertEqual(failed, 1)
            text = "\n".join(lines)
            self.assertIn("frame-A8-flicker0.5-memory62.5ms-seed0: a state in one part", text)
            self.assertIn("frame-S2-broken: FAILED", text)
            self.assertIn("WHICH WAY DONE, 1 failed", text)
            written = json.loads((where / "whichway.json").read_text())
            self.assertEqual(list(written), list(whichway.TWINS))
            self.assertIn("reversed", text)
            repaired = Path(folder) / "frame-S8-flicker0.5-memory62.5ms-seed0"
            self.assertFalse((where / "whichway_one_token.json").exists())  # S1 has one token as it is
            both = json.loads((repaired / "whichway_one_token.json").read_text())
            self.assertEqual(list(both), list(whichway.TWINS))
            self.assertEqual(text.count("both parts from one token"), 1)


if __name__ == "__main__":
    unittest.main()
