# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Step 1 of V3_STRING/STATE_AND_STEP_DESIGN.md: the flicker, the velocity
vector read from features, the start that holds the other frame, and gate W,
each on cases whose answer is known."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms, gate, readings, start, vector, world


def generator(seed=0):
    return torch.Generator(device="cpu").manual_seed(seed)


def scenes_of(n, seed=0, **changes):
    scenes = world.draw_scenes(n, generator(seed))
    scenes.update(changes)
    return scenes


def correlation(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float((a * b).mean() / (a.square().mean() * b.square().mean()).sqrt())


class Flicker(unittest.TestCase):
    def test_two_times_correlate_by_how_far_apart_they_are_and_by_nothing_else(self):
        n, memory = 300, 0.1
        times = torch.tensor([[0.05, -0.2, 0.0, -0.05]] * n)  # in no order
        scenes = world.draw_flicker(scenes_of(n), times, 0.5, memory, generator(1))
        at = {t: world.flicker_at(scenes, torch.full((n,), t)) for t in (0.05, -0.2, 0.0, -0.05)}
        for a in at:
            self.assertAlmostEqual(float(at[a].std()), 0.5, delta=0.01)
            for b in at:
                self.assertAlmostEqual(correlation(at[a], at[b]), math.exp(-abs(a - b) / memory), delta=0.02)
        # no memory of how it was changing: given the frame at 0, the one before it says nothing of the next
        now, before, later = (at[t].flatten().double() for t in (0.0, -0.05, 0.05))
        weights = torch.linalg.lstsq(torch.stack([now, before], dim=1), later).solution
        self.assertAlmostEqual(float(weights[0]), math.exp(-0.5), delta=0.02)
        self.assertAlmostEqual(float(weights[1]), 0.0, delta=0.02)

    def test_scenes_may_have_times_of_their_own_and_the_same_time_twice(self):
        n = 200
        first = torch.linspace(-0.25, -0.02, n)
        times = torch.stack([first, torch.zeros(n), first], dim=1)
        scenes = world.draw_flicker(scenes_of(n), times, 0.5, 0.1, generator(2))
        one, now = world.flicker_at(scenes, first), world.flicker_at(scenes, torch.zeros(n))
        near, far = first > -0.05, first < -0.2
        self.assertGreater(correlation(one[near], now[near]), 0.6)
        self.assertLess(correlation(one[far], now[far]), 0.2)
        self.assertTrue(torch.isfinite(scenes["flicker"]).all())
        self.assertTrue(torch.allclose(scenes["flicker"][:, 0], scenes["flicker"][:, 1]))  # `first`, twice

    def test_it_is_finer_than_any_scene_and_has_no_colour(self):
        scenes = world.draw_flicker(scenes_of(3), torch.zeros(3, 1), 0.5, 0.1, generator())
        spectrum = torch.fft.rfft2(scenes["flicker"][:, 0])
        fy, fx = torch.fft.fftfreq(world.FRAME)[:, None], torch.fft.rfftfreq(world.FRAME)[None, :]
        radius = torch.sqrt(fx**2 + fy**2)
        outside = (radius < world.FLICKER_BAND[0]) | (radius > world.FLICKER_BAND[1])
        self.assertLess(spectrum[..., outside].abs().max().item(), 1e-2)
        self.assertGreater(world.FLICKER_BAND[0], world.CUTOFF)

    def test_it_lies_over_the_picture_and_stays_where_it_is(self):
        n = 5
        plain = scenes_of(n)
        times = torch.tensor([[-0.1, 0.0]] * n)
        flickering = world.draw_flicker(plain, times, 0.5, 0.1, generator(3))
        added = world.render(flickering, times) - world.render(plain, times)
        for k in range(2):
            self.assertTrue(torch.allclose(added[:, :, k], world.flicker_at(flickering, times[:, k]), atol=1e-5))
        self.assertGreater(float(added.std()), 0.4)
        # what was given is as it was, and labels do not see it
        self.assertNotIn("flicker", plain)
        for a, b in zip(world.patch_labels(plain, times[:, 1], 8), world.patch_labels(flickering, times[:, 1], 8)):
            self.assertTrue(torch.equal(a, b))
        # scenes picked keep their own
        some = world.take(flickering, [3, 1])
        self.assertTrue(torch.allclose(world.render(some, times[:2]), world.render(flickering, times)[[3, 1]]))

    def test_it_can_only_be_drawn_at_the_times_it_was_made_for(self):
        scenes = world.draw_flicker(scenes_of(2), torch.tensor([[-0.1, 0.0]] * 2), 0.5, 0.1, generator())
        with self.assertRaisesRegex(ValueError, "not drawn at every time"):
            world.render(scenes, torch.tensor([[-0.1, 0.0], [-0.1, 0.01]]))
        for strength, memory in ((0.0, 0.1), (0.5, 0.0), (-1.0, 0.1)):
            with self.assertRaises(ValueError):
                world.draw_flicker(scenes_of(2), torch.zeros(2, 1), strength, memory, generator())


class OtherLook(unittest.TestCase):
    def test_the_motion_is_kept_and_the_look_is_not(self):
        scenes = world.draw_flicker(scenes_of(6), torch.zeros(6, 1), 0.5, 0.1, generator())
        other = world.other_look(scenes, generator(9))
        for key in ("ground_velocity", "object_velocity", "has_object", "centre", "radius"):
            self.assertTrue(torch.equal(other[key], scenes[key]), key)
        for key in ("ground", "object"):
            pictures = [torch.fft.irfft2(s[key], s=(world.CANVAS, world.CANVAS)) for s in (scenes, other)]
            pictures = [p - p.mean(dim=(2, 3), keepdim=True) for p in pictures]
            self.assertLess(abs(correlation(*pictures)), 0.1)
        self.assertNotIn("flicker", other)
        self.assertNotIn("flicker_times", other)

    def test_the_colour_of_what_a_patch_holds(self):
        flat = {"ground": [0.1, 0.2, 0.3], "object": [-1.0, 0.0, 2.0]}
        spectra = {
            k: torch.fft.rfft2(torch.tensor(c)[None, :, None, None].expand(1, 3, world.CANVAS, world.CANVAS))
            for k, c in flat.items()
        }
        colours = world.patch_colours(scenes_of(1, **spectra), torch.tensor([[0, 1, -1]]))
        wanted = torch.tensor([flat["ground"], flat["object"], [0.0] * 3])
        self.assertTrue(torch.allclose(colours[0], wanted, atol=1e-5))

    def test_patches_are_in_the_order_of_the_tokens(self):
        picture = torch.zeros(1, 2, 16, 16)
        picture[0, 1, 0:8, 8:16] = torch.arange(64.0).reshape(8, 8)  # first row, second column, second channel
        cut = world.patches(picture, 8)
        self.assertEqual(cut.shape, (1, 4, 128))
        self.assertTrue(torch.equal(cut[0, 1, 64:], torch.arange(64.0)))
        self.assertEqual(cut[0, [0, 2, 3]].abs().sum().item() + cut[0, 1, :64].abs().sum().item(), 0.0)


class Rows(unittest.TestCase):
    def test_still_patches_are_ground_at_rest(self):
        scenes = scenes_of(60)
        scene, place, velocity = readings.picked_rows(scenes, 8, 4, generator(), still=True)
        self.assertGreater(len(scene), 20)
        self.assertEqual(velocity.abs().sum().item(), 0.0)
        kind = world.patch_labels(scenes, torch.zeros(60), 8)[1][scene, place]
        self.assertTrue((kind == 0).all())  # and a rim, whose velocity is written as 0, is not among them
        self.assertTrue((readings.picked_rows(scenes, 8, 4, generator())[2].norm(dim=1) > 0).all())

    def test_the_times_a_flicker_is_drawn_at(self):
        frame = readings.flicker_times("frame", 2)
        self.assertTrue(torch.allclose(frame, torch.tensor([[-6.0, -4.0, -2.0, -1.0, 0.0]] * 2) / 24))
        pair = readings.flicker_times("pair", 1, (0, 1))
        self.assertTrue(torch.allclose(pair, torch.tensor([[0.0, 1.0]]) / 24))

    def test_a_flicker_changes_the_pictures_read_and_not_the_rows(self):
        for kind in ("frame", "pair"):
            model = arms.Model(kind, True, dim=16, depth=1)
            plain, fold, _ = readings.collect(model, n_scenes=12)
            flickering, other_fold, _ = readings.collect(model, n_scenes=12, flicker=(0.5, 0.1))
            for key in ("video", "point", "dx", "dy"):
                self.assertTrue(np.array_equal(plain[key], flickering[key]), key)
            self.assertTrue(np.array_equal(fold, other_fold))
            for pair in readings.PAIRS:
                self.assertGreater(np.abs(plain["x"][pair] - flickering["x"][pair]).max(), 1e-3)

    def test_the_flicker_read_with_is_the_one_asked_for(self):
        model = arms.Model("frame", False, dim=16, depth=1)
        with mock.patch.object(world, "draw_flicker", wraps=world.draw_flicker) as drawn:
            readings.collect(model, n_scenes=8, flicker=(0.3, 0.07))
        (_, times, strength, memory, _), _ = drawn.call_args
        self.assertEqual((strength, memory), (0.3, 0.07))
        self.assertTrue(torch.equal(times, readings.flicker_times("frame", 8)))

    def test_the_whole_reading_passes_the_flicker_on(self):
        model = arms.Model("frame", False, dim=16, depth=1)
        with mock.patch.object(readings, "collect", wraps=readings.collect) as seen:
            readings.read(model, n_scenes=40, n_boot=5, flicker=(0.5, 0.1))
            readings.read(model, n_scenes=40, n_boot=5)
        self.assertEqual([call.kwargs["flicker"] for call in seen.call_args_list], [(0.5, 0.1), None])


SCENES, EACH = 300, 4


def made_up(code, noise=0.02, seed=0):
    """Rows whose features are `code`(way [rows, 2], length [rows], pair) and noise."""
    rng = np.random.default_rng(seed)
    scene = np.repeat(np.arange(SCENES), EACH)
    length = np.exp(rng.uniform(np.log(2), np.log(24), SCENES))[scene]
    angle = rng.uniform(0, 2 * np.pi, SCENES)[scene]
    way = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    mix = rng.normal(size=(3, 6))
    x = {}
    for pair in vector.PAIRS:
        held = code(way, length, pair)
        x[pair] = held @ mix[: held.shape[1]]
        x[pair] = (x[pair] + noise * rng.normal(size=x[pair].shape)).astype(np.float32)
    return {"x": x, "video": scene, "dx": way[:, 0] * length, "dy": way[:, 1] * length}, scene % 5


class Vector(unittest.TestCase):
    def read(self, code, **how):
        rows, fold = made_up(code, **how)
        return vector.read(rows, fold, n_boot=60)

    def assertReads(self, report, share, degree, directions):
        for fitted, entry in report.items():
            self.assertTrue(entry["readable"], fitted)
            self.assertAlmostEqual(entry["share"]["value"], share, delta=0.08, msg=fitted)
            self.assertAlmostEqual(entry["slope"]["value"], share * degree, delta=0.04, msg=fitted)
            self.assertAlmostEqual(entry["degree"]["value"], degree, delta=0.08, msg=fitted)
            self.assertAlmostEqual(entry["directions"]["value"], directions, delta=0.06, msg=fitted)
            for key in ("slope", "degree", "share"):
                self.assertLessEqual(entry[key]["low"], entry[key]["value"] + 1e-9)
                self.assertGreaterEqual(entry[key]["high"], entry[key]["value"] - 1e-9)

    def test_a_velocity(self):
        report = self.read(lambda way, length, pair: way * length[:, None] / 10)
        self.assertReads(report, 0.0, 1.0, 1.0)
        for entry in report.values():
            for gain in entry["gain"].values():
                self.assertAlmostEqual(gain["value"], 1.0, delta=0.02)

    def test_a_displacement(self):
        report = self.read(lambda way, length, pair: way * length[:, None] * pair / 60)
        self.assertReads(report, 1.0, 1.0, 1.0)
        for pair in vector.PAIRS:  # fitted at 6 and used at `pair`, and the other way round
            self.assertAlmostEqual(report["6"]["gain"][str(pair)]["value"], pair / 6, delta=0.02)
            self.assertAlmostEqual(report[str(pair)]["gain"]["6"]["value"], 6 / pair, delta=0.03 * 6 / pair)
        # a gain far under the line at another gap is what is looked for, and does not make it unreadable
        self.assertLess(report["6"]["gain"]["1"]["value"], vector.READABLE)
        self.assertTrue(report["6"]["readable"])

    def test_the_square_root_of_speed_is_of_degree_a_half(self):
        self.assertReads(self.read(lambda way, length, pair: way * np.sqrt(length)[:, None] / 3), 0.0, 0.5, 1.0)
        # and of a displacement: a displacement code all the same, though its slope is a half
        self.assertReads(self.read(lambda way, length, pair: way * np.sqrt(length * pair)[:, None] / 6), 1.0, 0.5, 1.0)
        self.assertReads(self.read(lambda way, length, pair: way * (length * pair**0.5)[:, None] / 20), 0.5, 1.0, 1.0)

    def test_a_displacement_code_with_the_way_held_apart_is_not_called_free_of_the_gap(self):
        def start_code(way, length, pair):  # what `start.targets` asks of a token
            return np.concatenate([way, np.log2(length * pair / 6)[:, None] / 3], axis=1)

        for code in (start_code, lambda way, length, pair: way):
            for entry in self.read(code).values():
                self.assertAlmostEqual(entry["slope"]["value"], 0.0, delta=0.03)  # the slope alone would say it is
                self.assertAlmostEqual(entry["degree"]["value"], 0.0, delta=0.05)
                self.assertTrue(math.isnan(entry["share"]["value"]))
                self.assertGreater(min(gain["value"] for gain in entry["gain"].values()), vector.READABLE)
                self.assertFalse(entry["readable"])

    def test_the_degree_is_read_at_the_pair_fitted_at(self):
        report = self.read(lambda way, length, pair: way * length[:, None] ** (pair / 6) / 10, noise=0.002)
        self.assertFalse(report["1"]["readable"])  # a degree of a sixth
        self.assertTrue(report["4"]["readable"])
        for pair in vector.PAIRS:
            self.assertAlmostEqual(report[str(pair)]["degree"]["value"], pair / 6, delta=0.05)

    def test_one_direction_passes_everything_but_the_directions(self):
        self.assertReads(self.read(lambda way, length, pair: way[:, :1] * length[:, None] / 10), 0.0, 1.0, 0.0)

    def test_where_nothing_is_read_no_slope_is_given(self):
        for code in (lambda way, length, pair: 0 * way, lambda way, length, pair: length[:, None] / 10):
            for entry in self.read(code).values():
                self.assertFalse(entry["readable"])
                self.assertTrue(math.isnan(entry["slope"]["value"]))
                self.assertTrue(math.isnan(entry["share"]["value"]))
        self.assertIn("not given", vector.format_read(self.read(lambda way, length, pair: 0 * way)))
        # lost at one gap only: read at the others, and still no slope
        lost = self.read(lambda way, length, pair: way * length[:, None] / 10 * (pair != 1))
        self.assertTrue(lost["6"]["readable"])
        self.assertTrue(math.isnan(lost["6"]["slope"]["value"]))
        self.assertTrue(math.isnan(lost["6"]["share"]["value"]))
        self.assertAlmostEqual(lost["6"]["gain"]["1"]["value"], 0.0, delta=0.02)

    def test_a_row_is_answered_by_a_readout_that_did_not_see_its_scene(self):
        rng = np.random.default_rng(0)
        x, fold = rng.normal(size=(200, 150)), np.arange(200) % 5  # a readout could learn its own rows by heart
        y = rng.normal(size=(200, 2))
        self.assertLess(vector.r2(x, y, fold), 0.1)
        self.assertGreater(vector.r2(np.concatenate([y, x[:, :3]], axis=1), y, fold), 0.99)
        answers = vector.out_of_fold(x, y, fold, 5)
        changed = y.copy()
        changed[fold == 2] += 100.0
        again = vector.out_of_fold(x, changed, fold, 5)
        self.assertTrue(np.allclose(answers[fold == 2], again[fold == 2]))
        self.assertFalse(np.allclose(answers[fold == 1], again[fold == 1]))

    def test_every_scene_counts_the_same_in_the_gain(self):
        rows, fold = made_up(lambda way, length, pair: way * length[:, None] / 10)
        half = np.where(rows["video"][:, None] % 2 == 0, 1.0, 0.0)

        def answers(x, y, fold, n_folds, at=None):  # right in even scenes, 0 in odd ones
            return np.repeat((y * half)[:, None], len(at), axis=1)

        keep = (rows["video"] % 2 == 0) | (np.arange(len(fold)) % EACH == 0)  # odd scenes keep one row of four
        kept = {"x": {p: x[keep] for p, x in rows["x"].items()}, **{k: rows[k][keep] for k in ("video", "dx", "dy")}}
        half = half[keep]
        with mock.patch.object(vector, "out_of_fold", answers):
            report = vector.read(kept, fold[keep], n_boot=20)
        self.assertAlmostEqual(report["6"]["gain"]["6"]["value"], 0.5, places=6)

    def read_answers(self, scale):
        """A report on readouts that answer the true move times `scale`(scene [rows], pair)."""
        rows, fold = made_up(lambda way, length, pair: way)

        def answers(x, y, fold, n_folds, at=None):
            return np.stack([y * scale(rows["video"], pair)[:, None] for pair in vector.PAIRS], axis=1)

        with mock.patch.object(vector, "out_of_fold", answers):
            return vector.read(rows, fold, n_boot=60)

    def test_a_weak_gain_is_not_readable_however_right_its_degree(self):
        for size, readable in ((0.2, False), (0.3, True)):
            for entry in self.read_answers(lambda scene, pair: np.full(len(scene), size)).values():
                self.assertAlmostEqual(entry["degree"]["value"], 1.0, places=6)
                self.assertEqual(entry["readable"], readable)

    def test_a_gain_above_0_by_chance_gives_no_share(self):
        def scale(scene, pair):  # at 1 frame: +1.05 in half the scenes and -1 in the others, 0.025 in the mean
            return np.where(scene % 2 == 0, 1.05, -1.0) if pair == 1 else np.ones(len(scene))

        entry = self.read_answers(scale)["6"]
        self.assertAlmostEqual(entry["gain"]["1"]["value"], 0.025, places=6)
        self.assertLess(entry["gain"]["1"]["low"], 0.0)
        self.assertTrue(entry["readable"])
        for key in ("slope", "share"):
            self.assertTrue(math.isnan(entry[key]["value"]), key)

    def test_a_row_that_does_not_move_is_refused(self):
        rows, fold = made_up(lambda way, length, pair: way)
        rows["dx"][0] = rows["dy"][0] = 0.0
        with self.assertRaisesRegex(ValueError, "does not move"):
            vector.read(rows, fold)

    def test_what_changes_with_another_look(self):
        rng = np.random.default_rng(0)
        n, scene = 1200, np.repeat(np.arange(300), 4)
        motion, one, other = rng.normal(size=(3, n, 4))
        for look in (0.0, 1.0, 2.0):
            found = vector.swapped(5 + motion + look * one, 5 + motion + look * other, scene, n_boot=50)
            self.assertAlmostEqual(found["value"], look**2 / (1 + look**2), delta=0.03)
            self.assertLessEqual(found["low"], found["value"])
            self.assertGreaterEqual(found["high"], found["value"])
        self.assertAlmostEqual(vector.swapped(one, other, scene, n_boot=5)["value"], 1.0, delta=0.05)
        self.assertTrue(math.isnan(vector.swapped(one * 0, one * 0, scene, n_boot=5)["value"]))


class OtherFrame(torch.nn.Module):
    """A stand-in encoder whose token is what its patch shows in the OTHER
    frame, at one of three bands: all of it, the flicker's, or the scene's."""

    def __init__(self, kind, band, move=0.0):
        super().__init__()
        self.kind, self.band = kind, band
        self.encoder = type("E", (), {"patch_size": 8, "takes_frame_times": False})()

    def features(self, clip, times):
        other = clip[:, :, 0 if self.kind == "frame" else 1]
        if self.band != "all":
            spectrum = torch.fft.fft2(other)
            f = torch.fft.fftfreq(world.FRAME)
            fine = torch.sqrt(f[:, None] ** 2 + f[None] ** 2) >= world.FLICKER_BAND[0]
            other = torch.fft.ifft2(spectrum * (fine if self.band == "flicker" else ~fine)).real
        return world.patches(other, 8)


class Gate(unittest.TestCase):
    def measure(self, band, kind="frame", flicker=(0.5, 0.125), n=240):
        return gate.measure(OtherFrame(kind, band), flicker, n_scenes=n, n_boot=20)

    def test_without_a_flicker_still_patches_do_not_change(self):
        found = self.measure("all", flicker=None)
        self.assertEqual(sorted(found["pairs"]), sorted(gate.LEVJEPA))
        for entry in found["pairs"].values():
            self.assertLess(entry["ratio"], 0.1)  # not 0: the object may lie over a still patch at another time
            self.assertGreater(entry["moving"]["value"], 0.05)
        self.assertFalse(found["met"])
        self.assertNotIn("other_flicker", found)

    def test_tokens_that_hold_the_other_frames_flicker_pass_on_both_kinds(self):
        for kind in ("frame", "pair"):
            found = self.measure("flicker", kind)
            for name, entry in found["pairs"].items():
                self.assertAlmostEqual(entry["ratio"], 1.0, delta=0.15, msg=(kind, name))
            self.assertTrue(found["met"])
            self.assertGreater(found["other_flicker"], 0.95)
            self.assertLess(found["colour"], 0.1)
            for entry in found["swapped"].values():  # the flicker is drawn anew: nothing of the token is motion
                self.assertAlmostEqual(entry["value"], 1.0, delta=0.05)
            # how far it changes is what the flicker forgets in that time
            near, far = found["pairs"]["4-6"]["still"]["value"], found["pairs"]["1-6"]["still"]["value"]
            wanted = (1 - math.exp(-2 / 24 / 0.125)) / (1 - math.exp(-5 / 24 / 0.125))
            self.assertAlmostEqual(near / far, wanted, delta=0.05)

    def test_tokens_that_hold_the_other_frames_scene_do_not(self):
        found = self.measure("scene")
        self.assertLess(max(entry["ratio"] for entry in found["pairs"].values()), 0.1)
        self.assertFalse(found["met"])
        self.assertLess(found["other_flicker"], 0.1)
        self.assertGreater(found["colour"], 0.15)  # one patch of a texture gives its colour roughly
        for entry in found["swapped"].values():  # a token that is look and nothing else: all of it changes
            self.assertAlmostEqual(entry["value"], 1.0, delta=0.1)
        self.assertGreater(found["rows"], found["still_rows"])
        self.assertIn("does not pass", gate.format_measure(found))

    def test_every_pair_has_to_be_inside_the_line(self):
        def pairs(**changed):
            return {name: {"ratio": changed.get(name, 1.0)} for name in gate.LEVJEPA}

        self.assertTrue(gate.passes(pairs()))
        self.assertTrue(gate.passes({**pairs(), "1-2": {"ratio": 0.8}, "4-6": {"ratio": 1.4}}))
        for name in gate.LEVJEPA:
            for ratio in (0.79, 1.41, None, float("nan")):
                self.assertFalse(gate.passes({**pairs(), name: {"ratio": ratio}}), (name, ratio))
        self.assertTrue(gate.passes({name: {"ratio": ratio} for name, ratio in gate.LEVJEPA.items()}))

    def test_the_line_of_a_displacement_code(self):
        def short(low, high, least):
            return {"share": (low, high), "sensitivity": (least, 0.9)}

        self.assertTrue(gate.is_displacement_code(short(0.7, 1.3, 0.5)))
        for bad in ((0.69, 1.0, 0.8), (0.9, 1.31, 0.8), (0.9, 1.1, 0.49), (None, 1.0, 0.8), (0.9, 1.0, None)):
            self.assertFalse(gate.is_displacement_code(short(*bad)), bad)

    def test_the_setting_is_the_first_that_passes_both(self):
        def report(ratio=1.0, share=(0.9, 1.1)):
            return {
                "gate": {"pairs": {name: {"ratio": ratio} for name in gate.LEVJEPA}},
                "headline": {"share": share, "sensitivity": (0.8, 0.9)},
            }

        results = [("a", None), ("b", report(0.5)), ("c", report(share=(0.2, 1.0))), ("d", report()), ("e", report())]
        self.assertEqual(gate.chosen(results), "d")
        self.assertIsNone(gate.chosen(results[:3]))
        # the order fixed before the run: the smallest hold, then the longest memory
        self.assertEqual(gate.GRID, sorted(gate.GRID, key=lambda s: (s[0], -s[1])))
        self.assertEqual(len(set(gate.GRID)), 9)


class Start(unittest.TestCase):
    SMALL = "--batch 8 --dim 16 --depth 1 --device cpu --log-every 1"

    def test_what_the_token_is_fitted_to_besides_the_move(self):
        n = 4
        gap = torch.full((n,), 0.1)
        for kind, anchor, other in (("frame", 1, 0), ("pair", 0, 1)):
            times = arms.moment_times(kind, gap)
            scenes = world.draw_flicker(scenes_of(n), times, 0.5, 0.1, generator())
            clip = world.render(scenes, times)
            wanted = start.look_targets(scenes, clip, times, kind, 8)
            self.assertEqual(wanted.shape, (n, 64, 384))
            self.assertTrue(torch.equal(wanted[..., :192], world.patches(clip[:, :, anchor], 8)))
            self.assertTrue(torch.equal(wanted[..., 192:], world.patches(world.flicker_at(scenes, times[:, other]), 8)))
            self.assertEqual(times[0, anchor].item(), 0.0)

    def run_start(self, folder, extra, steps=2):
        real_read, real_measure, lines = readings.read, gate.measure, []
        self.read_with = []

        def read(model, device, **how):
            self.read_with.append(how["flicker"])
            return real_read(model, device, n_scenes=40, n_boot=5, **how)

        def measure(model, flicker, device):
            return real_measure(model, flicker, device, n_scenes=40, n_boot=5)

        with mock.patch.object(readings, "read", read), mock.patch.object(gate, "measure", measure):
            line = f"--seed 3 --steps {steps} {self.SMALL} --out {folder} {extra}"
            return start.main(line.split(), log=lines.append), lines

    def test_a_start_in_the_flickering_world(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines = self.run_start(folder, "--flicker 0.5 0.125 --hold 2")
            made = Path(folder) / "frame-start-flicker0.5-memory125ms-hold2-seed3"
            self.assertEqual(made.name, gate.folder_name("frame", 3, (0.5, 0.125), 2.0))
            written = json.loads((made / "report.json").read_text())
            self.assertEqual(sorted(written["gate"]["pairs"]), sorted(gate.LEVJEPA))
            self.assertIn("other_flicker", written["gate"])
            last = report["loss"][-1]
            self.assertAlmostEqual(last["loss"], last["move"] + last["own_patch"] + 2 * last["other_flicker"], places=4)
            self.assertIn("gate W", "\n".join(lines))
            self.assertEqual(self.read_with, [[0.5, 0.125]])  # the point-track reading sees the flicker too
            state = torch.load(made / "encoder.pt", weights_only=True)
            self.assertFalse(any(key.startswith("look") for key in state))  # the encoder alone is kept

    def test_without_one_it_is_the_start_it_was(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _ = self.run_start(folder, "")
            self.assertTrue((Path(folder) / "frame-start-seed3" / "encoder.pt").exists())
            self.assertNotIn("gate", report)
            self.assertEqual(self.read_with, [None])
            self.assertEqual(sorted(report["loss"][0]), ["loss", "update"])
            again, _ = self.run_start(folder, "--gate")
            self.assertEqual(again["loss"], report["loss"])
            self.assertNotIn("other_flicker", again["gate"])

    def test_the_other_frames_flicker_is_learned(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            report, _ = self.run_start(folder, "--flicker 0.5 1.0 --hold 8 --lr 0.003 --batch 16", steps=60)
        held = [entry["other_flicker"] for entry in report["loss"]]
        self.assertLess(np.mean(held[-5:]), 0.9 * np.mean(held[:5]))
        # a share of the flicker's own spread, not of a picture's: near 1 while little is held, where 0.25 is the most
        # that error could be were it not divided
        self.assertGreater(np.mean(held[-5:]), 0.5)
        self.assertLess(np.mean(held[-5:]), 1.1)


class Grid(unittest.TestCase):
    def test_the_command_of_a_setting_is_one_start_takes(self):
        seen = []
        with mock.patch.object(start, "train", side_effect=lambda args, log: seen.append(args) or (None, [], 0.0)):
            for setting in (None, gate.GRID[1]):
                line = gate.command("somewhere", 100, setting)
                self.assertEqual(line[1:3], ["-m", "app.rate_views.start"])
                with self.assertRaises(AttributeError):  # there is no model to read
                    start.main(line[3:], log=lambda text: None)
        self.assertEqual((seen[0].flicker, seen[0].gate, seen[0].seed), (None, True, 100))
        self.assertEqual([args.steps for args in seen], [gate.STEPS, gate.STEPS])
        self.assertEqual((seen[1].flicker, seen[1].hold), ([gate.STRENGTH, 0.125], 2.0))

    def test_the_grid_is_run_read_and_the_setting_named(self):
        good, lines, calls = (4.0, 0.25), [], []

        def go(command, log_path):
            calls.append(command)
            out = Path(command[command.index("--out") + 1])
            flicker, hold = None, None
            if "--flicker" in command:
                k = command.index("--flicker")
                flicker = (float(command[k + 1]), float(command[k + 2]))
                hold = float(command[command.index("--hold") + 1])
            ratio = 1.0 if flicker and hold >= good[0] else 0.3
            if (hold, flicker and flicker[1]) == (8.0, 0.125):
                return 1  # one that crashed
            folder = out / gate.folder_name("frame", 100, flicker, hold)
            folder.mkdir(parents=True)
            report = {
                "gate": {"pairs": {name: {"ratio": ratio} for name in gate.LEVJEPA}},
                "headline": {"share": [0.9, 1.1], "sensitivity": [0.7, 0.9]},
                "arguments": {"steps": gate.STEPS},
            }
            (folder / "report.json").write_text(json.dumps(report))
            return 0

        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(gate.main(["--out", folder], go=go, log=lines.append), 1)
            text = "\n".join(lines)
            self.assertEqual(len(calls), 10)
            self.assertIn("the setting by the rule: hold 4, memory 0.25 s, strength 0.5", text)
            self.assertRegex(text, r"hold 8, memory 125 ms +no report")
            self.assertRegex(text, r"no flicker +0.30.*gate W: no")
            self.assertIn("10 run or found, 1 with an exit code other than 0", text)
            calls.clear()
            gate.main(["--out", folder], go=go, log=lines.append)
            self.assertEqual(len(calls), 1)  # only the one that left no report is run again
        with tempfile.TemporaryDirectory() as folder:
            lines.clear()
            gate.main(["--out", folder], go=lambda command, log_path: 1, log=lines.append)
            self.assertIn("no setting passes both", "\n".join(lines))

    def test_a_start_made_another_way_is_not_taken_for_one_of_these(self):
        for report in ({"arguments": {"steps": gate.STEPS}}, {"gate": {}, "arguments": {"steps": 800}}):
            with tempfile.TemporaryDirectory() as folder:
                made = Path(folder) / "frame-start-seed100"
                made.mkdir()
                (made / "report.json").write_text(json.dumps(report))
                ran = mock.Mock(return_value=0)
                with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                    gate.main(["--out", folder], go=ran, log=lambda text: None)
                ran.assert_not_called()  # refused before anything is run or written over
                self.assertEqual(json.loads((made / "report.json").read_text()), report)


if __name__ == "__main__":
    unittest.main()
