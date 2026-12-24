# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""evals/input_format_study/follow.py: following things by what they look like, on pictures and looks whose
answers are known."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import follow, pointtrack, reach, run

PATCH = 16


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def unit(x):
    return F.normalize(x, dim=-1)


def texture(height, width, seed=0, channels=3):
    """A smooth random picture [channels, height, width]."""
    noise = torch.randn((1, channels, height, width), generator=generator(seed))
    kernel = torch.ones(channels, 1, 5, 5) / 25
    smooth = F.conv2d(F.pad(noise, (4,) * 4, mode="circular"), kernel, groups=channels)
    smooth = F.conv2d(smooth, kernel, groups=channels)
    return smooth[0] / smooth.std()


def slid(steps, size=128, seed=0):
    """[T, 3, size, size]: a big texture seen through a window; what is seen moves by steps[t] [T, 2] (x, y), whole."""
    big = texture(size * 3, size * 3, seed)
    return torch.stack([big[:, size - y : 2 * size - y, size - x : 2 * size - x] for x, y in steps])


class Looks(unittest.TestCase):
    def test_the_look_at_a_point(self):
        looks = unit(torch.randn((2, 4, 4, 6), generator=generator()))
        frame = torch.tensor([1, 0, 1, 0])
        point = torch.tensor([[24.0, 40.0], [32.0, 8.0], [0.0, 0.0], [63.9, 63.9]])
        got = follow.look_at(looks, frame, point, PATCH)
        self.assertTrue(torch.allclose(got[0], looks[1, 2, 1], atol=1e-5))  # the middle of column 1, row 2
        self.assertTrue(torch.allclose(got[1], unit(looks[0, 0, 1] + looks[0, 0, 2]), atol=1e-5))  # between two
        self.assertTrue(torch.allclose(got[2], looks[1, 0, 0], atol=1e-5))
        self.assertTrue(torch.allclose(got[3], looks[0, 3, 3], atol=1e-5))
        quarter = follow.look_at(looks, torch.tensor([0]), torch.tensor([[8.0 + 4.0, 8.0 + 12.0]]), PATCH)[0]
        by_hand = 0.75 * (0.25 * looks[0, 0, 0] + 0.75 * looks[0, 1, 0]) + 0.25 * (
            0.25 * looks[0, 0, 1] + 0.75 * looks[0, 1, 1]
        )
        self.assertTrue(torch.allclose(quarter, unit(by_hand), atol=1e-5))

    def test_the_mean_of_a_place_is_of_the_other_videos(self):
        frames = torch.randn((5, 4, 3), generator=generator())
        got = follow.places(frames)
        self.assertTrue(torch.allclose(got[2], frames[[0, 1, 3, 4]].mean(dim=0), atol=1e-6))
        with self.assertRaises(ValueError):
            follow.places(frames[:1])
        looks = follow.as_looks(frames, got[0])
        self.assertEqual(looks.shape, (5, 2, 2, 3))
        self.assertTrue(torch.allclose(looks[3, 1, 0], unit(frames[3, 2] - got[0, 2]), atol=1e-6))
        with self.assertRaises(ValueError):
            follow.as_looks(torch.zeros(1, 5, 3), 0.0)

    def test_the_least_to_a_part_of_a_cell(self):
        y, x = torch.meshgrid(torch.arange(9.0), torch.arange(11.0), indexing="ij")
        cost = torch.stack([(x - 4.3) ** 2 + 2 * (y - 6.8) ** 2, (x - 0.2) ** 2 + (y - 8.0) ** 2])
        value, gx, gy = follow._best(cost)
        self.assertAlmostEqual(float(gx[0]), 4.3, places=4)
        self.assertAlmostEqual(float(gy[0]), 6.8, places=4)
        self.assertEqual((float(gx[1]), float(gy[1])), (0.0, 8.0))  # nothing beside it on one side: the cell itself
        self.assertAlmostEqual(float(value[0]), 0.3**2 + 2 * 0.2**2, places=4)
        blocked = cost[:1].clone()
        blocked[0, :, 5] = float("inf")
        self.assertEqual(float(follow._best(blocked)[1][0]), 4.0)


class ThePath(unittest.TestCase):
    def world(self, n_frames=30, grid=8):
        """Looks that slide by one patch every 6 frames to the right, and two points that go with them."""
        strip = unit(torch.randn((grid, 40, 32), generator=generator(3)))
        column = [t // 6 for t in range(n_frames)]
        looks = torch.stack([strip[:, 20 - c : 20 - c + grid] for c in column])
        x = np.array([8.0 + 16 * c for c in column])
        tracks = np.stack([np.stack([x, np.full(n_frames, 24.0)], 1), np.stack([x + 16, np.full(n_frames, 72.0)], 1)])
        return looks, tracks, np.ones((2, n_frames), dtype=bool)

    def test_the_look_goes_with_the_thing(self):
        looks, tracks, seen = self.world()
        rows = follow.path(looks, tracks, seen, PATCH, 3, np.random.default_rng(0))
        moved = rows["patches"] > 0.5
        np.testing.assert_allclose(rows["followed"], 1.0, atol=1e-5)
        np.testing.assert_allclose(rows["watched"][~moved], 1.0, atol=1e-5)
        self.assertLess(np.abs(rows["watched"][moved]).mean(), 0.4)
        self.assertLess(np.abs(rows["other"]).mean(), 0.4)
        self.assertEqual(set(rows["lag"]), {1, 2, 4, 6, 12, 24})  # 48 frames later there is none
        # a start every 3 frames, for each lag and each of the two points
        self.assertEqual(int((rows["lag"] == 24).sum()), 2 * 2)
        np.testing.assert_allclose(rows["patches"][rows["lag"] == 6], 1.0)

    def test_the_other_point_is_never_the_point_itself_nor_one_out_of_sight(self):
        looks, tracks, seen = self.world()
        third = np.full((1, 30, 2), 100.0)
        tracks, seen = np.concatenate([tracks, third]), np.concatenate([seen, np.zeros((1, 30), dtype=bool)])
        asked, real = [], follow.look_at

        def note(looks, frame, where, patch):
            asked.append(where.numpy().copy())
            return real(looks, frame, where, patch)

        with mock.patch.object(follow, "look_at", note):
            follow.path(looks, tracks, seen, PATCH, 1, np.random.default_rng(0))
        # the look now, the same with the place left in, that one later at both places, and the three that are read
        for now, _, _, _, later, watched, other in zip(*[iter(asked)] * 7):
            np.testing.assert_array_equal(now, watched)
            self.assertTrue((np.abs(later - other).sum(axis=1) > 1).all())
            self.assertFalse((other == 100.0).any())
        alone = follow.path(looks, tracks[:1], seen[:1], PATCH, 1, np.random.default_rng(0))
        self.assertTrue(np.isnan(alone["other"]).all() and np.isfinite(alone["followed"]).all())

    def test_only_frames_in_which_it_is_seen(self):
        looks, tracks, seen = self.world()
        seen[:, 10:20] = False
        rows = follow.path(looks, tracks, seen, PATCH, 1, np.random.default_rng(0))
        both = [t for t in range(18) if not 10 <= t < 20 and not 10 <= t + 12 < 20]
        self.assertEqual(int((rows["lag"] == 12).sum()), 2 * len(both))


class TheMatch(unittest.TestCase):
    def test_tokens(self):
        strip = unit(torch.randn((30, 30, 32), generator=generator(1)))
        looks = torch.stack([strip[10:20, 10:20], strip[10 + 2 : 20 + 2, 10 - 3 : 20 - 3]])  # right by 3, up by 2
        point = torch.tensor([[72.0, 72.0], [88.0, 56.0]])
        place, alike = follow.match_tokens(looks, torch.tensor([1, 1]), point, torch.tensor([0, 0]), PATCH, batch=1)
        self.assertTrue(torch.allclose(place, point + torch.tensor([[-48.0, 32.0]]), atol=3.0))
        self.assertTrue(torch.allclose(alike, torch.ones(2), atol=1e-4))
        with mock.patch.object(follow, "REACH", 2):
            place, alike = follow.match_tokens(looks, torch.tensor([1, 1]), point, torch.tensor([0, 0]), PATCH)
        self.assertTrue(bool(((place - point).norm(dim=1) <= 2.8 * PATCH).all()) and float(alike.max()) < 0.8)

    def test_pixels(self):
        frames = slid([(0, 0), (11, -7), (-90, 3)])
        point = torch.tensor([[60.0, 70.0], [70.5, 50.2], [40.0, 64.0]])
        first, then = torch.tensor([1, 1, 0]), torch.tensor([0, 0, 1])
        place, alike, back = follow.match(
            lambda f, p, o: follow.match_pixels(frames, f, p, o, PATCH, batch=2), first, point, then
        )
        wanted = point + torch.tensor([[-11.0, 7.0], [-11.0, 7.0], [11.0, -7.0]])
        self.assertTrue(torch.allclose(place, wanted, atol=0.15), place - wanted)
        self.assertTrue(bool((alike > 0.99).all()) and bool((back < 0.2).all()))
        # 6 patches of 16 are 96 pixels: 90 is found where it is in the picture
        far, _ = follow.match_pixels(frames, torch.tensor([2]), torch.tensor([[20.0, 60.0]]), torch.tensor([0]), PATCH)
        self.assertTrue(torch.allclose(far, torch.tensor([[110.0, 57.0]]), atol=0.2))

    def test_pixels_to_a_part_of_a_pixel_and_under_another_light(self):
        big = texture(400, 400, seed=5)
        half = 0.5 * (big + big.roll(1, dims=2))  # moved right by half a pixel, and blurred by it
        frames = torch.stack([big[:, 100:228, 100:228], 0.8 * half[:, 100:228, 100:228] + 3.0])
        point = torch.tensor([[64.0, 64.0], [50.0, 80.0]])
        place, _ = follow.match_pixels(frames, torch.tensor([1, 1]), point, torch.tensor([0, 0]), PATCH)
        self.assertTrue(torch.allclose(place, point + torch.tensor([[-0.5, 0.0]]), atol=0.2), place - point)

    def test_pixels_are_what_a_plain_search_finds(self):
        """Every move tried one after the other, by the words of the function, at the edge of the picture too."""
        frames = torch.stack([texture(64, 64, 1), texture(64, 64, 2)])
        frames[1] = 0.6 * frames[0].roll((3, 5), dims=(1, 2)) + 0.4 * frames[1]
        points = torch.tensor([[3.0, 30.0], [33.0, 41.0], [60.0, 5.0]])
        with mock.patch.object(follow, "REACH", 1):
            place, alike = follow.match_pixels(
                frames, torch.ones(3).long(), points, torch.zeros(3).long(), PATCH, batch=2
            )
        for point, got, like in zip(points, place, alike):
            x0, y0, best = int(point[0]) - 8, int(point[1]) - 8, (np.inf, 0, 0)
            at = [(y, x) for y in range(y0, y0 + 16) for x in range(x0, x0 + 16) if 0 <= y < 64 and 0 <= x < 64]
            own = torch.stack([frames[1][:, y, x] for y, x in at])
            spread = (own.square().mean(0) - own.mean(0).square()).mean()
            for dy in range(-16, 17):
                for dx in range(-16, 17):
                    both = [(y, x) for y, x in at if 0 <= y + dy < 64 and 0 <= x + dx < 64]
                    if len(both) < 128:
                        continue
                    d = torch.stack([frames[1][:, y, x] - frames[0][:, y + dy, x + dx] for y, x in both])
                    cost = float((d.square().mean(0) - d.mean(0).square()).mean() / spread)
                    best = min(best, (cost, dx, dy))
            self.assertAlmostEqual(1 - float(like), best[0], places=3)
            wanted = (point + torch.tensor(best[1:])).clamp(0, 64)
            self.assertLessEqual(float((got - wanted).abs().max()), 0.5 + 1e-3)

    def test_a_window_without_a_pattern_has_no_match(self):
        frames = slid([(0, 0), (5, 0)])
        frames[:, :, :, :50] = 1.0
        place, alike = follow.match_pixels(
            frames, torch.tensor([1, 1]), torch.tensor([[20.0, 60.0], [90.0, 60.0]]), torch.tensor([0, 0]), PATCH
        )
        self.assertEqual((place[0].tolist(), float(alike[0])), ([20.0, 60.0], 0.0))
        self.assertTrue(torch.allclose(place[1], torch.tensor([85.0, 60.0]), atol=0.2) and float(alike[1]) > 0.99)
        corner, none = follow.match_pixels(
            frames, torch.tensor([1]), torch.tensor([[127.5, 0.5]]), torch.tensor([0]), PATCH
        )
        self.assertEqual((corner[0].tolist(), float(none[0])), ([127.5, 0.5], 0.0))

    def test_it_knows_its_mistakes(self):
        random = np.random.default_rng(0)
        wrong, video = random.random(400) < 0.3, np.repeat(np.arange(8), 50)
        self.assertEqual(follow.knows(wrong * 1.0, wrong, video, n_boot=20)["value"], 1.0)
        self.assertEqual(follow.knows(-1.0 * wrong, wrong, video, n_boot=20)["value"], 0.0)
        self.assertEqual(follow.knows(np.zeros(400), wrong, video, n_boot=20)["value"], 0.5)
        score = np.round(random.normal(size=400) + wrong, 1)  # with ties
        pairs = score[wrong][:, None] - score[~wrong][None]
        found = follow.knows(score, wrong, video, n_boot=50)
        self.assertAlmostEqual(found["value"], ((pairs > 0) + 0.5 * (pairs == 0)).mean(), places=9)
        self.assertTrue(found["low"] < found["value"] < found["high"])
        self.assertIsNone(follow.knows(score, np.zeros(400, dtype=bool), video))


class TheMemory(unittest.TestCase):
    GRID = 12

    def world(self, place, look, seed=0, hidden=()):
        """Looks of a ground that stands still and of one thing, a patch in size, at place(t) [2] (column, row, whole)
        with the look look(t); not drawn in the frames `hidden`."""
        n = len(place)
        ground = unit(torch.randn((self.GRID, self.GRID, 64), generator=generator(seed)))
        looks = ground[None].repeat(n, 1, 1, 1)
        for t, (x, y) in enumerate(place):
            if t not in hidden:
                looks[t, y, x] = look(t)
        true = torch.tensor(place).float() * PATCH + PATCH / 2
        return looks, true

    def turning(self, a_turn, seed=9):
        """A look that goes round in a plane, `a_turn` radians a frame."""
        one, two = torch.linalg.qr(torch.randn((64, 2), generator=generator(seed)))[0].T
        return lambda t: np.cos(a_turn * t) * one + np.sin(a_turn * t) * two

    def errors(self, looks, true, start=0):
        places, sure = follow.follow(looks, torch.tensor([start]), true[start][None], PATCH)
        return {kind: (place[0] - true).norm(dim=1) for kind, place in zip(follow.KINDS, places)}, sure[:, 0]

    def test_a_thing_that_looks_the_same_is_followed_by_all(self):
        place = [(1 + t // 2, 2 + t // 3) for t in range(20)]
        errors, sure = self.errors(*self.world(place, self.turning(0.0)))
        for kind, error in errors.items():
            self.assertLess(float(error.max()), 5.0, kind)
        self.assertTrue(bool(sure[:, 1:].all()) and not bool(sure[:, 0].any()))

    def test_one_that_turns_is_lost_by_a_memory_that_stays_as_it_was(self):
        place = [(1 + t // 3, 2 + t // 4) for t in range(28)]
        errors, _ = self.errors(*self.world(place, self.turning(2 * np.pi / 28)))
        for foresee in (False, True):
            self.assertGreater(float(errors["first", foresee][14]), PATCH)  # half way round: its look is the opposite
            for memory in ("latest", "views"):
                self.assertLess(float(errors[memory, foresee].max()), 5.0, (memory, foresee))

    def test_it_is_foreseen_through_a_time_out_of_sight_only_with_its_velocity(self):
        place = [(1, 1 + 0 * t) if t < 0 else (t // 2, 5) for t in range(24)]
        looks, true = self.world(place, self.turning(0.0), hidden=range(10, 18))
        errors, sure = self.errors(looks, true)
        self.assertFalse(bool(sure[:, 10:18].any()))
        for memory in ("first", "latest", "blended", "views"):
            self.assertLess(float(errors[memory, True][17]), 2.0 * PATCH, memory)
            self.assertGreater(float(errors[memory, False][17]), 3 * PATCH, memory)
            self.assertLess(float(errors[memory, True][-1]), 5.0, memory)  # found again, by a memory left alone

    def test_nothing_is_written_when_it_is_not_sure(self):
        place = [(4, 4)] * 12
        looks, true = self.world(place, self.turning(0.0), hidden=range(3, 9))
        errors, sure = self.errors(looks, true)
        for kind, error in errors.items():
            self.assertLess(float(error[9:].max()), 2.0, kind)
            if kind[0] != "fixed":
                self.assertLess(float(error.max()), 4.0, kind)
        self.assertEqual(sure[0].tolist(), [False, True, True] + [False] * 6 + [True] * 3)

    def test_points_are_given_at_their_own_frame_and_each_kind_goes_its_own_way(self):
        place = [(1 + t // 3, 2 + t // 4) for t in range(28)]
        looks, true = self.world(place, self.turning(2 * np.pi / 28))
        both, _ = follow.follow(looks, torch.tensor([0, 6]), true[[0, 6]], PATCH)
        self.assertEqual(both.shape, (10, 2, 28, 2))
        self.assertTrue(bool((both[:, 1, :7] == true[6]).all()))
        for i, start in enumerate((0, 6)):
            alone, _ = follow.follow(looks, torch.tensor([start]), true[start][None], PATCH)
            self.assertTrue(torch.allclose(both[:, i], alone[:, 0], atol=1e-4))
        for k, kind in enumerate(follow.KINDS):
            single, _ = follow.follow(looks, torch.tensor([0]), true[:1], PATCH, kinds=(kind,))
            self.assertTrue(torch.allclose(both[k, 0], single[0, 0], atol=1e-4), kind)

    def test_more_views_than_there_is_room_for(self):
        """Many looks in turn, and the first again at the end: it was kept."""
        n = 40
        around = unit(torch.randn((n, 64), generator=generator(4)))
        steps = [around[0]]
        for t in range(1, n - 1):
            steps.append(unit(steps[-1] + 0.5 * around[t]))
        with mock.patch.object(follow, "KEEP", 5):
            looks, true = self.world([(5, 5)] * n, lambda t: steps[t] if t < n - 1 else steps[0])
            errors, sure = self.errors(looks, true)
        views = follow.KINDS.index(("views", True))
        self.assertTrue(bool(sure[views, 1:].all()))
        self.assertLess(float(errors["views", True].max()), 3.0)

    def test_hidden(self):
        seen = np.ones((3, 20), dtype=bool)
        seen[0, 5:11] = False  # six frames
        seen[1, 5:10] = False  # five
        seen[2, :8] = False  # before it was ever seen
        got = follow.was_hidden(seen, np.array([0, 0, 8]))
        self.assertEqual(got[0].tolist(), [False] * 11 + [True] * 9)
        self.assertFalse(got[1:].any())


class TheReports(unittest.TestCase):
    def test_the_mean_is_the_test_s_own(self):
        random = np.random.default_rng(0)
        values, video, some = random.normal(size=500), random.integers(0, 9, 500), random.random(500) < 0.6
        mine = follow._mean(values, video, some, 200, 3)
        its = pointtrack._ratio(values, np.ones(500), video, some, 200, 3)
        for key in ("value", "low", "high"):
            self.assertAlmostEqual(mine[key], its[key], places=12)
        self.assertTrue(np.isnan(follow._mean(values, video, np.zeros(500, dtype=bool), 20, 0)["value"]))

    def test_the_match_in_numbers(self):
        move = np.array([[8.0, 0.0], [0.0, 16.0], [32.0, 0.0], [3.0, 4.0]])
        found = np.array([[8.0, 0.0], [0.0, 8.0], [-32.0, 0.0], [0.0, 0.0]])
        rows = dict(move=move, found=found, patches=np.linalg.norm(move, axis=1) / 16, pair=np.ones(4))
        rows.update(alike=np.array([0.9, 0.8, 0.1, 0.7]), back=np.array([0.0, 1.0, 40.0, 2.0]), video=np.arange(4))
        report, more = follow.read_match(rows, 4.0, n_boot=20)
        self.assertEqual((report["wrong_is_over_px"], report["without_a_match"]), (4.0, 0))
        nothing = follow.read_match({**rows, "alike": np.array([0.9, 0.8, 0.1, 0.0])}, 4.0, n_boot=5)[0]
        self.assertEqual(nothing["without_a_match"], 1)
        self.assertEqual([r["rows"] for r in report["by_move"]], [0, 1, 1, 1, 1, 0])
        by = {r["from"]: r for r in report["by_move"]}
        self.assertEqual([by[k]["way"]["value"] for k in (0.25, 0.5, 1.0, 2.0)], [0.0, 1.0, 1.0, -1.0])
        self.assertEqual([by[k]["off"] for k in (0.5, 1.0, 2.0)], [0.0, 1.0, 0.0])
        self.assertEqual([by[k]["error"] for k in (0.25, 0.5, 1.0, 2.0)], [5.0, 0.0, 8.0, 64.0])
        self.assertEqual([by[k]["wrong"]["value"] for k in (0.25, 0.5, 1.0, 2.0)], [1.0, 0.0, 1.0, 1.0])
        self.assertEqual(report["knows_by_going_back"]["value"], 1.0)
        self.assertEqual(report["knows_by_likeness"]["value"], 1.0)
        self.assertEqual(report["wrong_of_the_trusted_half"]["value"], 0.5)
        self.assertAlmostEqual(more["off"][3], np.log2(5) + 2)

    def test_the_memory_in_numbers(self):
        n = 90
        error = np.full((11, n), 100.0)
        views = follow.KINDS.index(("views", True))
        error[views] = 1.5
        error[follow.KINDS.index(("latest", True)), :45] = 3.0
        error[10, ::2] = 0.5
        alike = np.linspace(1, 0, n)
        rows = dict(error=error, alike=alike, hidden=np.arange(n) >= 80, video=np.arange(n) % 6)
        rows["away"] = np.where(np.arange(n) >= 30, 1.0, 0.5)
        rows["sure"] = np.ones((10, n), dtype=bool)
        rows["sure"][follow.KINDS.index(("latest", True)), 45:75] = False
        report = follow.read_memory(rows, n_boot=30)
        self.assertEqual(report["rows"], {"all": 90, "moved": 60, "changed": 20, "unchanged": 20, "hidden": 10})
        self.assertAlmostEqual(report["ways"]["latest, foreseen"]["unchanged"]["followed"]["value"], 0.75)
        self.assertAlmostEqual(report["sure"]["latest, foreseen"]["on"]["value"], 1.0)
        self.assertAlmostEqual(report["sure"]["latest, foreseen"]["off"]["value"], 15 / 45)
        self.assertAlmostEqual(report["gains"]["over latest, foreseen"]["unchanged"]["value"], 0.25)
        self.assertAlmostEqual(report["ways"]["latest, foreseen"]["moved"]["within"]["value"], 0.6 * 15 / 60)
        self.assertAlmostEqual(report["ways"]["views, foreseen"]["all"]["within"]["value"], 0.8)
        self.assertAlmostEqual(report["ways"]["latest, foreseen"]["all"]["within"]["value"], 0.3)
        self.assertAlmostEqual(report["ways"]["latest, foreseen"]["changed"]["within"]["value"], 0.0)
        self.assertAlmostEqual(report["ways"]["latest, foreseen"]["all"]["followed"]["value"], 0.5)
        self.assertAlmostEqual(report["ways"]["still"]["all"]["within"]["value"], 0.5)
        self.assertAlmostEqual(report["gains"]["over latest, foreseen"]["changed"]["value"], 1.0)
        self.assertAlmostEqual(report["gains"]["over latest, foreseen"]["moved"]["value"], 0.75)
        self.assertAlmostEqual(report["gains"]["over first, foreseen"]["hidden"]["value"], 1.0)
        self.assertAlmostEqual(report["gains"]["over still"]["all"]["value"], 0.5)
        with self.assertRaises(ValueError):
            follow.read_memory({**rows, "error": error[:10]})

    def test_the_path_in_numbers(self):
        n = 40
        rows = dict(followed=np.full(n, 0.9), watched=np.full(n, 0.4), other=np.full(n, 0.1), lag=np.full(n, 12))
        rows.update(patches=np.where(np.arange(n) < 10, 0.1, 1.5), video=np.arange(n) % 5)
        rows["other"][::2] = np.nan
        rows["raw_over"] = np.full(n, -0.2)
        rows["watched"][30:35], rows["watched"][35:] = 0.9, 0.95
        report = follow.read_path(rows, n_boot=10)
        by = {r["from"]: r for r in report["by_move"]}
        self.assertEqual((by[0.0]["rows"], by[1.0]["rows"]), (10, 30))
        self.assertAlmostEqual(by[1.0]["over"]["value"], (20 * 0.5 - 5 * 0.05) / 30)
        self.assertAlmostEqual(by[1.0]["closer"]["value"], (20 + 2.5) / 30)
        self.assertAlmostEqual(by[1.0]["raw"]["value"], -0.2)
        self.assertAlmostEqual(by[1.0]["other"]["value"], 0.1)
        lag = {r["frames"]: r["rows"] for r in report["by_lag"]}
        self.assertEqual((lag[12], lag[6]), (30, 0))  # under a patch is not among them


class PatchLooks(torch.nn.Module):
    """A frozen encoder that is known: a token is a random map of the colours of the four quarters of its own patch,
    and of its place."""

    def __init__(self, tubelet=2, place=5.0):
        super().__init__()
        self.tubelet = tubelet
        self.register_buffer("map", torch.randn((12, 48), generator=generator(7)))
        self.register_buffer("where", place * torch.randn((1024, 48), generator=generator(8)))

    def forward(self, clip, *_):
        b, _, t, height, width = clip.shape
        each = clip.transpose(1, 2).reshape(b * t, 3, height, width)
        x = F.unfold(F.avg_pool2d(each, 8), 2, stride=2).transpose(1, 2) @ self.map
        x = (x + self.where[: x.shape[1]]).reshape(b, t, x.shape[1], -1)
        return x.mean(dim=1) if self.tubelet == 2 else x.flatten(1, 2)


class WhatAWrongLineWouldChange(unittest.TestCase):
    memory = TheMemory()

    def test_it_is_looked_for_near_where_it_is_foreseen_and_not_everywhere(self):
        """Out of sight, while its twin stands six patches away."""
        look = self.memory.turning(0.0)
        looks, true = self.memory.world([(2, 5)] * 8, look, hidden=range(3, 8))
        looks[3:, 5, 8] = look(0)
        errors, _ = self.memory.errors(looks, true)
        for kind, error in errors.items():
            if kind[0] != "fixed":  # which goes to something every time, but never further than it looks
                self.assertLess(float(error[:7].max()), PATCH, kind)
        places, _ = follow.follow(looks, torch.tensor([0]), true[:1], PATCH, kinds=(("fixed", False),))
        self.assertLess(float(places[0, 0].diff(dim=0).norm(dim=1).max()), 3.3 * PATCH)

    def test_the_velocity_is_put_right_by_the_miss_over_the_time_out_of_sight(self):
        """By hand: right by one patch a frame, out of sight for three frames, and found two patches past it."""
        look, where = self.memory.turning(0.0), [0, 1, 2, 3, 3, 3, 3, 9, 9, 9]
        looks, true = self.memory.world([(x, 5) for x in where], look, hidden=(4, 5, 6, 8, 9))
        places, sure = follow.follow(looks, torch.tensor([0]), true[:1], PATCH, kinds=(("first", True),))
        self.assertEqual(sure[0, 0].tolist(), [False, True, True, True, False, False, False, True, False, False])
        speed, at = 0.0, 8.0
        for t in range(1, 10):
            ahead, seen_at = min(at + speed, 191.999), where[t] * 16 + 8.0
            if t in (4, 5, 6, 8, 9):
                at, speed = ahead, 0.9 * speed
            else:
                gone = {7: 4}.get(t, 1)
                at, speed = seen_at, speed + 0.3 * (seen_at - ahead) / gone
            self.assertAlmostEqual(float(places[0, 0, t, 0]), at, delta=0.6, msg=str(t))

    def test_every_look_has_the_floor_of_its_own_frame(self):
        """A thing that turns into the look of a place far off: sure by the floor of its first look, not by its own."""
        change = 6
        ground = unit(torch.randn((12, 12, 64), generator=generator(0)))
        one, two = unit(torch.randn((2, 64), generator=generator(1)))
        looks = ground[None].repeat(10, 1, 1, 1)
        for t in range(10):
            looks[t, 5, 5] = unit((1 - t / change) * one + (t / change) * two) if t <= change else two
        looks[:, 1, 10] = unit(two + 0.2 * one)  # a place far off that looks like what it becomes
        looks[8:, 5, 5] = ground[5, 5]  # and then it is gone: something a little like it is beside it
        looks[8:, 6, 6] = unit(two + 1.2 * ground[6, 6])
        kinds = (("latest", False), ("views", False), ("first", False))
        _, sure = follow.follow(looks, torch.tensor([0]), torch.tensor([[88.0, 88.0]]), PATCH, kinds=kinds)
        self.assertTrue(bool(sure[:2, 0, 1:5].all()))
        self.assertFalse(bool(sure[0, 0, 8:].any()))

    def test_the_views_are_held_to_the_first_look(self):
        """A place that is like a later view alone, and one that is less like it and like the first look too."""
        one, two, three = torch.linalg.qr(torch.randn((64, 3), generator=generator(6)))[0].T
        ground = unit(torch.randn((12, 12, 64), generator=generator(7)))
        looks = ground[None].repeat(8, 1, 1, 1)
        for t in range(6):
            looks[t, 5, 5] = unit(np.cos(0.25 * t) * one + np.sin(0.25 * t) * two)
        view = looks[5, 5, 5]
        looks[6:, 5, 5] = ground[5, 5]
        looks[6:, 5, 6], looks[6:, 5, 4] = view, unit(np.cos(0.4) * one + np.sin(0.4) * two + 0.01 * three)
        kinds = (("views", False), ("latest", False), ("first", False))
        places, _ = follow.follow(looks, torch.tensor([0]), torch.tensor([[88.0, 88.0]]), PATCH, kinds=kinds)
        self.assertLess(abs(float(places[0, 0, 6, 0]) - 72.0), 8.0)
        self.assertLess(abs(float(places[1, 0, 6, 0]) - 104.0), 8.0)

    def beside(self, *looks_there, floor=0.0):
        """Eight frames of a ground; in the first six a thing at (5, 5) with the look looks_there[0] (one, or one a
        frame); from then on it is gone and the looks looks_there[1:] stand to its left and its right.  `floor`: how
        alike a place far off is to the first look, all the time."""
        its, *after = looks_there
        ground = unit(torch.randn((12, 12, 512), generator=generator(7)))
        looks = ground[None].repeat(8, 1, 1, 1)
        for t in range(6):
            looks[t, 5, 5] = its(t)
        for x, look in zip((4, 6), after):
            if look is not None:
                looks[6:, 5, x] = look
        if floor:
            looks[:, 1, 10] = unit(floor * its(0) + (1 - floor**2) ** 0.5 * unit(ground[1, 10]))
        return looks

    def across(self, looks, *kinds):
        """Where each kind says it is at frame 6, across, and whether it was sure."""
        places, sure = follow.follow(looks, torch.tensor([0]), torch.tensor([[88.0, 88.0]]), PATCH, kinds=kinds)
        return [round(float(x)) for x in places[:, 0, 6, 0]], sure[:, 0, 6].tolist()

    def test_one_look_answers_where_it_is_not_sure_and_the_same_does_not(self):
        one = unit(torch.randn(512, generator=generator(1)))
        weak = unit(0.3 * one + unit(torch.randn(512, generator=generator(2))))
        at, sure = self.across(self.beside(lambda t: one, None, weak, floor=0.6), ("fixed", False), ("first", False))
        self.assertLess(abs(at[0] - 104), 6)
        self.assertLess(abs(at[1] - 88), 2)
        self.assertEqual(sure, [False, False])

    def test_a_blend_changes_slowly(self):
        """For one frame it looks otherwise; then the old look is on its left and the new one on its right."""
        one, two = unit(torch.randn((2, 512), generator=generator(1)))
        new = unit(one + two)
        looks = self.beside(lambda t: one if t < 5 else new, one, new)
        (blended, latest), _ = self.across(looks, ("blended", False), ("latest", False))
        self.assertLess(abs(blended - 72), 6)
        self.assertLess(abs(latest - 104), 6)

    def test_a_view_is_sure_by_its_own_floor(self):
        """It turned into the look of a place far off.  A little of that look is not enough to be sure of it."""
        one, two = unit(torch.randn((2, 512), generator=generator(1)))
        looks = self.beside(lambda t: unit(np.cos(0.3 * t) * one + np.sin(0.3 * t) * two), None, None)
        looks[:, 1, 10] = two
        looks[6:, 5, 6] = unit(0.6 * looks[5, 5, 5] + 0.8 * unit(torch.randn(512, generator=generator(3))))
        (_, _), sure = self.across(looks, ("views", False), ("latest", False))
        self.assertEqual(sure, [False, False])

    def test_a_slot_with_no_view_in_it_is_like_nothing(self):
        """A thing opposite to all about it: every likeness is under 0, and an empty slot must not be over them."""
        look = self.memory.turning(0.0)
        looks, true = self.memory.world([(5, 5)] * 6, look, hidden=range(3, 6))
        looks = torch.where((looks == look(0)).all(dim=3, keepdim=True), looks, unit(0.2 * looks - look(0)))
        _, sure = self.memory.errors(looks, true)
        self.assertEqual(sure[follow.KINDS.index(("views", True))].tolist(), [False, True, True, False, False, False])

    def test_the_first_view_is_never_given_up(self):
        """Many looks in turn; then the first again two patches away, where a memory without it stays behind."""
        n, around = 40, unit(torch.randn((40, 512), generator=generator(4)))
        steps = [around[0]]
        for t in range(1, n):
            steps.append(unit(steps[-1] + 0.9 * around[t]))
        ground = unit(torch.randn((12, 12, 512), generator=generator(5)))
        looks = ground[None].repeat(n, 1, 1, 1)
        for t in range(n - 1):
            looks[t, 5, 5] = steps[t]
        looks[n - 1, 5, 7] = steps[0]
        with mock.patch.object(follow, "KEEP", 5):
            places, sure = follow.follow(looks, torch.tensor([0]), torch.tensor([[88.0, 88.0]]), PATCH)
        views = follow.KINDS.index(("views", True))
        self.assertTrue(bool(sure[views, 0, -1]))
        self.assertLess(float((places[views, 0, -1] - torch.tensor([120.0, 88.0])).norm()), 4.0)

    def one_video(self):
        n, size = 40, 128
        steps = np.stack([np.arange(n) * 2 - 20, np.zeros(n, dtype=int)], axis=1)
        frames = slid(steps, size=size, seed=2)
        tracks = np.stack([64.0 + steps, 64.0 + steps + [10, 20], np.full((n, 2), 30.0)]).astype(np.float64)
        seen = np.ones((3, n), dtype=bool)
        seen[1, :7] = False
        shares = tracks / size
        labels = pointtrack.labels_of(shares, ~seen, size, size, size, PATCH, "xy", "last")
        labels["moving"] = labels["moving"] & (labels["frame"] % 12 == 0)
        tokens = PatchLooks()(torch.stack([frames, frames], dim=2))
        looks = follow.as_looks(tokens, tokens.mean(dim=(0, 1)))
        with mock.patch.object(follow, "REACH", 2):
            found = follow.of_video(looks, frames, tracks, seen, labels, PATCH, 12, np.random.default_rng(0))
        return found, labels, tracks

    def test_every_row_of_the_memory_by_hand(self):
        """Two points: one first seen at frame 7, one that goes out of sight for ten frames and comes back."""
        n = 40
        tracks = np.stack([np.stack([20.0 + 2 * np.arange(n), np.full(n, 40.0)], 1), np.full((n, 2), 90.0)])
        tracks[1, 20:, 1] += 24.0
        seen = np.ones((2, n), dtype=bool)
        seen[0, :7], seen[1, 10:20] = False, False
        looks = unit(torch.randn((n, 8, 8, 16), generator=generator(3)))
        labels = {"moving": np.zeros(1, dtype=bool), "frame": np.zeros(1, int), "point": np.zeros(1, int)}
        asked = {}

        def answers(looks, start, point, patch):
            asked.update(start=start.tolist(), point=point.tolist())
            k = len(follow.KINDS)
            places = torch.zeros(k, 2, n, 2) + torch.arange(k)[:, None, None, None]
            return places, (torch.arange(n) % 8 == 0).expand(k, 2, n)

        with mock.patch.object(follow, "follow", answers):
            frames, random = torch.zeros(n, 3, 256, 256), np.random.default_rng(0)
            rows = follow.of_video(looks, frames, tracks, seen, labels, PATCH, 12, random)["memory"]
        self.assertEqual((asked["start"], asked["point"]), ([7, 0], [[34.0, 40.0], [90.0, 90.0]]))
        when = [(0, t) for t in range(11, n, 4)] + [(1, t) for t in range(4, n, 4) if not 10 <= t < 20]
        self.assertEqual(rows["ahead"].tolist(), [t - (7 if p == 0 else 0) for p, t in when])
        self.assertEqual(rows["hidden"].tolist(), [p == 1 and t >= 20 for p, t in when])
        np.testing.assert_allclose(rows["away"], [2 * (t - 7) / 16 if p == 0 else 1.5 * (t >= 20) for p, t in when])
        true = np.array([tracks[p, t] for p, t in when])
        for k in (0, 7):
            np.testing.assert_allclose(rows["error"][k], np.linalg.norm(k - true, axis=1), rtol=1e-5)
        begin = np.array([[34.0, 40.0], [90.0, 90.0]])[[p for p, _ in when]]
        np.testing.assert_allclose(rows["error"][-1], np.linalg.norm(begin - true, axis=1), atol=1e-4)
        self.assertEqual(rows["sure"][3].tolist(), [t % 8 == 0 for _, t in when])
        for i, (p, t) in enumerate(when):
            now = follow.look_at(looks, torch.tensor([t]), torch.tensor(true[i : i + 1]).float(), PATCH)
            first = follow.look_at(looks, torch.tensor([7 * (p == 0)]), torch.tensor(begin[i : i + 1]).float(), PATCH)
            self.assertAlmostEqual(rows["alike"][i], float((now * first).sum()), places=5)

    def test_the_rows_of_the_match_are_those_of_reach(self):
        _, labels, tracks = self.one_video()
        moving = np.flatnonzero(labels["moving"])
        its = {"video": np.zeros(len(moving), int), "point": labels["point"][moving], "frame": labels["frame"][moving]}
        theirs = reach.moves([tracks], its, -1)
        far = np.linalg.norm(theirs, axis=2) >= reach.MIN_PIXELS
        mine = self.one_video()[0]["match"]["pixels"]
        for k, pair in enumerate(pointtrack.PAIR_FRAMES):
            np.testing.assert_allclose(mine["move"][mine["pair"] == pair], 2.0 * theirs[far[:, k], k])

    def test_the_rows_of_a_video(self):
        found, labels, tracks = self.one_video()
        match, memory = found["match"]["pixels"], found["memory"]
        moving = np.flatnonzero(labels["moving"])
        self.assertTrue(0 < len(moving) < len(labels["moving"]))  # the point that stands still gives none
        self.assertEqual(len(match["back"]), 4 * len(moving))  # two pixels a frame: a row for each of the four pairs
        # lengths are of a 256-pixel square, twice this one
        np.testing.assert_allclose(match["move"], np.stack([4.0 * match["pair"], 0 * match["pair"]], axis=1))
        np.testing.assert_allclose(match["found"], match["move"], atol=0.4)
        np.testing.assert_allclose(match["patches"], 2.0 * match["pair"] / 16)
        self.assertEqual(set(memory["ahead"] % 4), {0})
        self.assertGreater(memory["ahead"].min(), 0)
        self.assertEqual(len(memory["ahead"]), 9 + 8 + 9)
        self.assertEqual((memory["error"].shape, memory["sure"].shape), ((11, 26), (10, 26)))
        slow = {**labels, "moving": labels["moving"]}
        with mock.patch.object(follow, "match_pixels", lambda f, a, p, o, patch: (p, 0 * p[:, 0])):
            frames, looks = torch.zeros(40, 3, 128, 128), unit(torch.randn(40, 8, 8, 4))
            crawl = follow.of_video(
                looks, frames, 0.25 * tracks, np.ones((3, 40), bool), slow, PATCH, 12, np.random.default_rng(0)
            )
        self.assertEqual(set(crawl["match"]["pixels"]["pair"]), {2, 4, 6})  # half a pixel in one frame is left out


class TheCommand(unittest.TestCase):
    SIZE = 128

    def data(self, n_videos=6, frames=40, order="xy", seed=0):
        """Textured squares, 40 pixels wide, that go straight over a textured ground."""
        random, data = np.random.default_rng(seed), {}
        for v in range(n_videos):
            ground = texture(self.SIZE, self.SIZE, 10 + v).numpy().transpose(1, 2, 0)
            thing = 0.4 * texture(40, 40, 50 + v).numpy().transpose(1, 2, 0) + random.choice([-1.5, 1.5], 3)
            angle = 2 * np.pi * v / n_videos + 0.3
            step = random.uniform(1.0, 2.0) * np.array([np.cos(angle), np.sin(angle)])
            corner = np.rint(np.array([44.0, 44.0]) + (np.arange(frames)[:, None] - frames / 2) * step).astype(int)
            video = np.repeat(ground[None], frames, axis=0)
            for t, (x, y) in enumerate(corner):
                y0, y1, x0, x1 = max(0, y), min(self.SIZE, y + 40), max(0, x), min(self.SIZE, x + 40)
                video[t, y0:y1, x0:x1] = thing[y0 - y : y1 - y, x0 - x : x1 - x]
            on = np.stack([corner + 14.0, corner + np.array([26.0, 20.0]), np.full((frames, 2), 8.0)]) / self.SIZE
            gone = ((on < 0.02) | (on > 0.98)).any(axis=2)
            data[f"thing{v}"] = {
                "points": (on if order == "xy" else on[..., ::-1]).astype(np.float32).copy(),
                "occluded": gone, "video": np.clip(128 + 45 * video, 0, 255).astype(np.uint8),
            }  # fmt: skip
        return data

    def go(self, folder, *more, data=None, tubelet=2):
        path = Path(folder) / "tapvid.pkl"
        path.write_bytes(pickle.dumps(data if data is not None else self.data()))

        def load_encoder(args, resolution, frames_per_clip=16):
            return PatchLooks(tubelet), {"patch_size": 16, "tubelet_size": tubelet}, "made_up", torch.device("cpu")

        given = ["pointtrack-follow", "--run", folder, "--tapvid", str(path), "--out", folder]
        given += ["--size", str(self.SIZE)]
        with mock.patch.object(run, "load_encoder", load_encoder), mock.patch.object(pointtrack, "MIN_LABELS", 5):
            with mock.patch.object(follow, "REACH", 3):
                return run.main([*given, "--every", "4", *more])

    def test_from_the_pixels_to_the_report(self):
        for tubelet, order in ((2, "xy"), (1, "yx")):
            with tempfile.TemporaryDirectory() as folder:
                data = self.data(order=order)
                self.go(folder, "--point-order", order, "--tag", "things", data=data, tubelet=tubelet)
                name = "g0_pointtrack_follow_made_up_size128_every4_things"
                written = json.loads((Path(folder) / f"{name}.json").read_text())
                with np.load(Path(folder) / f"{name}_rows.npz") as saved:
                    rows = {key: saved[key] for key in saved.files}
            found = written["follow"]
            by = {r["from"]: r for r in found["match"]["pixels"]["by_move"]}
            for low in (0.25, 0.5):
                self.assertGreater(by[low]["rows"], 20)
                self.assertGreater(by[low]["way"]["value"], 0.97, (tubelet, low))
                self.assertLess(by[low]["error"], 1.5)
            self.assertGreater(found["path"]["by_move"][3]["over"]["value"], 0.1)
            self.assertEqual(written["settings"]["one_token_a_frame"], tubelet == 1)
            self.assertEqual(written["settings"]["point_order"], order)
            ways = found["memory"]["ways"]
            moved = {name: way["moved"]["followed"]["value"] for name, way in ways.items()}
            self.assertLess(moved["still"], 0.05)
            self.assertGreater(moved["views, foreseen"], 0.3)
            self.assertEqual(list(rows["names"]), [f"thing{v}" for v in range(6)])
            self.assertEqual(rows["memory_error"].shape, (11, len(rows["memory_video"])))
            for key in ("path", "tokens", "pixels", "memory"):  # what the intervals are drawn over
                self.assertEqual(set(rows[f"{key}_video"]), set(range(6)), key)
            self.assertEqual(rows["pixels_move"].shape, (len(rows["pixels_back"]), 2))
            # the lengths are of a 256-pixel square, the patches of the square used
            np.testing.assert_allclose(
                np.linalg.norm(rows["pixels_move"], axis=1) / 2 / 16, rows["pixels_patches"], rtol=1e-4
            )

    def test_the_place_is_taken_off(self):
        """The encoder writes its place into the token, five times as strong as the look."""
        with tempfile.TemporaryDirectory() as folder:
            report = self.go(folder, "--point-order", "xy")
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(follow, "places", lambda x: 0 * x):
            left = self.go(folder, "--point-order", "xy")
        found, left = (x["follow"]["path"]["by_move"][3] for x in (report, left))
        self.assertGreater(found["over"]["value"], 0.1)
        self.assertGreater(found["closer"]["value"], 0.8)
        self.assertLess(left["over"]["value"], 0.0)
        self.assertAlmostEqual(found["raw"]["value"], left["over"]["value"], places=4)

    def test_what_was_seen_is_kept_when_the_reading_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(follow, "read_path", side_effect=RuntimeError("stopped")):
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    self.go(folder, "--point-order", "xy")
            with np.load(Path(folder) / "g0_pointtrack_follow_made_up_size128_every4_rows.npz") as saved:
                self.assertGreater(len(saved["memory_video"]), 0)

    def test_every_video_has_the_mean_of_the_others_and_labels_that_end_at_their_frame(self):
        data, given, anchors, sights = self.data(n_videos=4, frames=90), [], [], []
        real, labels_of, of_video = follow.as_looks, pointtrack.labels_of, follow.of_video

        def as_looks(tokens, place):
            if torch.is_tensor(place):  # and not the reading with the place left in
                given.append((tokens[len(tokens) // 2].clone(), place.clone()))
            return real(tokens, place)

        def note_labels(*args):
            anchors.append(args[-1])
            return labels_of(*args)

        def note_video(looks, frames, tracks, seen, *more, **how):
            sights.append((tracks.copy(), seen.copy()))
            return of_video(looks, frames, tracks, seen, *more, **how)

        for record in data.values():  # nobody says that a point has left the picture: the command has to see it
            record["occluded"][:] = False
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(follow, "as_looks", as_looks):
            with mock.patch.object(pointtrack, "labels_of", note_labels):
                with mock.patch.object(follow, "of_video", note_video):
                    self.go(folder, "--point-order", "xy", data=data)
        self.assertEqual(set(anchors), {"last"})
        self.assertEqual(len(given), 4)
        middles = torch.stack([middle for middle, _ in given])
        for v, (_, place) in enumerate(given):
            others = middles[[k for k in range(4) if k != v]].mean(dim=0)
            self.assertTrue(torch.allclose(place, others, atol=1e-4), v)
        outside = 0
        for tracks, seen in sights:
            inside = ((tracks >= 0) & (tracks < self.SIZE)).all(axis=2)
            np.testing.assert_array_equal(seen, inside)
            outside += int((~inside).sum())
        self.assertGreater(outside, 0)

    def test_one_video_is_refused_and_a_quick_check_has_a_name_of_its_own(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "two videos"):
                self.go(folder, "--point-order", "xy", "--max-videos", "1")
            report = self.go(folder, "--point-order", "xy", "--max-videos", "3", "--no-pixels")
            names = sorted(path.name for path in Path(folder).glob("g0_*"))
        self.assertEqual(list(report["follow"]["match"]), ["tokens"])
        stem = "g0_pointtrack_follow_made_up_size128_every4_first3"
        self.assertEqual(names, [f"{stem}.json", f"{stem}_rows.npz"])


if __name__ == "__main__":
    unittest.main()
