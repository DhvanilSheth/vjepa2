# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""evals/input_format_study/ahead.py: a thing taken to go on as it goes now, on pictures, tracks and looks whose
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

from evals.input_format_study import ahead, follow, foresee, pointtrack, run
from tests.probes import test_follow
from tests.probes.test_follow import PatchLooks, generator, slid

PATCH = 16


def field(shifts, grid=8, dim=24, seed=0):
    """[T, grid, grid, dim]: looks of a wide smooth pattern that goes with shifts[t] (x, y in pixels): what a perfect
    encoder would see of a scene that slides."""
    g = generator(seed)
    waves = 0.012 * torch.randn((dim, 2), generator=g)
    phase = 6.28 * torch.rand(dim, generator=g)
    middle = (torch.arange(grid) + 0.5) * PATCH
    y, x = torch.meshgrid(middle, middle, indexing="ij")
    at = torch.stack([x, y], dim=2)[None] - torch.as_tensor(np.asarray(shifts), dtype=torch.float32)[:, None, None]
    return F.normalize(torch.cos(at @ waves.T * 6.28 + phase), dim=3)


def scene(steps, points, size=128, seed=0):
    """(looks, frames, tracks [points, T, 2], seen) of a texture that has gone steps[t] (whole pixels) at frame t."""
    steps = np.asarray(steps)
    tracks = np.asarray(points, dtype=np.float64)[:, None] + steps[None]
    seen = ((tracks >= 0) & (tracks < size)).all(axis=2)
    return field(steps, size // PATCH, seed=seed), slid(steps, size, seed), tracks, seen


class TheRows(unittest.TestCase):
    POINTS = [[40.0, 60.0], [60.0, 44.0], [52.0, 72.0]]

    def test_a_thing_that_goes_straight_is_where_it_is_foreseen_and_so_is_its_look(self):
        steps = np.arange(20)[:, None] * np.array([2, 1])
        looks, frames, tracks, seen = scene(steps, self.POINTS)
        with mock.patch.object(follow, "REACH", 2):
            rows = ahead.of_video(looks, frames, tracks, seen, PATCH, 1)
        k = {kind: i for i, kind in enumerate(ahead.KINDS)}
        np.testing.assert_allclose(rows["off"][k["true"]], 0.0, atol=1e-9)
        inside = ~rows["outside"].any(axis=0) & (rows["ahead"] <= 6)
        self.assertGreater(inside.sum(), 100)
        self.assertLess(np.median(rows["off"][k["pixels"]][inside]), 1.0)  # found from the pictures alone
        self.assertLess(np.median(rows["off"][k["both"]][inside]), 1.0)
        np.testing.assert_allclose(rows["carried"][k["true"]], rows["followed"], atol=1e-6)
        np.testing.assert_allclose(rows["carried"][k["stays"]], rows["watched"], atol=1e-6)
        # a thing that does not go is off by as far as it went; two pixels of the 256-pixel square are one of 128
        np.testing.assert_allclose(rows["off"][k["stays"]], 2 * np.hypot(2, 1) * rows["ahead"], rtol=1e-6)
        np.testing.assert_allclose(rows["patches"], np.hypot(2, 1) * rows["ahead"] / PATCH, rtol=1e-6)
        far = rows["patches"] > 0.5
        self.assertGreater(float((rows["followed"] - rows["watched"])[far].min()), 0.05)

    def test_every_row_is_a_point_seen_at_its_three_frames(self):
        rng = np.random.default_rng(0)
        tracks = 64 + rng.normal(0, 1.5, (4, 40, 2)).cumsum(axis=1)
        seen = rng.uniform(size=(4, 40)) < 0.8
        frames, looks = slid(np.zeros((40, 2), dtype=int)), field(np.zeros((40, 2)))
        rows = ahead.of_video(looks, frames, tracks, seen, PATCH, 3, pixels=False)
        wanted = []
        for gap in ahead.GAPS:
            for h in ahead.AHEAD:
                for i in range(4):
                    for t in range(gap, 40 - h):
                        if t % 3 == 0 and seen[i, t - gap] and seen[i, t] and seen[i, t + h]:
                            foreseen = tracks[i, t] + h * (tracks[i, t] - tracks[i, t - gap]) / gap
                            off = 2 * np.linalg.norm(foreseen - tracks[i, t + h])
                            moved = np.linalg.norm(tracks[i, t + h] - tracks[i, t]) / PATCH
                            wanted.append((gap, h, round(off, 5), round(moved, 5)))
        got = list(zip(rows["gap"], rows["ahead"], np.round(rows["off"][0], 5), np.round(rows["patches"], 5)))
        self.assertGreater(len(wanted), 200)
        self.assertEqual(sorted(got), sorted(wanted))
        self.assertEqual(rows["off"].shape[0], 4)  # no pixels asked for

    def test_the_looks_of_a_thing_that_changes_are_those_of_its_own_frames(self):
        """A picture that is another at every frame: every likeness worked out again, row by row."""
        looks = F.normalize(torch.randn((30, 8, 8, 12), generator=generator(3)), dim=3)
        rng = np.random.default_rng(3)
        tracks = 64 + rng.normal(0, 2.0, (3, 30, 2)).cumsum(axis=1)
        seen = ((tracks >= 0) & (tracks < 128)).all(axis=2)
        rows = ahead.of_video(looks, torch.zeros(30, 3, 128, 128), tracks, seen, PATCH, 1, pixels=False)

        def at(frame, place):
            place = torch.as_tensor(place[None], dtype=torch.float32)
            return follow.look_at(looks, torch.tensor([frame]), place, PATCH)[0]

        wanted = []
        for gap in ahead.GAPS:
            for h in ahead.AHEAD:
                for i in range(3):
                    for t in range(gap, 30 - h):
                        if seen[i, t - gap] and seen[i, t] and seen[i, t + h]:
                            p, q, now = tracks[i, t], tracks[i, t + h], at(t, tracks[i, t])
                            on = p + h * (p - tracks[i, t - gap]) / gap
                            wanted.append([float(now @ at(t + h, place)) for place in (p, q, on)])
        got = np.stack([rows["watched"], rows["followed"], rows["carried"][0]], axis=1)
        np.testing.assert_allclose(got, np.array(wanted), atol=1e-5)
        self.assertLess(rows["followed"].max(), 0.95)  # it is another at every frame
        self.assertEqual(ahead.AHEAD, (1, 2, 4, 6, 12, 24))

    def test_a_thing_that_turns_is_not_where_it_is_foreseen(self):
        steps = np.concatenate([np.arange(10)[:, None] * [3, 0], 27 - np.arange(1, 11)[:, None] * [3, 0]])
        steps[10:, 1] = 0
        looks, frames, tracks, seen = scene(steps, [[40.0, 60.0]])
        rows = ahead.of_video(looks, frames, tracks, seen, PATCH, 1, pixels=False)
        now9 = (rows["ahead"] == 6) & (rows["gap"] == 2) & np.isclose(rows["patches"], 18 / 16)
        self.assertGreater(rows["off"][0][now9].max(), 2 * 30)  # foreseen on, gone back: 36 px and more of 128

    def test_which_way_answers_where_both_are_asked(self):
        """By hand: pixels that come back, pixels that do not, a window without a pattern, and tokens that do not."""
        n, tracks = 5, np.zeros((5, 9, 2)) + 60.0
        looks, frames = torch.zeros(9, 8, 8, 4), torch.zeros(9, 3, 128, 128)

        def match(search, frame, point, other):
            by_pixels = search(None, None, None) == "pixels"
            place = point - (1.0 if by_pixels else 2.0)
            if by_pixels:  # 2 px of 128 are 4 of 256; no pattern: a likeness of 0 and back where it began
                return place, torch.tensor([0.9, 0.9, 0.0, 0.9, 0.9]), torch.tensor([2.0, 2.1, 0.0, 2.1, 9.0])
            return place, torch.full((n,), 0.5), torch.tensor([99.0, 8.0, 8.0, 8.1, 0.0])

        with mock.patch.object(follow, "match", match), \
                mock.patch.object(follow, "match_tokens", lambda *a: "tokens"), \
                mock.patch.object(follow, "match_pixels", lambda *a: "pixels"):
            seen = np.zeros((5, 9), dtype=bool)
            seen[:, 6] = True
            found = ahead.before(looks, frames, tracks, seen, PATCH, 1)
            np.testing.assert_array_equal(found["row"][:, 6], np.arange(5))
            got, said = ahead.velocities(found, np.arange(5), tracks, 4)
            found = ahead.before(looks, frames, tracks, seen, PATCH, 1, pixels=False)
            alone, by_tokens = ahead.velocities(found, np.arange(5), tracks, 4)
        np.testing.assert_array_equal(said, [0, 1, 1, 2, 1])
        np.testing.assert_allclose(got["both"], np.array([1.0, 2.0, 2.0, 0.0, 2.0])[:, None] * [1, 1] / 4)
        np.testing.assert_allclose(got["pixels"], 0.25)
        np.testing.assert_allclose(got["tokens"], 0.5)
        np.testing.assert_allclose(got["stays"], 0.0)
        np.testing.assert_array_equal(by_tokens, [2, 1, 1, 2, 1])
        self.assertNotIn("pixels", alone)

    def test_which_way_answered_is_said_of_its_own_row(self):
        speeds = np.array([0.5, 1.0, 1.5, 2.0])  # pixels a frame, by which a row's point is known again
        tracks = 40 + speeds[:, None, None] * np.arange(30)[None, :, None] * np.array([1.0, 0.0])
        seen = np.random.default_rng(1).uniform(size=(4, 30)) < 0.7

        def before(looks, frames, tracks, seen, patch, every, pixels):
            return {"row": np.repeat(np.arange(4)[:, None], 30, axis=1)}

        def velocities(found, rows, tracks, gap):
            return {kind: np.zeros((len(rows), 2)) for kind in ahead.KINDS}, rows

        with mock.patch.object(ahead, "velocities", velocities), mock.patch.object(ahead, "before", before):
            rows = ahead.of_video(field(np.zeros((30, 2))), torch.zeros(30, 3, 128, 128), tracks, seen, PATCH, 1)
        np.testing.assert_allclose(speeds[rows["said"]], rows["patches"] * PATCH / rows["ahead"], rtol=1e-9)

    def lessons(self, n=4):
        """Of made-up videos in which points go straight, each at its own speed, and are found where they were."""
        out, scenes = [], []
        for v in range(n):
            steps = np.arange(20)[:, None] * np.array([[1, 0], [0, 2], [-1, 1], [0, 0]][v % 4])
            looks, frames, tracks, seen = scene(steps, self.POINTS, seed=v)
            seen[0, 7] = False  # said to be hidden, where it is found all the same
            with mock.patch.object(follow, "REACH", 2):
                found = ahead.before(looks, frames, tracks, seen, PATCH, 1)
            out.append(ahead.lesson(found, tracks, seen, 2.0))
            scenes.append((looks, frames, tracks, seen, found))
        return out, scenes

    def test_what_a_video_teaches(self):
        (one, *_), (scene_, *_) = self.lessons(1)
        looks, frames, tracks, seen, found = scene_
        self.assertEqual(one["true"].shape, (len(found["point"]), 3, 2))
        for r, (i, t) in enumerate(zip(found["point"], found["now"])):
            for j, lag in enumerate(ahead.LAGS):
                self.assertEqual(one["seen"][r, j], t >= lag and seen[i, t - lag])
                if one["seen"][r, j]:
                    np.testing.assert_allclose(one["true"][r, j], 2 * (tracks[i, t - lag] - tracks[i, t]))
                    np.testing.assert_allclose(one["places"][r, j], one["true"][r, j], atol=1.0)  # px of 256
                else:
                    self.assertEqual(one["way"][r, j], 2 if t < lag else one["way"][r, j])
            for j, h in enumerate(ahead.AFTER):
                self.assertEqual(one["later"][r, j], t + h < 20 and seen[i, min(t + h, 19)])
                if one["later"][r, j]:
                    np.testing.assert_allclose(one["after"][r, j], 2 * (tracks[i, t + h] - tracks[i, t]))
        tokens = found["way"].index("tokens")
        for r, (i, t) in enumerate(zip(found["point"], found["now"])):
            for j, lag in enumerate(ahead.LAGS):
                sure = found["sure"][tokens, r, j] and t >= lag and seen[i, t - lag]
                self.assertEqual(one["sure"][r, j], sure)
                off = -2 * found["from"][tokens, r, j] - one["true"][r, j] if sure else 0.0
                np.testing.assert_allclose(one["off"][r, j], off, atol=1e-9)
        self.assertTrue((one["sure"] & (one["way"] == 0)).any())  # by token, though `both` goes by the pixels
        self.assertTrue((found["sure"][tokens] & ~one["seen"]).any())
        with mock.patch.object(ahead, "LESSON", 7):
            few = ahead.lesson(found, tracks, seen, 2.0)
        self.assertEqual(len(few["way"]), 7)

    def test_nothing_is_learned_from_the_video_itself(self):
        lessons, scenes = self.lessons()
        learned = ahead.learn(lessons, ["a", "b", "c", "d"])
        spoiled = [dict(one) for one in lessons]
        spoiled[1] = {**spoiled[1], "after": spoiled[1]["after"] + 40.0, "places": spoiled[1]["places"] - 30.0,
                      "true": spoiled[1]["true"] * 3.0}  # fmt: skip
        other = ahead.learn(spoiled, ["a", "b", "c", "d"])
        for key in ("sizes", "found", "true"):
            np.testing.assert_array_equal(ahead.learned_for(learned, "b")[key], ahead.learned_for(other, "b")[key])
            np.testing.assert_array_equal(ahead.learned_for(learned, "new")[key], learned[key][4])
        for name in ("a", "new"):
            self.assertGreater(
                np.abs(ahead.learned_for(learned, name)["true"] - ahead.learned_for(other, name)["true"]).max(), 0.01
            )

        # the way there is `both`'s, a gap of 2 goes by two looks, and what goes straight is foreseen
        looks, frames, tracks, seen, found = scenes[0]
        mine, asked, real = ahead.learned_for(learned, "a"), [], foresee.foretell

        def kept(weights, places, times, error, ahead_, now=0.0):
            asked.append((weights, places, times, error, ahead_))
            return real(weights, places, times, error, ahead_, now)

        with mock.patch.object(foresee, "foretell", kept):
            rows = ahead.of_video(looks, frames, tracks, seen, PATCH, 1, True, found, mine)
        plain = ahead.of_video(looks, frames, tracks, seen, PATCH, 1, True, found)
        np.testing.assert_array_equal(rows["off"][:5], plain["off"])
        self.assertEqual(rows["off"].shape[0], 7)
        near = (rows["ahead"] <= 6) & (rows["gap"] == 4)
        self.assertLess(rows["off"][5][near].max(), 6.0)  # of 12 px of 256 at the most
        self.assertLess(rows["off"][6][near].max(), 6.0)
        self.assertEqual({call[2].shape[1] for call in asked}, {2, 3})
        self.assertTrue(all((call[0] is mine["true"]) == (i % 2 == 0) for i, call in enumerate(asked)))
        for _, _, when, error, h in asked:
            np.testing.assert_array_equal(when[0], [-1, -2] if when.shape[1] == 2 else [-1, -2, -4])
            self.assertEqual(len(set(h)), 1)
        by_way = {round(float(x), 6) for call in asked[1::2] for x in np.unique(call[3])}
        self.assertLessEqual(by_way, {*np.round(mine["sizes"], 6), np.inf})
        self.assertLessEqual({float(x) for call in asked[::2] for x in np.unique(call[3])}, {foresee.HAND, np.inf})
        # `path` goes by where it was found, and not by where it was: found 1 px off (2 of 256), it says so
        asked.clear()
        with mock.patch.object(foresee, "foretell", kept):
            ahead.of_video(looks, frames, tracks, seen, PATCH, 1, True, {**found, "from": found["from"] + 1.0}, mine)
        real_places = ahead.paths(found, np.arange(len(found["point"])), tracks, seen, 2.0)
        some = found["row"][:, 4:][seen[:, 4:] & seen[:, :-4]]  # rows with four frames before them
        there = real_places["way"][some] < 2
        last = [call for call in asked[1::2] if call[2].shape[1] == 3 and call[4][0] == 1.0][0][1]
        first = [i for i, r in enumerate(some) if seen[found["point"][r], min(found["now"][r] + 1, 19)]
                 and found["now"][r] + 1 < 20]  # fmt: skip
        np.testing.assert_allclose(last[there[first]], real_places["places"][some][first][there[first]] - 2.0)

    def test_the_rows_are_of_every_nth_frame(self):
        looks, frames, tracks, seen = scene(np.arange(20)[:, None] * np.array([1, 0]), self.POINTS)
        found = ahead.before(looks, frames, tracks, seen, PATCH, 3, pixels=False)
        self.assertEqual(sorted(set(found["now"])), [3, 6, 9, 12, 15, 18])

    def test_the_size_of_an_error_is_that_of_its_own_way(self):
        rng, lessons = np.random.default_rng(0), []
        for _ in range(3):
            way, true = rng.choice(3, (900, 3)), 5 * rng.normal(size=(900, 3, 2))
            seen, sure = rng.uniform(size=way.shape) < 0.6, rng.uniform(size=way.shape) < 0.6
            places = true + np.array([1.5, 6.0, 0.0])[way][..., None] * rng.normal(size=true.shape)
            places[~seen] += 90.0  # what was not to be seen is no measure of a match
            off = np.where(sure[..., None], 3.0 * rng.normal(size=true.shape), 0.0)
            lessons.append({"places": np.where(way[..., None] < 2, places, 0.0), "way": way, "true": true,
                            "seen": seen, "after": 5 * rng.normal(size=(900, 4, 2)), "off": off, "sure": sure,
                            "later": np.ones((900, 4), dtype=bool)})  # fmt: skip
        with mock.patch.object(foresee, "GRID", foresee.GRID[:4]):
            sizes = ahead.learn(lessons, ["a", "b", "c"])["sizes"]
            np.testing.assert_allclose(sizes, [[1.5, 6.0, 3.0]] * 4, rtol=0.08)
            none = ahead.learn([{**one, "way": np.full_like(one["way"], 2)} for one in lessons], ["a", "b", "c"])
        np.testing.assert_allclose(none["sizes"][:, :2], 16.0)  # no match of a way: as wrong as a wrong one

    def test_every_video_teaches_as_much_and_marks_are_not_poor(self):
        """One long video of still points and three short ones in which all goes 4 px a frame."""
        def one(n, speed, seed):
            rng = np.random.default_rng(seed)
            v = speed * rng.choice([-1.0, 1.0], (n, 1, 2))
            true = v * -np.array(ahead.LAGS)[None, :, None]
            return {"places": true + rng.normal(size=true.shape), "way": np.zeros((n, 3), dtype=int), "true": true,
                    "seen": np.ones((n, 3), dtype=bool), "after": v * np.array(ahead.AFTER)[None, :, None],
                    "off": np.zeros_like(true), "sure": np.ones((n, 3), dtype=bool),
                    "later": np.ones((n, 4), dtype=bool)}  # fmt: skip

        calls, real = [], foresee.explains

        def kept(*args, **more):
            calls.append(more.get("marked"))
            return real(*args, **more)

        with mock.patch.object(foresee, "explains", kept):
            learned = ahead.learn([one(400, 0.0, 0), *(one(20, 4.0, s) for s in (1, 2, 3))], list("abcd"))
        still = np.array([s == 0 for s, _, _ in foresee.GRID])
        for key in ("found", "true"):
            np.testing.assert_allclose(learned[key][:, still].sum(axis=1), [0, 1 / 3, 1 / 3, 1 / 3, 1 / 4], atol=0.02)
        self.assertEqual(calls, [None] + [[False] * 3 + [True] * 4] * 5)

    def test_a_place_outside_of_the_picture_is_counted(self):
        steps = np.arange(20)[:, None] * np.array([4, 0])
        looks, frames, tracks, seen = scene(steps, [[60.0, 60.0]])
        rows = ahead.of_video(looks, frames, tracks, seen, PATCH, 1, pixels=False)
        self.assertFalse(rows["outside"][0].any())  # it goes straight, and is seen where it ends
        bent = tracks.copy()
        bent[0, 12:, 0] = bent[0, 11, 0]  # it stops at 104, and is foreseen past 128
        rows = ahead.of_video(looks, frames, bent, np.ones((1, 20), dtype=bool), PATCH, 1, pixels=False)
        self.assertTrue(rows["outside"][0].any())
        self.assertFalse(rows["outside"][-1].any())
        left = np.stack([128.0 - bent[..., 0], bent[..., 1]], axis=2)  # and past the other side
        rows = ahead.of_video(looks, frames, left, np.ones((1, 20), dtype=bool), PATCH, 1, pixels=False)
        self.assertTrue(rows["outside"][0].any())
        self.assertIsNone(ahead.of_video(looks, frames, tracks, np.zeros((1, 20), dtype=bool), PATCH, 1, pixels=False))


class TheReport(unittest.TestCase):
    def rows(self, n=600, seed=0):
        rng = np.random.default_rng(seed)
        ahead_, k = rng.choice(ahead.AHEAD, n), len(ahead.KINDS)
        watched = rng.uniform(0.2, 0.4, n)
        followed = watched + rng.uniform(0.2, 0.5, n)
        share = np.array([0.9, 0.3, 0.2, 0.6, 0.0])[:, None]
        return {
            "gap": rng.choice(ahead.GAPS, n), "ahead": ahead_, "patches": rng.uniform(0, 5, n),
            "watched": watched, "followed": followed, "said": rng.choice(3, n, p=[0.5, 0.3, 0.2]),
            "off": rng.uniform(0, 32, (k, n)) * np.array([0.6, 1.0, 1.2, 0.8, 2.0])[:, None],
            "carried": watched + share * (followed - watched) + 0.01 * rng.normal(size=(k, n)),
            "outside": rng.uniform(size=(k, n)) < 0.1, "video": rng.choice(12, n),
        }  # fmt: skip

    def test_the_numbers_are_those_of_the_rows(self):
        rows = self.rows()
        found = ahead.read_ahead(rows, ahead.KINDS, n_boot=50)
        entry = found["by_move"]["4"][3]  # 1 to 2 patches
        self.assertEqual((entry["from"], entry["to"]), (1.0, 2.0))
        some = (rows["gap"] == 4) & (rows["ahead"] <= 6) & (rows["patches"] >= 1) & (rows["patches"] < 2)
        self.assertEqual((entry["rows"], entry["videos"]), (some.sum(), len(np.unique(rows["video"][some]))))
        for k, kind in enumerate(ahead.KINDS):
            self.assertAlmostEqual(entry[kind]["on"]["value"], (rows["off"][k][some] <= 16).mean(), places=9)
            self.assertAlmostEqual(entry[kind]["off_by"], np.median(rows["off"][k][some]), places=9)
            above = (rows["carried"][k] - rows["watched"])[some].sum()
            self.assertAlmostEqual(
                entry[kind]["gets"]["value"], above / (rows["followed"] - rows["watched"])[some].sum(), places=9
            )
            self.assertAlmostEqual(entry[kind]["outside"], rows["outside"][k][some].mean(), places=9)
            self.assertAlmostEqual(entry[kind]["carried"]["value"], rows["carried"][k][some].mean(), places=9)
            gain = (rows["carried"][k] - rows["watched"])[some]
            self.assertAlmostEqual(entry[kind]["over_stays"]["value"], gain.mean(), places=9)
            share = (rows["off"][k] / (16 * rows["patches"]))[some]
            self.assertAlmostEqual(entry[kind]["off_by_share"], np.median(share), places=9)
            near, video = rows["off"][k] <= 16, rows["video"]
            each = [near[some & (video == v)].mean() for v in np.unique(video[some])]
            self.assertAlmostEqual(entry[kind]["on_mean_of_videos"], np.mean(each), places=9)
        self.assertAlmostEqual(entry["both_answered_by"]["tokens"], (rows["said"][some] == 1).mean(), places=9)
        for name in ("watched", "followed"):
            self.assertAlmostEqual(entry[name]["value"], rows[name][some].mean(), places=9)
        self.assertAlmostEqual(entry["largest_video"], np.bincount(rows["video"][some]).max() / some.sum(), places=9)
        every = (rows["gap"] == 4) & (rows["ahead"] <= 6)
        self.assertEqual(found["everywhere"]["4"]["rows"], every.sum())
        self.assertAlmostEqual(entry["true"]["gets"]["value"], 0.9, delta=0.03)
        self.assertLess(entry["true"]["on"]["low"], entry["true"]["on"]["value"])
        self.assertEqual(entry["true"]["on"]["groups"], entry["videos"])
        # by how far ahead: every horizon, where it went a patch or more, and two
        late = [e for e in found["by_ahead"]["2"] if e["frames"] == 24]
        for e in late:
            some = (rows["gap"] == 2) & (rows["ahead"] == 24) & (rows["patches"] >= e["from"])
            self.assertEqual(e["rows"], some.sum())
        self.assertEqual([e["from"] for e in late], [1.0, 2.0])

    def test_a_share_of_the_way_is_the_same_whatever_the_patch(self):
        """What stays misses by all of the way, at every size of the square; `off` is in px of 256 and `patches` in
        patches, so that a patch of 32 px (128 / 16) is not one of 16."""
        for patch in (32.0, 256 * 14 / 256, 256 * 16 / 384, 16.0):
            rows = self.rows()
            rows["off"][-1] = patch * rows["patches"]
            found = ahead.read_ahead(rows, ahead.KINDS, n_boot=5, patch=patch)
            for entry in (found["everywhere"]["4"], found["by_move"]["2"][3], found["by_ahead"]["4"][0]):
                self.assertAlmostEqual(entry["stays"]["off_by_share"], 1.0, places=9, msg=str(patch))

    def test_an_interval_that_is_not_there_is_no_failure(self):
        rows, real = self.rows(), ahead._ratio
        for end in ("low", "high"):
            with mock.patch.object(ahead, "_ratio", lambda *a: {**real(*a), end: float("nan")}):
                asked = ahead.read_ahead(rows, ahead.KINDS, n_boot=5)["asked"]
            self.assertEqual({one["met"] for one in asked}, {None})

    def test_no_interval_no_value(self):
        """So that a line cannot fail for want of the end of its interval."""
        got = pointtrack._interval(0.3, np.array([np.nan, np.inf]), 3)
        self.assertTrue(np.isnan([got["value"], got["low"], got["high"]]).all())

    def test_the_interval_is_that_of_videos(self):
        video = np.repeat(np.arange(20), 50)
        own = np.random.default_rng(0).normal(0.5, 0.2, 20)[video]
        found = ahead._ratio(own, np.ones(1000), video, np.ones(1000, dtype=bool), 500, 0)
        self.assertAlmostEqual(found["value"], own.mean(), places=9)
        self.assertGreater(found["high"] - found["low"], 0.1)  # over the 1,000 rows it would be 0.025
        self.assertTrue(np.isnan(ahead._ratio(own, own, video, np.zeros(1000, dtype=bool), 5, 0)["value"]))

    def test_the_lines_asked(self):
        rows = self.rows(4000)
        rows["off"][0] = np.where(rows["ahead"] == 24, 20.0, 3.0)  # near soon, off a second ahead
        rows["off"][3] = np.where(np.arange(4000) % 2, 3.0, 30.0)
        asked = {one["name"]: one for one in ahead.read_ahead(rows, ahead.KINDS, n_boot=20)["asked"]}
        self.assertEqual({name: one["met"] for name, one in asked.items()},
                         {"114": True, "115": False, "116": True, "117": True, "132": True, "133": True})  # fmt: skip
        some = (rows["gap"] == 4) & (rows["ahead"] <= 6) & (rows["patches"] >= 1) & (rows["patches"] < 2)
        self.assertEqual(asked["114"]["rows"], some.sum())
        some = (rows["gap"] == 4) & (rows["ahead"] == 24) & (rows["patches"] >= 2)
        self.assertEqual(asked["117"]["rows"], some.sum())
        self.assertAlmostEqual(asked["116"]["value"], 0.6, delta=0.02)
        self.assertEqual(asked["116"]["asked"], "least 0.5")
        exact = {**rows, "off": np.full_like(rows["off"], 16.0)}  # a patch off is still on it
        self.assertEqual(ahead.read_ahead(exact, ahead.KINDS, n_boot=5)["asked"][0]["value"], 1.0)
        none = {key: value[..., rows["patches"] < 1] for key, value in rows.items()}
        found = ahead.read_ahead(none, ahead.KINDS, n_boot=5)
        self.assertEqual([one["met"] for one in found["asked"]], [None] * 5 + [True])  # 133 is of every point
        text = ahead.format_report(found, ahead.KINDS)
        self.assertEqual(text.count("NOT READ"), 5)
        text = ahead.format_report(ahead.read_ahead(rows, ahead.KINDS, n_boot=5), ahead.KINDS)
        self.assertIn("114: true, on, least 0.8 asked: +1.00", text)
        self.assertIn("rows of 12 videos (the largest 0.", text)
        self.assertIn("115: both, on, least 0.6 asked: ", text)
        self.assertEqual((text.count("): MET"), text.count("): FAILED")), (5, 1))
        found = ahead.read_ahead(rows, ahead.KINDS, n_boot=5)
        lines = ahead.format_report(found, ahead.KINDS).split("\n")
        for i, kind in enumerate(ahead.KINDS):  # every kind under its own name
            entry = found["everywhere"]["2"][kind]
            self.assertTrue(lines[1 + i].startswith(f"      {kind:<9} on it {entry['on']['value']:+.2f} ["))
            self.assertIn(f"   carried {entry['carried']['value']:+.2f} [", lines[1 + i])
            self.assertIn(f"   gets {entry['gets']['value']:+.2f} [", lines[1 + i])
            self.assertIn(f"   over staying {entry['over_stays']['value']:+.2f} [", lines[1 + i])
            self.assertIn(f", mean of videos {entry['on_mean_of_videos']:.2f}   off by", lines[1 + i])
            self.assertIn(f" of the way, out of the picture {entry['outside']:.2f}   carried", lines[1 + i])
        entry = found["everywhere"]["2"]
        self.assertIn(f", to be had {entry['to_be_had']['value']:+.2f} [", lines[1 + len(ahead.KINDS)])
        for start in ("   1 to 2: ", "   24 frames ahead, 2 patches or more: "):
            for line in (one for one in lines if one.startswith(start)):
                self.assertRegex(line, r"\d+ rows, \d+ videos, the largest 0\.\d\d of the rows$")

    def test_whose_lines_they_are_and_when_they_are_not_read(self):
        self.assertEqual([(one[0], one[1], one[2], one[3], one[4], one[5]) for one in ahead.ASKED],
                         [("114", "any", "true", "on", "least", 0.8), ("115", "pair", "both", "on", "least", 0.6),
                          ("116", "pair", "both", "gets", "least", 0.5), ("117", "any", "true", "on", "under", 0.5),
                          ("131", "frame", "both", "gets", "least", 0.5),
                          ("132", "pair", "true", "gets", "least", 0.7),
                          ("133", "any", "both", "over_stays", "over", 0.0),
                          ("134", "any", "path", "over_stays", "over", 0.0),
                          ("135", "any", "path", "gets", "least", 0.5),
                          ("136", "any", "path", "over_stays", "least", -0.01),
                          ("137", "any", "path", "over_both", "over", 0.0),
                          ("142", "any", "path_true", "over_stays", "over", 0.0)])  # fmt: skip
        self.assertEqual([one[6:] for one in ahead.ASKED[-5:]],
                         [((2, 4), (0.0, np.inf)), ((2, 4), (1.0, np.inf)), ((2, 4), (0.0, 0.5)),
                          ((2, 4), (0.0, np.inf)), ((2, 4), (0.0, np.inf))])  # fmt: skip
        rows = self.rows()

        def names(rows=rows, kinds=ahead.KINDS, **more):
            return [one["name"] for one in ahead.read_ahead(rows, kinds, n_boot=5, **more)["asked"]]

        self.assertEqual(names(), ["114", "115", "116", "117", "132", "133"])
        self.assertEqual(names(encoder="frame"), ["114", "117", "131", "133"])
        self.assertEqual(names(patch=8.0), [])  # a patch is not 16 px of the 256-pixel square
        less = {key: np.delete(value, 2, axis=0) if value.ndim == 2 else value for key, value in rows.items()}
        self.assertEqual(names(less, [kind for kind in ahead.KINDS if kind != "pixels"]), ["114", "117", "132"])

    def test_a_share_of_next_to_nothing_is_not_given_and_a_gain_asks_for_its_interval(self):
        rows = self.rows()
        rows["followed"] = rows["watched"] + 0.04
        entry = ahead.read_ahead(rows, ahead.KINDS, n_boot=5)["by_move"]["4"][3]
        self.assertTrue(np.isnan(entry["both"]["gets"]["value"]))
        rows["followed"] = rows["watched"] + 0.06
        entry = ahead.read_ahead(rows, ahead.KINDS, n_boot=5)["by_move"]["4"][3]
        self.assertTrue(np.isfinite(entry["both"]["gets"]["value"]))
        # over `WORTH` in the mean, and 0 inside the interval of what there is to be had
        rows["followed"] = rows["watched"] + np.where(rows["video"] % 2, 0.70, -0.40)
        entry = ahead.read_ahead(rows, ahead.KINDS, n_boot=200)["by_move"]["4"][3]
        self.assertTrue(entry["to_be_had"]["value"] > 0.05 and entry["to_be_had"]["low"] < 0)
        self.assertTrue(np.isnan(entry["both"]["gets"]["value"]))
        # half the videos gain and half lose, the first by a hair more: a gain above 0, and 0 inside its interval
        rows["carried"][3] = rows["watched"] + np.where(rows["video"] % 2, 0.11, -0.10)
        (line,) = [one for one in ahead.read_ahead(rows, ahead.KINDS, n_boot=200)["asked"] if one["name"] == "133"]
        self.assertTrue(line["value"] > 0 > line["low"])
        self.assertFalse(line["met"])

    def test_the_path_is_held_against_both(self):
        rows, kinds = self.rows(), [*ahead.KINDS, *ahead.PATH]
        more = rows["carried"][3] + np.where(rows["patches"] < 0.5, -0.02, 0.05)
        rows["carried"] = np.concatenate([rows["carried"], rows["followed"][None], more[None]])
        for key in ("off", "outside"):
            rows[key] = np.concatenate([rows[key], rows[key][:2]])
        found = ahead.read_ahead(rows, kinds, n_boot=50)
        asked = {one["name"]: one for one in found["asked"]}
        some = (rows["gap"] == 4) & np.isin(rows["ahead"], (2, 4))
        far, near = rows["patches"] >= 1, rows["patches"] < 0.5
        for name, rows_ in (("134", some), ("135", some & far), ("136", some & near), ("137", some)):
            self.assertEqual(asked[name]["rows"], rows_.sum())
        self.assertAlmostEqual(asked["137"]["value"], np.where(rows["patches"] < 0.5, -0.02, 0.05)[some].mean())
        self.assertAlmostEqual(asked["134"]["value"], (more - rows["watched"])[some].mean())
        for entry, h in zip(found["every_ahead"]["2"], ahead.AHEAD):
            self.assertEqual((entry["frames"], entry["rows"]), (h, ((rows["gap"] == 2) & (rows["ahead"] == h)).sum()))
        text = ahead.format_report(found, kinds)
        self.assertEqual(text.count("   every point, "), 2 * len(ahead.AHEAD))
        self.assertIn(f"path {found['every_ahead']['2'][1]['path']['over_stays']['value']:+.2f} [", text)
        less = {key: np.delete(value, 2, axis=0) if value.ndim == 2 else value for key, value in rows.items()}
        names = [one["name"] for one in ahead.read_ahead(less, [k for k in kinds if k != "pixels"], n_boot=5)["asked"]]
        self.assertEqual(names, ["114", "117", "132", "142"])

    def test_moving_that_sends_still_things_off_is_seen_over_every_point(self):
        """The reviewer's case: among the points that went a patch or more all is well, and moving costs more than it
        gives, since most points are still and half of them are sent away."""
        rng = np.random.default_rng(4)
        n = 4000
        still, sent = rng.uniform(size=n) < 0.7, rng.uniform(size=n) < 0.5
        patches = np.where(still, 0.1, rng.uniform(1, 2, n))
        watched = np.where(still, 0.75, 0.40)
        off = np.where(still, np.where(sent, 30.0, 1.0), 8.0)
        carried = np.where(still, np.where(sent, 0.45, 0.75), 0.60)
        rows = {
            "gap": np.full(n, 4), "ahead": np.full(n, 4), "patches": patches, "watched": watched,
            "followed": np.where(still, 0.75, 0.70), "said": np.zeros(n, dtype=int), "video": rng.choice(20, n),
            "off": np.stack([np.zeros(n), off, off, off, 16 * patches]), "outside": np.zeros((5, n), dtype=bool),
            "carried": np.stack([np.where(still, 0.75, 0.70), carried, carried, carried, watched]),
        }  # fmt: skip
        found = ahead.read_ahead(rows, ahead.KINDS, n_boot=100)
        met = {one["name"]: one["met"] for one in found["asked"]}
        self.assertEqual((met["115"], met["116"], met["133"]), (True, True, False))
        every = found["everywhere"]["4"]
        self.assertLess(every["both"]["on"]["value"], every["stays"]["on"]["value"])
        self.assertLess(every["both"]["over_stays"]["high"], 0.0)
        self.assertTrue(np.isnan(found["by_move"]["4"][0]["both"]["gets"]["value"]))  # a still point: nothing to get
        self.assertIn("gets not read", ahead.format_report(found, ahead.KINDS))


class TheAheadCommand(unittest.TestCase):
    def go(self, folder, *more, data=None, tubelet=2, size=128):
        path = Path(folder) / "tapvid.pkl"
        path.write_bytes(pickle.dumps(data if data is not None else test_follow.TheCommand().data()))

        def load_encoder(args, resolution, frames_per_clip=16):
            return PatchLooks(tubelet), {"patch_size": 16, "tubelet_size": tubelet}, "made_up", torch.device("cpu")

        given = ["pointtrack-ahead", "--run", folder, "--tapvid", str(path), "--out", folder]
        given += ["--size", str(size)]
        with mock.patch.object(run, "load_encoder", load_encoder), mock.patch.object(pointtrack, "MIN_LABELS", 5), \
                mock.patch.object(follow, "REACH", 3), mock.patch.object(ahead, "WORTH", 0.01):
            return run.main([*given, "--every", "4", *more])

    def test_from_the_pixels_to_the_report(self):
        for tubelet, order in ((2, "xy"), (1, "yx")):
            with tempfile.TemporaryDirectory() as folder:
                data = test_follow.TheCommand().data(order=order)
                self.go(folder, "--point-order", order, "--tag", "things", data=data, tubelet=tubelet)
                name = "g0_pointtrack_ahead_made_up_size128_every4_things"
                written = json.loads((Path(folder) / f"{name}.json").read_text())
                with np.load(Path(folder) / f"{name}_rows.npz") as saved:
                    rows = {key: saved[key] for key in saved.files}
                path = Path(folder) / f"{name}_path.npz"
                with np.load(path) as saved:
                    learned = {key: saved[key] for key in saved.files}
                # read again with what was learned given: the same videos by name, each from the others
                self.go(folder, "--point-order", order, "--tag", "again", "--path-from", str(path), data=data,
                        tubelet=tubelet)  # fmt: skip
                self.assertFalse((Path(folder) / f"{name[:-6]}again_path.npz").exists())
                with self.assertRaisesRegex(SystemExit, "pixels"):
                    self.go(folder, "--no-pixels", "--path-from", str(path), "--point-order", order, data=data,
                            tubelet=tubelet)  # fmt: skip
                self.assertEqual((str(learned["encoder"]), int(learned["size"])), ("made_up", 128))
                with np.load(Path(folder) / f"{name[:-6]}again_rows.npz") as saved:
                    for key in saved.files:
                        np.testing.assert_array_equal(saved[key], rows[key], err_msg=key)
            self.assertEqual(list(learned["names"]), [f"thing{v}" for v in range(6)])
            self.assertEqual(learned["found"].shape, (7, len(foresee.GRID)))
            np.testing.assert_allclose(written["settings"]["a_match_is_off_px"], learned["sizes"][-1], atol=0.01)
            self.assertEqual(list(rows["kinds"]), [*ahead.KINDS, *ahead.PATH])
            self.assertEqual(rows["off"].shape, (7, len(rows["video"])))
            self.assertEqual(set(rows["video"]), set(range(6)))
            self.assertEqual(written["settings"]["one_token_a_frame"], tubelet == 1)
            self.assertTrue(written["settings"]["pixels"])
            entry = written["ahead"]["by_move"]["4"][2]  # half a patch to one: things that go straight
            self.assertGreater(entry["rows"], 30)
            self.assertGreater(entry["true"]["on"]["value"], 0.99)
            self.assertGreater(entry["pixels"]["on"]["value"], 0.9)
            self.assertGreater(entry["both"]["on"]["value"], 0.9)
            self.assertGreater(entry["true"]["gets"]["value"], 0.9)
            self.assertGreater(entry["both"]["gets"]["value"], 0.6)
            self.assertGreater(entry["path_true"]["gets"]["value"], 0.9)
            self.assertGreater(entry["path"]["gets"]["value"], 0.6)
            self.assertAlmostEqual(entry["stays"]["over_stays"]["value"], 0.0, places=6)
            self.assertEqual(written["ahead"]["asked"], [])  # patches of 32 px of the 256-pixel square

    def test_its_lines_and_what_is_handed_on(self):
        """At 256 pixels: whose lines are read, points out of sight left out, every look that of its own frame alone,
        and the mean token of the place, over the OTHER videos, taken off; with a token a frame and one a pair."""
        for tubelet, lines in ((1, ["114", "117", "142"]), (2, ["114", "117", "132", "142"])):  # no pixels
            with self.subTest(tubelet=tubelet):
                self.handed_on(tubelet, lines)

    def handed_on(self, tubelet, lines):
        data, given, real = test_follow.TheCommand().data(n_videos=3), [], ahead.of_video
        for record in data.values():
            record["occluded"][0, 5:12] = True  # in the middle of the picture

        def kept(looks, frames, tracks, seen, *more):
            given.append((looks, seen, more[-1]))
            return real(looks, frames, tracks, seen, *more)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ahead, "of_video", kept):
            report = self.go(folder, "--no-pixels", data=data, tubelet=tubelet, size=256)
            with np.load(next(Path(folder).glob("*_path.npz"))) as saved:
                learned = {key: saved[key] for key in ("sizes", "found", "true")}
        self.assertEqual([one["name"] for one in report["ahead"]["asked"]], lines)
        encoder = PatchLooks(1)

        def tokens(video):
            return encoder(pointtrack.square_frames(video, 256)[None].transpose(1, 2))[0].reshape(len(video), 256, -1)

        middles = [record["video"][len(record["video"]) // 2][None] for record in data.values()]
        middles = torch.stack([tokens(middle)[0] for middle in middles])
        self.assertGreater(np.abs(learned["true"][:3] - learned["true"][3]).max(axis=1).min(), 1e-4)
        for number, (looks, seen, its) in enumerate(given):
            for key in learned:  # what the other videos taught
                np.testing.assert_array_equal(its[key], learned[key][number])
            record = data[f"thing{number}"]
            self.assertFalse(seen[0, 5:12].any())
            self.assertTrue(seen[1, 5:12].all())
            others = middles[[i for i in range(3) if i != number]].mean(dim=0)
            wanted = F.normalize(tokens(record["video"]) - others, dim=2).reshape(looks.shape)
            self.assertTrue(torch.allclose(looks, wanted, atol=1e-4))

    def test_more_frames_than_can_be_held_ask_for_what_was_learned(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, "MOST_HELD", 239 * 64):
            with self.assertRaisesRegex(SystemExit, "path-from"):
                self.go(folder, "--no-pixels")

    def test_without_the_pixels_and_with_one_video(self):
        with tempfile.TemporaryDirectory() as folder:
            found = self.go(folder, "--no-pixels", "--max-videos", "3")["ahead"]
            self.assertNotIn("pixels", found["by_move"]["4"][2])
            self.assertEqual(found["by_move"]["4"][2]["both_answered_by"]["pixels"], 0.0)
            fewer = self.go(folder, "--no-pixels", "--max-videos", "3", "--every", "8")["ahead"]  # half the frames
            many, few = (sum(e["rows"] for e in x["by_move"]["4"]) for x in (found, fewer))
            self.assertTrue(0.3 * many < few < 0.7 * many)
            name = "g0_pointtrack_ahead_made_up_size128_every4_first3_nopixels.json"
            self.assertTrue((Path(folder) / name).exists())
            written = json.loads(next(Path(folder).glob("*_nopixels.json")).read_text())
            self.assertFalse(written["settings"]["pixels"])
            with self.assertRaisesRegex(SystemExit, "two videos or more"):
                self.go(folder, "--max-videos", "1")


if __name__ == "__main__":
    unittest.main()
