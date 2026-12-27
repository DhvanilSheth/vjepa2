# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Foretell, compare, put right (evals/input_format_study/loop.py), on things whose way is known."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import foresee, follow, loop, pointtrack, run
from tests.probes import test_follow
from tests.probes.test_follow import PatchLooks

PATCH, GRID = 16, 16
EVEN = np.full(len(foresee.GRID), 1.0 / len(foresee.GRID))
STEADY = np.array([float(one == (4.0, 100.0, 1.0)) for one in foresee.GRID])
LEARNED = {"sizes": np.array([1.0, 9.0, 2.0]), "found": STEADY, "true": STEADY}


def world(way, n_frames, strange=()):
    """Looks [T, G, G, D] of one thing at way[t] (pixels) on a ground of other looks, and others like it, less so, at
    the cells `strange`; its track [1, T, 2]; seen."""
    g = torch.Generator().manual_seed(0)
    ground, thing = F.normalize(torch.randn(GRID, GRID, 64, generator=g), dim=2), torch.zeros(64)
    thing[0] = 1.0
    looks = ground[None].repeat(n_frames, 1, 1, 1)
    looks[..., 0] = 0.0
    for x, y in strange:
        looks[:, y, x] = 0.6 * thing + 0.8 * looks[:, y, x]
    for t in range(n_frames):
        x, y = (np.asarray(way[t]) // PATCH).astype(int)
        looks[t, y, x] = thing
    return F.normalize(looks, dim=3), np.asarray(way, dtype=np.float64)[None], np.ones((1, n_frames), dtype=bool)


def places(cells):
    return [(16 * x + 8.0, 16 * y + 8.0) for x, y in cells]


class TheWindows(unittest.TestCase):
    """What `follow.follow` does for the kinds that are new; steps of 2 cells are in its window of 2.5, 3 and more are
    not."""

    def follow(self, cells, kinds, strange=()):
        looks, track, _ = world(places(cells), len(cells), strange)
        point = torch.tensor(track[:, 0], dtype=torch.float32)
        found, _ = follow.follow(
            looks, torch.tensor([0]), point, PATCH, kinds, loop.foretells(LEARNED, 6, 1.0)
        )  # fmt: skip
        return np.linalg.norm(found[:, 0].numpy() - track[0][None], axis=2)

    def test_a_thing_that_goes_faster_and_faster_is_stayed_with_by_its_path_alone(self):
        cells = [(x, 8) for x in (0, 1, 3, 5, 8, 11, 14)]  # its last steps are out of the window about where it was
        off = self.follow(cells, tuple(("fixed", way) for way in (False, "path")))
        self.assertGreater(off[0, 4:].min(), 16.0)
        self.assertLess(off[1].max(), 4.0)

    def test_a_thing_that_turns_back_is_looked_for_where_it_was_too(self):
        cells = [(2, 8), (4, 8), (6, 8), (8, 8), (6, 8), (4, 8)]
        off = self.follow(cells, (("fixed", "path"),))
        self.assertLess(off.max(), 4.0)

    def test_a_thing_that_goes_steadily_is_as_well_found_at_first_as_in_a_wide_window(self):
        """3 cells a look from the first: a thing found once has no path, and is looked for as `wide` does."""
        cells = [(1 + 3 * t, 8) for t in range(5)]
        off = self.follow(cells, tuple(("fixed", way) for way in ("wide", "path", False)))
        self.assertLess(off[:2].max(), 4.0)
        self.assertGreater(off[2, 1:].min(), 16.0)

    def test_once_it_has_a_path_its_window_is_no_larger(self):
        ways = tuple(("fixed", way) for way in ("wide", "path", "mirror"))
        off = self.follow([(8, 8), (8, 8), (8, 8), (11, 8)], ways)
        self.assertLess(off[0].max(), 4.0)
        self.assertGreater(off[1:, 3].min(), 16.0)

    def test_the_mirror_looks_at_as_much_and_the_other_way(self):
        ways = tuple(("fixed", way) for way in ("path", "mirror"))
        off = self.follow([(6, 8), (8, 8), (10, 8), (14, 8)], ways)  # goes on, out of the window about where it was
        self.assertLess(off[0].max(), 4.0)
        self.assertGreater(off[1, 3], 16.0)
        off = self.follow([(6, 8), (8, 8), (10, 8), (6, 8)], ways)  # and back, as far as it went on
        self.assertGreater(off[0, 3], 16.0)
        self.assertLess(off[1].max(), 4.0)

    def test_a_thing_out_of_sight_is_looked_for_where_it_was_last_found_too(self):
        """It goes 2 cells a look, is hidden for 3 looks, and has not gone on."""
        cells = [(1, 8), (3, 8), (5, 8), (5, 8), (5, 8), (5, 8), (5, 8), (5, 8)]
        looks, track, _ = world(places(cells), 8)
        looks[3:6] = looks[0].roll(5, dims=0)
        looks[3:6, ..., 0] = -0.1
        with mock.patch.object(follow, "WIDEN", 0.0):
            found, _ = follow.follow(
                looks, torch.tensor([0]), torch.tensor(track[:, 0], dtype=torch.float32), PATCH, (("views", "path"),),
                lambda last, when, t: last[:, 0] + 32.0 * (t - when[:, :1]) * torch.tensor([1.0, 0.0]),
            )  # fmt: skip
        self.assertLess(np.linalg.norm(found[0, 0, 6:].numpy() - track[0][6:], axis=1).max(), 4.0)

    def test_the_wide_window_has_twice_the_size(self):
        for step, wide in ((3, True), (4, False)):  # 2.5 patches, and 3.54
            off = self.follow([(4, 8), (4 + step, 8)], (("fixed", False), ("fixed", "wide")))
            self.assertGreater(off[0, 1], 16.0)
            self.assertEqual(off[1, 1] < 4.0, wide, step)

    def test_the_path_is_told_the_places_last_found_and_when(self):
        told = []

        def foretells(last, when, t):
            told.append((last.clone(), when.clone(), t))
            return last[:, 0]

        cells = [(2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8)]
        looks, track, _ = world(places(cells), 6)
        looks[3] = looks[0].roll(5, dims=0)
        looks[3, ..., 0] = -0.1  # out of sight at 3, and nothing there is like it
        found, sure = follow.follow(
            looks, torch.tensor([0]), torch.tensor(track[:, 0], dtype=torch.float32), PATCH, (("views", "path"),),
            foretells,
        )  # fmt: skip
        self.assertEqual(sure[0, 0].tolist(), [False, True, True, False, True, True])
        self.assertEqual([one[1][0].tolist() for one in told],
                         [[0, -1, -1, -1], [1, 0, -1, -1], [2, 1, 0, -1], [2, 1, 0, -1], [4, 2, 1, 0]])  # fmt: skip
        np.testing.assert_allclose(told[4][0][0].numpy(), track[0][[4, 2, 1, 0]], atol=4.0)
        self.assertEqual([one[2] for one in told], [1, 2, 3, 4, 5])
        told.clear()
        follow.follow(looks, torch.tensor([4]), torch.tensor(track[:, 4], dtype=torch.float32), PATCH,
                      (("views", "path"),), foretells)  # fmt: skip
        self.assertEqual([one[1][0].tolist() for one in told], [[4, -1, -1, -1]])  # given at 4, and not at 0

    def test_the_kinds_there_were_are_as_they_were(self):
        old = tuple((memory, way) for memory in ("fixed", "views") for way in (False, True))
        for seed in range(12):
            rng = np.random.default_rng(seed)
            cells = np.clip(np.cumsum(rng.integers(-3, 4, (12, 2)), axis=0) + 8, 0, 15)
            looks, track, _ = world(places(cells), 12, strange=rng.integers(0, 16, (12, 2)))
            given = torch.tensor([0]), torch.tensor(track[:, 0], dtype=torch.float32), PATCH
            alone, _ = follow.follow(looks, *given, old)
            among, _ = follow.follow(looks, *given, loop.KINDS, loop.foretells(LEARNED, 6, 1.0))
            for i, kind in enumerate(old):
                np.testing.assert_array_equal(alone[i], among[loop.KINDS.index(kind)])
            # and `wide` is the plain one with a window of twice the size, and nothing else
            root = 2**0.5 * (1 + 1e-5)  # a place just on its edge is in it
            with mock.patch.object(follow, "NEAR", root * follow.NEAR), \
                    mock.patch.object(follow, "WIDEN", root * follow.WIDEN):
                larger, _ = follow.follow(looks, *given, (("fixed", False), ("views", False)))
            for i, memory in enumerate(("fixed", "views")):
                np.testing.assert_array_equal(larger[i], among[loop.KINDS.index((memory, "wide"))])


class ItsPath(unittest.TestCase):
    def test_the_frames_between_looks_and_the_size_of_the_square_are_reckoned_with(self):
        rng = np.random.default_rng(0)
        last, when = rng.uniform(0, 128, (3, 4, 2)), np.array([[7, 6, 4, 0], [5, 2, -1, -1], [3, -1, -1, -1]])
        learned = {"sizes": np.array([1.0, 9.0, 3.0]), "found": EVEN}
        got = loop.foretells(learned, 4, 2.0)(torch.tensor(last), torch.tensor(when), 9).numpy()
        for r, k in enumerate((3, 1, 0)):
            if k == 0:
                np.testing.assert_allclose(got[r], last[r, 0])  # one place says nothing of where it goes
                continue
            before = 2 * (last[r, 1 : 1 + k] - last[r, 0])[None]
            back = 4.0 * (when[r, 1 : 1 + k] - when[r, 0])[None]
            goes = foresee.foretell(EVEN, before, back, np.full((1, k), 3.0), np.array([4.0 * (9 - when[r, 0])]), 3.0)
            np.testing.assert_allclose(got[r], last[r, 0] + goes[0] / 2, rtol=1e-6)
        back = loop.foretells(learned, 4, 2.0)(torch.tensor(last, dtype=torch.float32), torch.tensor(when), 9)
        self.assertEqual(back.dtype, torch.float32)  # as it was asked


class TheRows(unittest.TestCase):
    def test_every_rate_starts_and_is_scored_at_the_same_frames(self):
        rng, n_frames = np.random.default_rng(0), 50
        tracks = 100 + np.cumsum(rng.normal(0, 4, (5, n_frames, 2)), axis=1)
        seen = rng.uniform(size=(5, n_frames)) < 0.8
        seen[3] = False
        seen[4, ::12] = False  # seen, and in none of the frames that count
        calls = []

        def followed(looks, start, point, patch, kinds, foretells):
            calls.append((len(looks), start.numpy().copy(), point.numpy().copy()))
            k = torch.arange(len(kinds))[:, None, None, None]
            rate = {50: 1, 25: 2, 13: 4, 9: 6, 5: 12}[len(looks)]
            at = torch.tensor(tracks[seen[:, ::12].any(axis=1)][:, ::rate])
            return at[None] + 3.0 * k * torch.tensor([1.0, 0.0]), None

        looks = torch.zeros(n_frames, 8, 8, 4)  # a square of 128 pixels
        with mock.patch.object(follow, "follow", followed):
            rows = loop.of_video(looks, tracks, seen, PATCH, LEARNED)
        self.assertEqual([one[0] for one in calls], [50, 25, 13, 9, 5])
        wanted = []
        for i in range(5):
            beats = [t for t in range(0, 50, 12) if seen[i, t]]
            wanted += [(i, beats[0], t) for t in beats[1:]]
        away = [np.linalg.norm(tracks[i, t] - tracks[i, s]) for i, s, t in wanted]
        np.testing.assert_allclose(rows["away"], np.array(away) / PATCH)
        np.testing.assert_array_equal(rows["ahead"], [t - s for _, s, t in wanted])
        self.assertEqual(rows["error"].shape, (5, len(loop.NAMES), len(wanted)))
        for r, rate in enumerate(loop.RATES):
            np.testing.assert_array_equal(calls[r][1] * rate, [[t for t in range(0, 50, 12) if seen[i, t]][0]
                                                               for i in range(3)])  # fmt: skip
            np.testing.assert_allclose(rows["error"][r, -1], 2 * np.array(away))  # still, px of 256
            for k in range(len(loop.KINDS)):
                np.testing.assert_allclose(rows["error"][r, k], 6.0 * k, atol=1e-4)
            for n, (i, s, t) in enumerate(wanted):
                steps = [np.linalg.norm(tracks[i, u] - tracks[i, u - rate]) for u in range(s + rate, t + 1, rate)
                         if seen[i, u] and seen[i, u - rate]]  # fmt: skip
                self.assertAlmostEqual(rows["leap"][r, n], max(steps, default=0.0) / PATCH, places=9)
        self.assertIsNone(loop.of_video(looks[:12], tracks[:, :12], seen[:, :12], PATCH, LEARNED))
        self.assertIsNone(loop.of_video(looks, tracks, seen & False, PATCH, LEARNED))

    def test_looks_that_are_not_scored_together_are_refused(self):
        looks, track, seen = world(places([(1, 1)] * 13), 13)
        with self.assertRaisesRegex(ValueError, "divide 12"):
            loop.of_video(looks, track, seen, PATCH, LEARNED, rates=(1, 5))

    def test_a_thing_that_leaps_is_stayed_with_by_its_path(self):
        """The whole of it: 8 px a frame from rest, looks every 4 and 6 frames."""
        at = np.minimum(24 + 0.12 * np.arange(37.0) ** 2, 245)
        looks, track, seen = world([(x, 136.0) for x in at], 37)
        rows = loop.of_video(looks, track, seen, PATCH, LEARNED)
        on = {name: rows["error"][:, k] <= 16 for k, name in enumerate(loop.NAMES)}
        six = loop.RATES.index(6)
        self.assertGreater(rows["leap"][six].max(), follow.NEAR)
        self.assertTrue(on["fixed, path"][six].all())
        self.assertFalse(on["fixed"][six].all())


class TheReport(unittest.TestCase):
    def rows(self, n=900):
        rng, k = np.random.default_rng(0), len(loop.NAMES)
        return {"error": rng.uniform(0, 32, (5, k, n)) * np.linspace(1.4, 0.6, k)[:, None],
                "leap": rng.uniform(0, 5, (5, n)), "away": rng.uniform(0, 4, n),
                "ahead": rng.choice([12, 24], n), "video": rng.choice(9, n)}  # fmt: skip

    def test_the_numbers_are_those_of_the_rows(self):
        rows = self.rows()
        report = loop.read_loop(rows, n_boot=50)
        moved = rows["away"] >= 1
        for i, rate in enumerate(loop.RATES):
            leaps = moved & (rows["leap"][i] > 2.5 * 2**0.5)
            found = report["rates"][str(rate)]
            for key, some in (("moved", moved), ("leaps", leaps), ("steps", moved & ~leaps)):
                on = {name: (rows["error"][i, k] <= 16)[some].mean() for k, name in enumerate(loop.NAMES)}
                for name in loop.NAMES:
                    self.assertAlmostEqual(found["followed"][name][key]["value"], on[name], places=9)
                    self.assertEqual(found["followed"][name][key]["rows"], some.sum())
                for a, b in loop.GAINS:
                    self.assertAlmostEqual(found["gains"][f"{a} over {b}"][key]["value"], on[a] - on[b], places=9)
        self.assertEqual(len(loop.GAINS), 12)

    def test_the_lines_asked(self):
        self.assertEqual(loop.ASKED, (
            ("138", 6, ("fixed, path", "fixed, mirror"), "moved", "over", 0.0),
            ("139", 6, ("fixed, path", "fixed, mirror"), "leaps", "least", 0.05),
            ("140", 1, ("fixed, path", "fixed"), "moved", "below", 0.02),
            ("141", 6, ("fixed, path", "fixed, wide"), "moved", "over", 0.0),
            ("143", 6, ("fixed, wide", "fixed"), "moved", "over", 0.0),
        ))  # fmt: skip
        rows = self.rows()
        report = loop.read_loop(rows, n_boot=100)
        for one, (name, rate, (a, b), key, way, value) in zip(report["asked"], loop.ASKED):
            got = report["rates"][str(rate)]["gains"][f"{a} over {b}"][key]
            self.assertEqual((one["value"], one["low"]), (got["value"], got["low"]))
            met = {"over": got["low"] > value, "least": got["value"] >= value, "below": got["high"] < value}[way]
            self.assertEqual(one["met"], met, name)
        self.assertEqual({one["met"] for one in report["asked"]}, {True, False})
        text = loop.format_report(report)
        self.assertEqual(text.count(": MET") + text.count(": FAILED"), 5)
        for one in report["asked"]:
            line = next(line for line in text.split("\n") if line.startswith(one["name"]))
            self.assertTrue(line.endswith("MET" if one["met"] else "FAILED"))
            self.assertIn(f"{one['value']:+.3f} [{one['low']:+.3f}", line)
        for k, name in enumerate(loop.NAMES):
            value = report["rates"]["1"]["followed"][name]["moved"]["value"]
            self.assertTrue(text.split("\n")[1 + k].startswith(f"   {name:<16} followed: moved {value:+.3f} ["))
        # a gain that may be 0.02 is not under it
        for gain, met in ((0.0, True), (0.018, False)):
            even = {**rows, "error": np.full_like(rows["error"], 20.0)}
            more = np.random.default_rng(1).uniform(size=900) < gain
            even["error"][0, loop.NAMES.index("fixed, path"), more] = 10.0
            asked = {one["name"]: one for one in loop.read_loop(even, n_boot=200)["asked"]}
            self.assertEqual(asked["140"]["met"], met)
        # an interval that is not there is no failure
        real = follow._mean
        for end in ("low", "high"):
            with mock.patch.object(follow, "_mean", lambda *a: {**real(*a), end: float("nan")}):
                self.assertEqual({one["met"] for one in loop.read_loop(rows, n_boot=5)["asked"]}, {None})
        # no such rows: not read, and not failed
        rows["leap"][:] = 0.0
        report = loop.read_loop(rows, n_boot=20)
        self.assertEqual([one["met"] for one in report["asked"] if one["of"] == "leaps"], [None])
        self.assertIn(": NOT READ", loop.format_report(report))


class TheLoopCommand(unittest.TestCase):
    def test_from_the_pixels_to_the_report(self):
        data = test_follow.TheCommand().data(n_videos=3)
        names, given, real = np.array(["thing1", "other"]), [], loop.of_video

        def kept(looks, tracks, seen, patch, learned):
            given.append((looks, tracks, seen, learned))
            return real(looks, tracks, seen, patch, learned)

        def load_encoder(args, resolution, frames_per_clip=16):
            return PatchLooks(2), {"patch_size": 16, "tubelet_size": 2}, "made_up", torch.device("cpu")

        with tempfile.TemporaryDirectory() as folder:
            path, learned = Path(folder) / "tapvid.pkl", Path(folder) / "a_path.npz"
            path.write_bytes(pickle.dumps(data))
            weights = np.stack([STEADY, EVEN, EVEN])  # thing1 has its own
            sizes = np.array([[1.0, 9.0, 2.0], [1.0, 9.0, 3.0], [1.0, 9.0, 4.0]])
            its = {"names": names, "sizes": sizes, "found": weights, "true": weights, "encoder": "made_up"}
            np.savez(learned, **its, size=128, pixels=True)
            with mock.patch.object(run, "load_encoder", load_encoder), mock.patch.object(loop, "of_video", kept):
                # the least number of labels is left as it is: no readout is fitted, and DAVIS has few of them
                run.main(["pointtrack-loop", "--run", folder, "--tapvid", str(path), "--out", folder, "--size", "128",
                          "--path-from", str(learned), "--tag", "things"])  # fmt: skip
                for unlike in ({"size": 256}, {"encoder": "another"}, {"pixels": False}, {"pixels": None}):
                    other = {**its, "size": 128, "pixels": True, **unlike}
                    np.savez(learned, **{key: value for key, value in other.items() if value is not None})
                    with self.assertRaisesRegex(SystemExit, next(iter(unlike))):
                        run.main(["pointtrack-loop", "--run", folder, "--tapvid", str(path), "--out", folder, "--size",
                                  "128", "--path-from", str(learned), "--tag", "unlike"])  # fmt: skip
            written = json.loads((Path(folder) / "g0_pointtrack_loop_made_up_size128_things.json").read_text())
            with np.load(Path(folder) / "g0_pointtrack_loop_made_up_size128_things_rows.npz") as saved:
                rows = {key: saved[key] for key in saved.files}
        self.assertEqual([one[3]["sizes"][2] for one in given], [4.0, 2.0, 4.0])
        self.assertEqual(written["settings"]["a_match_is_off_px"], 4.0)
        self.assertEqual(list(rows["kinds"]), list(loop.NAMES))
        self.assertEqual(rows["error"].shape, (5, 11, len(rows["video"])))
        self.assertEqual(set(rows["video"]), {0, 1, 2})
        self.assertEqual(set(written["loop"]["rates"]), {"1", "2", "4", "6", "12"})
        self.assertTrue(written["settings"]["path_from"].endswith("a_path.npz"))
        ways = written["loop"]["rates"]["1"]["followed"]
        self.assertGreater(ways["fixed"]["moved"]["value"], ways["still"]["moved"]["value"] + 0.2)
        # the mean token of the place, over the other videos, is taken off, and every look is of its own frame
        encoder = PatchLooks(1)

        def tokens(video):
            return encoder(pointtrack.square_frames(video, 128)[None].transpose(1, 2))[0].reshape(len(video), 64, -1)

        middles = torch.stack([tokens(one["video"][len(one["video"]) // 2][None])[0] for one in data.values()])
        for number, (looks, _, seen, _) in enumerate(given):
            others = middles[[i for i in range(3) if i != number]].mean(dim=0)
            wanted = F.normalize(tokens(data[f"thing{number}"]["video"]) - others, dim=2).reshape(looks.shape)
            self.assertTrue(torch.allclose(looks, wanted, atol=1e-4))
            self.assertFalse((seen & data[f"thing{number}"]["occluded"]).any())


if __name__ == "__main__":
    unittest.main()
