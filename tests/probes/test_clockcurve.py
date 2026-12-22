# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The response to the time told by how far a rendered pair moves
(evals/input_format_study/clockcurve.py), on codes whose answer is known."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from evals.input_format_study import clockcurve, kinematics, run, stimuli
from tests.probes import test_input_format_study as study

STILL = 2.0**-8  # px: what the codes below take a still pair for


def speed(d, t):
    return np.log2(d) - np.log2(t)


def move(d, t):
    return np.log2(d)


def flat_when_slow(d, t):
    """A code of speed that hardly tells a slow move from a slower one."""
    return np.logaddexp(0.0, 1.5 * (speed(d, t) - 0.5)) / 1.5


def small_moves_ignore_the_clock(d, t):
    """Follows every move in full, and the clock by 0.4 up to 2 px."""
    return np.log2(d) - np.where(d < 3, 0.4, 1.0) * np.log2(t)


def made_rows(code, scenes=30, noise=0.0, spread=0.0, seed=0, sizes=clockcurve.SIZES):
    """Rows as `clockcurve.collect` gives them: two thirds of the scenes for
    fitting, 8 directions of every size and 2 still pairs in each."""
    rng = np.random.default_rng(seed)
    d = np.array([size for size in sizes for _ in range(8)] + [0.0, 0.0])
    direction = np.array([k for _ in sizes for k in range(8)] + [-1, -1])
    rows = {
        "scene": np.repeat(np.arange(scenes), len(d)),
        "test": np.repeat((np.arange(scenes) >= scenes * 2 // 3).astype(np.int8), len(d)),
        "d": np.tile(d, scenes).astype(np.float32),
        "direction": np.tile(direction, scenes),
        "object": np.ones(scenes * len(d), dtype=np.int8),
        "token": np.zeros(scenes * len(d), dtype=np.int64),
        "x": {},
    }
    shown = np.where(rows["d"] > 0, rows["d"], STILL).astype(np.float64)
    gain = 1 + spread * rng.normal(size=scenes)[rows["scene"]]
    for t in clockcurve.TIMES:
        x = rng.normal(size=(len(shown), 4))
        x[:, 0] = gain * code(shown, t) + noise * rng.normal(size=len(shown))
        rows["x"][t] = x.astype(np.float32)
    return rows


def report_of(code, **kwargs):
    return clockcurve.analyse(clockcurve.answers(made_rows(code, **kwargs)), n_boot=200)


def values(report, pair, key="response"):
    return [cell[key]["value"] for cell in report["pairs"][str(pair)]["cells"]]


class TestWeights(unittest.TestCase):
    def test_the_slope_is_minus_the_change_over_an_octave(self):
        weights = clockcurve._slope((1, 2))
        np.testing.assert_allclose(weights, [1, -1, 0, 0, 0, 0], atol=1e-12)
        answers = 3.0 - 0.7 * np.log2(np.array(clockcurve.TIMES))
        self.assertAlmostEqual(float(answers @ clockcurve._slope(clockcurve.TIMES)), 0.7)
        self.assertAlmostEqual(float(answers @ clockcurve._slope((4, 6))), 0.7)

    def test_the_same_change_moves_the_pair_instead_of_the_clock(self):
        sizes = clockcurve.SIZES
        own = np.sin(np.log2(np.array(sizes)))  # any answer; on the grid it is taken as it is
        got = clockcurve._same_change(2, (1, 2), sizes, (4.0,)) @ own
        # 4 px told 1 is 8 px told 2; told 2 it is itself
        self.assertAlmostEqual(float(got[0]), np.sin(3.0) - np.sin(2.0))
        got = clockcurve._same_change(1, (2, 4), sizes, (4.0,)) @ own
        self.assertAlmostEqual(float(got[0]), np.sin(1.0) - np.sin(0.0))

    def test_between_two_sizes_it_is_taken_on_a_line(self):
        sizes = (1.0, 2.0, 4.0, 8.0)
        own = np.array([0.0, 1.0, 5.0, 6.0])
        got = clockcurve._same_change(4, (4, 6), sizes, (4.0,)) @ own  # 4 px and 4 * 4 / 6 px
        there = 1.0 + (np.log2(4 * 4 / 6) - 1.0) * 4.0
        self.assertAlmostEqual(float(got[0]), (5.0 - there) / np.log2(6 / 4))

    def test_a_pair_that_was_not_rendered_gives_no_number(self):
        weights = clockcurve._same_change(6, clockcurve.TIMES, clockcurve.SIZES, clockcurve.READ)
        self.assertEqual(np.isnan(weights).all(axis=1).tolist(), [False] * 5 + [True])  # 16 px told 1 is 96 px told 6
        for pair in (1, 2, 4):
            weights = clockcurve._same_change(pair, clockcurve.TIMES, clockcurve.SIZES, clockcurve.READ)
            self.assertTrue(np.isfinite(weights).all(), pair)


class TestKnownCodes(unittest.TestCase):
    def test_a_code_of_speed_follows_the_clock_at_every_size(self):
        report = report_of(speed)
        for pair in clockcurve.PAIRS:
            part = report["pairs"][str(pair)]
            self.assertAlmostEqual(part["sensitivity"]["value"], 1.0, delta=0.01)
            self.assertLess(part["error"]["value"], 0.02)
            np.testing.assert_allclose(values(report, pair), 1.0, atol=0.01)
            same = [v for v in values(report, pair, "same_change") if np.isfinite(v)]
            self.assertEqual(len(same), 5 if pair == 6 else 6)
            np.testing.assert_allclose(same, 1.0, atol=0.01)
            for cell in part["cells"]:
                for step in cell["steps"].values():
                    self.assertAlmostEqual(step["response"]["value"], 1.0, delta=0.02)
            self.assertAlmostEqual(part["rise"]["value"], 0.0, delta=0.01)
            self.assertTrue(part["reading"].startswith("not here"), part["reading"])

    def test_a_code_of_the_move_does_not_follow_it(self):
        report = report_of(move)
        for pair in clockcurve.PAIRS:
            self.assertAlmostEqual(report["pairs"][str(pair)]["sensitivity"]["value"], 1.0, delta=0.01)
            np.testing.assert_allclose(values(report, pair), 0.0, atol=0.02)
            np.testing.assert_allclose(values(report, pair, "same_change")[:5], 0.0, atol=0.02)

    def test_a_weak_answer_to_slow_moves_is_not_put_on_the_clock(self):
        report = report_of(flat_when_slow)
        part = report["pairs"]["1"]
        response, same = values(report, 1), values(report, 1, "same_change")
        self.assertLess(response[1], 0.5)
        self.assertGreater(np.mean(response[3:5]), 0.8)  # over the slope at all sizes, which is above that at 4 and 8 px
        np.testing.assert_allclose(same[1:], 1.0, atol=0.05)
        self.assertTrue(part["reading"].startswith("the move"), part["reading"])
        for pair in (2, 4):  # it holds under every readout and step where the pair was rendered
            for cell in report["pairs"][str(pair)]["cells"][2:]:
                self.assertAlmostEqual(cell["same_change"]["value"], 1.0, delta=0.05)
                self.assertAlmostEqual(cell["steps"]["2-4"]["same_change"]["value"], 1.0, delta=0.05)

    def test_a_clock_not_followed_on_small_moves_is_put_on_the_clock(self):
        report = report_of(small_moves_ignore_the_clock)
        response, same = values(report, 1), values(report, 1, "same_change")
        np.testing.assert_allclose(response, [0.4, 0.4, 0.4, 1, 1, 1], atol=0.02)
        np.testing.assert_allclose(same, [0.4, 0.4, 0.4, 1, 1, 1], atol=0.02)
        part = report["pairs"]["1"]
        self.assertAlmostEqual(part["rise"]["value"], 0.6, delta=0.02)
        self.assertTrue(part["reading"].startswith("the clock"), part["reading"])

    def test_a_still_pair_is_read_apart(self):
        report = report_of(lambda d, t: np.where(d == STILL, -8.0 - 0.3 * np.log2(t), speed(d, t)))
        for pair in clockcurve.PAIRS:
            self.assertAlmostEqual(report["pairs"][str(pair)]["still"]["value"], 0.3, delta=0.01)
            np.testing.assert_allclose(values(report, pair), 1.0, atol=0.01)

    def test_a_readout_that_does_not_follow_a_small_move_has_no_same_change(self):
        report = report_of(lambda d, t: np.maximum(np.log2(d), 2.0) - np.log2(t))
        same = values(report, 1, "same_change")
        self.assertTrue(np.isnan(same[:3]).all())
        self.assertTrue(np.isfinite(same[4:]).all())


class TestByHand(unittest.TestCase):
    def test_every_number_of_one_readout(self):
        """Answers of half an octave per octave of the move where a readout is
        fitted, of two outside, and a clock of its own at every size."""
        sizes = np.array(clockcurve.SIZES)
        log_d = np.log2(sizes)
        inside = np.clip(log_d, -1.0, 5.0)
        answer = 0.5 * inside + 2.0 * (log_d - inside)
        clock = np.interp(log_d, np.log2(clockcurve.READ), [0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
        log_t = np.log2(np.array(clockcurve.TIMES))
        table = np.concatenate([np.zeros((1, 6)), answer[:, None] - clock[:, None] * log_t[None]])
        found = {
            "scenes": np.arange(4), "left_out": 0, "table": dict.fromkeys(clockcurve.PAIRS, np.stack([table] * 4)),
            "error": dict.fromkeys(clockcurve.PAIRS, np.full(4, 0.2)),
            "error_of_mean": np.full(4, 1.5), "strength": dict.fromkeys(clockcurve.PAIRS, 0.1),
        }  # fmt: skip
        part = clockcurve.analyse(found, n_boot=20)["pairs"]["1"]
        self.assertAlmostEqual(part["sensitivity"]["value"], 0.5)
        cells = part["cells"]
        np.testing.assert_allclose([c["clock"]["value"] for c in cells], [0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
        np.testing.assert_allclose([c["response"]["value"] for c in cells], [0.2, 0.4, 0.6, 0.8, 1.0, 1.4])
        # from 4 px on, a sixth of the move is still inside the range fitted on
        np.testing.assert_allclose([c["followed"]["value"] for c in cells[3:]], 0.5)
        np.testing.assert_allclose([c["same_change"]["value"] for c in cells[3:]], [0.8, 1.0, 1.4])
        self.assertGreater(cells[0]["followed"]["value"], 1.0)  # half a pixel and less: the steep part
        self.assertAlmostEqual(part["rise"]["value"], (0.8 + 1.0) / 2 - 0.4)
        self.assertAlmostEqual(part["still"]["value"], 0.0)

    def test_the_error_does_not_cancel(self):
        report = report_of(speed, noise=0.3)
        self.assertAlmostEqual(report["pairs"]["2"]["error"]["value"], 0.3 * np.sqrt(2 / np.pi), delta=0.04)


class TestReadout(unittest.TestCase):
    def test_test_scenes_are_not_fitted_on(self):
        rows = made_rows(speed)
        test = rows["test"] == 1
        for x in rows["x"].values():
            x[test, 1] = x[test, 0]  # the test scenes hold it in a place the others do not
            x[test, 0] = 0.0
        report = clockcurve.analyse(clockcurve.answers(rows), n_boot=50)
        self.assertLess(abs(report["pairs"]["2"]["sensitivity"]["value"]), 0.05)
        self.assertTrue(report["pairs"]["2"]["reading"].startswith("not read"))

    def test_sizes_outside_the_range_are_not_fitted_on(self):
        rows = made_rows(speed)
        far = (rows["test"] == 0) & ((rows["d"] < 0.49) | (rows["d"] > 32.1))
        for x in rows["x"].values():
            x[far, 0] = 50.0
        report = clockcurve.analyse(clockcurve.answers(rows), n_boot=50)
        for pair in clockcurve.PAIRS:
            self.assertAlmostEqual(report["pairs"][str(pair)]["sensitivity"]["value"], 1.0, delta=0.01)
            self.assertLess(report["pairs"][str(pair)]["error"]["value"], 0.02)

    def test_background_tokens_are_left_out(self):
        rows = made_rows(speed)
        off = rows["direction"] == 3
        rows["object"][off] = 0
        for x in rows["x"].values():
            x[off, 0] = -40.0
        report = clockcurve.analyse(clockcurve.answers(rows), n_boot=50)
        np.testing.assert_allclose(values(report, 4), 1.0, atol=0.01)
        self.assertLess(report["pairs"]["4"]["error"]["value"], 0.02)

    def test_the_label_is_the_move_over_a_quarter_second(self):
        found = clockcurve.answers(made_rows(speed))
        at = clockcurve.SIZES.index(2.0) + 1
        for pair in clockcurve.PAIRS:
            table = found["table"][pair]
            self.assertEqual(table.shape, (10, len(clockcurve.SIZES) + 1, 6))
            np.testing.assert_allclose(table[:, at, pair - 1], np.log2(2 * 6 / pair), atol=0.02)
            np.testing.assert_allclose(table[:, at, 0], np.log2(2 * 6), atol=0.03)

    def test_the_error_of_the_mean_by_hand(self):
        report = report_of(speed)
        sizes = np.log2([s for s in clockcurve.SIZES if 0.5 <= s <= 32])
        self.assertAlmostEqual(report["error_of_mean"]["value"], np.abs(sizes - sizes.mean()).mean(), places=4)

    def test_a_scene_without_a_size_is_left_out(self):
        rows = made_rows(speed)
        drop = (rows["scene"] == 25) & np.isclose(rows["d"], 8.0)
        for key in ("scene", "test", "d", "direction", "object", "token"):
            rows[key] = rows[key][~drop]
        rows["x"] = {t: x[~drop] for t, x in rows["x"].items()}
        found = clockcurve.answers(rows)
        self.assertEqual(found["left_out"], 1)
        self.assertNotIn(25, found["scenes"])
        self.assertEqual(len(found["error"][1]), 9)
        self.assertEqual(clockcurve.analyse(found, n_boot=20)["scenes"], 9)

    def test_an_unknown_size_is_refused(self):
        rows = made_rows(speed)
        rows["d"][5] = 3.3
        with self.assertRaisesRegex(ValueError, "none of the sizes"):
            clockcurve.answers(rows)

    def test_intervals_come_from_the_scenes(self):
        tight = report_of(small_moves_ignore_the_clock)["pairs"]["1"]["cells"][1]["response"]
        wide = report_of(small_moves_ignore_the_clock, spread=0.4)["pairs"]["1"]["sensitivity"]
        self.assertEqual(tight["groups"], 10)
        self.assertLess(tight["high"] - tight["low"], 0.02)
        self.assertGreater(wide["high"] - wide["low"], 0.1)
        self.assertLess(wide["low"], wide["value"])
        self.assertLess(wide["value"], wide["high"])


class TestReading(unittest.TestCase):
    @staticmethod
    def _part(rise, same, readable=True):
        def entry(value, half=0.02):
            return {"value": value, "low": value - half, "high": value + half}

        cells = [{"px": px, "same_change": entry(9.0)} for px in clockcurve.READ]
        cells[1]["same_change"] = entry(same)
        return {"readable": readable, "rise": entry(rise), "cells": cells}

    def test_every_branch(self):
        for rise, same, start in (
            (0.10, 1.0, "not here"),
            (0.31, 1.0, "not decided: the interval of the rise"),
            (0.60, 1.0, "the move"),
            (0.60, 0.5, "the clock"),
            (0.60, 1.6, "the other way"),
            (0.60, 0.79, "not decided: the interval of the same change"),
            (0.60, 1.26, "not decided: the interval of the same change"),
            (0.60, float("nan"), "not decided: the readout"),
        ):
            self.assertTrue(clockcurve.reading(self._part(rise, same)).startswith(start), (rise, same))
        self.assertTrue(clockcurve.reading(self._part(0.6, 1.0, readable=False)).startswith("not read"))


    def test_an_interval_without_bounds_decides_nothing(self):
        part = self._part(0.6, 1.0)
        for value in (0.5, 1.0, 1.6):
            part["cells"][1]["same_change"] = {"value": value, "low": float("nan"), "high": float("nan")}
            self.assertTrue(clockcurve.reading(part).startswith("not decided"), value)
        part["rise"] = {"value": 0.6, "low": float("nan"), "high": 0.7}
        self.assertTrue(clockcurve.reading(part).startswith("not decided"))


class TestVerdict(unittest.TestCase):
    CLOCK, MOVE, OTHER, NONE = 0.5, 1.0, 1.6, 0.79  # the "same change" at 1 px, each with 0.02 to both sides

    @staticmethod
    def _pairs(*same, rises=(0.6, 0.6, 0.6, 0.6), readable=(True, True, True, True)):
        pairs = {}
        for k, value, rise, read in zip(clockcurve.PAIRS, same, rises, readable):
            part = TestReading._part(rise, value, read)
            pairs[str(k)] = {**part, "reading": clockcurve.reading(part)}
        return pairs

    def test_the_readouts_whose_moves_were_all_fitted_on(self):
        self.assertEqual(clockcurve.DECIDING, (4, 6))

    def test_every_branch(self):
        clock, move, other, none = self.CLOCK, self.MOVE, self.OTHER, self.NONE
        for same, start in (
            ((move, move, move, move), "the move"),
            ((other, none, move, move), "the move"),  # moves too small to be seen
            ((move, move, none, move), "as found"),
            ((move, move, move, none), "as found"),
            ((move, move, move, other), "as found: told 1, the move: a small move is"),
            ((clock, none, move, other), "the clock"),
            ((move, clock, none, none), "the clock"),
            ((move, move, clock, move), "the clock"),
            ((move, move, move, clock), "the clock"),
        ):
            self.assertTrue(clockcurve.verdict(self._pairs(*same)).startswith(start), same)

    def test_the_rise_is_asked_of_the_readout_of_1_frame_alone(self):
        clock, move = self.CLOCK, self.MOVE
        for rises in ((0.6, 0.1, 0.1, 0.1), (0.6, 0.31, 0.31, 0.31), (0.6, 0.6, 0.6, 0.1)):
            for same, start in (((move,) * 4, "the move"), ((move, move, move, clock), "the clock")):
                found = clockcurve.verdict(self._pairs(*same, rises=rises))
                self.assertTrue(found.startswith(start), (rises, same))
        for rise, start in ((0.1, "not here"), (0.31, "not decided: the interval of the rise")):
            found = clockcurve.verdict(self._pairs(clock, clock, clock, clock, rises=(rise, 0.6, 0.6, 0.6)))
            self.assertTrue(found.startswith(start), rise)

    def test_a_readout_that_does_not_follow_the_move(self):
        clock, move = self.CLOCK, self.MOVE
        found = clockcurve.verdict(self._pairs(clock, clock, clock, clock, readable=(False, True, True, True)))
        self.assertTrue(found.startswith("not read"))
        found = clockcurve.verdict(self._pairs(move, move, move, clock, readable=(True, True, True, False)))
        self.assertTrue(found.startswith("as found"))  # neither for the clock nor for the move

    def test_codes_whose_cause_is_known(self):
        """The last four pass for something else under one readout or another."""

        def looks_still(answer):
            def code(d, t):
                seen = d**2 / (d**2 + 1)
                return seen * speed(d, t) + (1 - seen) * answer

            return code

        def weak_clock(upto):
            return lambda d, t: np.log2(d) - np.where(d < upto, 0.4, 1.0) * np.log2(t)

        for name, code, start in (
            ("speed", speed, "not here"),
            ("the move alone", move, "not here"),
            ("flat at slow speeds", lambda d, t: np.log2(d / t + 0.5), "the move"),
            ("the same, under 0.3 px unseen", lambda d, t: np.log2(np.hypot(d, 0.3) / t + 0.4), "the move"),
            ("small moves look still", looks_still(-3.0), "the clock"),
            ("small moves look still, less far", looks_still(-2.0), "the clock"),
            ("clock weak to 2 px", weak_clock(3), "the clock"),
            ("clock weak to 1 px", weak_clock(1.5), "the clock"),
        ):
            with self.subTest(name):
                self.assertTrue(report_of(code, noise=0.2)["verdict"].startswith(start))

    def test_no_interval_is_given_from_the_draws_that_are_left(self):
        """Scenes that follow a small move by 0 or by 0.3: the mean is over the
        line and some draws are not, so the number is not given."""
        log_d, log_t = np.log2(np.array(clockcurve.SIZES)), np.log2(np.array(clockcurve.TIMES))
        tables = []
        for i in range(12):
            slow = np.minimum(log_d, 0) * (0.3 if i < 5 else 0.0) + np.maximum(log_d, 0)
            tables.append(np.concatenate([np.zeros((1, 6)), slow[:, None] - 0.2 * log_t[None]]))
        found = {
            "scenes": np.arange(12), "left_out": 0, "table": dict.fromkeys(clockcurve.PAIRS, np.stack(tables)),
            "error": dict.fromkeys(clockcurve.PAIRS, np.zeros(12)), "error_of_mean": np.zeros(12),
            "strength": dict.fromkeys(clockcurve.PAIRS, 1.0),
        }  # fmt: skip
        part = clockcurve.analyse(found, n_boot=500)["pairs"]["1"]
        small, large = part["cells"][1], part["cells"][4]
        self.assertGreater(small["followed"]["value"], clockcurve.MIN_FOLLOWED)
        self.assertLess(small["followed"]["low"], clockcurve.MIN_FOLLOWED)
        self.assertTrue(np.isnan([small["same_change"][key] for key in ("value", "low", "high")]).all())
        self.assertTrue(np.isnan(small["steps"]["1-2"]["same_change"]["value"]))
        self.assertTrue(np.isfinite(large["same_change"]["value"]))
        self.assertTrue(np.isfinite(large["steps"]["1-2"]["same_change"]["value"]))

    def test_a_draw_that_follows_little_is_kept(self):
        slow = np.minimum(np.log2(np.array(clockcurve.SIZES)), 0) * 0.05  # follows moves up to 1 px by 0.05
        table = np.concatenate([np.zeros((1, 6)), slow[:, None] - 0.2 * np.log2(np.array(clockcurve.TIMES))[None]])
        self.assertAlmostEqual(clockcurve._numbers(table, 1, clockcurve.SIZES)["same all"][1], 0.2 / 0.05)
        table[1:] = -table[1:]  # one that goes the wrong way has no such number
        self.assertTrue(np.isnan(clockcurve._numbers(table, 1, clockcurve.SIZES)["same all"][1]))


class TestRendered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = study._fake_sources(9)
        cls.scenes = stimuli.make_scenes(cls.sources, 12, 64, seed=0, n_static=1)
        cls.encoder = study._SpeedEncoder(True)
        cls.features = staticmethod(kinematics.make_feature_fn(cls.encoder))
        cls.rows = clockcurve.collect(
            cls.features, cls.sources, cls.scenes, "pan", size=64, n_tokens=3, n_static=1, batch_size=50
        )

    def test_every_pair_is_told_every_time(self):
        told = {tuple(np.round(row * 24, 4).tolist()) for seen in self.encoder.seen for row in seen.numpy()}
        self.assertEqual(told, {(0.0, float(t)) for t in range(1, 7)})
        n = 12 * (len(clockcurve.SIZES) * 8 + 1) * 3
        self.assertEqual({t: x.shape for t, x in self.rows["x"].items()}, {t: (n, 3) for t in range(1, 7)})
        self.assertEqual(len(self.rows["scene"]), n)

    def test_the_rows_are_the_same_tokens_under_every_time(self):
        # this encoder's last number is log(mean change / interval): the same tokens differ by log(time) alone
        first, moving = self.rows["x"][1][:, 2], self.rows["d"] >= 0.5
        for t in range(2, 7):
            off = first - self.rows["x"][t][:, 2]
            np.testing.assert_allclose(off[moving], np.log(t), atol=0.02)

    def test_a_real_render_read_by_a_speed_reader(self):
        report = clockcurve.analyse(clockcurve.answers(self.rows), n_boot=50)
        same = values(report, 1, "same_change")
        np.testing.assert_allclose(same[:3], 1.0, atol=0.2)

    def test_rows_that_do_not_match_are_refused(self):
        real, calls = kinematics.collect, []

        def shuffled(*args, **kwargs):
            rows = real(*args, **kwargs)
            calls.append(1)
            if len(calls) == 3:
                rows["token"] = rows["token"][::-1]
            return rows

        with mock.patch.object(kinematics, "collect", shuffled), self.assertRaisesRegex(RuntimeError, "token differs"):
            clockcurve.collect(self.features, self.sources, self.scenes[:2], "pan", size=64, n_tokens=3, n_static=1)

    def test_an_encoder_without_a_clock_is_refused(self):
        features = kinematics.make_feature_fn(study._SpeedEncoder(False))
        with self.assertRaisesRegex(ValueError, "no clock"):
            clockcurve.collect(features, self.sources, self.scenes, "pan", size=64)


class TestCommand(unittest.TestCase):
    def _main(self, root, encoder, tubelet=2):
        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder, {"patch_size": 16, "tubelet_size": tubelet}, "standin", "cpu"

        argv = [
            "clockcurve", "--run", "unused", "--out", str(root / "out"), "--davis", str(root / "DAVIS"),
            "--scenes", "9", "--size", "64", "--tokens", "2", "--static", "1",
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv)

    def test_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study._write_fake_davis(root / "DAVIS", "train", n_sequences=6)
            report = self._main(root, study._SpeedEncoder(True))
            text = (root / "out" / "g0_clockcurve_standin.json").read_text()
            self.assertNotIn("NaN", text)
            self.assertEqual(json.loads(text), report)
            self.assertEqual(sorted(report["families"]), ["object", "pan"])
            self.assertEqual(report["settings"]["frames_told"], [1, 2, 3, 4, 5, 6])
            for part in report["families"].values():
                self.assertEqual(sorted(part["pairs"]), ["1", "2", "4", "6"])
                self.assertIsNone(part["pairs"]["6"]["cells"][5]["same_change"]["value"])
            with np.load(root / "out" / "g0_clockcurve_standin_answers.npz") as saved:
                table = saved["pan_told2"]
                self.assertEqual(table.shape, (len(saved["pan_scene"]), len(clockcurve.SIZES) + 1, 6))
                np.testing.assert_allclose(table.mean(axis=0), report["families"]["pan"]["pairs"]["2"]["answers"])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, "no frame times"):
                self._main(Path(tmp), study._SpeedEncoder(False))
            with self.assertRaisesRegex(SystemExit, "another tubelet"):
                self._main(Path(tmp), study._SpeedEncoder(True), tubelet=1)

    def test_the_report_as_text(self):
        text = clockcurve.format_report(report_of(small_moves_ignore_the_clock), "pan")
        self.assertIn("pan: 10 test scenes (0 left out)", text)
        self.assertIn("1 px +0.40 [", text)
        self.assertIn("16 px n/a", text)
        self.assertIn("reading: the clock", text)
        self.assertIn("  verdict: the clock", text)
        self.assertEqual(text.count("    followed: 0.5 px "), 4)


if __name__ == "__main__":
    unittest.main()
