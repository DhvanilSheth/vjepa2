# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests V0, S1 and S2 of V3_STRING/EVAL_PROTOCOL.md (evals/input_format_study/
clocksign.py), on stand-in encoders whose answers are known."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from evals.input_format_study import clocksign, realvideo, run
from tests.probes.test_realvideo import (
    DIRECTION,
    _difference,
    _TubeletMean,
    _world,
    _write_panning_davis,
    displacement_student,
    speed_student,
    teacher,
)

K = 7


def size_only_student(clip, times):
    """A speed code that uses how long the interval is, not which way the
    clock runs."""
    interval = (times[:, 1::2] - times[:, 0::2]).abs()[:, :, None]
    return (_difference(clip) / interval * 0.25 * realvideo.FPS)[..., None].mul(DIRECTION).flatten(1, 2)


def _one_way_world(n_frames, seed, curve=0.0):
    """`_world` with every patch changing the same way as time goes on: a
    scene with a usual direction, which a code can know without seeing it."""
    frames = _world(n_frames, seed, curve)
    step = frames[1:] - frames[:-1]
    return torch.cat([frames[:1], frames[:1] + step.abs().cumsum(0)])


def _collect(student, timed, curve=0.0, frames=72, n_fit=6, n_test=4, world=_world):
    lengths = {f"fit{i}": frames for i in range(n_fit)}
    lengths.update({f"test{i}": frames for i in range(n_test)})
    seeds = {name: i for i, name in enumerate(lengths)}
    return clocksign.collect(
        student,
        teacher,
        [name for name in lengths if name.startswith("fit")],
        [name for name in lengths if name.startswith("test")],
        lambda name: world(lengths[name], seeds[name], curve),
        timed,
    )


def _shares(report, condition, name="direction_share"):
    return [cell[name]["value"] for cell in report["conditions"][condition]["cells"]]


def _shown(report, condition):
    return _shares(report, condition, "as_shown_share")


def _coordinate(report, condition):
    # the map M is a ridge fit in float32: exact to about 1 part in 10^4
    return [round(value, 3) for value in _shares(report, condition, "order_coordinate")]


def order_blind_student(clip, times):
    """Knows how much each patch changed between its two frames and not which
    of the two came first."""
    return (_difference(clip).abs()[..., None] * DIRECTION).flatten(1, 2)


class TestLayout(unittest.TestCase):
    def test_candidates_are_the_seven_gaps_in_both_directions(self):
        self.assertEqual(clocksign.SIGNED_FRAMES, (-12, -8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8, 12))
        self.assertEqual(clocksign.SIGNED_FRAMES[clocksign.AHEAD], realvideo.CANDIDATE_FRAMES)
        self.assertEqual(
            [-k for k in clocksign.SIGNED_FRAMES[clocksign.BEHIND]], list(reversed(realvideo.CANDIDATE_FRAMES))
        )

    def test_a_scored_token_has_twelve_frames_on_both_sides(self):
        self.assertEqual(clocksign.scored_tokens(0, 49).tolist(), [False, False] + [True] * 5 + [False])
        self.assertEqual(clocksign.scored_tokens(12, 67).tolist(), [True] * 8)
        self.assertEqual(clocksign.scored_tokens(12, 66).tolist(), [True] * 7 + [False])
        self.assertEqual(clocksign.scored_tokens(0, 100).tolist(), [False, False] + [True] * 6)

    def test_a_reversed_clip_covers_the_frames_of_a_filmed_one(self):
        self.assertEqual(clocksign.CLIP_SPAN, 48)
        for n in (49, 61, 72, 100):
            filmed = clocksign.clip_starts(n, False)
            self.assertEqual(filmed, realvideo.clip_starts(n))
            shown = clocksign.clip_starts(n, True)
            # position s of the reversed video is filmed frame n - 1 - s
            covered = [(n - 1 - s - clocksign.CLIP_SPAN, n - 1 - s) for s in shown]
            self.assertEqual(covered, [(s, s + clocksign.CLIP_SPAN) for s in filmed])
        self.assertEqual(clocksign.clip_starts(72, True), [23, 11])

    def test_a_clock_that_runs_back_needs_an_encoder_that_takes_time(self):
        self.assertEqual(clocksign.conditions(timed=True), ["A", "B", "C"])
        self.assertEqual(clocksign.conditions(timed=False), ["A", "B"])

    def test_what_the_clock_says_the_scene_did(self):
        self.assertEqual([clocksign.expected_gap(c) for c in "ABC"], [6, 6, -6])
        self.assertEqual(clocksign.DIRECTION_GATE, 0.70)
        # the pair 0.25 s on in the scene as filmed is ahead when the frames
        # are shown as filmed and behind when they are shown in reverse
        self.assertEqual(clocksign.forward_columns("A"), clocksign.AHEAD)
        self.assertEqual(clocksign.forward_columns("B"), clocksign.BEHIND)
        self.assertEqual(clocksign.forward_columns("C"), clocksign.BEHIND)


class TestKnownAnswers(unittest.TestCase):
    def test_a_displacement_code(self):
        report = clocksign.analyse(_collect(displacement_student, timed=False), n_boot=30)
        self.assertEqual(list(report["conditions"]), ["A", "B"])
        self.assertTrue(report["valid"] and report["direction_gate"])
        self.assertEqual(_shares(report, "A"), [1.0] * 4)  # S1: the feature says which way
        self.assertEqual(_shares(report, "B"), [0.0] * 4)  # V0: backward is just another video
        self.assertEqual(_shown(report, "A"), [1.0] * 4)
        self.assertEqual(_shown(report, "B"), [1.0] * 4)  # and it is read in the order shown
        self.assertEqual(_coordinate(report, "A"), [1.0] * 4)
        self.assertEqual(_coordinate(report, "B"), [1.0] * 4)
        self.assertNotIn("s2", report)
        v0 = report["v0"]
        self.assertEqual(v0["videos"], 4)
        self.assertAlmostEqual(v0["slope_ahead_a_minus_b"]["value"], 0.0, places=6)
        self.assertEqual([entry["value"] for entry in v0["direction_a_minus_mirrored_b"]], [0.0] * 4)
        self.assertEqual([entry["pair"] for entry in v0["direction_a_minus_mirrored_b"]], [1, 2, 4, 6])
        for condition in "AB":
            part = report["conditions"][condition]
            self.assertAlmostEqual(part["slopes"]["ahead"]["value"], 1.0, places=6)
            self.assertAlmostEqual(part["slopes"]["nearest"]["value"], 1.0, places=6)
            for cell in part["cells"]:
                self.assertEqual(cell["share_shown"], 1.0)
                self.assertEqual(cell["histogram"][clocksign.SIGNED_FRAMES.index(cell["pair"])], cell["tokens"])
        self.assertAlmostEqual(report["conditions"]["A"]["slopes"]["among_forward"]["value"], 1.0, places=6)
        # nothing reads forward in B, so that slope does not exist
        self.assertFalse(np.isfinite(report["conditions"]["B"]["slopes"]["among_forward"]["value"]))

    def test_a_speed_code_that_uses_the_signed_clock(self):
        report = clocksign.analyse(_collect(speed_student, timed=True), n_boot=30)
        self.assertEqual(list(report["conditions"]), ["A", "B", "C"])
        self.assertEqual(_shares(report, "A"), [1.0] * 4)
        self.assertEqual(_shares(report, "B"), [0.0] * 4)
        self.assertEqual(_shares(report, "C"), [1.0] * 4)  # S2: the scene did move forward
        self.assertEqual(_shown(report, "B"), [1.0] * 4)  # the motion as shown
        self.assertEqual(_shown(report, "C"), [0.0] * 4)  # under the true clock: its frames in filmed order
        self.assertEqual([entry["value"] for entry in report["s2"]["as_shown_c_minus_b"]], [-1.0] * 4)
        self.assertEqual([entry["pair"] for entry in report["s2"]["as_shown_c_minus_b"]], [1, 2, 4, 6])
        self.assertEqual(report["s2"]["as_shown_c_minus_b"][0]["videos"], 4)
        # the same frames under the other clock: every reading moves to the pairs that run as filmed
        self.assertEqual([entry["value"] for entry in report["s2"]["direction_c_minus_b"]], [1.0] * 4)
        self.assertEqual([entry["low"] for entry in report["s2"]["direction_c_minus_b"]], [1.0] * 4)
        # at 0.25 s the feature sits on the order shown in B and on the other order in C
        self.assertEqual((_coordinate(report, "B")[3], _coordinate(report, "C")[3]), (1.0, -1.0))
        turned = report["s2"]["order_coordinate_c_minus_b"][3]
        self.assertAlmostEqual(turned["value"], -2.0, places=3)
        self.assertAlmostEqual(turned["low"], -2.0, places=3)
        self.assertEqual((turned["pair"], turned["videos"]), (6, 4))
        distance = report["s2"]["mean_distance"][3]
        self.assertAlmostEqual(distance["order_shown"]["B"], 0.0, places=6)
        self.assertAlmostEqual(distance["other_order"]["C"], 0.0, places=6)
        # it turned round, it did not break: as far from the order shown as it was from the other
        self.assertAlmostEqual(distance["order_shown"]["C"] / distance["other_order"]["B"], 1.0, places=3)
        self.assertGreater(distance["order_shown"]["C"], 0.01)
        for condition in "ABC":
            part = report["conditions"][condition]
            self.assertAlmostEqual(part["slopes"]["nearest"]["value"], 0.0, places=6)
            for cell in part["cells"]:
                self.assertEqual(cell["share_clock"], 1.0)
        c = report["conditions"]["C"]
        self.assertEqual(c["expected_gap_frames"], -6)
        self.assertAlmostEqual(c["slopes"]["among_forward"]["value"], 0.0, places=6)
        self.assertAlmostEqual(c["slopes"]["behind"]["value"], 0.0, places=6)
        for cell in c["cells"]:
            self.assertEqual(cell["histogram"][clocksign.SIGNED_FRAMES.index(-6)], cell["tokens"])

    def test_a_speed_code_that_uses_only_the_size_of_the_clock(self):
        report = clocksign.analyse(_collect(size_only_student, timed=True), n_boot=30)
        self.assertEqual(_shares(report, "A"), [1.0] * 4)
        self.assertEqual(_shares(report, "C"), [0.0] * 4)  # reads the motion as shown, like B
        self.assertEqual(_shown(report, "C"), _shown(report, "B"))
        self.assertEqual(_shown(report, "C")[3], 1.0)
        self.assertEqual([entry["value"] for entry in report["s2"]["as_shown_c_minus_b"]], [0.0] * 4)
        self.assertEqual([entry["value"] for entry in report["s2"]["direction_c_minus_b"]], [0.0] * 4)
        for entry in report["s2"]["order_coordinate_c_minus_b"]:
            self.assertAlmostEqual(entry["value"], 0.0, places=6)
        self.assertTrue(report["direction_gate"])
        for cell in report["conditions"]["C"]["cells"]:
            self.assertEqual(cell["share_clock"], 0.0)
            self.assertEqual(cell["histogram"], report["conditions"]["B"]["cells"][0]["histogram"])
        self.assertAlmostEqual(report["conditions"]["C"]["slopes"]["ahead"]["value"], 0.0, places=6)

    def test_the_order_is_judged_against_the_two_frames_a_token_shows(self):
        def faint_reversal(clip, times):
            """Under a decreasing clock: the change the other way round, a third as large."""
            sign = torch.sign(times[:, 1::2] - times[:, 0::2])[:, :, None]
            change = _difference(clip) * torch.where(sign > 0, 1.0, -1.0 / 3.0)
            return (change[..., None] * DIRECTION).flatten(1, 2)

        report = clocksign.analyse(_collect(faint_reversal, timed=True), n_boot=10)
        self.assertEqual(_shown(report, "B"), [1.0] * 4)
        # 0.25 s: a third of the change, reversed, is nearer the two frames in
        # the other order (distance 2/3 of the change) than in the order shown
        # (4/3), though the shortest pair in the order shown is nearer still (1/2)
        self.assertEqual(_shown(report, "C")[3], 0.0)
        self.assertEqual(_coordinate(report, "C")[3], round(-1 / 3, 3))
        cell = report["conditions"]["C"]["cells"][3]
        # a third of the change, reversed, is exactly the pair 2 frames behind: no other of the 14 is near
        self.assertEqual(cell["histogram"][clocksign.SIGNED_FRAMES.index(-2)], cell["tokens"])
        self.assertGreater(cell["median_margin"], 0.99)
        # distances are squared: 4/3 of the change from the order shown, 2/3 from the other
        own = cell["mean_distance"][clocksign.SIGNED_FRAMES.index(6)]
        self.assertAlmostEqual(own / cell["mean_distance_other_order"], 4.0, places=2)

    def test_a_feature_that_turns_round_in_part_moves_the_coordinate_and_not_the_share(self):
        def one_part_turns(clip, times):
            """Four parts read the change; under a decreasing clock the first of them turns round."""
            sign = torch.sign(times[:, 1::2] - times[:, 0::2])[:, :, None, None]
            turned = torch.where(sign > 0, DIRECTION, DIRECTION * torch.tensor([-1.0, 1.0, 1.0, 1.0]))
            return (_difference(clip)[..., None] * turned).flatten(1, 2)

        report = clocksign.analyse(_collect(one_part_turns, timed=True), n_boot=10)
        self.assertEqual(_shown(report, "C"), [1.0] * 4)  # most of the feature still says "as shown"
        self.assertEqual([entry["value"] for entry in report["s2"]["as_shown_c_minus_b"]], [0.0] * 4)
        # the first part carries 1 of DIRECTION's 5.3125 units of squared length
        kept = 1 - 2 * 1.0 / float(DIRECTION.pow(2).sum())
        self.assertAlmostEqual(_coordinate(report, "C")[3], kept, places=3)
        self.assertAlmostEqual(report["s2"]["order_coordinate_c_minus_b"][3]["value"], kept - 1, places=3)

    def test_a_feature_that_breaks_is_further_from_both_orders(self):
        def breaks(clip, times):
            """Under a decreasing clock: noise in place of the feature."""
            feature = displacement_student(clip, times)
            if bool((times[:, 1] < times[:, 0]).all()):
                generator = torch.Generator().manual_seed(int(clip.sum().abs() * 1000) % 2**31)
                return 30.0 * torch.randn(feature.shape, generator=generator)
            return feature

        report = clocksign.analyse(_collect(breaks, timed=True), n_boot=10)
        distance = report["s2"]["mean_distance"][3]
        self.assertGreater(distance["order_shown"]["C"], distance["order_shown"]["B"] + 1.0)
        self.assertGreater(distance["other_order"]["C"], distance["other_order"]["B"])
        self.assertLess(abs(_shown(report, "C")[3] - 0.5), 0.2)

    def test_a_timed_model_that_ignores_its_clock_reads_c_as_b(self):
        report = clocksign.analyse(_collect(displacement_student, timed=True), n_boot=30)
        b, c = report["conditions"]["B"], report["conditions"]["C"]
        self.assertEqual([x["histogram"] for x in b["cells"]], [x["histogram"] for x in c["cells"]])
        self.assertEqual(_shares(report, "C"), [0.0] * 4)

    def test_a_code_blind_to_order_passes_on_content_and_fails_on_order(self):
        # the 14 candidates hold different frames: the nearest one runs the
        # way the token's own frames do even for a code that cannot tell
        # (a, b) from (b, a).  Only the comparison with the same two frames
        # in the other order shows it.
        clip = _world(16, 3).permute(1, 0, 2, 3)[None]
        swapped = clip.clone()
        swapped[:, :, 0::2], swapped[:, :, 1::2] = clip[:, :, 1::2], clip[:, :, 0::2]
        torch.testing.assert_close(order_blind_student(clip, None), order_blind_student(swapped, None))
        data = _collect(order_blind_student, timed=False, curve=0.02, world=_one_way_world)
        report = clocksign.analyse(data, n_boot=20)
        self.assertTrue(report["valid"])
        self.assertEqual(_shares(report, "A"), [1.0] * 4)  # looks like a code that knows the direction
        self.assertEqual(_shown(report, "A"), [1.0] * 4)  # it knows the usual one
        self.assertEqual(_shown(report, "B"), [0.0] * 4)  # and says so when the scene runs the other way
        self.assertFalse(report["direction_gate"])
        # a code that reads the order passes in the same world
        data = _collect(displacement_student, timed=False, curve=0.02, world=_one_way_world)
        report = clocksign.analyse(data, n_boot=20)
        self.assertEqual(_shown(report, "B"), [1.0] * 4)
        self.assertTrue(report["direction_gate"])

    def test_tokens_are_compared_with_their_own_candidates(self):
        # in a curved world every token has its own candidates, forward and
        # backward: a reading is exact only if student and teacher line up
        report = clocksign.analyse(_collect(displacement_student, timed=False, curve=0.02), n_boot=20)
        for condition in "AB":
            for cell in report["conditions"][condition]["cells"]:
                self.assertEqual(cell["share_shown"], 1.0)

    def test_what_the_student_is_shown_and_told(self):
        seen = []

        def student(clip, times):
            seen.append((clip.clone(), times.clone()))
            return speed_student(clip, times)

        data = _collect(student, timed=True, n_fit=5, n_test=1)
        world = _world(72, 5)  # the one test video
        # the test video gives 2 clips: A for both (4 pairs each), then B and C for both
        tests = seen[-(3 * 4 * 2) :]
        # clip 0, condition A, pair 1 frame: frames as filmed, times increasing
        clip, times = tests[0]
        torch.testing.assert_close(clip[0, :, 0], world[0])
        torch.testing.assert_close(clip[0, :, 1], world[1])
        np.testing.assert_allclose(times[0, :4].numpy(), np.array([0, 1, 6, 7]) / 24, rtol=1e-6)
        # clip 0, condition B, pair 1: the frames of A's clip 0 (0 .. 48) from
        # the last one down, times still increasing
        clip, times = tests[8]
        torch.testing.assert_close(clip[0, :, 0], world[48])
        torch.testing.assert_close(clip[0, :, 1], world[47])
        torch.testing.assert_close(clip[0, :, 14], world[48 - 42])
        np.testing.assert_allclose(times[0, :4].numpy(), np.array([0, 1, 6, 7]) / 24, rtol=1e-6)
        # clip 0, condition C, pair 4: the same frames as B, the times decrease
        clip, times = tests[8 + 4 + 2]
        torch.testing.assert_close(clip[0, :, 0], world[48])
        torch.testing.assert_close(clip[0, :, 1], world[48 - 4])
        np.testing.assert_allclose(times[0, :4].numpy(), -np.array([0, 4, 6, 10]) / 24, rtol=1e-6)
        # the second clip of B is the second clip of A backward
        torch.testing.assert_close(tests[16][0][0, :, 0], world[60])
        self.assertEqual(data["orientations"]["reversed"]["conditions"], ["B", "C"])

    def test_the_map_is_fitted_on_filmed_order_under_the_true_clock(self):
        seen = []

        def student(clip, times):
            seen.append(times.clone())
            return speed_student(clip, times)

        _collect(student, timed=True, n_fit=5, n_test=1)
        for times in seen[:10]:  # 5 fit videos x 2 clips
            np.testing.assert_allclose(times[0, :4].numpy(), [0, 0.25, 0.25, 0.5], rtol=1e-6)

    def test_an_untimed_student_is_given_no_times(self):
        seen = []

        def student(clip, times):
            seen.append(times)
            return displacement_student(clip, times)

        _collect(student, timed=False, n_fit=5, n_test=1)
        self.assertTrue(all(times is None for times in seen))

    def test_only_moving_tokens_are_counted(self):
        data = _collect(displacement_student, timed=False)
        report = clocksign.analyse(data, n_boot=10)
        for key in ("filmed", "reversed"):
            part = data["orientations"][key]
            self.assertTrue((part["motion"] == 0).any())  # a quarter of the patches stand still
            self.assertEqual(report["tokens"][key], len(part["motion"]))
            self.assertEqual(report["moving_tokens"][key], int((part["motion"] > np.median(part["motion"])).sum()))
            self.assertLess(report["moving_tokens"][key], report["tokens"][key])
        # a patch moves as much backward as forward: the same tokens count
        np.testing.assert_allclose(
            np.sort(data["orientations"]["filmed"]["motion"]),
            np.sort(data["orientations"]["reversed"]["motion"]),
            rtol=1e-5,
        )

    def test_the_motion_rule_is_the_one_of_r1_on_the_video_as_shown(self):
        # curved: a patch changes faster late in the video, so its change over
        # the frames after a token is not its change over the frames before
        world = _world(72, 5, 0.02)
        data = _collect(displacement_student, timed=False, curve=0.02, n_fit=5, n_test=1)

        def motion(first, near, far):
            pairs = torch.stack([torch.stack([world[first], world[k]], dim=1) for k in (near, far)])
            features = teacher(pairs)  # [2, P, D]
            return (features[0] - features[1]).norm(dim=1)

        # filmed, first scored token: first frame 12, and the video goes on to 13 and 24
        torch.testing.assert_close(torch.from_numpy(data["orientations"]["filmed"]["motion"][:4]), motion(12, 13, 24))
        # reversed, first scored token: shown from filmed frame 48, and the video shown goes on to 47 and 36:
        # the frames the token itself shows, as in A
        got = torch.from_numpy(data["orientations"]["reversed"]["motion"][:4])
        torch.testing.assert_close(got, motion(48, 47, 36))
        self.assertFalse(torch.allclose(got, motion(48, 49, 60), rtol=1e-3))

    def test_readings_within_each_set_are_sizes_of_gaps(self):
        data = _collect(displacement_student, timed=False, n_fit=5, n_test=2)
        for key in ("filmed", "reversed"):
            part = data["orientations"][key]
            moving = part["motion"] > 0
            # ahead: the pair shown (1, 2, 4, 6 frames); behind runs the other
            # way, and the nearest of those is the shortest, 1 frame
            self.assertEqual(np.unique(part["ahead"][moving], axis=0).tolist(), [[0, 1, 3, 4]])
            self.assertEqual(np.unique(part["behind"][moving], axis=0).tolist(), [[0, 0, 0, 0]])
        data = _collect(speed_student, timed=True, n_fit=5, n_test=2)
        part = data["orientations"]["reversed"]
        moving = part["motion"] > 0
        self.assertEqual(part["conditions"], ["B", "C"])
        # C: 0.25 s (6 frames, the fifth gap) behind as shown, whatever the pair
        self.assertEqual(np.unique(part["behind"][moving][:, 4:], axis=0).tolist(), [[4, 4, 4, 4]])
        self.assertEqual(np.unique(part["ahead"][moving][:, :4], axis=0).tolist(), [[4, 4, 4, 4]])

    def test_distances_are_kept_per_condition(self):
        report = clocksign.analyse(_collect(speed_student, timed=True, n_fit=5, n_test=2), n_boot=10)
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        for cell_b, cell_c in zip(report["conditions"]["B"]["cells"], report["conditions"]["C"]["cells"]):
            self.assertAlmostEqual(cell_b["mean_distance"][plus6], 0.0, places=6)
            self.assertAlmostEqual(cell_c["mean_distance"][minus6], 0.0, places=6)
            self.assertGreater(cell_b["mean_distance"][minus6], 0.01)
            self.assertGreater(cell_c["mean_distance"][plus6], 0.01)

    def test_tokens_near_either_end_are_left_out(self):
        data = _collect(displacement_student, timed=False, frames=61, n_fit=5, n_test=1)
        # clips start at 0 and 12; first frames 12 .. 42 and 12 .. 48 have 12 frames on both sides
        self.assertEqual(len(data["orientations"]["filmed"]["motion"]), (6 + 7) * 4)
        self.assertEqual(len(data["orientations"]["reversed"]["motion"]), (6 + 7) * 4)

    def test_short_videos_are_skipped_and_named(self):
        lengths = {"fit0": 60, "fit1": 60, "fit2": 60, "fit3": 60, "fit4": 60, "long": 60, "short": 55}
        data = clocksign.collect(
            displacement_student,
            teacher,
            [n for n in lengths if n.startswith("fit")],
            ["long", "short"],
            lambda name: _world(lengths[name], len(name)),
            False,
        )
        self.assertEqual(data["used"], {"fit": 5, "test": 2})
        # 55 frames give one clip, and its tokens 12 .. 42 are scored
        self.assertEqual(data["skipped"], {"fit": [], "test": []})
        data = clocksign.collect(
            displacement_student,
            teacher,
            [n for n in lengths if n.startswith("fit")],
            ["long", "tiny"],
            lambda name: _world(lengths.get(name, 40), len(name)),
            False,
        )
        self.assertEqual(data["skipped"]["test"], ["tiny"])
        self.assertEqual(data["orientations"]["filmed"]["videos"], ["long"])
        # a skipped video leaves no gap in the numbering
        data = clocksign.collect(
            displacement_student,
            teacher,
            [n for n in lengths if n.startswith("fit")],
            ["tiny", "long"],
            lambda name: _world(lengths.get(name, 40), len(name)),
            False,
        )
        for key in ("filmed", "reversed"):
            self.assertEqual(data["orientations"][key]["videos"], ["long"])
            self.assertEqual(np.unique(data["orientations"][key]["video"]).tolist(), [0])
        self.assertEqual(clocksign.analyse(data, n_boot=5)["v0"]["videos"], 1)

    def test_no_usable_video_is_an_error(self):
        with self.assertRaises(ValueError):
            clocksign.collect(
                displacement_student,
                teacher,
                ["a"] * 5,
                ["b"],
                lambda name: _world(60 if name == "a" else 30, 0),
                False,
            )


def _part(
    choice, conditions, ahead=None, behind=None, video=None, motion=None, as_shown=None, videos=None, order=None
):
    choice = np.asarray(choice, dtype=np.int8)
    n = len(choice)
    shown = np.ones(choice.shape, dtype=bool) if as_shown is None else np.asarray(as_shown, dtype=bool)
    size = np.where(choice >= K, choice - K, K - 1 - choice).astype(np.int8)
    return {
        "conditions": list(conditions),
        "pairs": [1, 2, 4, 6],
        "video": np.zeros(n, dtype=np.int64) if video is None else np.asarray(video),
        "videos": ["v0", "v1", "v2", "v3"] if videos is None else list(videos),
        "motion": np.arange(1, n + 1, dtype=np.float32) if motion is None else np.asarray(motion),
        "choice": choice,
        "ahead": size if ahead is None else np.asarray(ahead, dtype=np.int8),
        "behind": size if behind is None else np.asarray(behind, dtype=np.int8),
        "as_shown": shown,
        "order": np.where(shown, 1.0, -1.0).astype(np.float32) if order is None else np.asarray(order, np.float32),
        "margin": np.full(choice.shape, 0.5, dtype=np.float16),
        "distance": np.zeros((choice.shape[1], 2 * K)),
        "distance_other_order": np.zeros(choice.shape[1]),
    }


def _data(choice, reversed_choice=None, reversed_conditions=("B",), reversed_options=None, **options):
    """Hand-written choices [tokens, conditions x 4] for A, and for the
    reversed orientation (by default the same choices mirrored: what a code
    that reads the frames as shown gives)."""
    choice = np.asarray(choice)
    if reversed_choice is None:
        reversed_choice = choice
    mirrored = {**options, **(reversed_options or {})}
    return {
        "orientations": {
            "filmed": _part(choice, ("A",), **options),
            "reversed": _part(reversed_choice, reversed_conditions, **mirrored),
        }
    }


class TestAnalysis(unittest.TestCase):
    def test_direction_share_counts_the_forward_set(self):
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        # 8 tokens; the 4 with the largest motion count; 3 of them read ahead
        choice = np.full((8, 4), minus6)
        choice[5:] = plus6
        report = clocksign.analyse(_data(choice), n_boot=10)
        self.assertEqual(report["moving_tokens"]["filmed"], 4)
        self.assertEqual(_shares(report, "A"), [0.75] * 4)
        self.assertEqual(report["conditions"]["A"]["cells"][0]["share_clock"], 0.75)
        self.assertTrue(report["direction_gate"])  # 0.75 >= 0.70

    def test_the_gates(self):
        plus6, minus6, plus2 = (clocksign.SIGNED_FRAMES.index(k) for k in (6, -6, 2))
        choice = np.full((20, 4), plus6)
        choice[10:16] = minus6  # 6 of the 10 moving tokens read backward
        order = np.ones((20, 4), dtype=bool)
        order[10:13, 3] = False  # 0.25 s, the video backward: 7 of the 10 moving tokens read the order shown
        report = clocksign.analyse(_data(choice, reversed_options={"as_shown": order}), n_boot=10)
        self.assertTrue(report["valid"])  # among the ahead candidates all read 0.25 s
        self.assertEqual(report["conditions"]["B"]["cells"][3]["as_shown_share"]["value"], 0.7)
        self.assertTrue(report["direction_gate"])  # 0.70 passes; the direction share (0.4) plays no part
        order[13, 3] = False
        report = clocksign.analyse(_data(choice, reversed_options={"as_shown": order}), n_boot=10)
        self.assertFalse(report["direction_gate"])
        order[:] = True
        order[10:, :3] = False  # the other pairs do not count
        order[:10] = False  # nor do tokens that stand still
        report = clocksign.analyse(_data(choice, reversed_options={"as_shown": order}), n_boot=10)
        self.assertTrue(report["direction_gate"])
        # the order shown in A does not open the gate
        report = clocksign.analyse(_data(choice, reversed_options={"as_shown": ~order}), n_boot=10)
        self.assertFalse(report["direction_gate"])
        choice = np.full((10, 4), plus2)
        report = clocksign.analyse(_data(choice), n_boot=10)
        self.assertTrue(report["direction_gate"])
        self.assertFalse(report["valid"])  # nothing reads 0.25 s where the map was fitted
        self.assertEqual(report["share_at_fitted_cell"], 0.0)

    def test_as_shown_is_counted_per_condition_and_pair(self):
        choice = np.full((8, 8), clocksign.SIGNED_FRAMES.index(6))
        order = np.zeros((8, 8), dtype=bool)
        order[4:6, 1] = True  # B, 2 frames: 2 of the 4 moving tokens
        order[4:7, 6] = True  # C, 4 frames: 3 of the 4
        order[:4] = True  # tokens that stand still
        data = _data(
            choice[:, :4], choice, reversed_conditions=("B", "C"), reversed_options={"as_shown": order}
        )
        report = clocksign.analyse(data, n_boot=10)
        self.assertEqual(_shown(report, "A"), [1.0] * 4)
        self.assertEqual(_shown(report, "B"), [0.0, 0.5, 0.0, 0.0])
        self.assertEqual(_shown(report, "C"), [0.0, 0.0, 0.75, 0.0])
        self.assertEqual(
            [entry["value"] for entry in report["s2"]["as_shown_c_minus_b"]], [0.0, -0.5, 0.75, 0.0]
        )

    def test_the_order_coordinate_is_a_median_over_moving_tokens(self):
        choice = np.full((8, 8), clocksign.SIGNED_FRAMES.index(6))
        order = np.zeros((8, 8), dtype=np.float32)
        order[:4] = 9.0  # tokens that stand still
        order[4:, 3] = [0.2, 0.4, 0.9, 5.0]  # B, 0.25 s
        order[4:, 7] = [0.1, 0.1, 0.4, -7.0]  # C, 0.25 s: differences -0.1, -0.3, -0.5, -12
        data = _data(choice[:, :4], choice, reversed_conditions=("B", "C"), reversed_options={"order": order})
        report = clocksign.analyse(data, n_boot=10)
        self.assertAlmostEqual(report["conditions"]["B"]["cells"][3]["order_coordinate"]["value"], 0.65, places=6)
        self.assertAlmostEqual(report["conditions"]["C"]["cells"][3]["order_coordinate"]["value"], 0.1, places=6)
        self.assertAlmostEqual(report["s2"]["order_coordinate_c_minus_b"][3]["value"], -0.4, places=6)
        self.assertEqual(report["s2"]["order_coordinate_c_minus_b"][0]["value"], 0.0)

    def test_a_median_resamples_videos(self):
        out = clocksign._bootstrap_median([[1.0, 1.0, 1.0], [5.0], [9.0, 9.0, 9.0]], 300, 0)
        self.assertEqual((out["value"], out["low"], out["high"], out["videos"]), (5.0, 1.0, 9.0, 3))
        self.assertIsNone(clocksign._bootstrap_median([[], []], 10, 0)["value"])
        # a video without tokens can be drawn and adds nothing
        out = clocksign._bootstrap_median([[2.0], []], 50, 0)
        self.assertEqual((out["value"], out["low"], out["high"]), (2.0, 2.0, 2.0))

    def test_v0_pairs_a_with_b_by_video(self):
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        video = np.repeat(np.arange(4), 10)
        motion = np.tile([0.0] * 5 + [1.0] * 5, 4)
        filmed = np.full((40, 4), plus6)
        filmed[video == 3] = minus6  # A: video v3 reads backward; direction share 0.75
        # B holds v3, v2, v1 in that order and not v0; its v3 reads ahead as shown
        b_video = np.repeat(np.arange(3), 10)
        shown = np.full((30, 4), plus6)  # B: everything reads ahead as shown: direction share 0
        shown[b_video == 1] = minus6  # but v2, which reads the scene as filmed
        data = _data(filmed, video=video, motion=motion)
        data["orientations"]["reversed"] = _part(
            shown, ("B",), video=b_video, motion=motion[:30], videos=["v3", "v2", "v1"]
        )
        v0 = clocksign.analyse(data, n_boot=200, seed=3)["v0"]
        self.assertEqual(v0["videos"], 3)  # v0 is left out of the comparison
        # on v1, v2, v3: A's share is 2/3; B's is 1/3, mirrored 2/3
        entry = v0["direction_a_minus_mirrored_b"][0]
        self.assertAlmostEqual(entry["value"], 0.0, places=12)
        # v1 reads forward in A and as shown in B (difference 0); v2 forward in
        # both (A 1, B mirrored 0: +1); v3 backward in A, as shown in B (-1).
        # Drawn together the difference moves; drawn apart it would move more
        self.assertLess(entry["low"], 0.0)
        self.assertGreater(entry["high"], 0.0)
        self.assertGreaterEqual(entry["low"], -1.0)
        only_v1 = _data(filmed[video == 1], video=np.zeros(10, dtype=np.int64), motion=motion[:10])
        only_v1["orientations"]["filmed"]["videos"] = ["v1"]
        only_v1["orientations"]["reversed"] = _part(
            shown[b_video == 2], ("B",), video=np.zeros(10, dtype=np.int64), motion=motion[:10], videos=["v1"]
        )
        entry = clocksign.analyse(only_v1, n_boot=20)["v0"]["direction_a_minus_mirrored_b"][0]
        self.assertEqual((entry["value"], entry["low"], entry["high"]), (0.0, 0.0, 0.0))

    def test_v0_matches_videos_by_name(self):
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        video = np.repeat(np.arange(3), 10)
        motion = np.tile([0.0] * 5 + [1.0] * 5, 3)
        # A: v0 and v1 read ahead (forward), v2 behind.  Direction share 1, 1, 0
        filmed = np.full((30, 4), plus6)
        filmed[video == 2] = minus6
        # B lists its videos as v2, v0, v1.  v2 reads ahead as shown, v0 and v1
        # behind (the scene as filmed): direction share 0, 1, 1; mirrored 1, 0, 0
        shown = np.full((30, 4), minus6)
        shown[video == 0] = plus6
        data = _data(filmed, video=video, motion=motion, videos=["v0", "v1", "v2"])
        data["orientations"]["reversed"] = _part(shown, ("B",), video=video, motion=motion, videos=["v2", "v0", "v1"])
        report = clocksign.analyse(data, n_boot=100, seed=2)
        self.assertEqual(_shares(report, "A"), [2 / 3] * 4)
        self.assertEqual(_shares(report, "B"), [2 / 3] * 4)
        # by name, A minus B mirrored is +1 for v0 and v1 and -1 for v2: a draw
        # of three videos gives anything from -1 to 1.  Matched by position in
        # the two lists it would be 0, +1, 0 and never negative
        entry = report["v0"]["direction_a_minus_mirrored_b"][0]
        self.assertAlmostEqual(entry["value"], 1 / 3)
        self.assertEqual((entry["low"], entry["high"]), (-1.0, 1.0))

    def test_v0_slopes_are_matched_by_name_too(self):
        shown_pair = [0, 1, 3, 4]  # reads the pair shown: slope 1
        quarter = [4, 4, 4, 4]  # reads 0.25 s whatever is shown: slope 0
        video = np.repeat(np.arange(3), 10)
        motion = np.tile([0.0] * 5 + [1.0] * 5, 3)
        choice = np.full((30, 4), clocksign.SIGNED_FRAMES.index(6))
        ahead_a = np.array([shown_pair] * 20 + [quarter] * 10)  # v0, v1 slope 1; v2 slope 0
        ahead_b = np.array([quarter] * 10 + [shown_pair] * 20)  # listed v2, v0, v1: the same, by name
        data = _data(choice, video=video, motion=motion, videos=["v0", "v1", "v2"], ahead=ahead_a)
        data["orientations"]["reversed"] = _part(
            choice, ("B",), video=video, motion=motion, videos=["v2", "v0", "v1"], ahead=ahead_b
        )
        entry = clocksign.analyse(data, n_boot=100, seed=1)["v0"]["slope_ahead_a_minus_b"]
        for key in ("value", "low", "high"):  # whichever videos are drawn, A and B agree on them
            self.assertAlmostEqual(entry[key], 0.0, places=9)

    def test_a_resampled_difference_of_shares_uses_the_tokens_drawn(self):
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        # v0 has 10 moving tokens and reads ahead; v1 has 2 and reads behind
        video = np.array([0] * 20 + [1] * 4)
        motion = np.array([0.0] * 10 + [1.0] * 10 + [0.0] * 2 + [1.0] * 2)
        filmed = np.where(video[:, None] == 0, plus6, minus6) * np.ones((1, 4), dtype=np.int64)
        shown = np.where(video[:, None] == 0, plus6, minus6) * np.ones((1, 4), dtype=np.int64)
        # B, video by video, is A mirrored (ahead as shown is backward as filmed)
        data = _data(filmed, shown, video=video, motion=motion, videos=["v0", "v1"])
        report = clocksign.analyse(data, n_boot=100, seed=0)
        self.assertAlmostEqual(_shares(report, "A")[0], 10 / 12)
        entry = report["v0"]["direction_a_minus_mirrored_b"][0]
        self.assertEqual((entry["value"], entry["low"], entry["high"]), (0.0, 0.0, 0.0))

    def test_a_draw_without_a_number_is_left_out(self):
        first = clocksign._PerVideo(2, lambda picked: float("nan") if set(picked.tolist()) == {0} else 1.0)
        second = clocksign._PerVideo(2, lambda picked: 0.0)
        out = clocksign._bootstrap_difference(first, second, 200, 0)
        self.assertEqual((out["value"], out["low"], out["high"]), (1.0, 1.0, 1.0))

    def test_the_share_reading_a_quarter_second_is_per_pair(self):
        choice = np.full((8, 4), clocksign.SIGNED_FRAMES.index(6))
        margin = np.tile(np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float16), (8, 1))
        data = _data(choice, ahead=np.tile([0, 1, 3, 4], (8, 1)))
        data["orientations"]["filmed"]["margin"] = margin
        report = clocksign.analyse(data, n_boot=5)
        cells = report["conditions"]["A"]["cells"]
        self.assertEqual([cell["share_ahead_canonical"] for cell in cells], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual([round(cell["median_margin"], 3) for cell in cells], [0.0, 0.1, 0.2, 0.3])
        self.assertTrue(report["valid"])
        # exactly half of the moving tokens read 0.25 s where the map was fitted: enough
        ahead = np.tile([0, 1, 3, 4], (8, 1))
        ahead[4:6, 3] = 0
        self.assertEqual(clocksign.analyse(_data(choice, ahead=ahead), n_boot=5)["share_at_fitted_cell"], 0.5)
        self.assertTrue(clocksign.analyse(_data(choice, ahead=ahead), n_boot=5)["valid"])

    def test_v0_slope_difference(self):
        # A reads the pair shown (slope 1); B reads 0.25 s whatever it is shown (slope 0)
        filmed = np.tile([clocksign.SIGNED_FRAMES.index(k) for k in (1, 2, 4, 6)], (8, 1))
        shown = np.full((8, 4), clocksign.SIGNED_FRAMES.index(6))
        v0 = clocksign.analyse(_data(filmed, shown), n_boot=10)["v0"]
        self.assertAlmostEqual(v0["slope_ahead_a_minus_b"]["value"], 1.0, places=6)
        self.assertAlmostEqual(v0["slope_ahead_a_minus_b"]["low"], 1.0, places=6)

    def test_the_bootstrap_of_a_difference_draws_the_same_videos_for_both(self):
        values = np.array([0.0, 1.0, 2.0, 3.0])
        first = clocksign._PerVideo(4, lambda picked: values[picked].mean())
        second = clocksign._PerVideo(4, lambda picked: values[picked].mean() - 0.25)
        out = clocksign._bootstrap_difference(first, second, 50, 0)
        self.assertEqual((out["value"], out["low"], out["high"], out["videos"]), (0.25, 0.25, 0.25, 4))

    def test_a_token_at_the_median_does_not_move(self):
        choice = np.full((5, 4), clocksign.SIGNED_FRAMES.index(6))
        report = clocksign.analyse(_data(choice, motion=[1, 1, 1, 2, 3]), n_boot=5)
        self.assertEqual(report["moving_tokens"]["filmed"], 2)

    def test_the_slope_among_forward_readings_leaves_the_others_out(self):
        ahead = {k: clocksign.SIGNED_FRAMES.index(k) for k in (1, 2, 4, 6)}
        behind = clocksign.SIGNED_FRAMES.index(-12)
        # every moving token: half read the pair shown ahead, half read 12 frames behind
        choice = np.zeros((8, 4), dtype=np.int64)
        for p, pair in enumerate((1, 2, 4, 6)):
            choice[:, p] = np.where(np.arange(8) % 2 == 0, ahead[pair], behind)
        report = clocksign.analyse(_data(choice), n_boot=10)
        slopes = report["conditions"]["A"]["slopes"]
        self.assertAlmostEqual(slopes["among_forward"]["value"], 1.0, places=6)
        self.assertLess(slopes["nearest"]["value"], 0.75)  # the backward readings do not move

    def test_the_restricted_slopes_use_the_restricted_readings(self):
        choice = np.full((8, 4), clocksign.SIGNED_FRAMES.index(6))
        ahead = np.tile([0, 1, 3, 4], (8, 1))  # 1, 2, 4, 6 frames: the pair shown
        behind = np.full((8, 4), 4)
        report = clocksign.analyse(_data(choice, ahead=ahead, behind=behind), n_boot=10)
        slopes = report["conditions"]["A"]["slopes"]
        self.assertAlmostEqual(slopes["ahead"]["value"], 1.0, places=6)
        self.assertAlmostEqual(slopes["behind"]["value"], 0.0, places=6)
        self.assertAlmostEqual(slopes["nearest"]["value"], 0.0, places=6)

    def test_the_interval_comes_from_resampling_videos(self):
        plus6, minus6 = clocksign.SIGNED_FRAMES.index(6), clocksign.SIGNED_FRAMES.index(-6)
        choice = np.full((40, 4), plus6)
        video = np.repeat(np.arange(4), 10)
        choice[video == 3] = minus6  # one video of four reads backward
        data = _data(choice, video=video, motion=np.tile([0.0] * 5 + [1.0] * 5, 4))
        share = clocksign.analyse(data, n_boot=400, seed=1)["conditions"]["A"]["cells"][0]["direction_share"]
        self.assertEqual(share["value"], 0.75)
        self.assertEqual(share["videos"], 4)
        self.assertLess(share["low"], 0.75)
        self.assertGreater(share["high"], 0.75)
        again = clocksign.analyse(data, n_boot=400, seed=1)["conditions"]["A"]["cells"][0]["direction_share"]
        self.assertEqual(share, again)
        # tokens of one video stay together: a share can only be a multiple of a quarter
        self.assertIn(round(share["low"] * 4, 6), {0.0, 1.0, 2.0, 3.0})

    def test_bootstrap_share_without_tokens(self):
        self.assertIsNone(clocksign._bootstrap_share([0, 0], [0, 0], 10, 0)["value"])

    def test_a_resampled_share_is_a_share_of_the_tokens_drawn(self):
        # a video with 10 tokens, all hits, and one with a single miss
        share = clocksign._bootstrap_share([10, 0], [10, 1], 400, 0)
        self.assertAlmostEqual(share["value"], 10 / 11)
        self.assertEqual((share["low"], share["high"]), (0.0, 1.0))

    def test_sizes_of_gaps_behind_are_read_as_sizes(self):
        # every token reads the pair it is shown, behind: -1, -2, -4, -6 frames
        choice = np.tile([clocksign.SIGNED_FRAMES.index(-k) for k in (1, 2, 4, 6)], (8, 1))
        report = clocksign.analyse(_data(choice), n_boot=10)
        self.assertAlmostEqual(report["conditions"]["A"]["slopes"]["nearest"]["value"], 1.0, places=6)
        self.assertAlmostEqual(report["conditions"]["B"]["slopes"]["among_forward"]["value"], 1.0, places=6)
        self.assertEqual(_shares(report, "A"), [0.0] * 4)
        self.assertEqual(_shares(report, "B"), [1.0] * 4)

    def test_table_names_every_condition(self):
        report = clocksign.analyse(_collect(speed_student, timed=True, n_fit=5, n_test=2), n_boot=10)
        text = clocksign.format_table(report)
        for needle in ("A  filmed order", "B  reverse order, clock increasing", "C  reverse order, true clock"):
            self.assertIn(needle, text)
        self.assertIn("among_forward", text)
        tokens = report["tokens"]["filmed"]
        self.assertIn(f"{report['moving_tokens']['filmed']} of {tokens} scored (filmed); ", text.split("\n")[0])
        self.assertNotIn("TOO FEW", text)
        self.assertIn("the order of two frames is told apart (B, 0.25 s): yes", text)
        # the speed code turns round with the clock: -100 points, coordinate -2
        self.assertIn("own frames as shown, C minus B, points: -100.0 [-100.0, -100.0]", text)
        self.assertIn("nearest of 14 runs as filmed, C minus B, points: +100.0 [+100.0, +100.0]", text)
        # it reads 0.25 s whatever it is shown: 6 times the shortest pair, once the pair of 0.25 s
        self.assertIn("towards the other order): -12.00 [-12.00, -12.00], ", text)
        self.assertTrue(text.split("\n")[-2].endswith("-2.00 [-2.00, -2.00]"))
        self.assertEqual(sum(line.startswith("S2  ") for line in text.split("\n")), 4)
        self.assertIn("mean distance to the order shown, B -> C", text.split("\n")[-1])
        self.assertIn("order coordinate [95%]", text)
        report = clocksign.analyse(_collect(displacement_student, timed=False, n_fit=5, n_test=2), n_boot=10)
        self.assertIn("among_forward     -", clocksign.format_table(report))  # B has no forward reading
        self.assertNotIn("S2", clocksign.format_table(report))
        blind = _collect(order_blind_student, timed=False, n_fit=5, n_test=2, world=_one_way_world)
        self.assertIn("NO: S1 fails and S2 says nothing", clocksign.format_table(clocksign.analyse(blind, n_boot=10)))


class _TubeletMeanAndChange(_TubeletMean):
    """`_TubeletMean` plus the change from the first frame of a token to the
    second: it reads the order of its two frames."""

    def forward(self, clip):
        change = clip[:, :, 1::2] - clip[:, :, 0::2]
        change = torch.nn.functional.avg_pool2d(change.transpose(1, 2).flatten(0, 1), self.kernel[1])
        change = change.reshape(clip.shape[0], -1, *change.shape[1:]).permute(0, 1, 3, 4, 2).flatten(1, 3)
        return torch.cat([super().forward(clip), change], dim=2)


class TestCommandLine(unittest.TestCase):
    def _run(self, root, extra=(), frames=64, encoder=_TubeletMeanAndChange, command="clocksign"):
        davis = root / "DAVIS"
        if not davis.exists():
            _write_panning_davis(
                davis, {"train": [f"fit{i}" for i in range(6)], "val": [f"test{i}" for i in range(3)]}, n_frames=frames
            )

        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder(), {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

        argv = [
            command, "--run", str(root / "run"), "--teacher", "/x/vjepa2_1_vitb_dist_vitG_384.pt",
            "--davis", str(davis), "--out", str(root / "out"), "--size", "32", "--batch-size", "5",
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv + list(extra))

    def test_clocksign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self._run(root)
            self.assertEqual(report["videos_used"], {"fit": 6, "test": 3})
            self.assertEqual(list(report["conditions"]), ["A", "B"])  # the stand-in takes no time
            self.assertTrue(report["valid"] and report["direction_gate"])
            # a panning texture: every token reads the pair it was shown, in the order shown
            self.assertGreater(min(_shares(report, "A")), 0.9)
            self.assertLess(max(_shares(report, "B")), 0.1)
            self.assertGreater(min(_shown(report, "B")), 0.9)
            self.assertEqual(report["v0"]["videos"], 3)
            self.assertGreater(report["conditions"]["A"]["slopes"]["ahead"]["value"], 0.9)
            self.assertGreater(report["conditions"]["B"]["slopes"]["ahead"]["value"], 0.9)
            written = json.loads((root / "out" / "g0_clocksign_run_latest.json").read_text())
            self.assertEqual(written["conditions"]["A"]["cells"], report["conditions"]["A"]["cells"])
            self.assertEqual(written["settings"]["signed_candidate_frames"], list(clocksign.SIGNED_FRAMES))
            self.assertIsNone(written["conditions"]["B"]["slopes"]["among_forward"]["value"])  # NaN is not JSON
            with np.load(root / "out" / "g0_clocksign_run_latest_tokens.npz") as saved:
                tokens = {name: saved[name] for name in saved.files}
            self.assertEqual(tokens["filmed_conditions"].tolist(), ["A"])
            self.assertEqual(tokens["reversed_conditions"].tolist(), ["B"])
            self.assertEqual(tokens["filmed_choice"].shape, (len(tokens["filmed_motion"]), 4))
            self.assertEqual(tokens["reversed_as_shown"].shape, (len(tokens["reversed_motion"]), 4))
            self.assertEqual(tokens["reversed_as_shown"].dtype, bool)
            np.testing.assert_array_equal(tokens["reversed_order"] > 0, tokens["reversed_as_shown"])
            moving = tokens["filmed_motion"] > np.median(tokens["filmed_motion"])
            histogram = np.bincount(tokens["filmed_choice"][moving, 0], minlength=14).tolist()
            self.assertEqual(histogram, written["conditions"]["A"]["cells"][0]["histogram"])
            self._run(root, ["--max-videos", "5"])
            self.assertTrue((root / "out" / "g0_clocksign_run_latest_first5.json").exists())

    def test_an_encoder_blind_to_order_does_not_pass_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self._run(Path(tmp), encoder=_TubeletMean)
            self.assertTrue(report["valid"])
            self.assertGreater(min(_shares(report, "A")), 0.9)  # the candidates hold different frames
            self.assertFalse(report["direction_gate"])
            self.assertLessEqual(report["conditions"]["B"]["cells"][3]["as_shown_share"]["value"], 0.5)

    def test_a_copy_of_davis_is_named_and_never_replaces_the_original(self):
        for command in ("clocksign", "realvideo"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                report = self._run(root, command=command)
                self.assertEqual(report["settings"]["davis"], os.path.abspath(root / "DAVIS"))
                self.assertIsNone(report["settings"]["frames_copy"])
                plain = root / "out" / f"g0_{command}_run_latest.json"
                before = plain.read_text()
                record = {"direction": "backward", "encoder_arguments": ["-crf", "23"]}
                (root / "DAVIS" / "copy.json").write_text(json.dumps(record))
                with self.assertRaisesRegex(SystemExit, "--tag"):
                    self._run(root, command=command)
                for bad in ("a/b", "a b"):
                    with self.assertRaisesRegex(SystemExit, "letters, digits"):
                        self._run(root, ["--tag", bad], command=command)
                with self.assertRaisesRegex(SystemExit, "--max-videos"):
                    self._run(root, ["--tag", "first5"], command=command)
                report = self._run(root, ["--tag", "h264_backward"], command=command)
                self.assertEqual(report["settings"]["frames_copy"], record)
                tagged = root / "out" / f"g0_{command}_run_latest_h264_backward.json"
                self.assertEqual(json.loads(tagged.read_text())["settings"]["frames_copy"], record)
                self.assertTrue((root / "out" / f"g0_{command}_run_latest_h264_backward_tokens.npz").exists())
                self.assertEqual(plain.read_text(), before)
                self.assertEqual(report["settings"]["frame_type"], [".jpg"])
                # the record may sit beside the video folders (a copy made with --frames)
                (root / "DAVIS" / "copy.json").rename(root / "DAVIS" / "JPEGImages" / "480p" / "copy.json")
                with self.assertRaisesRegex(SystemExit, "--tag"):
                    self._run(root, command=command)
                report = self._run(root, ["--tag", "beside"], command=command)
                self.assertEqual(report["settings"]["frames_copy"], record)

    def test_a_tag_is_checked_for_any_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root, ["--max-videos", "5"])
            quick = root / "out" / "g0_clocksign_run_latest_first5.json"
            before = quick.read_text()
            for bad in ("first5", "first12", "a/b"):
                with self.assertRaises(SystemExit):
                    self._run(root, ["--tag", bad])
            self.assertEqual(quick.read_text(), before)
            self._run(root, ["--tag", "first", "--max-videos", "5"])  # a word, not a count
            self.assertTrue((root / "out" / "g0_clocksign_run_latest_first5_first.json").exists())

    def test_png_frames_without_annotations_are_read(self):
        # a re-encoded copy of DAVIS holds .png frames and no annotations
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._run(root)
            davis = root / "DAVIS"
            for path in sorted((davis / "JPEGImages" / "480p").glob("*/*.jpg")):
                Image.open(path).save(path.with_suffix(".png"))
                path.unlink()
            for path in sorted((davis / "Annotations" / "480p").glob("*/*.png")):
                path.unlink()
            # DAVIS's own frames are .jpg: frames of another kind are never run under its name
            with self.assertRaisesRegex(SystemExit, "png"):
                self._run(root)
            again = self._run(root, ["--tag", "png"])
            self.assertEqual(_shares(again, "A"), _shares(first, "A"))
            self.assertEqual(again["settings"]["frame_type"], [".png"])
            self.assertIsNone(again["settings"]["frames_copy"])

    def test_frame_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "JPEGImages" / "480p" / "a"
            folder.mkdir(parents=True)
            with self.assertRaises(ValueError):
                run.frame_files(tmp, "a")
            for name in ("00001.jpg", "00000.jpg", "notes.txt"):
                (folder / name).write_bytes(b"")
            self.assertEqual([Path(p).name for p in run.frame_files(tmp, "a")], ["00000.jpg", "00001.jpg"])
            (folder / "00002.png").write_bytes(b"")
            with self.assertRaises(ValueError):  # two kinds of frame in one folder
                run.frame_files(tmp, "a")


if __name__ == "__main__":
    unittest.main()
