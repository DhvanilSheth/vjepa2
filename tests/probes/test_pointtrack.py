# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test R3 of V3_STRING/EVAL_PROTOCOL.md (evals/input_format_study/
pointtrack.py), on stand-in encoders and hand-made rows whose answers are
known."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evals.input_format_study import pointtrack, realvideo, run
from src.models.utils.patch_embed import PatchEmbed3D

SIZE, PATCH = 64, 16
GRID = SIZE // PATCH
FRAME = (854, 480)  # width, height of a DAVIS frame


# --------------------------------------------------------------------------- #
# geometry and labels
# --------------------------------------------------------------------------- #


class Geometry(unittest.TestCase):
    def test_a_point_lands_where_the_picture_puts_it(self):
        """`to_square` follows the resize and the crop of `square_image`: a
        white dot drawn at a point of the frame is found at the mapped place."""
        for width, height in ((854, 480), (480, 854), (300, 256), (256, 256)):
            for share in ((0.5, 0.5), (0.4, 0.25), (0.62, 0.8)):
                x, y = share[0] * width, share[1] * height
                picture = np.zeros((height, width, 3), dtype=np.uint8)
                picture[int(y) - 6 : int(y) + 7, int(x) - 6 : int(x) + 7] = 255
                square = realvideo.square_image(Image.fromarray(picture), 256)
                gray = square.mean(0) - square.mean(0).min()
                ys, xs = torch.meshgrid(torch.arange(256.0) + 0.5, torch.arange(256.0) + 0.5, indexing="ij")
                found = np.array([float((gray * xs).sum() / gray.sum()), float((gray * ys).sum() / gray.sum())])
                mapped = pointtrack.to_square(np.array([int(x) + 0.5, int(y) + 0.5]) / (width, height), width, height, 256)
                if (mapped >= 8).all() and (mapped < 248).all():
                    np.testing.assert_allclose(found, mapped, atol=1.0, err_msg=f"{width}x{height} {share}")

    def test_the_square_of_a_davis_frame(self):
        self.assertEqual(
            pointtrack.square_geometry(854, 480, 256), {"width": 455, "height": 256, "left": 99, "top": 0}
        )
        self.assertEqual(
            pointtrack.square_geometry(480, 854, 256), {"width": 256, "height": 455, "left": 0, "top": 99}
        )
        # the centre of the frame is the centre of the square; the order of the two numbers can be swapped
        np.testing.assert_allclose(pointtrack.to_square([0.5, 0.5], 854, 480, 256), [128.5, 128.0])
        np.testing.assert_allclose(
            pointtrack.to_square([0.25, 0.6], 854, 480, 256, "yx"), pointtrack.to_square([0.6, 0.25], 854, 480, 256)
        )
        with self.assertRaisesRegex(ValueError, "xy or yx"):
            pointtrack.to_square([0.5, 0.5], 854, 480, 256, "rowcol")

    def test_frames_are_prepared_as_the_other_tests_prepare_them(self):
        video = np.random.default_rng(0).integers(0, 255, (3, 48, 80, 3), dtype=np.uint8)
        made = pointtrack.square_frames(video, 32)
        self.assertEqual(tuple(made.shape), (3, 3, 32, 32))
        torch.testing.assert_close(made[1], realvideo.square_image(Image.fromarray(video[1]), 32))

    def test_tokens_are_numbered_as_the_patch_embedding_numbers_them(self):
        """A point's token index (rows first, then columns) is the place of its
        patch in the output of the encoder's own first layer."""
        embed = PatchEmbed3D(patch_size=PATCH, tubelet_size=2, in_chans=3, embed_dim=4)
        torch.nn.init.constant_(embed.proj.weight, 1.0)
        torch.nn.init.zeros_(embed.proj.bias)
        for x, y in ((5.0, 40.0), (63.0, 0.0), (17.0, 17.0)):
            clip = torch.zeros(1, 3, 2, SIZE, SIZE)
            clip[..., int(y), int(x)] = 1.0
            lit = int(embed(clip)[0].sum(dim=1).argmax())
            points = np.array([[[x, y]] * 7]) / SIZE  # one point, 7 frames, not moving
            labels = pointtrack.labels_of(points, np.zeros((1, 7), dtype=bool), SIZE, SIZE, SIZE, PATCH)
            self.assertEqual(labels["token"].tolist(), [lit])


def _line(start, per_frame, n_frames=12):
    """[n_frames, 2] of a point that starts at `start` and moves `per_frame`
    pixels of a SIZE x SIZE frame each frame, as shares of the frame."""
    t = np.arange(n_frames, dtype=np.float64)[:, None]
    return (np.asarray(start, dtype=np.float64) + t * np.asarray(per_frame, dtype=np.float64)) / SIZE


class Labels(unittest.TestCase):
    def _labels(self, tracks, occluded=None):
        points = np.stack(tracks)
        occluded = np.zeros(points.shape[:2], dtype=bool) if occluded is None else occluded
        return pointtrack.labels_of(points, occluded, SIZE, SIZE, SIZE, PATCH)

    def test_a_label_needs_the_point_in_every_frame_shown(self):
        tracks = [_line((10, 20), (1, 0)), _line((40, 50), (0, 0)), _line((58, 5), (1, 0)), _line((30, 55), (0, 1))]
        labels = self._labels(tracks)
        # 12 frames leave starts 0 to 5.  The third point leaves on the right (x = 58 + s + 6 >= 64) and the
        # fourth at the bottom (y = 55 + s + 6 >= 64 from s = 3 on)
        got = sorted(zip(labels["point"].tolist(), labels["frame"].tolist()))
        self.assertEqual(got, [(p, f) for p in (0, 1) for f in range(6)] + [(3, f) for f in range(3)])
        first = (labels["point"] == 0) & (labels["frame"] == 3)
        np.testing.assert_allclose(labels["dx"][first], 6.0)
        np.testing.assert_allclose(labels["dy"][first], 0.0)
        self.assertEqual(labels["token"][first].tolist(), [1 * GRID + 0])  # x = 13, y = 20
        down = labels["point"] == 3
        np.testing.assert_allclose(labels["dx"][down], 0.0)
        np.testing.assert_allclose(labels["dy"][down], 6.0)  # y grows downward
        self.assertEqual(labels["token"][down].tolist(), [3 * GRID + 1] * 3)
        self.assertTrue(labels["moving"][labels["point"] != 1].all())
        self.assertFalse(labels["moving"][labels["point"] == 1].any())
        # ordered by frame, then by point
        self.assertEqual(labels["frame"].tolist(), sorted(labels["frame"].tolist()))
        # hidden in one of the frames s, s+1, s+2, s+4, s+6: no label; hidden at s+3 or s+5: kept
        for hidden, lost in ((4, {0, 2, 3, 4}), (9, {3, 5})):
            occluded = np.zeros((4, 12), dtype=bool)
            occluded[0, hidden] = True
            kept = self._labels(tracks, occluded)
            self.assertEqual(set(kept["frame"][kept["point"] == 0].tolist()), set(range(6)) - lost, hidden)

    def test_a_move_under_two_pixels_is_not_a_moving_label(self):
        # 1.8 and 2.04 px in 6 frames, along x, along y and along the diagonal
        cases = (((0.3, 0), False), ((0.34, 0), True), ((0, 0.3), False), ((0, 0.34), True), ((0.25, 0.25), True))
        for per_frame, moving in cases:
            labels = self._labels([_line((20, 30), per_frame, 8)])
            self.assertEqual(labels["moving"].tolist(), [moving, moving], per_frame)

    def test_a_video_too_short_gives_no_label(self):
        self.assertEqual(len(self._labels([_line((10, 20), (1, 0), 6)])["frame"]), 0)
        self.assertEqual(pointtrack.clip_starts(48), [])
        self.assertEqual(pointtrack.clip_starts(49), [0])
        self.assertEqual(pointtrack.clip_starts(51), [0, 1, 2])

    def test_folds_are_dealt_by_sorted_name(self):
        fold = pointtrack.fold_of(["d", "b", "a", "c", "f", "e", "g"])
        self.assertEqual([fold[name] for name in "abcdefg"], [0, 1, 2, 3, 4, 0, 1])


# --------------------------------------------------------------------------- #
# which number is x
# --------------------------------------------------------------------------- #


def _moving_patch_file(order="xy", n_videos=6, n_frames=20, height=96, width=160, seed=0):
    """A TAP-Vid-like table: a textured square slides over a textured still
    background, 2 px per frame to the right and, after 23 frames, back; with
    points on the square.  The square stays in the middle of the frame."""
    rng = np.random.default_rng(seed)
    data = {}
    for v in range(n_videos):
        background = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
        thing = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
        there = (2 * np.arange(n_frames)) % 92
        left = 34 + 2 * v + np.where(there <= 46, there, 92 - there)
        top = 28
        video = np.stack([background] * n_frames)
        for k in range(n_frames):
            video[k, top : top + 40, left[k] : left[k] + 40] = thing
        inside = rng.uniform(6, 34, (5, 2))
        x = (left[None] + inside[:, :1]) / width
        y = np.repeat((top + inside[:, 1:]) / height, n_frames, axis=1)
        points = np.stack([x, y] if order == "xy" else [y, x], axis=-1).astype(np.float32)
        data[f"clip{v}"] = {"points": points, "occluded": np.zeros((5, n_frames), dtype=bool), "video": video}
    return data


def _diagonal_pan_file(n_videos=3, n_frames=20, side=96, seed=0):
    """Square frames looking at a texture through a window that moves 2 px per
    frame along the diagonal.  Swapping a point's two numbers mirrors it about
    that diagonal, and a mirrored point follows the scene just as well: the
    pixels cannot say which number is x."""
    rng = np.random.default_rng(seed)
    data = {}
    for v in range(n_videos):
        world = rng.integers(0, 255, (side + 2 * n_frames, side + 2 * n_frames, 3), dtype=np.uint8)
        video = np.stack([world[2 * k : 2 * k + side, 2 * k : 2 * k + side] for k in range(n_frames)])
        fixed = rng.uniform(50, 90, (8, 1, 2))  # places in the world, (x, y)
        points = ((fixed - 2 * np.arange(n_frames)[None, :, None]) / side).astype(np.float32)
        data[f"pan{v}"] = {"points": points, "occluded": np.zeros((8, n_frames), dtype=bool), "video": video}
    return data


class WhichNumberIsX(unittest.TestCase):
    def test_the_pixels_say_which_number_is_x(self):
        for order in ("xy", "yx"):
            found, report = pointtrack.point_order(_moving_patch_file(order))
            self.assertEqual(found, order)
            self.assertGreater(report[order], 0.9)
            self.assertGreaterEqual(report["labels"][order], 50)

    def test_points_that_follow_nothing_are_refused(self):
        data = _moving_patch_file()
        rng = np.random.default_rng(1)
        for record in data.values():
            record["points"] = rng.uniform(0.1, 0.9, record["points"].shape).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "cannot tell"):
            pointtrack.point_order(data)

    def test_two_readings_that_follow_equally_well_are_refused(self):
        with self.assertRaisesRegex(ValueError, "cannot tell") as refused:
            pointtrack.point_order(_diagonal_pan_file())
        self.assertRegex(str(refused.exception), r"1\.00 of \d+ labels read as \(x, y\) and 1\.00")


# --------------------------------------------------------------------------- #
# what the encoder is shown: a stand-in whose tokens say it back
# --------------------------------------------------------------------------- #


def _telling_frames(video, n_frames):
    """[n, 3, SIZE, SIZE]: channel 0 holds the frame's number, channel 1 the
    video's, channel 2 the number of the patch each pixel lies in."""
    frames = torch.zeros(n_frames, 3, SIZE, SIZE)
    frames[:, 0] = torch.arange(n_frames, dtype=torch.float32)[:, None, None]
    frames[:, 1] = float(video)
    patch = torch.arange(GRID * GRID, dtype=torch.float32).reshape(GRID, GRID)
    frames[:, 2] = patch.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)
    return frames


def _telling_student(clip, times):
    """A token reports (its first frame, its second frame, the video, the patch
    read from the pixels, the time of each frame, its time-step), in the patch
    embedding's order of tokens."""
    b, _, t, _, _ = clip.shape
    first, second = F.avg_pool2d(clip[:, 0, 0::2], PATCH), F.avg_pool2d(clip[:, 0, 1::2], PATCH)
    video, patch = F.avg_pool2d(clip[:, 1, 0::2], PATCH), F.avg_pool2d(clip[:, 2, 0::2], PATCH)
    t0 = times[:, 0::2, None, None].expand_as(first)
    t1 = times[:, 1::2, None, None].expand_as(first)
    step = torch.arange(t // 2, dtype=torch.float32)[None, :, None, None].expand_as(first)
    return torch.stack([first, second, video, patch, t0, t1, step], dim=-1).reshape(b, -1, 7)


def _random_tracks(rng, n_points, n_frames):
    """Points that drift and jitter over a DAVIS-shaped frame, some hidden."""
    start = rng.uniform(0.3, 0.7, (n_points, 1, 2))
    step = rng.normal(0, 0.003, (n_points, n_frames, 2)) + rng.normal(0, 0.006, (n_points, 1, 2))
    return (start + np.cumsum(step, axis=1)).astype(np.float32), rng.random((n_points, n_frames)) < 0.05


class WhatTheEncoderIsShown(unittest.TestCase):
    LENGTHS = (34, 49, 50, 55, 70)

    def setUp(self):
        rng = np.random.default_rng(0)
        self.videos = []
        for v, n_frames in enumerate(self.LENGTHS):
            points, occluded = _random_tracks(rng, 10, n_frames)
            self.videos.append((f"v{v}", pointtrack.labels_of(points, occluded, *FRAME, SIZE, PATCH)))
        self.collected = pointtrack.collect(
            _telling_student,
            self.videos,
            lambda name: _telling_frames(int(name[1:]), self.LENGTHS[int(name[1:])]),
            True,
            GRID * GRID,
            batch_size=3,
        )

    def _label_rows(self, rows):
        """(video number of every row, index of its label in the labels of
        that video, {(video, point, frame): index} of all moving labels)."""
        index = {}
        for v, (_, labels) in enumerate(self.videos):
            for i in np.flatnonzero(labels["moving"]):
                index[(v, int(labels["point"][i]), int(labels["frame"][i]))] = i
        video = np.array([int(self.collected["videos"][v][1:]) for v in rows["video"]])
        keys = zip(video.tolist(), rows["point"].tolist(), rows["frame"].tolist())
        return video, np.array([index[key] for key in keys]), index

    def test_every_row_is_the_token_of_its_label(self):
        self.assertEqual(set(self.collected["alone"]["x"]), {0, 1, 2, 4, 6})
        self.assertEqual(set(self.collected["clip"]["x"]), {1, 2, 4, 6})
        for layout in pointtrack.LAYOUTS:
            rows = self.collected[layout]
            video, label, _ = self._label_rows(rows)
            token = np.array([self.videos[v][1]["token"][i] for v, i in zip(video, label)])
            self.assertGreater(len(set(token.tolist())), 4)  # the points are not all in one patch
            for key in ("dx", "dy"):
                np.testing.assert_allclose(rows[key], [self.videos[v][1][key][i] for v, i in zip(video, label)])
            for pair, x in rows["x"].items():
                where = f"{layout} pair {pair}"
                self.assertEqual(len(x), len(rows["frame"]), where)
                np.testing.assert_allclose(x[:, 0], rows["frame"], err_msg=where)
                np.testing.assert_allclose(x[:, 1], rows["frame"] + pair, err_msg=where)
                np.testing.assert_allclose(x[:, 2], video, err_msg=where)
                np.testing.assert_allclose(x[:, 3], token, err_msg=where)
                np.testing.assert_allclose(x[:, 6], rows["position"], err_msg=where)
                first = rows["position"] * 6 / 24.0  # tokens of a clip start 6 frames apart; alone the place is 0
                told = (6 if pair == pointtrack.STATIC else pair) / 24.0
                np.testing.assert_allclose(x[:, 4], first, atol=1e-6, err_msg=where)
                np.testing.assert_allclose(x[:, 5], first + told, atol=1e-6, err_msg=where)

    def test_the_rows_are_the_labels_each_layout_can_hold(self):
        alone, clip = self.collected["alone"], self.collected["clip"]
        video, _, index = self._label_rows(alone)
        self.assertEqual(set(zip(video.tolist(), alone["point"].tolist(), alone["frame"].tolist())), set(index))
        self.assertEqual(len(alone["frame"]), len(index))
        self.assertTrue((alone["position"] == 0).all())
        # a label at frame f is in the clip that starts at f - 6 * place, for every place that leaves a clip
        wanted = set()
        for v, point, frame in index:
            starts = set(pointtrack.clip_starts(self.LENGTHS[v]))
            wanted |= {(v, point, frame, place) for place in range(pointtrack.N_TOKENS) if frame - 6 * place in starts}
        video, _, _ = self._label_rows(clip)
        got = list(zip(video.tolist(), clip["point"].tolist(), clip["frame"].tolist(), clip["position"].tolist()))
        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(set(got), wanted)
        self.assertEqual(sorted(set(clip["position"].tolist())), list(range(pointtrack.N_TOKENS)))
        self.assertNotIn(0, set(video.tolist()))  # 34 frames: no clip

    def test_an_output_with_the_wrong_number_of_tokens_is_refused(self):
        def one_more(clip, times):
            out = _telling_student(clip, times)
            return torch.cat([out[:, :1], out], dim=1)  # as an encoder with a class token would give

        with self.assertRaisesRegex(ValueError, "features of shape"):
            pointtrack.collect(one_more, self.videos, lambda name: _telling_frames(0, 70), True, GRID * GRID)

    def test_without_appearance_takes_the_first_frame_feature_away(self):
        alone = self.collected["alone"]
        motion = pointtrack.without_appearance(alone)
        self.assertEqual(set(motion["x"]), {1, 2, 4, 6})
        np.testing.assert_allclose(motion["x"][4][:, 1], 4.0)  # second frame minus first frame
        np.testing.assert_allclose(motion["x"][4][:, 3], 0.0)  # the patch is the same
        np.testing.assert_array_equal(motion["frame"], alone["frame"])
        with self.assertRaisesRegex(ValueError, "first frame shown twice"):
            pointtrack.without_appearance(self.collected["clip"])
        half = pointtrack.take(alone, alone["frame"] < 10)
        self.assertEqual(len(half["x"][6]), int((alone["frame"] < 10).sum()))
        self.assertTrue((half["frame"] < 10).all())

    def _collect(self, student=_telling_student, timed=True, **kw):
        load = lambda name: _telling_frames(int(name[1:]), self.LENGTHS[int(name[1:])])  # noqa: E731
        return pointtrack.collect(student, self.videos, load, timed, GRID * GRID, batch_size=3, **kw)

    def test_a_false_clock_changes_the_time_told_and_nothing_else(self):
        cells = pointtrack.dial_cells()
        lengths = []

        def student(clip, times):
            lengths.append(clip.shape[2])
            return _telling_student(clip, times)

        collected = self._collect(student, layouts=("alone",), dials=cells)
        self.assertIsNone(collected["clip"])
        self.assertEqual(set(lengths), {2})  # no clip of sixteen frames was fed
        alone = collected["alone"]
        self.assertEqual(set(alone["x"]), {0, 1, 2, 4, 6})
        for pair, x in alone["x"].items():  # under the true clock, and the first frame twice: as without dials
            np.testing.assert_array_equal(x, self.collected["alone"]["x"][pair])
        self.assertEqual({pair: tuple(several) for pair, several in alone["x_dial"].items()}, cells)
        for pair, several in alone["x_dial"].items():
            true = alone["x"][pair]
            for dial, x in several.items():
                where = f"pair {pair} dial {dial}"
                self.assertEqual(x.shape, true.shape, where)
                np.testing.assert_array_equal(x[:, :4], true[:, :4], err_msg=where)  # frames, video, patch
                np.testing.assert_allclose(x[:, 4], 0.0, atol=1e-6, err_msg=where)
                np.testing.assert_allclose(x[:, 5], dial * pair / 24.0, atol=1e-6, err_msg=where)
                self.assertGreater(float(np.abs(x[:, 5] - true[:, 5]).min()), 0.01, where)
        # the two things done to rows carry the false clocks along
        motion = pointtrack.without_appearance(alone)
        self.assertEqual({pair: tuple(several) for pair, several in motion["x_dial"].items()}, cells)
        np.testing.assert_allclose(motion["x_dial"][2][2.0][:, 1], 2.0)  # second frame minus first
        np.testing.assert_allclose(motion["x_dial"][2][2.0][:, 5], 4 / 24.0 - 0.25, atol=1e-6)
        np.testing.assert_allclose(motion["x_dial"][4][0.5][:, 3], 0.0)  # the patch is the same
        early = alone["frame"] < 10
        half = pointtrack.take(alone, early)
        self.assertEqual(len(half["x_dial"][4][0.5]), int(early.sum()))
        np.testing.assert_array_equal(half["x_dial"][4][0.5][:, 0], alone["frame"][early])

    def test_a_false_clock_needs_an_encoder_with_a_clock_and_tokens_fed_alone(self):
        cells = pointtrack.dial_cells()
        with self.assertRaisesRegex(ValueError, "takes no times"):
            self._collect(timed=False, dials=cells)
        with self.assertRaisesRegex(ValueError, "fed alone"):
            self._collect(layouts=("clip",), dials=cells)
        only_clips = self._collect(layouts=("clip",))
        self.assertIsNone(only_clips["alone"])
        np.testing.assert_array_equal(only_clips["clip"]["x"][4], self.collected["clip"]["x"][4])
        self.assertNotIn("x_dial", self.collected["alone"])

    def test_the_false_clocks_are_times_training_drew(self):
        cells = pointtrack.dial_cells()
        self.assertEqual(cells, {1: (2.0,), 2: (0.5, 1.5, 2.0), 4: (0.5, 0.75, 1.5), 6: (0.5,)})
        for pair, several in cells.items():
            for dial in several:
                told = dial * pair
                self.assertNotEqual(dial, 1.0)
                self.assertEqual(told, round(told))
                self.assertTrue(1 <= told <= 6, f"{pair} {dial}")


# --------------------------------------------------------------------------- #
# the readout: hand-made rows whose code is known
# --------------------------------------------------------------------------- #

PAIRS = np.array(pointtrack.PAIR_FRAMES, dtype=np.float64)
LOG_PAIRS = np.log2(PAIRS / 6.0)


def _rows(code, n_videos=20, per_video=60, noise=0.0, appearance=None, static="nothing", seed=0, places=False):
    """Rows of a layout whose features are known.

    A label is a displacement of random length (2 to 60 px) and direction;
    every video has its own typical length.  Feature of a row at a pair:
    [m + noise, cos, sin, a], where m is log2 of the length the encoder
    reports and a is an appearance cue that is the same at every pair.

    code          "displacement": the length moved between the two frames
                  shown.  "speed": the length moved in 6 frames.  "noise": m
                  is noise only.  An array [rows] of 0/1 picks one of the
                  first two row by row.
    appearance    None, or the noise of a cue that knows the label by sight.
    static        what the first frame twice gives: "nothing", "appearance"
                  (the cue, in the FIRST place of the feature), or None for a
                  layout that has no such input."""
    rng = np.random.default_rng(seed)
    n = n_videos * per_video
    video = np.repeat(np.arange(n_videos), per_video).astype(np.int32)
    centre = rng.uniform(1.5, 5.0, n_videos)[video]
    length = 2.0 ** np.clip(centre + rng.normal(0, 0.7, n), 1.0, 5.9)
    angle = rng.uniform(-np.pi, np.pi, n)
    cue = np.log2(length) + rng.normal(0, appearance, n) if appearance is not None else np.zeros(n)
    position = (np.arange(n) % pointtrack.N_TOKENS).astype(np.int8) if places else np.zeros(n, dtype=np.int8)
    if isinstance(code, str):
        as_displacement = np.full(n, 1.0 if code == "displacement" else 0.0)
    else:
        as_displacement = np.asarray(code, dtype=np.float64)
    x = {}
    for pair in PAIRS:
        m = np.log2(length) + as_displacement * np.log2(pair / 6.0)
        if isinstance(code, str) and code == "noise":
            m = np.zeros(n)
        feature = [m + noise * rng.normal(size=n), np.cos(angle), np.sin(angle), cue]
        x[int(pair)] = np.stack(feature, axis=1).astype(np.float32)
    if static is not None:
        first = cue if static == "appearance" else np.zeros(n)
        x[pointtrack.STATIC] = np.stack([first, np.zeros(n), np.zeros(n), np.zeros(n)], axis=1).astype(np.float32)
    rows = {
        "video": video,
        "point": (np.arange(n) % per_video).astype(np.int32),
        "frame": np.zeros(n, dtype=np.int32),
        "dx": length * np.cos(angle),
        "dy": length * np.sin(angle),
        "position": position,
        "x": x,
    }
    names = [f"v{v:02d}" for v in range(n_videos)]
    fold = np.array([pointtrack.fold_of(names)[names[v]] for v in video])
    return rows, fold


def _analyse(rows, fold, **kw):
    return pointtrack.analyse(rows, fold, n_boot=300, **kw)


class Readout(unittest.TestCase):
    def test_a_displacement_code_has_slope_one_and_a_speed_code_slope_zero(self):
        for code, slope in (("displacement", 1.0), ("speed", 0.0)):
            rows, fold = _rows(code, noise=0.01)
            report, prediction = _analyse(rows, fold)
            target = np.log2(np.hypot(rows["dx"], rows["dy"]))
            self.assertEqual(prediction.shape, (len(target), 4, 4))
            self.assertEqual(report["rows"], len(target))
            self.assertEqual(report["labels"], len(target))
            self.assertEqual(report["videos"], 20)
            for q, fitted in enumerate(pointtrack.PAIR_FRAMES):
                entry = report["readout"][str(fitted)]
                self.assertAlmostEqual(entry["slope"]["value"], slope, delta=0.03, msg=f"{code} {fitted}")
                self.assertAlmostEqual(entry["sensitivity"]["value"], 1.0, delta=0.03)
                self.assertAlmostEqual(entry["share"]["value"], slope, delta=0.03)
                self.assertTrue(entry["readable"])
                self.assertLess(report["error"][str(fitted)][str(fitted)]["value"], 0.05)
                # prediction is [row, fitted pair, tested pair]: a displacement code read at pair p
                # with the readout of pair q is off by log2(p / q), sign included
                for p, tested in enumerate(pointtrack.PAIR_FRAMES):
                    off = float(np.mean(prediction[:, q, p] - target))
                    self.assertAlmostEqual(off, slope * np.log2(tested / fitted), delta=0.03)
                    error = report["error"][str(fitted)][str(tested)]["value"]
                    self.assertAlmostEqual(error, slope * abs(np.log2(tested / fitted)), delta=0.05)
            self.assertLess(report["direction_error_deg"]["6"]["value"], 3.0)
            self.assertLess(report["direction_error_deg"]["1"]["value"], 3.0)

    def test_a_noisy_displacement_code_keeps_its_share(self):
        """A readout of a noisy code answers nearer the mean, which pulls the
        slope toward 0 for any code.  The share does not move."""
        slopes = []
        for noise in (0.3, 0.6, 1.0):
            report, _ = _analyse(*_rows("displacement", noise=noise))
            entry = report["readout"]["6"]
            slopes.append(entry["slope"]["value"])
            self.assertAlmostEqual(entry["slope"]["value"], entry["sensitivity"]["value"], delta=0.05)
            self.assertAlmostEqual(entry["share"]["value"], 1.0, delta=0.1, msg=str(noise))
            self.assertTrue(entry["readable"])
            self.assertLess(entry["share"]["low"], 1.1)
            self.assertGreater(entry["share"]["high"], 0.9)
        self.assertLess(slopes[2], 0.75)
        self.assertGreater(slopes[0], slopes[1])
        self.assertGreater(slopes[1], slopes[2])
        # the same noise on a speed code: slope and share stay at 0
        report, _ = _analyse(*_rows("speed", noise=0.6))
        self.assertAlmostEqual(report["readout"]["6"]["share"]["value"], 0.0, delta=0.05)

    def test_a_feature_that_knows_nothing_is_not_read_as_a_speed_code(self):
        rows, fold = _rows("noise", noise=1.0)
        for pair in pointtrack.PAIR_FRAMES:
            rows["x"][pair][:, 1:] = 0.0  # no direction either
        report, _ = _analyse(rows, fold)
        entry = report["readout"]["6"]
        self.assertAlmostEqual(entry["slope"]["value"], 0.0, delta=0.05)  # the slope alone would pass any line
        self.assertLess(entry["sensitivity"]["value"], 0.1)
        self.assertFalse(entry["readable"])
        self.assertIn("not read", pointtrack.format_table({"alone": report}))
        self.assertGreater(report["direction_error_deg"]["6"]["value"], 60.0)
        self.assertGreater(report["error"]["6"]["6"]["value"], 0.9 * report["error_of_fit_mean"]["value"])

    def test_the_tables_are_fitted_pair_then_tested_pair(self):
        """A speed code that is noisy at a pair of 1 frame only.  The readout
        of 6 frames is thrown by the noise when used at 1; the readout of 1
        frame, which trusts its feature less, is merely timid when used at 6."""
        rows, fold = _rows("speed", noise=0.0)
        rng = np.random.default_rng(7)
        rows["x"][1][:, 0] += rng.normal(0, 1.0, len(fold)).astype(np.float32)
        report, _ = _analyse(rows, fold)
        self.assertAlmostEqual(report["error"]["6"]["1"]["value"], np.sqrt(2 / np.pi), delta=0.08)
        self.assertLess(report["error"]["1"]["6"]["value"], report["error"]["6"]["1"]["value"] - 0.2)
        self.assertLess(report["error"]["6"]["6"]["value"], 0.02)

    def test_the_sensitivity_is_taken_at_the_fitted_pair(self):
        """A code that follows only half of the label at a pair of 1 frame.
        Each readout follows the whole label at the pair it was fitted at."""
        rows, fold = _rows("speed", noise=0.01)
        target = np.log2(np.hypot(rows["dx"], rows["dy"]))
        rows["x"][1][:, 0] = (0.5 * target).astype(np.float32)
        report, _ = _analyse(rows, fold)
        for fitted in pointtrack.PAIR_FRAMES:
            self.assertAlmostEqual(report["readout"][str(fitted)]["sensitivity"]["value"], 1.0, delta=0.03, msg=str(fitted))

    def test_half_the_rows_of_each_code_give_half(self):
        rng = np.random.default_rng(3)
        report, _ = _analyse(*_rows(rng.random(1200) < 0.5, noise=0.01))
        self.assertAlmostEqual(report["readout"]["6"]["slope"]["value"], 0.5, delta=0.06)

    def test_the_error_of_answering_the_mean_uses_the_fitted_videos(self):
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(rows, fold)
        target = np.log2(np.hypot(rows["dx"], rows["dy"]))
        by_hand = np.full(len(target), np.nan)
        for k in range(5):
            by_hand[fold == k] = np.abs(target[fold == k] - target[fold != k].mean())
        per_video = [by_hand[rows["video"] == v].mean() for v in range(20)]
        self.assertAlmostEqual(report["error_of_fit_mean"]["value"], float(np.mean(per_video)), places=8)
        self.assertGreater(report["error_of_fit_mean"]["value"], 0.8)
        self.assertAlmostEqual(report["median_move_px"], float(np.median(np.hypot(rows["dx"], rows["dy"]))), places=4)

    def test_a_readout_is_never_scored_on_a_video_it_was_fitted_on(self):
        """A feature that only names the row lets a readout learn every label
        by heart.  Scored on other videos, that is worth nothing."""
        rows, fold = _rows("speed", n_videos=10, per_video=12)
        code = np.eye(len(fold), dtype=np.float32)
        rows["x"] = {pair: code for pair in rows["x"]}
        report, _ = _analyse(rows, fold)
        self.assertGreater(report["error"]["6"]["6"]["value"], 0.8 * report["error_of_fit_mean"]["value"])
        target = np.log2(np.hypot(rows["dx"], rows["dy"]))
        everything = np.ones(len(target), dtype=bool)
        by_heart, _ = pointtrack._readout(code, target, everything, everything)
        self.assertLess(np.abs(by_heart(code)[:, 0] - target).mean(), 0.05)  # so the line above can fail

    def test_direction_is_read_from_the_feature(self):
        rows, fold = _rows("speed", noise=0.01)
        for pair in pointtrack.PAIR_FRAMES:  # the feature holds the direction turned by 90 degrees
            rows["x"][pair] = rows["x"][pair][:, [0, 2, 1, 3]] * np.array([1, -1, 1, 1], dtype=np.float32)
        self.assertLess(_analyse(rows, fold)[0]["direction_error_deg"]["6"]["value"], 3.0)  # a linear readout undoes it
        for pair in pointtrack.PAIR_FRAMES:
            rows["x"][pair][:, 1:3] = 0.0
        self.assertGreater(_analyse(rows, fold)[0]["direction_error_deg"]["6"]["value"], 60.0)

    def test_what_the_second_frame_adds(self):
        """The first frame twice gives a cue that knows the label to within
        0.5 (in the first place of the feature, where a pair holds the
        motion); a pair gives the motion itself."""
        rows, fold = _rows("displacement", noise=0.01, appearance=0.5, static="appearance")
        gain = _analyse(rows, fold)[0]["appearance"]
        self.assertGreater(gain["error_first_frame_twice"]["value"], 0.25)
        self.assertLess(gain["error_first_frame_twice"]["value"], 0.45)
        self.assertLess(gain["error_pair_of_0.25s"]["value"], 0.05)
        self.assertGreater(gain["gain"]["low"], 0.2)
        rows["x"].pop(pointtrack.STATIC)
        self.assertNotIn("appearance", _analyse(rows, fold)[0])

    def test_a_cue_in_the_picture_lowers_the_share_and_taking_it_away_restores_it(self):
        rows, fold = _rows("displacement", noise=0.4, appearance=0.4, static=None)
        zero = np.zeros(len(fold))
        rows["x"][pointtrack.STATIC] = np.stack([zero, zero, zero, rows["x"][6][:, 3]], axis=1).astype(np.float32)
        with_cue = _analyse(rows, fold)[0]["readout"]["6"]
        self.assertLess(with_cue["share"]["value"], 0.7)  # a displacement code, and still not 1
        self.assertGreater(with_cue["share"]["value"], 0.3)
        motion = _analyse(pointtrack.without_appearance(rows), fold)[0]["readout"]["6"]
        self.assertAlmostEqual(motion["share"]["value"], 1.0, delta=0.1)

    def test_each_place_is_scored_with_its_own_readout(self):
        """The last token of a clip codes displacement and the others speed:
        the last token's slope is 1 at every fitted pair, not a mix."""
        rows, fold = _rows("speed", places=True, n_videos=20, per_video=96, static=None)
        last = rows["position"] == pointtrack.N_TOKENS - 1
        other, _ = _rows("displacement", places=True, n_videos=20, per_video=96, static=None)
        for pair in pointtrack.PAIR_FRAMES:
            rows["x"][pair][last] = other["x"][pair][last]
        report, _ = _analyse(rows, fold, places=True)
        places = report["by_place"]
        self.assertEqual(list(places), ["first token", "middle tokens", "last token"])
        self.assertEqual(places["first token"]["rows"], int((rows["position"] == 0).sum()))
        self.assertEqual(places["last token"]["rows"], int(last.sum()))
        self.assertEqual(sum(place["rows"] for place in places.values()), report["rows"])
        for fitted in pointtrack.PAIR_FRAMES:
            self.assertAlmostEqual(places["last token"]["readout"][str(fitted)]["slope"]["value"], 1.0, delta=0.03)
            self.assertAlmostEqual(places["first token"]["readout"][str(fitted)]["slope"]["value"], 0.0, delta=0.03)
            self.assertAlmostEqual(places["middle tokens"]["readout"][str(fitted)]["slope"]["value"], 0.0, delta=0.03)
        self.assertNotIn("by_place", _analyse(rows, fold)[0])
        self.assertIn("last token, fitted and scored on its own rows", pointtrack.format_table({"clip": report}))

    def test_the_fast_labels_are_those_of_twelve_pixels_or_more(self):
        rows, fold = _rows("displacement", noise=0.01)
        report, _ = _analyse(rows, fold)
        self.assertEqual(report["fast"]["rows"], int((np.hypot(rows["dx"], rows["dy"]) >= 12.0).sum()))
        self.assertLess(report["fast"]["rows"], report["rows"])
        self.assertAlmostEqual(report["fast"]["readout"]["6"]["slope"]["value"], 1.0, delta=0.03)

    def test_the_slope_and_its_interval(self):
        rng = np.random.default_rng(0)
        video = np.repeat(np.arange(12), [2, 3, 4, 5, 6, 8, 10, 14, 20, 28, 35, 45])  # 180 rows, unequal videos
        shift = np.log2(np.array([1, 2, 4, 6]) / 2.0)
        signed = rng.normal(size=(180, 4)) + (1.0 + 0.3 * rng.normal(size=12)[video][:, None]) * (shift - shift.mean())
        pick = rng.random(180) < 0.9
        entry = pointtrack._slope(signed, shift, video, pick, 2000, 0)
        expected = np.polyfit(np.tile(shift, pick.sum()), signed[pick].reshape(-1), 1)[0]
        self.assertAlmostEqual(entry["value"], expected, places=10)
        self.assertEqual(entry["groups"], 12)
        # the interval is that of resampling videos, by hand
        draws = []
        for _ in range(2000):
            chosen = rng.integers(0, 12, 12)
            index = np.concatenate([np.flatnonzero(pick & (video == g)) for g in chosen])
            draws.append(np.polyfit(np.tile(shift, len(index)), signed[index].reshape(-1), 1)[0])
        low, high = np.percentile(draws, [2.5, 97.5])
        self.assertAlmostEqual(entry["low"], low, delta=0.06)
        self.assertAlmostEqual(entry["high"], high, delta=0.06)
        self.assertGreater(entry["high"] - entry["low"], 0.1)
        self.assertLess(entry["high"] - entry["low"], 0.7)  # 0.49; dividing every resample by the same count gives 0.95
        self.assertEqual(pointtrack._slope(signed, shift, video, np.zeros(180, dtype=bool), 10, 0)["groups"], 0)

    def test_the_sensitivity_is_the_slope_of_the_answer_on_the_label(self):
        rng = np.random.default_rng(1)
        video = np.repeat(np.arange(10), 20)
        target = rng.normal(3, 1, 200)
        answer = 1.0 + 0.4 * target + rng.normal(0, 0.2, 200)
        signed = 0.4 * LOG_PAIRS[None] + (answer - target)[:, None]
        everything = np.ones(200, dtype=bool)
        fold = video % 5
        out = pointtrack._transfer(signed, LOG_PAIRS, answer, target, video, fold, everything, 500, 0)
        # within folds: both centred on their fold's mean, then one least-squares slope
        centre = lambda values: values - np.array([values[fold == k].mean() for k in range(5)])[fold]  # noqa: E731
        by_hand = float((centre(target) * centre(answer)).sum() / (centre(target) ** 2).sum())
        # a constant of its own per fold, as each fold's readout has, does not change it
        moved = pointtrack._transfer(signed, LOG_PAIRS, answer + 3.0 * fold, target, video, fold, everything, 500, 0)
        self.assertAlmostEqual(moved["sensitivity"]["value"], by_hand, places=8)
        self.assertAlmostEqual(out["sensitivity"]["value"], by_hand, places=8)
        self.assertAlmostEqual(out["slope"]["value"], 0.4, places=8)
        self.assertAlmostEqual(out["share"]["value"], 0.4 / by_hand, places=8)
        self.assertTrue(out["readable"])
        self.assertLess(out["share"]["low"], out["share"]["value"])
        self.assertGreater(out["share"]["high"], out["share"]["value"])
        self.assertLess(out["sensitivity"]["low"], out["sensitivity"]["value"])
        flat = pointtrack._transfer(signed, LOG_PAIRS, 0.1 * answer, target, video, fold, everything, 500, 0)
        self.assertFalse(flat["readable"])  # an answer that follows 4% of the label

    def test_too_few_folds_score_nothing(self):
        rows, fold = _rows("speed", n_videos=2)
        report, prediction = _analyse(rows, fold)
        self.assertEqual(report["rows"], 0)
        self.assertTrue(np.isnan(prediction).all())
        self.assertIn("alone", pointtrack.format_table({"alone": report, "clip": None}))

    def test_the_ridge_strength_chosen_is_reported(self):
        report, _ = _analyse(*_rows("speed", noise=0.01))
        for fitted in pointtrack.PAIR_FRAMES:
            chosen = report["ridge_strength"][str(fitted)]
            self.assertEqual(len(chosen), 5)
            self.assertTrue(all(value in pointtrack.probes.RIDGE_GRID for value in chosen))


def _with_clock(rows, follows):
    """The rows, with the features of the same tokens told a false clock.  An
    encoder that follows its clock by `follows` (1: fully, 0: not at all;
    [rows] for row by row) reports a length divided by dial ** follows."""
    rows = dict(rows)
    rows["x_dial"] = {}
    for pair, several in pointtrack.dial_cells().items():
        rows["x_dial"][pair] = {}
        for dial in several:
            x = rows["x"][pair].copy()
            x[:, 0] -= follows * np.log2(dial)
            rows["x_dial"][pair][dial] = x
    return rows


class FalseClock(unittest.TestCase):
    def test_a_code_that_follows_its_clock_has_clock_share_one(self):
        """Whatever the code does under the true clock: the two are separate
        questions, and each pair is answered with its own readout."""
        for code in ("speed", "displacement"):
            for follows in (1.0, 0.5, 0.0):
                rows, fold = _rows(code, noise=0.01)
                report, _ = _analyse(_with_clock(rows, follows), fold)
                self.assertEqual(set(report["clock"]), {"1", "2", "4", "6"})
                for pair, several in pointtrack.dial_cells().items():
                    entry = report["clock"][str(pair)]
                    where = f"{code} follows {follows} pair {pair}"
                    self.assertEqual(entry["dials"], list(several))
                    self.assertAlmostEqual(entry["slope"]["value"], follows, delta=0.03, msg=where)
                    self.assertAlmostEqual(entry["share"]["value"], follows, delta=0.03, msg=where)
                    self.assertTrue(entry["readable"])
                    for dial in several:  # told a slower clock, the same frames are a shorter move
                        moved = entry["mean_shift"][f"{dial:g}"]
                        self.assertAlmostEqual(moved, -follows * np.log2(dial), delta=0.03, msg=f"{where} dial {dial}")
                    if follows == 1.0:
                        self.assertGreater(entry["share"]["low"], 0.9)
                        self.assertLess(entry["share"]["high"], 1.1)
                # the pair test is not touched by the false clocks
                plain, _ = _analyse(rows, fold)
                self.assertNotIn("clock", plain)
                self.assertEqual(plain["readout"], report["readout"])
                self.assertEqual(plain["error"], report["error"])

    def test_a_noisy_code_keeps_its_clock_share(self):
        rows, fold = _rows("speed", noise=0.6)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        for pair in pointtrack.dial_cells():
            entry = report["clock"][str(pair)]
            self.assertLess(entry["slope"]["value"], 0.9)  # the readout answers nearer the mean
            self.assertAlmostEqual(entry["share"]["value"], 1.0, delta=0.1)
            # the sensitivity is that of the same readout in the pair test
            self.assertAlmostEqual(
                entry["sensitivity"]["value"], report["readout"][str(pair)]["sensitivity"]["value"], places=6
            )

    def test_half_the_rows_following_give_half(self):
        rows, fold = _rows("speed", noise=0.01)
        follows = (np.arange(len(fold)) % 2).astype(np.float64)
        report, _ = _analyse(_with_clock(rows, follows), fold)
        self.assertAlmostEqual(report["clock"]["2"]["share"]["value"], 0.5, delta=0.05)

    def test_the_sensitivity_is_that_of_the_answer_under_the_true_clock(self):
        """If only the long moves follow the clock, an answer under a false
        clock follows the label more or less than the readout does.  The
        share is over what the readout follows when nothing is falsified."""
        rows, fold = _rows("speed", noise=0.3)
        length = np.hypot(rows["dx"], rows["dy"])
        report, _ = _analyse(_with_clock(rows, (length > np.median(length)).astype(np.float64)), fold)
        for pair in pointtrack.dial_cells():
            entry, pairs = report["clock"][str(pair)], report["readout"][str(pair)]
            self.assertAlmostEqual(entry["sensitivity"]["value"], pairs["sensitivity"]["value"], places=9)
            self.assertAlmostEqual(entry["share"]["value"], 0.5, delta=0.1)

    def test_a_feature_that_knows_nothing_is_not_read(self):
        rows, fold = _rows("noise", noise=1.0)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertFalse(report["clock"]["4"]["readable"])
        self.assertIn("false clock, pair of 4 frames and its own readout", pointtrack.format_table({"alone": report}))
        self.assertIn("not read", pointtrack.format_table({"alone": report}).split("false clock, pair of 4")[1])

    def test_the_same_feature_under_a_false_clock_gives_the_same_answer(self):
        """Row by row, and so with the readout of the row's own fold: a
        feature that only names the row is answered differently by every
        fold's readout."""
        rows, fold = _rows("speed", n_videos=10, per_video=12)
        code = np.eye(len(fold), dtype=np.float32)
        rows["x"] = {pair: code for pair in rows["x"]}
        rows["x_dial"] = {pair: {dial: code for dial in several} for pair, several in pointtrack.dial_cells().items()}
        report, _ = _analyse(rows, fold)
        for pair, several in pointtrack.dial_cells().items():
            entry = report["clock"][str(pair)]
            self.assertAlmostEqual(entry["slope"]["value"], 0.0, places=9)
            self.assertAlmostEqual(entry["slope"]["low"], 0.0, places=9)
            self.assertAlmostEqual(entry["slope"]["high"], 0.0, places=9)
            for dial in several:
                self.assertAlmostEqual(entry["mean_shift"][f"{dial:g}"], 0.0, places=9)

    def test_too_few_folds_score_nothing(self):
        rows, fold = _rows("speed", n_videos=2)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertEqual(report["clock"]["2"]["slope"]["groups"], 0)
        self.assertFalse(report["clock"]["2"]["readable"])

    def test_the_table_says_how_far_the_answer_moved(self):
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        table = pointtrack.format_table({"alone": report})
        line = [text for text in table.split("\n") if "false clock, pair of 2 frames" in text]
        self.assertEqual(len(line), 1)
        self.assertRegex(line[0], r"clock share \+1\.0\d \[")
        self.assertRegex(line[0], r"answer moves by \+1\.0\d at 0\.5 x, -0\.5[89] at 1\.5 x, -1\.0\d at 2 x")


# --------------------------------------------------------------------------- #
# references read off the annotations
# --------------------------------------------------------------------------- #


def _steady_tracks(n_videos=10, n_points=8, n_frames=20, jitter=0.0, slowest=0.4, seed=0):
    """Points that move on straight lines at constant speed over a 256 x 256
    frame, each with its own speed (px per frame) and direction; `jitter` is
    the error of an annotation, in px.  Returns ([(name, labels)], {name:
    points in px of the square})."""
    rng = np.random.default_rng(seed)
    videos, squares = [], {}
    for v in range(n_videos):
        speed = rng.uniform(slowest, 3.0, (n_points, 1, 1))
        angle = rng.uniform(-np.pi, np.pi, (n_points, 1, 1))
        step = speed * np.concatenate([np.cos(angle), np.sin(angle)], axis=2)
        points = rng.uniform(100, 156, (n_points, 1, 2)) + step * np.arange(n_frames)[None, :, None]
        points = (points + rng.normal(0, jitter, points.shape)) / 256.0
        name = f"v{v:02d}"
        videos.append((name, pointtrack.labels_of(points, np.zeros((n_points, n_frames), dtype=bool), 256, 256, 256, 16)))
        squares[name] = pointtrack.to_square(points, 256, 256, 256)
    return videos, squares


class References(unittest.TestCase):
    def _report(self, kind, **kw):
        videos, squares = _steady_tracks(**kw)
        rows, names, floored = pointtrack.reference_rows(videos, squares, kind)
        fold = pointtrack.fold_of(names)
        report, _ = _analyse(rows, np.array([fold[names[v]] for v in rows["video"]]))
        return rows, floored, report

    def test_on_steady_motion_the_two_references_are_one_and_zero(self):
        for kind, slope in (("displacement", 1.0), ("rescaled", 0.0)):
            rows, floored, report = self._report(kind)
            self.assertEqual(set(rows["x"]), {1, 2, 4, 6})
            self.assertTrue((rows["position"] == 0).all())
            label = np.log2(np.hypot(rows["dx"], rows["dy"]))
            for pair in pointtrack.PAIR_FRAMES:
                moved = slope * np.log2(pair / 6.0)  # the rescaled code is the label at every pair
                np.testing.assert_allclose(rows["x"][pair][:, 0], label + moved, atol=1e-4)
                # the direction of the move shown is the direction of the label
                np.testing.assert_allclose(rows["x"][pair][:, 1] * np.hypot(rows["dx"], rows["dy"]), rows["dx"], atol=1e-3)
                np.testing.assert_allclose(rows["x"][pair][:, 2] * np.hypot(rows["dx"], rows["dy"]), rows["dy"], atol=1e-3)
            self.assertEqual(max(floored.values()), 0.0)
            for fitted in pointtrack.PAIR_FRAMES:
                entry = report["readout"][str(fitted)]
                self.assertAlmostEqual(entry["slope"]["value"], slope, delta=0.02, msg=f"{kind} {fitted}")
                self.assertAlmostEqual(entry["sensitivity"]["value"], 1.0, delta=0.02)
                self.assertAlmostEqual(entry["share"]["value"], slope, delta=0.02)
            self.assertLess(report["direction_error_deg"]["1"]["value"], 2.0)

    def test_annotation_error_moves_both_references(self):
        """An error of half a pixel lengthens the short moves: the code of
        displacement shrinks less than the pair does, and the rescaled code
        overshoots at short pairs."""
        _, _, displacement = self._report("displacement", jitter=0.5)
        _, _, rescaled = self._report("rescaled", jitter=0.5)
        self.assertLess(displacement["readout"]["6"]["slope"]["value"], 0.95)
        self.assertGreater(displacement["readout"]["6"]["slope"]["value"], 0.5)
        self.assertLess(rescaled["readout"]["6"]["slope"]["value"], -0.05)
        # the two are the same code up to a known shift: their slopes differ by the sensitivity
        gap = displacement["readout"]["6"]["slope"]["value"] - rescaled["readout"]["6"]["slope"]["value"]
        self.assertAlmostEqual(gap, displacement["readout"]["6"]["sensitivity"]["value"], delta=0.03)

    def test_a_move_under_the_floor_counts_as_the_floor(self):
        videos, squares = _steady_tracks(slowest=0.36)
        rows, _, floored = pointtrack.reference_rows(videos, squares, "displacement", floor=0.5)
        under = np.hypot(rows["dx"], rows["dy"]) / 6 < 0.5  # a steady move: a sixth of the label in 1 frame
        self.assertGreater(under.sum(), 0)
        self.assertAlmostEqual(floored[1], under.mean(), places=6)
        np.testing.assert_allclose(rows["x"][1][under, 0], np.log2(0.5), atol=1e-6)
        self.assertEqual(floored[6], 0.0)
        with self.assertRaisesRegex(ValueError, "one of"):
            pointtrack.reference_rows(videos, squares, "speed")
        still = [(name, {**labels, "moving": np.zeros_like(labels["moving"])}) for name, labels in videos]
        with self.assertRaisesRegex(ValueError, "no moving label"):
            pointtrack.reference_rows(still, squares, "displacement")


# --------------------------------------------------------------------------- #
# the command
# --------------------------------------------------------------------------- #


class _Clocked(torch.nn.Module):
    """An encoder that takes times.  A token is the mean grey of its patch in
    the first frame and in the second and, if it `follows`, minus log2 of the
    frames it is told lie between the two."""

    takes_frame_times = True

    def __init__(self, follows):
        super().__init__()
        self.follows = follows
        self.lengths = set()

    def forward(self, clip, frame_times):
        self.lengths.add(clip.shape[2])
        gray = clip.mean(dim=1)
        first, second = F.avg_pool2d(gray[:, 0::2], PATCH), F.avg_pool2d(gray[:, 1::2], PATCH)
        told = (frame_times[:, 1::2] - frame_times[:, 0::2])[:, :, None, None].expand_as(first) * 24.0
        clock = -torch.log2(told) if self.follows else torch.zeros_like(first)
        return torch.stack([first, second, clock], dim=-1).reshape(len(clip), -1, 3)


class _BlobSpeed(torch.nn.Module):
    """An encoder that takes times, for videos of one bright blob.  Every
    token holds log2 of how far the blob's centre moves between the two
    frames; if it `follows` its clock, of that move stretched to 0.25 s by
    the time it is told lies between them."""

    takes_frame_times = True

    def __init__(self, follows):
        super().__init__()
        self.follows = follows

    def forward(self, clip, frame_times):
        b, _, t, height, width = clip.shape
        bright = (clip.mean(dim=1) > 0).float()  # [b, t, H, W]: black is about -2, white about +2
        area = bright.sum(dim=(2, 3)).clamp_min(1.0)
        y = (bright.sum(dim=3) * torch.arange(height)).sum(dim=2) / area
        x = (bright.sum(dim=2) * torch.arange(width)).sum(dim=2) / area
        moved = torch.hypot(x[:, 1::2] - x[:, 0::2], y[:, 1::2] - y[:, 0::2])
        code = torch.log2(moved.clamp_min(0.25))
        if self.follows:
            code = code + torch.log2(6.0 / ((frame_times[:, 1::2] - frame_times[:, 0::2]) * 24.0))
        tokens = (height // PATCH) * (width // PATCH)
        return code[:, :, None, None].expand(b, t // 2, tokens, 1).reshape(b, -1, 1)


class _FirstAndSecond(torch.nn.Module):
    """A token is the mean grey of its patch in the first frame, and in the
    second: enough to see which pixels the command fed for which row."""

    def forward(self, clip):
        gray = clip.mean(dim=1)
        first, second = F.avg_pool2d(gray[:, 0::2], PATCH), F.avg_pool2d(gray[:, 1::2], PATCH)
        return torch.stack([first, second], dim=-1).reshape(len(clip), -1, 2)


def _dot_file(order="xy", n_videos=6, n_frames=56, seed=0):
    """A TAP-Vid-like table of 480 x 854 videos: one white blob on black moves
    on a straight line inside the middle of the frame, and the one point of
    the video is its centre."""
    rng = np.random.default_rng(seed)
    data = {}
    for v in range(n_videos):
        start = np.array([rng.uniform(340, 400), rng.uniform(120, 200)])
        per_frame = np.array([rng.uniform(0.8, 2.0), rng.uniform(0.8, 2.5)])
        centre = start + np.arange(n_frames)[:, None] * per_frame  # (x, y) in pixels of the frame
        video = np.zeros((n_frames, 480, 854, 3), dtype=np.uint8)
        for k, (x, y) in enumerate(np.rint(centre).astype(int)):
            video[k, y - 12 : y + 13, x - 12 : x + 13] = 255
        shares = centre / np.array([854.0, 480.0])
        points = (shares if order == "xy" else shares[:, ::-1])[None].astype(np.float32)
        data[f"dot{v}"] = {"points": points, "occluded": np.zeros((1, n_frames), dtype=bool), "video": video}
    return data


class Command(unittest.TestCase):
    def _run(self, root, extra=(), data=None, size="32", encoder=None):
        path = root / "tapvid.pkl"
        with open(path, "wb") as handle:
            pickle.dump(data if data is not None else _moving_patch_file(n_frames=60), handle)

        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder or _FirstAndSecond(), {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

        argv = [
            "pointtrack", "--run", str(root / "run"), "--tapvid", str(path), "--out", str(root / "out"),
            "--size", size, "--batch-size", "4", *extra,
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv)

    def test_the_command_writes_the_three_analyses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subtract = mock.Mock(wraps=pointtrack.without_appearance)
            with mock.patch.object(pointtrack, "MIN_LABELS", 10), mock.patch.object(pointtrack, "without_appearance", subtract):
                report = self._run(root, ["--tag", "check"])
            subtract.assert_called_once()
            self.assertIn(pointtrack.STATIC, subtract.call_args.args[0]["x"])  # given the lone tokens
            self.assertEqual(report["settings"]["point_order"], "xy")
            self.assertEqual(report["settings"]["frames_point_must_be_seen_in"], [0, 1, 2, 4, 6])
            self.assertEqual(len(report["videos"]), 6)
            for layout in ("clip", "alone", pointtrack.MOTION):
                self.assertGreater(report[layout]["rows"], 0)
                self.assertEqual(report[layout]["videos"], 6)
                self.assertIn("readout", report[layout])
            self.assertIn("by_place", report["clip"])
            self.assertIn("appearance", report["alone"])
            self.assertNotIn("appearance", report[pointtrack.MOTION])
            written = root / "out" / "g0_pointtrack_run_latest_check.json"
            self.assertEqual(json.loads(written.read_text())["clip"]["rows"], report["clip"]["rows"])
            with np.load(root / "out" / "g0_pointtrack_run_latest_check_rows.npz") as saved:
                self.assertEqual(saved["clip_prediction"].shape, (report["clip"]["rows"], 4, 4))
                self.assertEqual(saved["videos"].tolist(), [f"clip{v}" for v in range(6)])
                # a video is in one fold, the one its name gives it
                fold = pointtrack.fold_of([f"clip{v}" for v in range(6)])
                for layout in ("clip", "alone", pointtrack.MOTION):
                    by_name = np.array([fold[str(saved["videos"][v])] for v in saved[f"{layout}_video"]])
                    np.testing.assert_array_equal(saved[f"{layout}_fold"], by_name)

    def test_the_false_clock_command_feeds_lone_tokens_only(self):
        cells = pointtrack.dial_cells()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            self._run(root, ["--tag", "check"])  # the full run, whose file must be left alone
            full = (root / "out" / "g0_pointtrack_run_latest_check.json").read_bytes()
            with self.assertRaisesRegex(SystemExit, "takes no frame times"):
                self._run(root, ["--false-clock"])
            # without the flag an encoder that takes times is run as before: clips too, and no false clock
            encoder = _Clocked(True)
            report = self._run(root, ["--tag", "timed"], encoder=encoder)
            self.assertEqual(encoder.lengths, {2, 16})
            self.assertEqual(report["settings"]["layouts"], ["clip", "alone"])
            self.assertIsNone(report["settings"]["false_clock_dials"])
            for layout in ("clip", "alone", pointtrack.MOTION):
                self.assertNotIn("clock", report[layout])
            for follows in (False, True):
                encoder = _Clocked(follows)
                report = self._run(root, ["--false-clock", "--tag", "check"], encoder=encoder)
                self.assertEqual(encoder.lengths, {2})  # no clip of sixteen frames is fed
                self.assertEqual(report["settings"]["layouts"], ["alone"])
                self.assertEqual(
                    report["settings"]["false_clock_dials"], {str(pair): list(several) for pair, several in cells.items()}
                )
                self.assertNotIn("clip", report)
                for layout in ("alone", pointtrack.MOTION):
                    self.assertGreater(report[layout]["rows"], 0)
                    self.assertEqual(set(report[layout]["clock"]), {str(pair) for pair in cells})
                    for pair, several in cells.items():
                        entry = report[layout]["clock"][str(pair)]
                        for dial in several:
                            moved = entry["mean_shift"][f"{dial:g}"]
                            if not follows:  # the same frames give the same feature, so the same answer
                                self.assertAlmostEqual(moved, 0.0, places=5)
                        if not follows:
                            self.assertAlmostEqual(entry["slope"]["value"], 0.0, places=5)
                written = root / "out" / "g0_pointtrack_run_latest_clock_check.json"
                self.assertEqual(json.loads(written.read_text())["alone"]["rows"], report["alone"]["rows"])
                with np.load(root / "out" / "g0_pointtrack_run_latest_clock_check_rows.npz") as saved:
                    self.assertNotIn("clip_prediction", saved.files)
                    self.assertEqual(saved["alone_prediction"].shape, (report["alone"]["rows"], 4, 4))
            self.assertEqual((root / "out" / "g0_pointtrack_run_latest_check.json").read_bytes(), full)
            self.assertFalse((root / "out" / "g0_pointtrack_run_latest_clock.json").exists())

    def test_the_false_clock_command_tells_a_follower_from_a_code_of_what_is_shown(self):
        """From the pixels to the report: an encoder that stretches the move
        it sees by the time it is told has clock share 1 and no slope over
        the pairs; one that reports the move it sees has clock share 0 and
        slope 1."""
        data = _dot_file(n_videos=10)
        for follows in (True, False):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                report = self._run(Path(tmp), ["--false-clock"], data=data, size="256", encoder=_BlobSpeed(follows))
            for layout in ("alone", pointtrack.MOTION):
                part = report[layout]
                self.assertEqual(part["videos"], 10)
                # the blob is drawn at whole pixels, so its move over 1 or 2 frames is rough: the
                # pair of 6 frames is held to its value, the shorter ones to the direction
                pairs, clock = part["readout"]["6"], part["clock"]
                if follows:
                    self.assertAlmostEqual(clock["6"]["share"]["value"], 1.0, delta=0.1, msg=layout)
                    self.assertGreater(clock["6"]["slope"]["value"], 0.8)
                    self.assertGreater(clock["6"]["mean_shift"]["0.5"], 0.8)  # half the time told: twice the move
                    self.assertGreater(clock["4"]["slope"]["value"], 0.5)
                    self.assertAlmostEqual(pairs["share"]["value"], 0.0, delta=0.05)
                    for pair, several in pointtrack.dial_cells().items():
                        for dial in several:
                            moved = clock[str(pair)]["mean_shift"][f"{dial:g}"]
                            self.assertGreater(-moved * np.log2(dial), 0.0, f"{layout} pair {pair} dial {dial}")
                else:
                    for pair in pointtrack.dial_cells():
                        self.assertAlmostEqual(clock[str(pair)]["slope"]["value"], 0.0, places=6)
                    self.assertAlmostEqual(pairs["share"]["value"], 1.0, delta=0.1)
                    self.assertGreater(pairs["slope"]["value"], 0.8)

    def test_the_rows_show_the_pixels_of_their_point(self):
        """On videos of one moving blob, the token of every row is where the
        blob is in the frame the row starts at, whichever way the file stores
        a point; and the label is how far the blob moves in the square."""
        seen = {}
        for order in ("xy", "yx"):
            data = _dot_file(order)
            kept = {}

            def collect(*args, **kwargs):
                kept["out"] = pointtrack_collect(*args, **kwargs)
                return kept["out"]

            pointtrack_collect = pointtrack.collect
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                with mock.patch.object(pointtrack, "collect", collect):
                    report = self._run(Path(tmp), data=data, size="256")
                self.assertEqual(report["settings"]["point_order"], order)
                with np.load(Path(tmp) / "out" / "g0_pointtrack_run_latest_rows.npz") as saved:
                    seen[order] = {key: saved[key] for key in saved.files}
            names = sorted(data)
            self.assertEqual(kept["out"]["videos"], names)
            for layout in pointtrack.LAYOUTS:
                arrays = seen[order]
                video, frame = arrays[f"{layout}_video"], arrays[f"{layout}_frame"]
                self.assertGreater(len(frame), 100)
                for v, name in enumerate(names):
                    points = data[name]["points"][0].astype(np.float64)
                    shares = points if order == "xy" else points[:, ::-1]
                    centre = shares * np.array([455.0, 256.0]) - np.array([99.0, 0.0])  # the square of a DAVIS frame
                    rows = video == v
                    moved = centre[frame[rows] + 6] - centre[frame[rows]]
                    np.testing.assert_allclose(arrays[f"{layout}_dx"][rows], moved[:, 0], atol=1e-3)
                    np.testing.assert_allclose(arrays[f"{layout}_dy"][rows], moved[:, 1], atol=1e-3)
                # the pixels: black is about -2 after normalising, and the blob's centre is in the row's patch
                for pair in pointtrack.PAIR_FRAMES:
                    first = kept["out"][layout]["x"][pair][:, 0]
                    self.assertGreater(float((first > -1.9).mean()), 0.99, f"{order} {layout} {pair}")
        for key in seen["xy"]:
            if seen["xy"][key].dtype.kind == "f":
                np.testing.assert_allclose(seen["xy"][key], seen["yx"][key], atol=1e-4, equal_nan=True, err_msg=key)
            else:
                np.testing.assert_array_equal(seen["xy"][key], seen["yx"][key], err_msg=key)

    def test_the_reference_command_needs_no_encoder(self):
        """On videos of one blob that moves steadily, stored either way, the
        code of displacement read off the annotations has slope 1 and the
        rescaled one slope 0."""
        for order in ("xy", "yx"):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                root = Path(tmp)
                path = root / "tapvid.pkl"
                with open(path, "wb") as handle:
                    pickle.dump(_dot_file(order), handle)
                argv = ["reference", "--tapvid", str(path), "--out", str(root / "out"), "--tag", "check"]
                analyse = mock.Mock(wraps=pointtrack.analyse)
                with mock.patch.object(run, "load_encoder", side_effect=AssertionError("no encoder is needed")):
                    with mock.patch.object(pointtrack, "analyse", analyse):
                        report = run.main(argv)
                # a video is in one fold, the one its name gives it
                by_name = pointtrack.fold_of([f"dot{v}" for v in range(6)])
                for call in analyse.call_args_list:
                    rows, fold = call.args[:2]
                    np.testing.assert_array_equal(fold, [by_name[f"dot{v}"] for v in rows["video"]])
                self.assertEqual(analyse.call_count, 2)
                self.assertEqual(report["settings"]["point_order"], order)
                self.assertEqual(set(pointtrack.REFERENCES) & set(report), set(pointtrack.REFERENCES))
                for kind, slope in (("displacement", 1.0), ("rescaled", 0.0)):
                    part = report[kind]
                    self.assertEqual(part["videos"], 6)
                    self.assertAlmostEqual(part["readout"]["6"]["slope"]["value"], slope, delta=0.03, msg=f"{order} {kind}")
                    self.assertAlmostEqual(part["mean_code_minus_label"]["1"], slope * np.log2(1 / 6), delta=0.03)
                    self.assertAlmostEqual(part["mean_code_minus_label"]["6"], 0.0, delta=1e-4)
                    self.assertEqual(part["floored"]["1"], 0.0)
                written = json.loads((root / "out" / "g0_pointtrack_reference_check.json").read_text())
                self.assertEqual(written["settings"]["floor_px"], 0.25)

    def test_too_few_labels_and_the_wrong_patch_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(SystemExit, "fewer than 5000"):
                self._run(root)
            with mock.patch.object(pointtrack, "MIN_LABELS", 10):
                with self.assertRaisesRegex(SystemExit, "patches of 8 px"):
                    self._run(root, ["--patch-size", "8"])
            self.assertFalse((root / "out").exists())

    def test_a_file_that_is_not_a_table_of_videos_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(SystemExit, "not a TAP-Vid file"):
                self._run(root, data={"a": {"points": np.zeros((1, 8, 2), dtype=np.float32)}})
            data = _moving_patch_file(n_frames=60)
            data["clip2"]["occluded"] = data["clip2"]["occluded"][:, :-1]
            with self.assertRaisesRegex(SystemExit, "clip2.*do not describe the same frames"):
                self._run(root, data=data)
            data = _moving_patch_file(n_frames=60)
            data["clip4"]["video"] = data["clip4"]["video"][:-1]  # one frame fewer than the points
            with self.assertRaisesRegex(SystemExit, "clip4.*do not describe the same frames"):
                self._run(root, data=data)

    def test_an_order_the_pixels_cannot_tell_must_be_given(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 1):
            root = Path(tmp)
            data = _diagonal_pan_file(n_videos=5, n_frames=20)
            with self.assertRaisesRegex(SystemExit, "cannot tell.*--point-order"):
                self._run(root, data=data)
            report = self._run(root, ["--point-order", "yx"], data=data)
            self.assertEqual(report["settings"]["point_order"], "yx")
            self.assertIn("refused", report["settings"]["point_order_check"])
            # an order that the pixels contradict is refused
            with self.assertRaisesRegex(SystemExit, "the pixels say xy"):
                self._run(root, ["--point-order", "yx"], data=_moving_patch_file(n_frames=60))


if __name__ == "__main__":
    unittest.main()
