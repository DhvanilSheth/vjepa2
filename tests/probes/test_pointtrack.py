# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test R3 of V3_STRING/EVAL_PROTOCOL.md (evals/input_format_study/
pointtrack.py), on stand-in encoders and hand-made rows whose answers are
known."""

import argparse
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evals.input_format_study import pointtrack, realvideo, run, tapvid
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

    def _past(self, tokens, stride):
        """The "past" rows, and the frame numbers of every clip the encoder was fed."""
        fed = []

        def student(clip, times):
            fed.extend(clip[:, 0, :, 0, 0].tolist())
            return _telling_student(clip, times)

        collected = self._collect(student, layouts=("past",), past=(tokens, stride))
        return collected, np.array(fed)

    def test_the_past_clip_ends_at_the_token_and_shows_nothing_later(self):
        for tokens, stride in ((4, 2), (8, 1), (3, 2)):
            where = f"{tokens} tokens {stride} pairs apart"
            collected, fed = self._past(tokens, stride)
            self.assertIsNone(collected["clip"], where)
            self.assertIsNone(collected["alone"], where)
            rows = collected["past"]
            self.assertEqual(set(rows["x"]), {1, 2, 4, 6})
            reach = (tokens - 1) * stride * 6
            self.assertEqual(pointtrack.past_reach(tokens, stride), reach)
            # the rows are the labels with room for the clip of the widest pair before them, each once
            video, label, index = self._label_rows(rows)
            wanted = {key for key in index if key[2] >= reach}
            got = list(zip(video.tolist(), rows["point"].tolist(), rows["frame"].tolist()))
            self.assertEqual(len(got), len(set(got)), where)
            self.assertEqual(set(got), wanted, where)
            self.assertGreater(len(got), 50, where)
            self.assertTrue((rows["position"] == tokens - 1).all())
            token = np.array([self.videos[v][1]["token"][i] for v, i in zip(video, label)])
            for pair, x in rows["x"].items():
                here = f"{where}, pair {pair}"
                np.testing.assert_allclose(x[:, 0], rows["frame"], err_msg=here)  # its own two frames
                np.testing.assert_allclose(x[:, 1], rows["frame"] + pair, err_msg=here)
                np.testing.assert_allclose(x[:, 2], video, err_msg=here)
                np.testing.assert_allclose(x[:, 3], token, err_msg=here)
                np.testing.assert_allclose(x[:, 6], tokens - 1, err_msg=here)  # the last time-step
                # true times, counted from the first frame of the clip
                before = (tokens - 1) * stride * pair / 24.0
                np.testing.assert_allclose(x[:, 4], before, atol=1e-6, err_msg=here)
                np.testing.assert_allclose(x[:, 5], before + pair / 24.0, atol=1e-6, err_msg=here)
            # every clip fed: as many frames as asked, none after the token's second frame, the
            # token's own pair last, the tokens before it `stride` pairs apart
            self.assertEqual(fed.shape[1], 2 * tokens, where)
            np.testing.assert_array_equal(fed.max(axis=1), fed[:, -1])
            pairs = fed[:, -1] - fed[:, -2]
            self.assertEqual(set(pairs.tolist()), {1.0, 2.0, 4.0, 6.0})
            np.testing.assert_array_equal(fed[:, 1::2] - fed[:, 0::2], np.repeat(pairs[:, None], tokens, axis=1))
            np.testing.assert_array_equal(np.diff(fed[:, 0::2], axis=1), np.repeat(stride * pairs[:, None], tokens - 1, axis=1))
            self.assertGreaterEqual(fed.min(), 0.0)
            if stride == 2:  # an even frame rate: every frame one pair after the last
                np.testing.assert_array_equal(np.diff(fed, axis=1), np.repeat(pairs[:, None], 2 * tokens - 1, axis=1))
            np.testing.assert_array_equal(
                pointtrack.past_frames(40, 6, tokens, stride)[-2:], [40, 46]
            )
        np.testing.assert_array_equal(pointtrack.past_frames(40, 6), [4, 10, 16, 22, 28, 34, 40, 46])
        np.testing.assert_array_equal(pointtrack.past_frames(40, 2, 8, 1)[:6], [26, 28, 28, 30, 30, 32])

    def test_the_past_clip_is_run_only_when_asked_and_only_as_training_could_draw_it(self):
        self.assertIsNone(self.collected["past"])
        lengths = set()

        def student(clip, times):
            lengths.add(clip.shape[2])
            self.assertIsNone(times)
            return torch.zeros(len(clip), clip.shape[2] // 2 * GRID * GRID, 3)

        collected = self._collect(student, timed=False, layouts=("past", "alone"))
        self.assertEqual(lengths, {2, 8})
        self.assertIsNone(collected["clip"])
        self.assertGreater(len(collected["past"]["frame"]), 0)
        self.assertEqual(len(collected["alone"]["frame"]), sum(int(labels["moving"].sum()) for _, labels in self.videos))
        for past, message in (((1, 2), "at least one token before"), ((4, 3), "training drew"), ((4, 0), "training drew")):
            with self.assertRaisesRegex(ValueError, message):
                self._collect(layouts=("past",), past=past)
        for layouts in (("past", "pairs"), ()):
            with self.assertRaisesRegex(ValueError, "layouts are among"):
                self._collect(layouts=layouts)
        with self.assertRaisesRegex(ValueError, "reaches outside"):
            pointtrack._past(_telling_student, _telling_frames(0, 40), np.array([30]), 6, True, 4, GRID * GRID, 4, 2)

    def test_a_false_clock_changes_the_time_told_and_nothing_else(self):
        cells = pointtrack.told_cells()
        lengths = []

        def student(clip, times):
            lengths.append(clip.shape[2])
            return _telling_student(clip, times)

        collected = self._collect(student, layouts=("alone",), told=cells)
        self.assertIsNone(collected["clip"])
        self.assertEqual(set(lengths), {2})  # no clip of sixteen frames was fed
        alone = collected["alone"]
        self.assertEqual(set(alone["x"]), {0, 1, 2, 4, 6})
        for pair, x in alone["x"].items():  # under the true clock, and the first frame twice: as without false clocks
            np.testing.assert_array_equal(x, self.collected["alone"]["x"][pair])
        self.assertEqual({pair: tuple(several) for pair, several in alone["x_told"].items()}, cells)
        for pair, several in alone["x_told"].items():
            true = alone["x"][pair]
            for told, x in several.items():
                where = f"pair {pair} told {told}"
                self.assertEqual(x.shape, true.shape, where)
                np.testing.assert_array_equal(x[:, :4], true[:, :4], err_msg=where)  # frames, video, patch
                np.testing.assert_allclose(x[:, 4], 0.0, atol=1e-6, err_msg=where)
                np.testing.assert_allclose(x[:, 5], told / 24.0, atol=1e-6, err_msg=where)
        # the two things done to rows carry the false clocks along
        motion = pointtrack.without_appearance(alone)
        self.assertEqual({pair: tuple(several) for pair, several in motion["x_told"].items()}, cells)
        np.testing.assert_allclose(motion["x_told"][2][4][:, 1], 2.0)  # second frame minus first
        np.testing.assert_allclose(motion["x_told"][2][4][:, 5], 4 / 24.0 - 0.25, atol=1e-6)
        np.testing.assert_allclose(motion["x_told"][4][5][:, 3], 0.0)  # the patch is the same
        early = alone["frame"] < 10
        half = pointtrack.take(alone, early)
        self.assertEqual(len(half["x_told"][4][5]), int(early.sum()))
        np.testing.assert_array_equal(half["x_told"][4][5][:, 0], alone["frame"][early])

    def test_a_false_clock_needs_an_encoder_with_a_clock_and_tokens_fed_alone(self):
        cells = pointtrack.told_cells()
        with self.assertRaisesRegex(ValueError, "takes no times"):
            self._collect(timed=False, told=cells)
        with self.assertRaisesRegex(ValueError, "fed alone"):
            self._collect(layouts=("clip",), told=cells)
        with self.assertRaisesRegex(ValueError, "not that pair's own time"):
            self._collect(told={2: (2, 3)})
        with self.assertRaisesRegex(ValueError, "a pair of the test"):
            self._collect(told={3: (2,)})
        for bad in (0, 7, -1, 2.5):
            with self.assertRaisesRegex(ValueError, "whole number of frames in the range training drew"):
                self._collect(told={4: (bad,)})
        only_clips = self._collect(layouts=("clip",))
        self.assertIsNone(only_clips["alone"])
        np.testing.assert_array_equal(only_clips["clip"]["x"][4], self.collected["clip"]["x"][4])
        self.assertNotIn("x_told", self.collected["alone"])

    def test_the_false_clocks_are_times_training_drew(self):
        cells = pointtrack.told_cells()
        self.assertEqual(set(cells), set(pointtrack.PAIR_FRAMES))
        for pair, several in cells.items():
            self.assertEqual(several, tuple(t for t in (1, 2, 3, 4, 5, 6) if t != pair))
        # the first run told a part of them: the dials of R2 that give whole frames from 1 to 6
        first = pointtrack.first_cells()
        self.assertEqual(first, {1: (2,), 2: (1, 3, 4), 4: (2, 3, 6), 6: (3,)})
        for pair, several in first.items():
            self.assertTrue(set(several) <= set(cells[pair]))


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
        for pair in ("1", "6"):  # the direction readouts too, that of 6 frames and each pair's own
            self.assertGreater(report["direction_error_deg"][pair]["value"], 60.0)
            self.assertGreater(report["direction_error_own_deg"][pair]["value"], 60.0)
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

    def test_a_direction_coded_another_way_at_a_pair_is_found_by_that_pair_s_readout(self):
        """At the pair of 1 frame the direction is turned by a quarter turn in
        the feature.  The readout of 6 frames is then off by 90 degrees
        there; a readout fitted at 1 frame is not."""
        rows, fold = _rows("speed", noise=0.01)
        turned = rows["x"][1].copy()
        turned[:, 1], turned[:, 2] = -rows["x"][1][:, 2], rows["x"][1][:, 1]
        rows["x"][1] = turned
        report, _ = _analyse(rows, fold)
        self.assertAlmostEqual(report["direction_error_deg"]["1"]["value"], 90.0, delta=3.0)
        self.assertLess(report["direction_error_own_deg"]["1"]["value"], 3.0)
        for pair in ("2", "4", "6"):
            self.assertLess(report["direction_error_deg"][pair]["value"], 3.0)
            self.assertLess(report["direction_error_own_deg"][pair]["value"], 3.0)
        self.assertEqual(report["direction_error_own_deg"]["6"], report["direction_error_deg"]["6"])
        table = pointtrack.format_table({"alone": report})
        self.assertRegex(table, r"direction, each pair with its own readout, median error in degrees at 1: [0-2],")
        self.assertRegex(table, r"direction, readout fitted at 6 frames, median error in degrees at 1: (89|90|91),")

    def test_the_videos_can_be_dealt_into_folds_another_way(self):
        names = [f"v{v:02d}" for v in range(30)]
        by_name = pointtrack.fold_of(names)
        seen = set()
        for seed in range(6):
            dealt = pointtrack.fold_draw(names[::-1], seed=seed)
            self.assertEqual(dealt, pointtrack.fold_draw(names, seed=seed))  # whatever order the names come in
            self.assertEqual(set(dealt), set(names))
            self.assertEqual(sorted(np.bincount(list(dealt.values())).tolist()), [6] * 5)
            self.assertNotEqual(dealt, by_name)
            seen.add(tuple(dealt[name] for name in names))
        self.assertEqual(len(seen), 6)
        uneven = pointtrack.fold_draw(names[:13], seed=0)
        self.assertEqual(sorted(np.bincount(list(uneven.values())).tolist()), [2, 2, 3, 3, 3])

    def test_the_headline_numbers_of_a_report(self):
        rows, fold = _rows("speed", noise=0.3)
        plain, _ = _analyse(rows, fold)
        numbers = pointtrack.headline(plain)
        self.assertEqual(len(numbers), 8)
        self.assertEqual(numbers["pair share, fitted at 4"], plain["readout"]["4"]["share"]["value"])
        self.assertEqual(numbers["sensitivity, fitted at 1"], plain["readout"]["1"]["sensitivity"]["value"])
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        numbers = pointtrack.headline(report)
        # of the three wider steps, 1 to 2 is also a neighbouring step and is listed once
        self.assertEqual(len(numbers), 8 + 4 * (3 + 5 + 2 + 4 + 1))
        clock = report["clock"]["2"]
        self.assertEqual(numbers["clock share over all times, pair 2"], clock["all"]["share"]["value"])
        self.assertEqual(numbers["response 5 to 6, pair 2"], clock["steps"]["5-6"]["share"]["value"])
        self.assertEqual(numbers["response 4 to 6, pair 2"], clock["wide_steps"]["4-6"]["share"]["value"])
        self.assertEqual(numbers["frame share, pair 2"], clock["frames"]["share"]["value"])
        self.assertEqual(numbers["frame share at the readout's time, pair 2"], clock["frames_own_time"]["share"]["value"])
        self.assertEqual(numbers["frame share, mean of the two, pair 2"], clock["frames_mean"]["share"]["value"])
        self.assertEqual(numbers["frame share, first less second, pair 2"], clock["frames_difference"]["share"]["value"])
        self.assertEqual(numbers["5 frames between 4 and 6, pair 2"], clock["five_between_four_and_six"]["value"])
        self.assertEqual(numbers["clock share over 1, 2, 4, 6 frames, pair 2"], clock["pairs"]["share"]["value"])
        self.assertEqual(numbers["clock share over the times of the first run, pair 2"], clock["first"]["share"]["value"])
        # where the answer does not move from 4 to 6 frames told, the ratio is not a number to compare
        still, _ = _analyse(_with_clock(rows, 0.0), fold)
        self.assertFalse(still["clock"]["2"]["five_between_four_and_six"]["read"])
        self.assertTrue(np.isnan(pointtrack.headline(still)["5 frames between 4 and 6, pair 2"]))

    def test_the_ridge_strength_chosen_is_reported(self):
        report, _ = _analyse(*_rows("speed", noise=0.01))
        for fitted in pointtrack.PAIR_FRAMES:
            chosen = report["ridge_strength"][str(fitted)]
            self.assertEqual(len(chosen), 5)
            self.assertTrue(all(value in pointtrack.probes.RIDGE_GRID for value in chosen))


def _with_clock(rows, follows, cells=None, response=None):
    """The rows, with the features of the same tokens told a false clock.

    follows    how far the encoder follows its clock (1: fully, 0: not at all;
               [rows] for row by row; {pair: ...} for one value per pair
               shown): told t frames where p are shown, it reports a length
               divided by (t / p) ** follows.
    response   in place of that, F with F(t) the log2 length taken off when t
               frames are told: the feature changes by -(F(t) - F(p))."""
    rows = dict(rows)
    rows["x_told"] = {}
    for pair, several in (cells or pointtrack.told_cells()).items():
        rows["x_told"][pair] = {}
        for told in several:
            x = rows["x"][pair].copy()
            here = follows[pair] if isinstance(follows, dict) else follows
            x[:, 0] -= here * np.log2(told / pair) if response is None else response(told) - response(pair)
            rows["x_told"][pair][told] = x
    return rows


class FalseClock(unittest.TestCase):
    def test_what_the_clock_does_and_what_the_frames_do_are_told_apart(self):
        """Three encoders with the same answer to the pair test or to the
        clock test, and what the two shares say of each.

          rescales by its clock    shows the move of its frames, stretched to
                                   0.25 s by the time it is told
          speed without a clock    the same length at every pair, whatever it
                                   is told (as from blur)
          displacement             the move of its frames, whatever it is told
        """
        cases = {
            "rescales by its clock": ("speed", 1.0, 1.0, 1.0),
            "rescales by half": ("displacement", 0.5, 1.5, 0.5),
            "speed without a clock": ("speed", 0.0, 0.0, 0.0),
            "displacement": ("displacement", 0.0, 1.0, 0.0),
        }
        for name, (code, follows, frame_share, clock_share) in cases.items():
            rows, fold = _rows(code, noise=0.01)
            report, _ = _analyse(_with_clock(rows, follows), fold)
            self.assertEqual(set(report["clock"]), {"1", "2", "4", "6"})
            for pair, several in pointtrack.told_cells().items():
                entry = report["clock"][str(pair)]
                where = f"{name}, pair {pair}"
                self.assertEqual(entry["told"], [1, 2, 3, 4, 5, 6])
                for key in ("all", "pairs", "first"):
                    self.assertAlmostEqual(entry[key]["slope"]["value"], clock_share, delta=0.03, msg=f"{where} {key}")
                    self.assertAlmostEqual(entry[key]["share"]["value"], clock_share, delta=0.03, msg=f"{where} {key}")
                    self.assertTrue(entry[key]["readable"])
                self.assertEqual(list(entry["steps"]), ["1-2", "2-3", "3-4", "4-5", "5-6"])
                for step, found in entry["steps"].items():
                    self.assertAlmostEqual(found["share"]["value"], clock_share, delta=0.03, msg=f"{where} {step}")
                self.assertAlmostEqual(entry["frames"]["share"]["value"], frame_share, delta=0.03, msg=where)
                # what the clock does is the same for every pair shown, so the second way agrees
                self.assertAlmostEqual(entry["frames_own_time"]["share"]["value"], frame_share, delta=0.03, msg=where)
                self.assertAlmostEqual(entry["frames_mean"]["share"]["value"], frame_share, delta=0.03, msg=where)
                self.assertAlmostEqual(entry["frames_difference"]["share"]["value"], 0.0, delta=0.03, msg=where)
                between = entry["five_between_four_and_six"]
                self.assertAlmostEqual(between["even"], 0.5503, places=3)
                if clock_share:
                    self.assertAlmostEqual(between["value"], between["even"], delta=0.02, msg=where)
                    self.assertAlmostEqual(between["low"], between["even"], delta=0.02)
                    self.assertAlmostEqual(between["high"], between["even"], delta=0.02)
                    self.assertLessEqual(between["low"], between["high"])
                self.assertEqual(list(entry["wide_steps"]), ["1-2", "2-4", "4-6"])
                for step, found in entry["wide_steps"].items():
                    self.assertAlmostEqual(found["share"]["value"], clock_share, delta=0.03, msg=f"{where} {step}")
                self.assertEqual(entry["move"][str(pair)], 0.0)
                for told in several:  # told a longer time, the same frames are a shorter move in 0.25 s
                    moved = entry["move"][str(told)]
                    self.assertAlmostEqual(moved, -follows * np.log2(told / pair), delta=0.03, msg=f"{where} told {told}")
                if follows == 1.0:
                    self.assertGreater(entry["all"]["share"]["low"], 0.9)
                    self.assertLess(entry["all"]["share"]["high"], 1.1)
            # the pair test is not touched by the false clocks
            plain, _ = _analyse(rows, fold)
            self.assertNotIn("clock", plain)
            self.assertEqual(plain["readout"], report["readout"])
            self.assertEqual(plain["error"], report["error"])

    def test_the_pair_slope_is_the_frame_slope_minus_the_clock_slope(self):
        """Exactly, whatever the code: the pair test changes the frames and
        the clock together."""
        rows, fold = _rows("displacement", noise=0.5, seed=3)
        report, _ = _analyse(_with_clock(rows, 0.0, response=lambda t: -0.2 * t - (t == 6)), fold)
        for pair in pointtrack.PAIR_FRAMES:
            entry = report["clock"][str(pair)]
            rebuilt = entry["frames"]["slope"]["value"] - entry["pairs"]["slope"]["value"]
            self.assertAlmostEqual(rebuilt, report["readout"][str(pair)]["slope"]["value"], places=9)
            self.assertGreater(abs(entry["pairs"]["slope"]["value"]), 0.1)

    def test_a_clock_that_only_some_frames_follow_parts_the_two_frame_shares(self):
        """Pairs of 1 and 2 frames follow their clock, pairs of 4 and 6 do
        not.  For the readout of 6 frames, whose own pair ignores the clock:
        told the time of the pair shown, its own frames answer as ever and
        the others answer a speed, so nothing moves with the frames; told 6
        frames, the short pairs report their move stretched by 6 over the
        pair where it should be by 1, and the frames do move the answer."""
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(_with_clock(rows, {1: 1.0, 2: 1.0, 4: 0.0, 6: 0.0}), fold)
        entry = report["clock"]["6"]
        self.assertAlmostEqual(entry["frames"]["share"]["value"], 0.0, delta=0.03)
        shift = np.log2(np.array([1, 2, 4, 6]) / 6.0)
        moved = np.array([np.log2(1 / 6.0), np.log2(2 / 6.0), 0.0, 0.0])
        centred = shift - shift.mean()
        expected = float((centred * moved).sum() / (centred**2).sum())
        self.assertGreater(expected, 0.8)
        self.assertAlmostEqual(entry["frames_own_time"]["share"]["value"], expected, delta=0.03)
        self.assertAlmostEqual(entry["frames_mean"]["share"]["value"], expected / 2, delta=0.03)
        self.assertAlmostEqual(entry["frames_difference"]["share"]["value"], -expected, delta=0.03)
        self.assertLess(entry["frames_difference"]["share"]["high"], -0.5)  # an interaction the interval sees
        # the mean of the two ways is exact arithmetic on their slopes
        self.assertAlmostEqual(
            entry["frames_mean"]["slope"]["value"],
            (entry["frames"]["slope"]["value"] + entry["frames_own_time"]["slope"]["value"]) / 2,
            places=9,
        )
        # and for the readout of 1 frame, whose own pair follows: the first way sees the clock's doing
        self.assertAlmostEqual(report["clock"]["1"]["all"]["share"]["value"], 1.0, delta=0.03)
        self.assertAlmostEqual(report["clock"]["6"]["all"]["share"]["value"], 0.0, delta=0.03)

    def test_a_clock_followed_unevenly_shows_in_the_steps(self):
        """Exact up to 5 frames told, and one octave too far at 6."""
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(_with_clock(rows, 1.0, response=lambda t: np.log2(t) + (t == 6)), fold)
        jump = 1.0 + 1.0 / np.log2(6 / 5)
        for pair in pointtrack.PAIR_FRAMES:
            steps = report["clock"][str(pair)]["steps"]
            for step in ("1-2", "2-3", "3-4", "4-5"):
                self.assertAlmostEqual(steps[step]["share"]["value"], 1.0, delta=0.03, msg=f"{pair} {step}")
            self.assertAlmostEqual(steps["5-6"]["share"]["value"], jump, delta=0.1)
            # told 5 frames the answer is where an even response puts it between 4 and 6 less the jump
            between = report["clock"][str(pair)]["five_between_four_and_six"]
            self.assertAlmostEqual(between["value"], np.log2(5 / 4) / (np.log2(6 / 4) + 1.0), delta=0.02)
            self.assertLess(between["high"], 0.3)
            wide = report["clock"][str(pair)]["wide_steps"]
            self.assertAlmostEqual(wide["1-2"]["share"]["value"], 1.0, delta=0.03)
            self.assertAlmostEqual(wide["2-4"]["share"]["value"], 1.0, delta=0.03)
            self.assertAlmostEqual(wide["4-6"]["share"]["value"], 1.0 + 1.0 / np.log2(1.5), delta=0.08)
            self.assertGreater(steps["5-6"]["share"]["low"], jump - 0.3)
            self.assertLess(steps["5-6"]["share"]["high"], jump + 0.3)
        # the times of the first run see it at the pairs of 4 and 6 frames only
        self.assertAlmostEqual(report["clock"]["2"]["first"]["share"]["value"], 1.0, delta=0.03)
        self.assertAlmostEqual(report["clock"]["6"]["first"]["share"]["value"], 2.0, delta=0.05)
        self.assertGreater(report["clock"]["4"]["first"]["share"]["value"], 1.3)
        self.assertAlmostEqual(report["clock"]["6"]["move"]["3"], 2.0, delta=0.05)
        self.assertAlmostEqual(report["clock"]["4"]["move"]["6"], -np.log2(1.5) - 1.0, delta=0.05)

    def test_the_times_of_the_first_run_alone_give_its_clock_share(self):
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(_with_clock(rows, 1.0, cells=pointtrack.first_cells()), fold)
        for pair, several in pointtrack.first_cells().items():
            entry = report["clock"][str(pair)]
            self.assertEqual(entry["told"], sorted(several + (pair,)))
            self.assertAlmostEqual(entry["first"]["share"]["value"], 1.0, delta=0.03)
            self.assertEqual(entry["first"], entry["all"])
            self.assertNotIn("frames", entry)  # the other pairs' times were not all told
            self.assertNotIn("pairs", entry)
            self.assertNotIn("wide_steps", entry)
            self.assertNotIn("frames_own_time", entry)
            self.assertNotIn("frames_mean", entry)
            self.assertNotIn("five_between_four_and_six", entry)
        self.assertIn("false clock, pair of 4 frames", pointtrack.format_table({"alone": report}))
        # a part of the first run's times is not the first run: no such share is given
        report, _ = _analyse(_with_clock(rows, 1.0, cells={4: (1, 2, 5)}), fold)
        self.assertEqual(list(report["clock"]), ["4"])
        self.assertEqual(report["clock"]["4"]["told"], [1, 2, 4, 5])
        self.assertNotIn("first", report["clock"]["4"])
        self.assertAlmostEqual(report["clock"]["4"]["all"]["share"]["value"], 1.0, delta=0.03)

    def test_the_table_prints_each_number_under_its_own_name(self):
        """With a clock followed unevenly and by half, no two of the numbers
        of a pair are alike, so one printed in another's place shows."""
        rows, fold = _rows("displacement", noise=0.3, seed=5)
        report, _ = _analyse(_with_clock(rows, 0.0, response=lambda t: 0.5 * np.log2(t) + 0.7 * (t == 6)), fold)
        table = pointtrack.format_table({"alone": report})

        def cell(found, key="share"):
            return f"{found[key]['value']:+.2f} [{found[key]['low']:+.2f}, {found[key]['high']:+.2f}]"

        for pair in ("2", "4"):
            entry = report["clock"][pair]
            section = table.split(f"false clock, pair of {pair} frames")[1].split("false clock")[0]
            named = [entry[key] for key in ("all", "pairs", "first", "frames", "frames_own_time", "frames_mean")]
            self.assertEqual(len({cell(found) for found in named}), len(named) - 2)  # the three frame shares agree
            self.assertNotEqual(cell(entry["frames"], "slope"), cell(entry["pairs"], "slope"))
            self.assertIn(
                f"over all times {cell(entry['all'])}; 1, 2, 4, 6 frames {cell(entry['pairs'])}; "
                f"the times of the first run {cell(entry['first'])}",
                section,
            )
            self.assertIn(
                f"displacement code 1): {cell(entry['frames'])}; frame slope {cell(entry['frames'], 'slope')} "
                f"minus clock slope {cell(entry['pairs'], 'slope')} is the slope of the pair test",
                section,
            )
            self.assertIn(
                f"depend on the frames): {cell(entry['frames_own_time'])}; mean of the two {cell(entry['frames_mean'])}; "
                f"first less second {cell(entry['frames_difference'])}",
                section,
            )
            for step, found in {**entry["steps"], **entry["wide_steps"]}.items():
                self.assertIn(f"{step.replace('-', ' to ')}: {cell(found)}", section)
            between = entry["five_between_four_and_six"]
            self.assertTrue(between["read"])
            self.assertIn(f"and 6 (1): {cell({'share': between})}", section)
            self.assertIn(f"the move from 4 to 6: {cell({'share': between['move_4_to_6']})}", section)

    def test_the_ratio_and_its_interval(self):
        """The sum of the numerator over the sum of the denominator, over the
        rows picked, and its interval from resampling whole videos."""
        rng = np.random.default_rng(0)
        video = np.repeat(np.arange(12), rng.integers(3, 40, 12))
        denominator = rng.normal(1.0, 0.3, len(video)) * (1 + video % 3)  # videos weigh differently
        numerator = 0.4 * denominator + rng.normal(0, 0.5, len(video)) + 0.1 * (video % 3)
        rows = video != 5
        found = pointtrack._ratio(numerator, denominator, video, rows, n_boot=400, seed=7)
        self.assertAlmostEqual(found["value"], numerator[rows].sum() / denominator[rows].sum(), places=12)
        self.assertEqual(found["groups"], 11)
        groups = np.unique(video[rows])
        picks = np.random.default_rng(7).integers(0, len(groups), size=(400, len(groups)))
        draws = []
        for pick in picks:
            chosen = groups[pick]
            top = sum(numerator[video == g].sum() for g in chosen)
            bottom = sum(denominator[video == g].sum() for g in chosen)
            draws.append(top / bottom)
        low, high = np.percentile(draws, [2.5, 97.5])
        self.assertAlmostEqual(found["low"], low, places=10)
        self.assertAlmostEqual(found["high"], high, places=10)
        self.assertGreater(high - low, 0.05)
        per_video = np.mean([numerator[video == g].sum() / denominator[video == g].sum() for g in groups])
        self.assertGreater(abs(per_video - found["value"]), 0.005)  # not the mean of the videos' ratios
        self.assertEqual(pointtrack._ratio(numerator, denominator, video, np.zeros(len(video), dtype=bool), 10, 0)["groups"], 0)

    def test_a_ratio_of_two_noises_is_not_read(self):
        """An encoder that ignores its clock but for a trace of noise: the
        answer does not move from 4 to 6 frames told, and where the answer
        told 5 frames lies between them means nothing."""
        rows, fold = _rows("displacement", noise=0.2)
        rng = np.random.default_rng(1)
        noisy = _with_clock(rows, 0.0)
        for pair, several in noisy["x_told"].items():
            for told in several:
                several[told] = several[told] + rng.normal(0, 1e-3, several[told].shape).astype(np.float32)
        report, _ = _analyse(noisy, fold)
        for pair in pointtrack.PAIR_FRAMES:
            found = report["clock"][str(pair)]["five_between_four_and_six"]
            self.assertFalse(found["read"], pair)
            self.assertLess(found["move_4_to_6"]["low"], 0.0)
            self.assertGreater(found["move_4_to_6"]["high"], 0.0)
        table = pointtrack.format_table({"alone": report})
        self.assertEqual(table.count("not read: the answer may not move from 4 to 6 frames"), 4)
        for pair in pointtrack.PAIR_FRAMES:  # and it is no number to compare across partitions
            self.assertTrue(np.isfinite(report["clock"][str(pair)]["five_between_four_and_six"]["value"]))
            self.assertTrue(np.isnan(pointtrack.headline(report)[f"5 frames between 4 and 6, pair {pair}"]))
        # a follower is read
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertTrue(report["clock"]["4"]["five_between_four_and_six"]["read"])
        self.assertAlmostEqual(report["clock"]["4"]["five_between_four_and_six"]["move_4_to_6"]["value"], -0.585, delta=0.15)

    def test_rows_no_readout_was_scored_on_stay_out_of_the_clock_numbers(self):
        """The rows of a video outside the five folds are fitted on and never
        scored.  Their answers are not numbers, and no mean may take them."""
        rows, fold = _rows("speed", noise=0.2)
        outside = rows["video"] == 3
        fold = np.where(outside, 9, fold)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertEqual(report["rows"], int((~outside).sum()))
        for pair, several in pointtrack.told_cells().items():
            entry = report["clock"][str(pair)]
            for told in several:
                self.assertAlmostEqual(entry["move"][str(told)], -np.log2(told / pair), delta=0.35)
            for key in ("all", "pairs", "first", "frames", "frames_own_time"):
                self.assertAlmostEqual(entry[key]["share"]["value"], 1.0, delta=0.1, msg=f"{pair} {key}")
            self.assertAlmostEqual(entry["five_between_four_and_six"]["value"], 0.55, delta=0.05)
            self.assertEqual(entry["five_between_four_and_six"]["groups"], 19)

    def test_the_order_and_the_kind_of_the_keys_do_not_matter(self):
        rows, fold = _rows("displacement", noise=0.3)
        ordered = _with_clock(rows, 0.0, response=lambda t: 0.8 * np.log2(t) + 0.5 * (t == 6))
        mixed = dict(ordered)
        mixed["x_told"] = {
            np.int64(pair): {float(told): ordered["x_told"][pair][told] for told in reversed(list(ordered["x_told"][pair]))}
            for pair in (4, 1, 6, 2)
        }
        first, second = {}, {}
        report, _ = _analyse(ordered, fold, keep=first)
        again, _ = _analyse(mixed, fold, keep=second)
        self.assertEqual(json.dumps(report["clock"], sort_keys=True), json.dumps(again["clock"], sort_keys=True))
        self.assertEqual(list(again["clock"]), ["1", "2", "4", "6"])
        self.assertEqual(again["clock"]["4"]["told"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(pointtrack.headline(report), pointtrack.headline(again))
        np.testing.assert_array_equal(first["told"], second["told"])
        np.testing.assert_array_equal(first["other"], second["other"])

    def test_the_answers_under_the_false_clocks_can_be_kept(self):
        rows, fold = _rows("speed", noise=0.01)
        kept = {}
        report, prediction = _analyse(_with_clock(rows, 1.0), fold, keep=kept)
        self.assertEqual(kept["told"].shape, (len(fold), 4, 6))
        self.assertEqual(kept["other"].shape, (len(fold), 4, 4))
        for q, pair in enumerate(pointtrack.PAIR_FRAMES):
            # told its own time a pair is under its true clock; so are the frames of the fitted pair
            np.testing.assert_allclose(kept["told"][:, q, pair - 1], prediction[:, q, q], atol=1e-6)
            np.testing.assert_allclose(kept["other"][:, q, q], prediction[:, q, q], atol=1e-6)
            for told in range(1, 7):
                moved = float(np.mean(kept["told"][:, q, told - 1] - prediction[:, q, q]))
                self.assertAlmostEqual(moved, report["clock"][str(pair)]["move"][str(told)], places=5)
                self.assertAlmostEqual(moved, -np.log2(told / pair), delta=0.03)
            for p, shown in enumerate(pointtrack.PAIR_FRAMES):  # the frames of pair p told q frames: a follower
                moved = float(np.mean(kept["other"][:, q, p] - prediction[:, q, q]))
                self.assertAlmostEqual(moved, np.log2(shown / pair), delta=0.03, msg=f"{pair} {shown}")
        plain = {}
        _analyse(rows, fold, keep=plain)
        self.assertEqual(plain, {})

    def test_a_noisy_code_keeps_its_clock_share(self):
        rows, fold = _rows("speed", noise=0.6)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        for pair in pointtrack.PAIR_FRAMES:
            entry = report["clock"][str(pair)]
            self.assertLess(entry["all"]["slope"]["value"], 0.9)  # the readout answers nearer the mean
            self.assertAlmostEqual(entry["all"]["share"]["value"], 1.0, delta=0.1)
            self.assertAlmostEqual(entry["frames"]["share"]["value"], 1.0, delta=0.1)
            self.assertAlmostEqual(entry["steps"]["4-5"]["share"]["value"], 1.0, delta=0.1)

    def test_half_the_rows_following_give_half(self):
        rows, fold = _rows("speed", noise=0.01)
        follows = (np.arange(len(fold)) % 2).astype(np.float64)
        report, _ = _analyse(_with_clock(rows, follows), fold)
        self.assertAlmostEqual(report["clock"]["2"]["all"]["share"]["value"], 0.5, delta=0.05)

    def test_the_sensitivity_is_that_of_the_answer_under_the_true_clock(self):
        """If only the long moves follow the clock, an answer under a false
        clock follows the label more or less than the readout does.  The
        shares are over what the readout follows when nothing is falsified."""
        rows, fold = _rows("speed", noise=0.3)
        length = np.hypot(rows["dx"], rows["dy"])
        report, _ = _analyse(_with_clock(rows, (length > np.median(length)).astype(np.float64)), fold)
        for pair in pointtrack.PAIR_FRAMES:
            entry, pairs = report["clock"][str(pair)], report["readout"][str(pair)]
            parts = ("all", "pairs", "first", "frames", "frames_own_time", "frames_mean", "frames_difference")
            for found in (*(entry[key] for key in parts), entry["steps"]["2-3"], entry["wide_steps"]["2-4"]):
                self.assertAlmostEqual(found["sensitivity"]["value"], pairs["sensitivity"]["value"], places=9)
            self.assertAlmostEqual(entry["all"]["share"]["value"], 0.5, delta=0.1)

    def test_a_feature_that_knows_nothing_is_not_read(self):
        rows, fold = _rows("noise", noise=1.0)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertFalse(report["clock"]["4"]["all"]["readable"])
        table = pointtrack.format_table({"alone": report}).split("false clock, pair of 4 frames")[1]
        # steps, wider steps, clock shares, the two frame shares
        self.assertEqual(table.split("false clock")[0].count("not read"), 5 + 3 + 3 + 1 + 3)

    def test_the_same_feature_under_a_false_clock_gives_the_same_answer(self):
        """Row by row, and so with the readout of the row's own fold: a
        feature that only names the row is answered differently by every
        fold's readout."""
        rows, fold = _rows("speed", n_videos=10, per_video=12)
        code = np.eye(len(fold), dtype=np.float32)
        rows["x"] = {pair: code for pair in rows["x"]}
        rows["x_told"] = {pair: {told: code for told in several} for pair, several in pointtrack.told_cells().items()}
        report, _ = _analyse(rows, fold)
        for pair, several in pointtrack.told_cells().items():
            entry = report["clock"][str(pair)]
            for found in (entry["all"], entry["frames"], entry["frames_own_time"], entry["steps"]["5-6"]):
                self.assertAlmostEqual(found["slope"]["value"], 0.0, places=9)
                self.assertAlmostEqual(found["slope"]["low"], 0.0, places=9)
                self.assertAlmostEqual(found["slope"]["high"], 0.0, places=9)
            for told in several:
                self.assertAlmostEqual(entry["move"][str(told)], 0.0, places=9)

    def test_too_few_folds_score_nothing(self):
        rows, fold = _rows("speed", n_videos=2)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        self.assertEqual(report["clock"]["2"]["all"]["slope"]["groups"], 0)
        self.assertFalse(report["clock"]["2"]["all"]["readable"])
        self.assertEqual(report["clock"]["2"]["five_between_four_and_six"]["groups"], 0)
        self.assertIn("false clock", pointtrack.format_table({"alone": report}))

    def test_the_table_says_how_far_the_answer_moved(self):
        rows, fold = _rows("speed", noise=0.01)
        report, _ = _analyse(_with_clock(rows, 1.0), fold)
        table = pointtrack.format_table({"alone": report})
        at = table.split("\n").index(
            [text for text in table.split("\n") if "false clock, pair of 2 frames and its own readout" in text][0]
        )
        head, moves, steps, wide, shares, frames, own_time, between = table.split("\n")[at : at + 8]
        self.assertRegex(own_time, r"; mean of the two \+1\.0\d \[.*; first less second [+-]0\.00 \[")
        self.assertRegex(
            between,
            r"told 5 frames, between those told 4 \(0\) and 6 \(1\): \+0\.5[45] \[.*\(even .*: 0\.55; "
            r"the move from 4 to 6: -0\.5[89] \[",
        )
        self.assertRegex(wide, r"wider steps, frames told 1 to 2: \+1\.0\d \[.*, 2 to 4: \+1\.0\d \[.*, 4 to 6: \+1\.0\d \[")
        self.assertRegex(own_time, r"every input told this pair's time .*: \+1\.0\d \[")
        self.assertRegex(head, r"\(sensitivity \+1\.0\d \[")
        self.assertRegex(
            moves, r"frames told 1: \+1\.0\d, 3: -0\.5[89], 4: -1\.0\d, 5: -1\.3[0-4], 6: -1\.5[89]$"
        )
        self.assertRegex(steps, r"frames told 1 to 2: \+1\.0\d \[.*, 5 to 6: \+1\.0\d \[")
        self.assertRegex(shares, r"over all times \+1\.0\d \[.*; 1, 2, 4, 6 frames \+1\.0\d \[.*; the times of the first run \+1")
        self.assertRegex(frames, r"frame share .*: \+1\.0\d \[.*; frame slope \+1\.0\d \[.* minus clock slope \+1\.0\d")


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


def _saved(rows, fold, layout="alone"):
    """What the command saves of a false-clock run, as `by_motion` reads it,
    and the report of the run."""
    kept = {}
    report, prediction = pointtrack.analyse(rows, fold, n_boot=50, keep=kept)
    arrays = {f"{layout}_{key}": rows[key] for key in ("video", "dx", "dy")}
    arrays[f"{layout}_fold"] = fold.astype(np.int8)
    arrays[f"{layout}_prediction"] = prediction
    for key, value in kept.items():
        arrays[f"{layout}_{key}"] = value
    return arrays, report


def _thirds(rows):
    """0, 1, 2 for the slowest, middle and fastest third of the rows by label."""
    label = np.log2(np.hypot(rows["dx"], rows["dy"]))
    return np.searchsorted(np.quantile(label, [1 / 3, 2 / 3]), label, side="right")


class ByMotion(unittest.TestCase):
    """The response to a false clock, split by how far the point moves."""

    def _report(self, follows, noise=0.0, **kw):
        rows, fold = _rows("displacement", noise=noise)
        if callable(follows):
            follows = follows(rows)
        arrays, report = _saved(_with_clock(rows, follows), fold)
        return pointtrack.by_motion(arrays, n_boot=200, **kw), report, rows, arrays

    def test_a_clock_followed_alike_by_every_row_gives_every_part_the_same(self):
        for noise in (0.0, 0.6):
            found, report, _, _ = self._report(1.0, noise=noise)
            self.assertEqual(set(found["pairs"]), {"1", "2", "4", "6"})
            for fitted, entry in found["pairs"].items():
                sensitivity = entry["sensitivity"]["value"]
                self.assertAlmostEqual(sensitivity, report["readout"][fitted]["sensitivity"]["value"], places=4)
                if noise:
                    self.assertLess(sensitivity, 0.9)  # a noisy readout: the slope is its sensitivity, not 1
                self.assertEqual(len(entry["parts"]), 3)
                for part in entry["parts"]:
                    for name in ("all", "1-2", "2-4", "4-6"):
                        found_here = part["response"][name]
                        # with noise the parts differ a little by the folds alone (see `by_motion`)
                        self.assertAlmostEqual(found_here["value"], 1.0, delta=0.08 if noise else 0.01, msg=f"{noise} {fitted} {name}")
                        self.assertLessEqual(found_here["low"], found_here["value"])
                        self.assertGreaterEqual(found_here["high"], found_here["value"])
                    self.assertAlmostEqual(part["all"]["slope"]["value"], sensitivity, delta=(0.08 if noise else 0.01) * sensitivity)
                for name, value in entry["fast_less_slow"].items():
                    # each fold has a readout of its own and the fast rows are not spread evenly over
                    # the folds: taken inside each fold, nothing is left
                    self.assertAlmostEqual(value["value"], 0.0, delta=1e-4, msg=f"{noise} {name}")
                    self.assertAlmostEqual(value["low"], 0.0, delta=1e-4)
                    self.assertAlmostEqual(value["high"], 0.0, delta=1e-4)
                    self.assertEqual(value["groups"], 20)
            if noise:  # and the raw clock slopes of slow and fast rows do differ, by the folds alone
                raw = [abs(e["parts"][2]["all"]["slope"]["value"] - e["parts"][0]["all"]["slope"]["value"]) for e in found["pairs"].values()]
                normal = [abs(e["fast_less_slow"]["all"]["value"]) for e in found["pairs"].values()]
                self.assertGreater(max(raw), 0.015)
                self.assertLess(max(normal), max(raw))

    def test_a_clock_followed_more_by_fast_points_shows_in_the_parts_of_every_pair(self):
        found, _, rows, _ = self._report(lambda rows: np.array([0.5, 1.0, 1.5])[_thirds(rows)])
        for fitted, entry in found["pairs"].items():
            for part, wanted in zip(entry["parts"], (0.5, 1.0, 1.5)):
                for name in ("all", "1-2", "2-4", "4-6"):
                    self.assertAlmostEqual(part["response"][name]["value"], wanted, delta=0.03, msg=f"{fitted} {name}")
                    whole = part["all"] if name == "all" else part["steps"][name]
                    self.assertAlmostEqual(whole["slope"]["value"], wanted, delta=0.03)
            for name, value in entry["fast_less_slow"].items():
                self.assertAlmostEqual(value["value"], 1.0, delta=0.03, msg=name)
                self.assertGreater(value["low"], 0.9)
                self.assertLess(value["high"], 1.1)

    def test_a_response_that_differs_between_pairs_only_leaves_the_parts_alike(self):
        follows = {1: 0.5, 2: 1.0, 4: 1.25, 6: 2.0}
        found, report, _, _ = self._report(follows)
        for fitted, entry in found["pairs"].items():
            for part in entry["parts"]:
                self.assertAlmostEqual(part["response"]["all"]["value"], follows[int(fitted)], delta=0.03)
            self.assertAlmostEqual(entry["fast_less_slow"]["all"]["value"], 0.0, places=4)
            # read off the saved rows, the whole of a pair is what the run itself reported
            for name in ("slope", "sensitivity", "share"):
                self.assertAlmostEqual(
                    entry["whole"]["all"][name]["value"], report["clock"][fitted]["all"][name]["value"], places=4
                )
                for step in ("1-2", "2-4", "4-6"):
                    self.assertAlmostEqual(
                        entry["whole"][step][name]["value"], report["clock"][fitted]["wide_steps"][step][name]["value"], places=4
                    )

    def test_a_step_followed_too_far_by_fast_points_only_shows_in_that_step(self):
        """Fast points: twice the response from 4 to 6 frames told, exact below."""
        rows, fold = _rows("displacement")
        fast = _thirds(rows) == 2
        exact = np.log2
        doubled = lambda t: np.log2(t) + max(0.0, np.log2(t / 4.0))  # noqa: E731
        rows = dict(rows)
        rows["x_told"] = {}
        for pair, several in pointtrack.told_cells().items():
            rows["x_told"][pair] = {}
            for told in several:
                x = rows["x"][pair].copy()
                x[:, 0] -= np.where(fast, doubled(told) - doubled(pair), exact(told) - exact(pair))
                rows["x_told"][pair][told] = x
        arrays, _ = _saved(rows, fold)
        found = pointtrack.by_motion(arrays, n_boot=100)
        for fitted, entry in found["pairs"].items():
            for b, part in enumerate(entry["parts"]):
                self.assertAlmostEqual(part["response"]["1-2"]["value"], 1.0, delta=0.03)
                self.assertAlmostEqual(part["response"]["2-4"]["value"], 1.0, delta=0.03)
                self.assertAlmostEqual(part["response"]["4-6"]["value"], 2.0 if b == 2 else 1.0, delta=0.05, msg=f"{fitted} {b}")
            self.assertAlmostEqual(entry["fast_less_slow"]["4-6"]["value"], 1.0, delta=0.05)
            self.assertAlmostEqual(entry["fast_less_slow"]["1-2"]["value"], 0.0, places=4)
            self.assertAlmostEqual(entry["fast_less_slow"]["2-4"]["value"], 0.0, places=4)
            self.assertGreater(entry["fast_less_slow"]["all"]["value"], 0.05)

    def test_the_parts_are_equal_shares_of_the_scored_rows_by_the_label(self):
        found, _, rows, arrays = self._report(1.0)
        length = np.hypot(rows["dx"], rows["dy"])
        for bins in (3, 2, 5):
            found = pointtrack.by_motion(arrays, bins=bins, n_boot=20)
            self.assertEqual(found["bins"], bins)
            for fitted, entry in found["pairs"].items():
                self.assertEqual(entry["rows"], len(length))
                self.assertEqual(sum(part["rows"] for part in entry["parts"]), len(length))
                self.assertLessEqual(max(p["rows"] for p in entry["parts"]) - min(p["rows"] for p in entry["parts"]), 1)
                np.testing.assert_allclose(entry["edges_px"], np.quantile(length, np.linspace(0, 1, bins + 1)[1:-1]), rtol=1e-4)
                medians = [part["median_move_px"] for part in entry["parts"]]
                self.assertEqual(medians, sorted(medians))  # slowest first
                self.assertLess(medians[0], entry["edges_px"][0])
                self.assertGreater(medians[-1], entry["edges_px"][-1])
                for part in entry["parts"]:
                    self.assertAlmostEqual(part["median_shown_px"], part["median_move_px"] * int(fitted) / 6.0)
                    self.assertGreater(part["videos"], 5)
        # rows a readout was not scored on, or not under every clock, are in no part
        broken = {key: value.copy() for key, value in arrays.items()}
        broken["alone_prediction"][:100] = np.nan
        broken["alone_told"][100:150, :, 4] = np.nan
        broken["alone_told"][150:160, 0, 2] = np.nan  # the readout of 1 frame only
        found = pointtrack.by_motion(broken, n_boot=20)
        self.assertEqual(found["pairs"]["6"]["rows"], len(length) - 150)
        self.assertEqual(found["pairs"]["1"]["rows"], len(length) - 160)
        self.assertEqual(sum(part["rows"] for part in found["pairs"]["1"]["parts"]), len(length) - 160)
        for entry in found["pairs"].values():  # and in no difference: a row without an answer has no slope
            for value in entry["fast_less_slow"].values():
                self.assertAlmostEqual(value["value"], 0.0, delta=1e-4)
        np.testing.assert_allclose(
            found["pairs"]["6"]["edges_px"], np.quantile(length[150:], [1 / 3, 2 / 3]), rtol=1e-4
        )

    def test_the_first_frame_subtracted_rows_are_read_under_their_own_name(self):
        rows, fold = _rows("displacement")
        arrays, _ = _saved(_with_clock(rows, 1.0), fold, layout=pointtrack.MOTION)
        self.assertEqual(pointtrack.by_motion(arrays, pointtrack.MOTION, n_boot=20)["layout"], pointtrack.MOTION)
        with self.assertRaisesRegex(ValueError, "not the rows of a false-clock run"):
            pointtrack.by_motion(arrays, n_boot=20)  # no rows named "alone" in it

    def test_rows_of_another_shape_are_refused(self):
        _, _, _, arrays = self._report(1.0)
        with self.assertRaisesRegex(ValueError, "at least two parts"):
            pointtrack.by_motion(arrays, bins=1)
        without = {key: value for key, value in arrays.items() if key != "alone_told"}
        with self.assertRaisesRegex(ValueError, "alone_told"):
            pointtrack.by_motion(without)
        for key, cut in (("alone_told", np.s_[:, :, :5]), ("alone_prediction", np.s_[:, :3]), ("alone_told", np.s_[:-1])):
            with self.assertRaisesRegex(ValueError, "expected 4 fitted pairs"):
                pointtrack.by_motion({**arrays, key: arrays[key][cut]})
        nothing = {**arrays, "alone_prediction": np.full_like(arrays["alone_prediction"], np.nan)}
        with self.assertRaisesRegex(ValueError, "no row was scored"):
            pointtrack.by_motion(nothing)

    def test_the_difference_of_two_means_is_taken_inside_each_fold(self):
        rng = np.random.default_rng(3)
        video = np.repeat(np.arange(12), 40)
        fold = video % 3
        values = rng.normal(size=len(video)) + 0.5 * rng.normal(size=12)[video]
        first = (np.arange(len(video)) % 3 == 0) & (video != 11)  # one video has no row of the first set
        second = np.arange(len(video)) % 3 == 1
        found = pointtrack._difference(values, first, second, video, fold, 400, 7)
        inside = [values[first & (fold == k)].mean() - values[second & (fold == k)].mean() for k in range(3)]
        held = [(first & (fold == k)).sum() + (second & (fold == k)).sum() for k in range(3)]
        self.assertAlmostEqual(found["value"], np.average(inside, weights=held), places=12)
        self.assertEqual(found["groups"], 12)
        # the same resamples, rebuilt from the rows: the videos of each fold among themselves
        generator = np.random.default_rng(7)
        draws = np.zeros(400)
        for k in range(3):
            names = np.unique(video[(first | second) & (fold == k)])
            for d, pick in enumerate(generator.integers(0, len(names), size=(400, len(names)))):
                a = np.concatenate([values[first & (video == names[g])] for g in pick])
                b = np.concatenate([values[second & (video == names[g])] for g in pick])
                draws[d] += held[k] * (a.mean() - b.mean()) / sum(held) if len(a) and len(b) else np.nan
        self.assertTrue(np.isnan(draws).any())  # a resample in which a fold lost one of the two: left out
        low, high = np.percentile(draws[np.isfinite(draws)], [2.5, 97.5])
        self.assertAlmostEqual(found["low"], low, places=10)
        self.assertAlmostEqual(found["high"], high, places=10)
        self.assertLess(found["low"], found["value"])
        self.assertGreater(found["high"], found["value"])
        # a level that differs between folds, with one set mostly in the high fold, is no difference
        level = np.array([0.0, 5.0, -3.0])[fold]
        lopsided = first & ((fold == 1) | (np.arange(len(video)) % 5 == 0))
        self.assertAlmostEqual(
            pointtrack._difference(level, lopsided, second, video, fold, 50, 0)["value"], 0.0, places=12
        )
        self.assertGreater(level[lopsided].mean() - level[second].mean(), 1.0)
        same = pointtrack._difference(values, first, first, video, fold, 50, 0)
        self.assertEqual((same["value"], same["low"], same["high"]), (0.0, 0.0, 0.0))
        empty = pointtrack._difference(values, first, np.zeros(len(video), dtype=bool), video, fold, 50, 0)
        self.assertEqual(empty["groups"], 0)
        self.assertNotEqual(empty["value"], empty["value"])
        back = pointtrack._difference(values, second, first, video, fold, 50, 0)
        self.assertAlmostEqual(back["value"], -found["value"], places=12)
        # a fold that holds one of the two only is left out
        only = second & (fold != 2)
        kept = pointtrack._difference(values, first, only, video, fold, 50, 0)
        self.assertAlmostEqual(kept["value"], np.average(inside[:2], weights=held[:2]), places=12)
        self.assertEqual(kept["groups"], 8)

    def test_the_table_names_each_part_and_each_step(self):
        found, _, _, _ = self._report(lambda rows: np.array([0.5, 1.0, 1.5])[_thirds(rows)])
        text = pointtrack.format_by_motion(found)
        self.assertEqual(text.count("pair of "), 4)
        self.assertEqual(text.count("slowest:"), 4)
        self.assertEqual(text.count("fastest:"), 4)
        self.assertEqual(text.count("part 2:"), 4)
        self.assertEqual(text.count("fastest less slowest inside each fold, response: all times +1.0"), 4)
        lines = text.split("\n")
        at = next(i for i, line in enumerate(lines) if line.strip().startswith("slowest:"))
        self.assertIn("clock slope, all times +0.50", lines[at + 1])
        self.assertIn("1 to 2 +0.50", lines[at + 1])
        self.assertIn("4 to 6 +0.50", lines[at + 1])
        self.assertIn("response (over the sensitivity of the readout on all its rows; exact 1), all times +0.50 [", lines[at + 2])
        self.assertIn("; 1 to 2 +0.50 [", lines[at + 2])
        fastest = next(i for i, line in enumerate(lines) if line.strip().startswith("fastest:"))
        self.assertIn("all times +1.50", lines[fastest + 1])
        entry = found["pairs"]["1"]
        self.assertIn(f"parts divide at {entry['edges_px'][0]:.1f}, {entry['edges_px'][1]:.1f} px", text)
        self.assertIn(f"median {entry['parts'][0]['median_move_px']:.1f} px ({entry['parts'][0]['median_shown_px']:.1f} between", text)
        # a noisy readout, whose clock slope is its sensitivity and whose response is 1: each under its name
        noisy = self._report(1.0, noise=0.6)[0]
        lines = pointtrack.format_by_motion(noisy).split("\n")
        at = next(i for i, line in enumerate(lines) if line.strip().startswith("slowest:"))
        part = noisy["pairs"]["1"]["parts"][0]
        slope, response = part["all"]["slope"]["value"], part["response"]["all"]["value"]
        self.assertGreater(response - slope, 0.1)
        self.assertIn(f"clock slope, all times {slope:+.2f} [", lines[at + 1])
        self.assertIn(f"exact 1), all times {response:+.2f} [", lines[at + 2])
        self.assertIn(f"1 to 2 {part['steps']['1-2']['slope']['value']:+.2f} [", lines[at + 1])
        self.assertIn(f"1 to 2 {part['response']['1-2']['value']:+.2f} [", lines[at + 2])
        five = pointtrack.format_by_motion(pointtrack.by_motion(self._report(1.0)[3], bins=5, n_boot=10))
        self.assertEqual(five.count("part 4:"), 4)
        self.assertEqual(five.count("part 5:"), 0)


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


LEAN = 0.3 / np.log2(6)  # `_leaning`: octaves of the conversion per octave of the time told and of the move shown


def _leaning(n_videos=25, per_video=80, still=0, seed=0):
    """Labels whose motion is not steady, by a law: a point shown to move x
    (log2 px) over j frames goes on to x + (1 + LEAN (x - 2)) log2(6 / j) over
    6.  Told j frames, an encoder that has learned the law answers that, so
    its response to the clock at a move x is exactly 1 + LEAN (x - 2).  With
    `still`, that many labels more per video that do not move, whose moves
    over fewer than 6 frames are an error of the annotation of 1 px.
    Returns (rows of the displacement reference, fold, table)."""
    rng = np.random.default_rng(seed)
    n = n_videos * per_video
    video = np.repeat(np.arange(n_videos), per_video)
    label, angle = rng.uniform(1.0, 6.0, n), rng.uniform(-np.pi, np.pi, n)
    shown = {}
    for j in range(1, 7):
        away = np.log2(6 / j)
        shown[j] = (label - away + 2 * LEAN * away) / (1 + LEAN * away)
    rows = {
        "video": video.astype(np.int32),
        "point": np.tile(np.arange(per_video), n_videos).astype(np.int32),
        "frame": np.zeros(n, dtype=np.int32),
        "position": np.zeros(n, dtype=np.int8),
        "dx": 2**label * np.cos(angle),
        "dy": 2**label * np.sin(angle),
        "x": {
            pair: np.stack([shown[pair], np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
            for pair in pointtrack.PAIR_FRAMES
        },
    }
    extra = np.repeat(np.arange(n_videos), still)
    table = {
        "video": np.concatenate([video, extra]),
        "fold": np.concatenate([video, extra]) % 5,
        "moving": np.concatenate([np.ones(n, dtype=bool), np.zeros(len(extra), dtype=bool)]),
        "label": np.concatenate([label, np.full(len(extra), -2.0)]),
        "shown": {j: np.concatenate([shown[j], np.full(len(extra), -2.0 if j == 6 else 0.0)]) for j in shown},
    }
    return rows, video % 5, table


class Conversions(unittest.TestCase):
    """The response to a false clock that real motion asks for."""

    def _split(self, converted, unsupported, fold):
        arrays, report = _saved(converted, fold)
        split = pointtrack.by_motion(arrays, n_boot=20)
        length = np.hypot(converted["dx"], converted["dy"])
        return split, pointtrack.unsupported_by_part(unsupported, length, split), report

    def test_on_steady_motion_every_conversion_is_exact(self):
        videos, squares = _steady_tracks(n_videos=20, n_points=16)
        fold = pointtrack.fold_of([name for name, _ in videos])
        table = pointtrack.conversion_table(videos, squares, fold)
        rows, names, _ = pointtrack.reference_rows(videos, squares, "displacement")
        row_fold = np.array([fold[names[v]] for v in rows["video"]])
        label = np.log2(np.hypot(rows["dx"], rows["dy"]))
        for kind in pointtrack.CONVERSIONS:
            converted, unsupported, _ = pointtrack.convert(rows, row_fold, table, kind)
            self.assertEqual({pair: set(several) for pair, several in converted["x_told"].items()},
                             {pair: set(several) for pair, several in pointtrack.told_cells().items()})
            for pair in pointtrack.PAIR_FRAMES:
                np.testing.assert_allclose(converted["x"][pair][:, 0], label, atol=1e-3)  # the true clock
                np.testing.assert_array_equal(converted["x"][pair][:, 1:], rows["x"][pair][:, 1:])
                for told, x in converted["x_told"][pair].items():
                    np.testing.assert_allclose(x[:, 0], label - np.log2(told / pair), atol=1e-3)
            split, share, report = self._split(converted, unsupported, row_fold)
            self.assertLess(report["error"]["6"]["1"]["value"], 0.02)
            for pair, entry in split["pairs"].items():
                for part in entry["parts"]:
                    self.assertAlmostEqual(part["response"]["all"]["value"], 1.0, delta=0.02, msg=(kind, pair))
            if kind == "steady":
                self.assertEqual(max(max(several) for several in share.values()), 0.0)

    def test_the_law_of_the_motion_is_learned_and_comes_out_as_the_response(self):
        rows, fold, table = _leaning()
        converted, unsupported, _ = pointtrack.convert(rows, fold, table, "moving points")
        for p, pair in enumerate(pointtrack.PAIR_FRAMES):
            x = rows["x"][pair][:, 0].astype(np.float64)
            for j in range(1, 7):
                found = converted["x"][pair] if j == pair else converted["x_told"][pair][j]
                asked = x + (1 + LEAN * (x - 2)) * np.log2(6 / j)
                edge = np.log2(6 / j) if j < 6 else 0.0
                low, high = [(end - edge + 2 * LEAN * edge) / (1 + LEAN * edge) for end in (1.0, 6.0)]
                inside = (x > low + 0.6) & (x < high - 0.6)  # clear of the ends, where the mean leans to one side
                np.testing.assert_allclose(found[inside, 0], asked[inside], atol=0.03, err_msg=f"{pair} told {j}")
                self.assertFalse(unsupported[inside, p, j - 1].any())
                beyond = (x < low - 0.4) | (x > high + 0.4)
                self.assertTrue(unsupported[beyond, p, j - 1].all())
        split, share, _ = self._split(converted, unsupported, fold)
        read = 0
        for pair, entry in split["pairs"].items():
            for part, off in zip(entry["parts"], share[pair]):
                if off < 0.02:
                    read += 1
                    asked = 1 + LEAN * (np.log2(part["median_shown_px"]) - 2)
                    self.assertAlmostEqual(part["response"]["all"]["value"], asked, delta=0.12, msg=(pair, part))
        self.assertGreaterEqual(read, 3)
        # the slowest and the fastest of one pair respond differently, and a steady conversion does not show it
        self.assertGreater(split["pairs"]["2"]["fast_less_slow"]["all"]["value"], 0.2)
        steady, none, _ = pointtrack.convert(rows, fold, table, "steady")
        split, _, _ = self._split(steady, none, fold)
        for entry in split["pairs"].values():
            self.assertAlmostEqual(entry["fast_less_slow"]["all"]["value"], 0.0, delta=0.01)

    def test_a_row_is_converted_by_what_other_folds_show(self):
        rows, fold, table = _leaning()
        before, _, curves = pointtrack.convert(rows, fold, table, "moving points")
        self.assertEqual(sorted(curves), [0, 1, 2, 3, 4])
        own = table["fold"] == 2
        changed = {**table, "label": np.where(own, table["label"] + 3.0, table["label"])}
        after, _, _ = pointtrack.convert(rows, fold, changed, "moving points")
        for pair in pointtrack.PAIR_FRAMES:
            np.testing.assert_array_equal(after["x"][pair][fold == 2], before["x"][pair][fold == 2])
            self.assertGreater(np.abs(after["x"][pair][fold != 2] - before["x"][pair][fold != 2]).max(), 0.3)

    def test_still_points_teach_only_the_kind_that_reads_them(self):
        """Labels that do not move, shown to move 1 px by an error of the
        annotation: with them a move of 1 px over 1 frame means less."""
        rows, fold, table = _leaning(still=40)
        alone, _, _ = pointtrack.convert(rows, fold, _leaning()[2], "moving points")
        moving, _, _ = pointtrack.convert(rows, fold, table, "moving points")
        every, _, _ = pointtrack.convert(rows, fold, table, "all points")
        np.testing.assert_array_equal(moving["x"][1], alone["x"][1])
        near = np.abs(rows["x"][1][:, 0]) < 0.2
        self.assertGreater(near.sum(), 20)
        self.assertLess((every["x"][1] - moving["x"][1])[near, 0].mean(), -2.0)
        far = rows["x"][1][:, 0] > 1.5
        np.testing.assert_allclose(every["x"][1][far], moving["x"][1][far], atol=1e-3)
        with self.assertRaisesRegex(ValueError, "one of"):
            pointtrack.convert(rows, fold, table, "learned")
        # the curve starts at the shortest move there can be
        for floor in (0.25, 1.0):
            _, _, curves = pointtrack.convert(rows, fold, table, "all points", floor=floor)
            self.assertEqual({float(grid[0]) for several in curves.values() for grid, _, _ in several.values()}, {np.log2(floor)})

    def test_a_curve_by_hand(self):
        rng = np.random.default_rng(0)
        shown, video = np.concatenate([np.full(60, 1.0), np.full(60, 3.0), np.full(49, 5.0)]), np.arange(169) % 6
        residual = np.concatenate([rng.permutation(np.repeat([0.2, 0.6], 30)), np.full(60, -1.0), np.full(49, 9.0)])
        label = shown + np.log2(6 / 2) + residual
        shown = np.concatenate([shown, [np.nan]])  # a point not seen at that frame says nothing
        grid, correction, supported = pointtrack.conversion_curve(shown, np.append(label, 50.0), np.append(video, 0), 2)
        self.assertEqual((grid[0], grid[-1], grid[1] - grid[0]), (-2.0, 8.0, 0.125))
        np.testing.assert_array_equal(np.flatnonzero(supported), np.flatnonzero((abs(grid - 1) <= 0.25) | (abs(grid - 3) <= 0.25)))
        at = {float(x): float(c) for x, c in zip(grid, correction)}
        self.assertAlmostEqual(at[1.0], 0.4)
        self.assertAlmostEqual(at[3.0], -1.0)
        self.assertAlmostEqual(at[-2.0], 0.4)  # before the first supported move: held
        self.assertAlmostEqual(at[8.0], -1.0)  # after the last (49 rows at 5 are one too few): held
        self.assertAlmostEqual(at[2.0], -0.3)  # between two: on the line that joins them
        # enough rows, too few videos
        with self.assertRaisesRegex(ValueError, "told 2 frames.*nothing to learn"):
            pointtrack.conversion_curve(shown[:60], label[:60], np.arange(60) % 4, 2)
        # rows are weighted by how near they are
        shown, label = np.repeat([1.0, 1.25], 40), np.repeat([1.0, 2.25], 40)
        _, correction, _ = pointtrack.conversion_curve(shown, label, np.arange(80) % 5, 6)
        self.assertAlmostEqual(correction[np.argmin(abs(grid - 1.0))], np.exp(-0.5) / (1 + np.exp(-0.5)))

    def test_the_table_holds_every_label_and_skips_frames_not_seen(self):
        videos, squares = _steady_tracks(n_videos=3, n_points=40, slowest=0.01)
        self.assertLess(min(np.hypot(labels["dx"], labels["dy"]).min() for _, labels in videos), 0.4)  # under the floor
        squares = {name: value.copy() for name, value in squares.items()}
        squares["v01"][:, 9] = np.nan
        fold = {"v00": 0, "v01": 1, "v02": 4}
        table = pointtrack.conversion_table(videos, squares, fold, floor=0.5)
        self.assertEqual(len(table["label"]), sum(len(labels["frame"]) for _, labels in videos))
        self.assertGreater((~table["moving"]).sum(), 0)
        np.testing.assert_array_equal(np.unique(table["fold"]), [0, 1, 4])
        start = 0
        for v, (name, labels) in enumerate(videos):
            here = slice(start, start + len(labels["frame"]))
            start += len(labels["frame"])
            self.assertTrue((table["video"][here] == v).all())
            np.testing.assert_array_equal(table["moving"][here], labels["moving"])
            length = np.hypot(labels["dx"], labels["dy"])
            np.testing.assert_allclose(table["label"][here], np.log2(np.maximum(length, 0.5)))
            for j in range(1, 7):
                found = table["shown"][j][here]
                missing = (name == "v01") & ((labels["frame"] == 9) | (labels["frame"] + j == 9))
                np.testing.assert_array_equal(np.isnan(found), missing)
                np.testing.assert_allclose(found[~missing], np.log2(np.maximum(length * j / 6, 0.5))[~missing], atol=1e-6)

    def test_the_share_of_answers_without_support_by_hand(self):
        report = {"bins": 3, "pairs": {"1": {"edges_px": [4.0, 8.0]}, "6": {"edges_px": [4.0, 8.0]}}}
        unsupported = np.zeros((4, 4, 6), dtype=bool)
        unsupported[0, 0, :3] = True  # a slow row at the pair of 1 frame
        unsupported[3, 3] = True  # a fast one at the pair of 6
        found = pointtrack.unsupported_by_part(unsupported, np.array([2.0, 3.0, 5.0, 20.0]), report)
        self.assertEqual(found, {"1": [0.25, 0.0, 0.0], "6": [0.0, 0.0, 1.0]})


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


class _EachFrame(torch.nn.Module):
    """One token per patch of every FRAME, in (frame, row, column) order: the
    mean grey of the patch in the frame before (in its own, for the first
    frame) and in its own.  A frame sees no later frame, and the token of the
    second frame of a pair is the token `_FirstAndSecond` gives for the pair."""

    def forward(self, clip):
        gray = F.avg_pool2d(clip.mean(dim=1), PATCH)  # [b, T, h, w]
        before = torch.cat([gray[:, :1], gray[:, :-1]], dim=1)
        return torch.stack([before, gray], dim=-1).reshape(len(clip), -1, 2)


class _EachFrameSeeingAhead(torch.nn.Module):
    """As `_EachFrame`, but a token holds the frame AFTER its own (its own, for
    the last frame): the first frame of a pair sees the second."""

    def forward(self, clip):
        gray = F.avg_pool2d(clip.mean(dim=1), PATCH)
        after = torch.cat([gray[:, 1:], gray[:, -1:]], dim=1)
        return torch.stack([gray, after], dim=-1).reshape(len(clip), -1, 2)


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


def _labels_at(frames, moving=None):
    frames = np.asarray(frames)
    return {"frame": frames, "moving": np.ones(len(frames), dtype=bool) if moving is None else np.asarray(moving)}


def _figure_rows(seed=0, n_videos=10, per_video=40, dim=6):
    """Rows of a layout whose feature is a noisy linear code of the move the
    pair shows, with the videos dealt into folds in turn."""
    rng = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_videos), per_video).astype(np.int32)
    length, angle = 2 ** rng.uniform(1, 5, len(video)), rng.uniform(-np.pi, np.pi, len(video))
    weights = rng.normal(size=dim)
    rows = {
        "video": video,
        "point": np.tile(np.arange(per_video), n_videos).astype(np.int32),
        "frame": np.zeros(len(video), dtype=np.int32),
        "dx": length * np.cos(angle),
        "dy": length * np.sin(angle),
        "position": np.zeros(len(video), dtype=np.int8),
        "x": {
            pair: (np.log2(length * pair / 6)[:, None] * weights + 0.3 * rng.normal(size=(len(video), dim))).astype(np.float32)
            for pair in pointtrack.PAIR_FRAMES
        },
    }
    return rows, video % pointtrack.N_FOLDS


class Figure(unittest.TestCase):
    def test_the_frame_is_drawn_by_the_seed_among_frames_with_enough_labels(self):
        videos = [
            ("b", _labels_at([0, 0, 0, 4, 4, 9])),  # frame 0 has three labels
            ("a", _labels_at([2, 2, 5, 5, 5, 7, 7, 7])),  # frames 5 and 7 have three
            ("c", _labels_at([1, 1, 3, 3])),  # none has three
            ("d", _labels_at([6, 6, 6], moving=[True, True, False])),  # three start, two of them moving
        ]
        allowed = {("a", 5), ("a", 7), ("b", 0)}
        drawn = [pointtrack.figure_sample(videos, seed, 3) for seed in range(40)]
        self.assertEqual(set(drawn), allowed)  # every allowed frame turns up, and no other
        self.assertEqual(drawn, [pointtrack.figure_sample(videos[::-1], seed, 3) for seed in range(40)])
        # a video is drawn first, then a frame of it: "b" has one frame and is drawn as often as "a" with two
        self.assertGreater(sum(name == "b" for name, _ in drawn), 10)
        self.assertEqual({name for name, _ in (pointtrack.figure_sample(videos, s, 2) for s in range(60))}, set("abcd"))
        with self.assertRaisesRegex(ValueError, "no frame at which 4"):
            pointtrack.figure_sample(videos, 0, 4)

    def test_the_answers_on_a_frame_are_those_of_the_readouts_that_score_its_video(self):
        rows, fold = _figure_rows()
        _, prediction = pointtrack.analyse(rows, fold, n_boot=2)
        for video in (3, 9):
            mine = rows["video"] == video
            dense = {pair: rows["x"][pair][mine] for pair in pointtrack.PAIR_FRAMES}
            answers = pointtrack.dense_answers(rows, fold, video, dense)
            self.assertEqual(answers.shape, (4, 4, int(mine.sum())))
            np.testing.assert_allclose(answers, prediction[mine].transpose(1, 2, 0), atol=1e-5)
        # the readouts of another fold are other readouts: the same features get other answers
        elsewhere = pointtrack.dense_answers(rows, fold, 4, {pair: rows["x"][pair][rows["video"] == 3] for pair in pointtrack.PAIR_FRAMES})
        self.assertGreater(np.abs(elsewhere - prediction[rows["video"] == 3].transpose(1, 2, 0)).max(), 1e-3)
        with self.assertRaisesRegex(ValueError, "no row"):
            pointtrack.dense_answers(rows, fold, 99, dense)
        split = fold.copy()
        split[np.flatnonzero(rows["video"] == 3)[:5]] = (fold[rows["video"] == 3][0] + 1) % pointtrack.N_FOLDS
        with self.assertRaisesRegex(ValueError, "more than one fold"):
            pointtrack.dense_answers(rows, split, 3, dense)
        with self.assertRaisesRegex(ValueError, "fewer than three folds"):
            pointtrack.dense_answers(rows, fold % 2, 3, dense)


def _with_still_points(data):
    """`_moving_patch_file` with three more points per video that never move:
    two on the background above and below the band the square slides in, and
    one inside that band, in patches the points of the square pass through."""
    out = {}
    for name, record in data.items():
        n_frames = record["points"].shape[1]
        fixed = np.array([[70.0, 8.0], [90.0, 88.0], [75.0, 50.0]]) / np.array([160.0, 96.0])
        still = np.repeat(fixed[:, None], n_frames, axis=1).astype(np.float32)
        out[name] = {
            "points": np.concatenate([record["points"], still]),
            "occluded": np.concatenate([record["occluded"], np.zeros((3, n_frames), dtype=bool)]),
            "video": record["video"],
        }
    return out


def _still_table(seed=0, n_videos=12):
    """Rows and answers in which a row's answer is what its point looks like
    plus a table by kind: moving[fitted, shown] or still[fitted, shown]."""
    rng = np.random.default_rng(seed)
    moving_table, still_table = rng.normal(3.0, 1.0, (4, 5)), rng.normal(1.0, 0.3, (4, 5))
    video, point, still, looks = [], [], [], []
    for v in range(n_videos):
        look = rng.normal(0.0, 0.5, 9)
        for k in range(9):  # points 0-2 only move, 3-5 do both (not in videos 0 and 1), 6-8 are only still
            kinds = [False] * 4 if k < 3 else [False, False, True, True, True] if k < 6 else [True] * 3
            if v == 0 and k >= 3:
                continue  # a video with no still row
            if v == 1 and 3 <= k < 6:
                kinds = [False, False]  # a video with still rows and no point of both kinds
            for kind in kinds:
                video.append(v), point.append(k), still.append(kind), looks.append(look[k])
    rows = {"video": np.array(video), "point": np.array(point), "still": np.array(still)}
    answers = np.where(rows["still"][:, None, None], still_table, moving_table) + np.array(looks)[:, None, None]
    return rows, answers.astype(np.float32), moving_table, still_table, np.array(looks)


class MovingAgainstStill(unittest.TestCase):
    def test_a_still_label_stays_put_in_every_frame_shown_in_a_patch_of_its_own(self):
        n_frames = 20
        at = lambda x, y: np.tile(np.array([[x, y]], dtype=np.float64), (n_frames, 1))  # noqa: E731
        k = np.arange(n_frames)[:, None]
        tracks = [
            at(8, 8) + [0.03, 0.0] * k,  # 0: drifts 0.18 px in 6 frames: still
            at(40, 8) + [1.0, 0.0] * k,  # 1: moves 6 px in 6 frames
            at(8, 40) + [0.2, 0.0] * k,  # 2: 1.2 px in 6 frames: neither still nor moving
            at(44, 12) + [0.0, 0.0] * k,  # 3: still, but in the patch point 1 starts in
            at(40, 40) + np.where(k % 6 == 2, 3.0, 0.0) * [1.0, 0.0],  # 4: back where it was 6 frames on, not in between
            at(9, 42) + [0.0, 0.0] * k,  # 5: still, in the patch of point 2
            at(56, 56) + [0.0, 0.0] * k,  # 6: still
        ]
        points = np.stack(tracks) / 64.0  # shares of a 64 x 64 frame
        occluded = np.zeros(points.shape[:2], dtype=bool)
        labels = pointtrack.labels_of(points, occluded, 64, 64, 64, 16)
        self.assertEqual(set(labels["point"][labels["moving"]]), {1})
        still = pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", labels)
        of = lambda point: still[labels["point"] == point]  # noqa: E731
        self.assertTrue(of(0).all() and of(6).all())
        self.assertFalse(of(1).any() or of(2).any() or of(5).any())
        # point 3 shares the patch of point 1 until point 1 leaves it, after 8 frames
        frames_3 = labels["frame"][labels["point"] == 3]
        np.testing.assert_array_equal(of(3), frames_3 >= 8)
        # point 4 is away at every 6th frame: at s itself, or at s + 1, s + 2, s + 4 or s + 6, unless s is 3 or 5 after one
        frames_4 = labels["frame"][labels["point"] == 4]
        np.testing.assert_array_equal(of(4), np.isin(frames_4 % 6, [3, 5]))
        # a looser bound takes in point 2 and, with it, point 5 of the same patch
        loose = pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", labels, most=1.5)
        self.assertTrue(loose[labels["point"] == 2].all() and loose[labels["point"] == 5].all())
        # of more than are kept, the ones kept are spread evenly over them, first and last included
        every = np.flatnonzero(still)
        for keep in (2, 5, len(every) - 1):
            fewer = np.flatnonzero(pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", labels, keep=keep))
            self.assertEqual(len(fewer), keep)
            self.assertTrue(set(fewer) <= set(every) and fewer[0] == every[0] and fewer[-1] == every[-1])
            self.assertLessEqual(np.diff(np.searchsorted(every, fewer)).max() - np.diff(np.searchsorted(every, fewer)).min(), 1)
        for keep in (len(every), len(every) + 3):
            np.testing.assert_array_equal(pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", labels, keep=keep), still)
        # only at frames at which a moving label of the test starts
        thinned = {**labels, "moving": labels["moving"] & (labels["frame"] % 4 == 0)}
        still = pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", thinned)
        self.assertEqual(set(labels["frame"][still]), {0, 4, 8, 12})
        self.assertFalse(pointtrack.still_labels(points, occluded, 64, 64, 64, "xy", {**labels, "moving": labels["moving"] & False}).any())

    def test_still_rows_are_answered_by_the_readouts_of_the_test(self):
        rows, fold = _figure_rows()
        rng = np.random.default_rng(5)
        rows["x"][pointtrack.STATIC] = rng.normal(size=rows["x"][6].shape).astype(np.float32)
        _, prediction = pointtrack.analyse(rows, fold, n_boot=2)
        # three still rows per video, with features of their own, put before the moving rows of the video
        extra = np.repeat(np.arange(10), 3)
        order = np.argsort(np.concatenate([extra, rows["video"]]), kind="stable")
        merged = {key: np.concatenate([np.zeros(30, dtype=rows[key].dtype), rows[key]])[order] for key in ("point", "frame", "dx", "dy")}
        merged["video"] = np.concatenate([extra, rows["video"]])[order].astype(np.int32)
        merged["still"] = np.concatenate([np.ones(30, dtype=bool), np.zeros(len(rows["video"]), dtype=bool)])[order]
        quiet = {pair: rng.normal(size=(30, 6)).astype(np.float32) for pair in rows["x"]}
        merged["x"] = {pair: np.concatenate([quiet[pair], rows["x"][pair]])[order] for pair in rows["x"]}
        answers = pointtrack.still_answers(merged, merged["video"] % pointtrack.N_FOLDS)
        self.assertEqual(answers.shape, (len(order), 4, 5))
        self.assertTrue(np.isfinite(answers).all())
        # the moving rows get the answers the test gives them
        np.testing.assert_allclose(answers[~merged["still"]][:, :, :4], prediction, atol=1e-5)
        # the still rows, and the first frame twice, get those of the readouts their video is held out of
        for video in (0, 7):
            dense = {pair: quiet[pair][extra == video] for pair in pointtrack.PAIR_FRAMES}
            expected = pointtrack.dense_answers(rows, fold, video, dense)  # [fitted, shown, rows]
            got = answers[merged["still"] & (merged["video"] == video)]
            np.testing.assert_allclose(got[:, :, :4], expected.transpose(2, 0, 1), atol=1e-5)
            twice = {pair: rows["x"][pointtrack.STATIC][rows["video"] == video] for pair in pointtrack.PAIR_FRAMES}
            expected = pointtrack.dense_answers(rows, fold, video, twice)
            got = answers[~merged["still"] & (merged["video"] == video)]
            np.testing.assert_allclose(got[:, :, 4], expected.transpose(2, 0, 1)[:, :, 0], atol=1e-5)

    def test_the_report_is_means_over_videos_of_each_videos_own_numbers(self):
        rows, answers, moving_table, still_table, looks = _still_table()
        report = pointtrack.still_report(rows, answers, n_boot=200)
        self.assertEqual(report["shown"], ["1", "2", "4", "6", "first frame twice"])
        self.assertEqual(
            report["counts"],
            {
                "videos": 12, "moving_rows": 12 * 12 + 6 * 11, "still_rows": 9 * 10 + 9 * 11,
                "videos_with_still_rows": 11, "points_moving_and_still": 30, "videos_with_such_points": 10,
            },
        )  # fmt: skip
        still, video = rows["still"], rows["video"]
        value = lambda name, q, p: report["fitted"][str(pointtrack.PAIR_FRAMES[q])][name][p]  # noqa: E731
        for q, p in ((0, 0), (3, 0), (3, 3), (1, 4)):
            # what the points look like is the same on both sides of a point that is both: only the tables are left
            entry = value("same_point", q, p)
            self.assertAlmostEqual(entry["value"], moving_table[q, p] - still_table[q, p], places=4)
            self.assertAlmostEqual(entry["high"] - entry["low"], 0.0, places=4)
            self.assertEqual(entry["groups"], 10)
            # over all the rows it is not: each video's own mean of each kind, then the mean over videos
            per_video = [
                (looks[(video == v) & ~still].mean(), looks[(video == v) & still].mean()) for v in range(1, 12)
            ]
            self.assertAlmostEqual(value("moving", q, p)["value"], moving_table[q, p] + np.mean([m for m, _ in per_video]), places=4)
            self.assertAlmostEqual(value("still", q, p)["value"], still_table[q, p] + np.mean([s for _, s in per_video]), places=4)
            self.assertAlmostEqual(
                value("separation", q, p)["value"], moving_table[q, p] - still_table[q, p] + np.mean([m - s for m, s in per_video]), places=4
            )
            self.assertEqual(value("separation", q, p)["groups"], 11)
            self.assertLess(value("separation", q, p)["low"], value("separation", q, p)["high"])
            ranked = []
            for v in range(1, 12):
                a, b = answers[(video == v) & ~still, q, p], answers[(video == v) & still, q, p]
                ranked.append(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in a for y in b]))
            self.assertAlmostEqual(value("ranked_above", q, p)["value"], float(np.mean(ranked)), places=6)
        for q in range(4):
            fitted = report["fitted"][str(pointtrack.PAIR_FRAMES[q])]
            self.assertEqual(len(fitted["above_itself"]), 4)
            for p in range(4):
                # every video's moving rows, the video without a still row too: what a point looks like cancels
                self.assertAlmostEqual(fitted["above_itself"][p]["value"], moving_table[q, p] - moving_table[q, 4], places=4)
                self.assertEqual(fitted["above_itself"][p]["groups"], 12)
                expected = (moving_table[q, p] - still_table[q, p]) - (moving_table[q, 3] - still_table[q, 3])
                for name in ("separation", "same_point"):
                    self.assertAlmostEqual(fitted["change"][name][p]["value"], expected, places=4)
                self.assertAlmostEqual(fitted["change"]["still"][p]["value"], still_table[q, p] - still_table[q, 3], places=4)
                self.assertAlmostEqual(fitted["change"]["moving"][p]["value"], moving_table[q, p] - moving_table[q, 3], places=4)
            self.assertEqual(set(fitted["change"]), set(pointtrack.STILL_PARTS))
        with self.assertRaisesRegex(ValueError, "first frame twice"):
            pointtrack.still_report(rows, answers[:, :, :4])

    def test_ties_count_half_and_the_text_names_what_is_too_small_to_read(self):
        rows = {"video": np.repeat(np.arange(3), 4), "point": np.tile([0, 1, 2, 3], 3), "still": np.tile([False, False, True, True], 3)}
        answers = np.zeros((12, 4, 5), dtype=np.float32)
        answers[~rows["still"]] = 2.0
        answers[::4] = 0.0  # one moving row of each video ties with both still rows
        answers[:, :, 0] += np.where(rows["still"], 0.0, -1.0)[:, None]  # shown 1 frame apart, moving rows answer an octave less
        report = pointtrack.still_report(rows, answers, n_boot=50)
        self.assertAlmostEqual(report["fitted"]["6"]["ranked_above"][3]["value"], 0.75)
        self.assertAlmostEqual(report["fitted"]["6"]["ranked_above"][0]["value"], 0.5)  # one row above, one below
        self.assertAlmostEqual(report["fitted"]["6"]["change"]["separation"][0]["value"], -1.0)
        self.assertEqual(report["counts"]["points_moving_and_still"], 0)
        text = pointtrack.format_still(report)
        self.assertIn("6 moving rows in 3 videos; 6 still rows", text)
        self.assertIn("answer at moving, px: 1.0 | 2.0 | 2.0 | 2.0 | 2.0", text)
        self.assertIn("answer at still, px: 1.0 | 1.0 | 1.0 | 1.0 | 1.0", text)
        self.assertIn("separation, octaves: +0.00 [+0.00, +0.00] | +1.00 [+1.00, +1.00]", text)
        self.assertIn("same point moving and still, octaves: n/a | n/a", text)
        self.assertIn("moving ranked above still, share: 0.50 [0.50, 0.50] | 0.75 [0.75, 0.75]", text)
        self.assertIn("change from 6 frames apart to 1: moving -1.00 [-1.00, -1.00]; still +0.00 [+0.00, +0.00]; separation -1.00", text)
        self.assertIn("by the pair the readout is fitted at: 1: -1.00 [-1.00, -1.00]; 2: -1.00", text)
        self.assertIn("fewer than 10 videos is given and not read", text)
        rows, answers, *_ = _still_table()
        self.assertNotIn("not read", pointtrack.format_still(pointtrack.still_report(rows, answers, n_boot=20)))


class TokensPerFrame(unittest.TestCase):
    def test_the_later_frame_of_every_pair_is_kept(self):
        for n_frames in (2, 16):
            clip = torch.rand(3, 3, n_frames, 2 * PATCH, 3 * PATCH)
            kept = pointtrack.later_frame_tokens(_EachFrame()(clip), n_frames, 6)
            self.assertEqual(tuple(kept.shape), (3, n_frames // 2 * 6, 2))
            torch.testing.assert_close(kept, _FirstAndSecond()(clip))
        # by number: frame f, patch p is token f * P + p, and frames 1, 3, ... are kept
        numbered = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4 * 6, 1)
        kept = pointtrack.later_frame_tokens(numbered, 4, 6)
        self.assertEqual(kept[0, :, 0].tolist(), [*range(6, 12), *range(18, 24)])
        self.assertEqual(kept[1, :, 0].tolist(), [*range(30, 36), *range(42, 48)])

    def test_what_is_not_a_token_per_patch_of_every_frame_is_refused(self):
        features = torch.zeros(2, 4 * 6, 5)
        for n_frames, tokens in ((3, 8), (1, 24), (0, 6), (4, 5), (2, 6), (8, 6)):
            with self.assertRaises(ValueError):
                pointtrack.later_frame_tokens(features, n_frames, tokens)
        with self.assertRaises(ValueError):
            pointtrack.later_frame_tokens(features[0], 4, 6)

    def test_whether_the_first_frame_sees_the_second_is_measured(self):
        first, second, other = torch.rand(3, 3, 2 * PATCH, 2 * PATCH)
        blind = pointtrack.change_with_the_later_frame(_EachFrame(), first, second, other, 4)
        self.assertEqual(blind[0], 0.0)
        self.assertGreater(blind[1], 0.0)
        seeing = pointtrack.change_with_the_later_frame(_EachFrameSeeingAhead(), first, second, other, 4)
        self.assertGreater(seeing[0], 0.0)
        # nothing replaced, nothing moves
        self.assertEqual(pointtrack.change_with_the_later_frame(_EachFrame(), first, second, second, 4), (0.0, 0.0))
        # the share is of the tokens' own size: an encoder ten times as large reads the same
        tenfold = pointtrack.change_with_the_later_frame(lambda clip: 10 * _EachFrame()(clip), first, second, other, 4)
        self.assertAlmostEqual(tenfold[1], blind[1], places=5)
        with self.assertRaises(ValueError):  # an encoder with a token per pair has no first frame's tokens
            pointtrack.change_with_the_later_frame(_FirstAndSecond(), first, second, other, 4)


    def test_patches_of_another_size_and_tokens_of_other_lengths_are_refused(self):
        args = argparse.Namespace(patch_size=16, size=64, dtype="float32")
        for geometry in ({"patch_size": 8, "tubelet_size": 2}, {"patch_size": 8, "tubelet_size": 1},
                         {"patch_size": 16, "tubelet_size": 4}, {"patch_size": 16, "tubelet_size": 0}):  # fmt: skip
            with self.assertRaises(SystemExit):
                run._pair_student(_EachFrame(), geometry, args)
        student, raw = run._pair_student(_FirstAndSecond(), {"patch_size": 16, "tubelet_size": 2}, args)
        self.assertIsNone(raw)
        clip = torch.rand(2, 3, 2, 64, 64)
        torch.testing.assert_close(student(clip, None), _FirstAndSecond()(clip))
        student, raw = run._pair_student(_EachFrame(), {"patch_size": 16, "tubelet_size": 1}, args)
        torch.testing.assert_close(student(clip, None), _FirstAndSecond()(clip))
        torch.testing.assert_close(raw(clip), _EachFrame()(clip))

        class Timed(_EachFrame):  # a token per frame and a clock: the times must reach it
            takes_frame_times = True

            def forward(self, clip, frame_times):
                self.told = frame_times
                return super().forward(clip)

        timed = Timed()
        student, _ = run._pair_student(timed, {"patch_size": 16, "tubelet_size": 1}, args)
        times = torch.tensor([[0.0, 0.25], [0.0, 1 / 24]])
        torch.testing.assert_close(student(clip, times), _FirstAndSecond()(clip))
        torch.testing.assert_close(timed.told, times)


class Command(unittest.TestCase):
    def _run(self, root, extra=(), data=None, size="32", encoder=None, tubelet=2):
        path = root / "tapvid.pkl"
        with open(path, "wb") as handle:
            pickle.dump(data if data is not None else _moving_patch_file(n_frames=60), handle)

        def load_encoder(args, resolution, frames_per_clip=16):
            geometry = {"patch_size": 16, "tubelet_size": tubelet}
            return encoder or _FirstAndSecond(), geometry, "run_latest", torch.device("cpu")

        argv = [
            "pointtrack", "--run", str(root / "run"), "--tapvid", str(path), "--out", str(root / "out"),
            "--size", size, "--batch-size", "4", *extra,
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv)

    def _figure(self, root, extra=(), size="32", encoder=None, tubelet=2):
        def load_encoder(args, resolution, frames_per_clip=16):
            geometry = {"patch_size": 16, "tubelet_size": tubelet}
            return encoder or _FirstAndSecond(), geometry, "run_latest", torch.device("cpu")

        argv = [
            "pointtrack-figure", "--run", str(root / "run"), "--tapvid", str(root / "tapvid.pkl"),
            "--out", str(root / "out"), "--size", size, "--batch-size", "4", *extra,
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv)

    def _still(self, root, extra=(), size="64", encoder=None, tubelet=2):
        def load_encoder(args, resolution, frames_per_clip=16):
            geometry = {"patch_size": 16, "tubelet_size": tubelet}
            return encoder or _FirstAndSecond(), geometry, "run_latest", torch.device("cpu")

        argv = [
            "pointtrack-still", "--run", str(root / "run"), "--tapvid", str(root / "tapvid.pkl"),
            "--out", str(root / "out"), "--size", size, "--batch-size", "4", *extra,
        ]  # fmt: skip
        with mock.patch.object(run, "load_encoder", load_encoder):
            return run.main(argv)

    def test_an_encoder_with_a_token_per_frame_is_read_at_the_later_frame_of_each_pair(self):
        """`_EachFrame`'s later-frame token is `_FirstAndSecond`'s token, so every
        command must write for it what it writes for `_FirstAndSecond`."""

        def arrays(path):
            with np.load(path) as saved:
                return {key: saved[key] for key in saved.files}

        def same(a, b):
            self.assertEqual(sorted(a), sorted(b))
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            pair, frame = Path(tmp) / "pair", Path(tmp) / "frame"
            data = _with_still_points(_moving_patch_file(n_frames=60))
            reports = {}
            for root, encoder, tubelet in ((pair, None, 2), (frame, _EachFrame(), 1)):
                root.mkdir()
                reports[root] = [
                    self._run(root, data=data, size="64", encoder=encoder, tubelet=tubelet),
                    self._still(root, encoder=encoder, tubelet=tubelet),
                ]
                self._figure(root, ["--min-points", "2"], size="64", encoder=encoder, tubelet=tubelet)
            for name in (
                "g0_pointtrack_run_latest_rows.npz",
                "g0_pointtrack_run_latest_still_rows.npz",
                "g0_pointtrack_run_latest_figure_seed0.npz",
            ):
                same(arrays(pair / "out" / name), arrays(frame / "out" / name))
            for of_pairs, of_frames in zip(reports[pair], reports[frame]):
                self.assertIsNone(of_pairs["settings"]["per_frame_tokens"])
                record = of_frames["settings"]["per_frame_tokens"]
                self.assertIn("later frame", record["token_read"])
                self.assertEqual(record["first_frame_tokens_move_when_the_later_frame_is_replaced"], 0.0)
                self.assertGreater(record["later_frame_tokens_move_when_the_later_frame_is_replaced"], 0.0)
                self.assertEqual(of_frames["settings"]["tubelet_size"], 1)
            def written(report, key):  # as the file holds it: a NaN is not equal to itself
                return json.dumps(run.without_nan(report[key]), sort_keys=True)

            for layout in ("clip", "alone", pointtrack.MOTION):
                self.assertEqual(written(reports[pair][0], layout), written(reports[frame][0], layout))
            for key in reports[pair][1]:  # the whole report of the still command but what names the encoder
                if key not in ("settings", "seconds"):
                    self.assertEqual(written(reports[pair][1], key), written(reports[frame][1], key))
            self.assertIn("counts", reports[pair][1])
            # an encoder that sees ahead is run all the same, and what it sees is on record
            ahead = Path(tmp) / "ahead"
            ahead.mkdir()
            seen = self._run(
                ahead, ["--layouts", "alone"], data=data, size="64", encoder=_EachFrameSeeingAhead(), tubelet=1
            )
            self.assertGreater(
                seen["settings"]["per_frame_tokens"]["first_frame_tokens_move_when_the_later_frame_is_replaced"], 0.0
            )
            # tokens of any other number of frames are refused by each command
            for command in (self._still, self._figure, self._run):  # `_run` last: it writes the file anew
                with self.assertRaisesRegex(SystemExit, "tokens of 2 frames or of 1"):
                    command(pair, tubelet=4)

    def test_the_still_command_answers_still_points_with_the_readouts_of_the_test(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            data = _with_still_points(_moving_patch_file(n_frames=60))
            self._run(root, ["--layouts", "alone"], data=data, size="64")
            with np.load(root / "out" / "g0_pointtrack_run_latest_alone_rows.npz") as saved:
                test = {key: saved[key] for key in saved.files}
            report = self._still(root)
            with open(root / "out" / "g0_pointtrack_run_latest_still.json") as handle:
                self.assertEqual(json.load(handle)["counts"], report["counts"])
            with np.load(root / "out" / "g0_pointtrack_run_latest_still_rows.npz") as saved:
                rows = {key: saved[key] for key in saved.files}
            moving = ~rows["still"]
            # the moving rows are the rows of the test, in its order, with its answers
            for key in ("video", "point", "frame", "dx", "dy"):
                np.testing.assert_array_equal(rows[key][moving], test[f"alone_{key}"])
            np.testing.assert_array_equal(rows["videos"], test["videos"])
            np.testing.assert_allclose(rows["answers"][moving][:, :, :4], test["alone_prediction"], atol=1e-4)
            self.assertEqual(rows["answers"].shape[1:], (4, 5))
            self.assertTrue(np.isfinite(rows["answers"]).all())
            # the still rows are of the three points added, never of a point of the square
            self.assertEqual(set(rows["point"][rows["still"]]), {5, 6, 7})
            self.assertTrue((np.hypot(rows["dx"], rows["dy"])[rows["still"]] == 0).all())
            self.assertEqual(report["counts"]["still_rows"], int(rows["still"].sum()))
            self.assertEqual(report["counts"]["moving_rows"], len(test["alone_video"]))
            self.assertEqual(report["counts"]["points_moving_and_still"], 0)
            # the two on the background are still at every frame of the test; the one in the band only
            # at frames at which no point of the square is in its patch
            per_point = [int((rows["still"] & (rows["point"] == k)).sum()) for k in (5, 6, 7)]
            self.assertEqual(per_point[0], per_point[1])
            self.assertTrue(0 < per_point[2] < per_point[0])
            frames_of_test = {(v, f) for v, f in zip(test["alone_video"], test["alone_frame"])}
            self.assertEqual(per_point[0], len(frames_of_test))
            self.assertTrue({(v, f) for v, f in zip(rows["video"][rows["still"]], rows["frame"][rows["still"]])} <= frames_of_test)
            # at every Nth frame, and a quick check, write files of their own
            thinned = self._still(root, ["--every", "4", "--tag", "x"])
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_still_every4_x.json").exists())
            self.assertLess(thinned["counts"]["still_rows"], report["counts"]["still_rows"])
            with np.load(root / "out" / "g0_pointtrack_run_latest_still_every4_x_rows.npz") as saved:
                self.assertTrue((saved["frame"] % 4 == 0).all())
            with self.assertRaisesRegex(SystemExit, "no still label"):
                with open(root / "tapvid.pkl", "wb") as handle:
                    pickle.dump(_moving_patch_file(n_frames=60), handle)
                self._still(root)

    def test_the_figure_command_writes_one_drawn_frame_with_the_tests_own_answers(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            data = _moving_patch_file(n_frames=60)
            self._run(root, ["--layouts", "alone"], data=data)
            with np.load(root / "out" / "g0_pointtrack_run_latest_alone_rows.npz") as saved:
                rows = {key: saved[key] for key in saved.files}
            done = self._figure(root, ["--min-points", "2"])
            self.assertEqual(done["path"], str(root / "out" / "g0_pointtrack_run_latest_figure_seed0.npz"))
            with np.load(done["path"]) as saved:
                figure = {key: saved[key] for key in saved.files}
            name, first = str(figure["video"]), int(figure["frame"])
            self.assertEqual((done["video"], done["frame"]), (name, first))
            again = self._figure(root, ["--min-points", "2", "--tag", "again"])
            self.assertEqual((again["video"], again["frame"]), (name, first))  # the seed decides
            others = {(d["video"], d["frame"]) for d in (self._figure(root, ["--min-points", "2", "--seed", str(s)]) for s in range(1, 6))}
            self.assertGreater(len(others | {(name, first)}), 2)
            # the labels of that frame, and for each the answers the test itself gave it
            at_frame = (rows["videos"][rows["alone_video"]] == name) & (rows["alone_frame"] == first)
            self.assertGreaterEqual(int(at_frame.sum()), 2)
            self.assertEqual(sorted(figure["label_point"]), sorted(rows["alone_point"][at_frame]))
            self.assertEqual(figure["answers"].shape, (4, 4, 4))  # a frame of 32 px has 2 x 2 tokens
            for i, point in enumerate(figure["label_point"]):
                row = np.flatnonzero(at_frame & (rows["alone_point"] == point))
                self.assertEqual(len(row), 1)
                np.testing.assert_allclose(
                    figure["answers"][:, :, figure["label_token"][i]], rows["alone_prediction"][row[0]], atol=1e-4
                )
                np.testing.assert_allclose(figure["label_dx"][i], rows["alone_dx"][row[0]], atol=1e-5)
                # the points are in pixels of the picture: the label is their move over 6 frames, the token their patch
                start, end = figure["points"][point, first], figure["points"][point, first + 6]
                np.testing.assert_allclose(end - start, [figure["label_dx"][i], figure["label_dy"][i]], atol=1e-3)
                self.assertEqual(int(start[1] // 16) * 2 + int(start[0] // 16), int(figure["label_token"][i]))
            # the pictures are the frames the encoder was fed, as pictures
            self.assertEqual(figure["pictures"].shape, (5, 32, 32, 3))
            self.assertEqual(figure["pictures"].dtype, np.uint8)
            self.assertEqual(list(figure["shown_frames"]), [first + k for k in (0, 1, 2, 4, 6)])
            for k, frame in enumerate(figure["shown_frames"]):
                source = Image.fromarray(data[name]["video"][frame])
                scale = 32 / min(source.size)
                width, height = max(32, round(source.width * scale)), max(32, round(source.height * scale))
                resized = source.resize((width, height), Image.BICUBIC)
                left, top = (width - 32) // 2, (height - 32) // 2
                expected = np.asarray(resized.crop((left, top, left + 32, top + 32)))
                self.assertLessEqual(int(np.abs(figure["pictures"][k].astype(int) - expected.astype(int)).max()), 1)
            self.assertEqual(figure["occluded"].shape, figure["points"].shape[:2])
            # a frame named in place of the one drawn
            named = self._figure(root, ["--video", name, "--frame", str(first), "--tag", "named", "--seed", "3"])
            self.assertEqual((named["video"], named["frame"]), (name, first))
            # every video is answered by the readouts of its own fold, not by those of the first video
            for other in sorted(data)[1:4]:
                of_video = rows["videos"][rows["alone_video"]] == other
                frame = int(rows["alone_frame"][of_video][0])
                path = self._figure(root, ["--video", other, "--frame", str(frame), "--tag", other])["path"]
                with np.load(path) as saved:
                    for i, point in enumerate(saved["label_point"]):
                        row = np.flatnonzero(of_video & (rows["alone_frame"] == frame) & (rows["alone_point"] == point))
                        np.testing.assert_allclose(
                            saved["answers"][:, :, saved["label_token"][i]], rows["alone_prediction"][row[0]], atol=1e-4
                        )
            with self.assertRaisesRegex(SystemExit, "comes with --frame"):
                self._figure(root, ["--video", name])
            with self.assertRaisesRegex(SystemExit, "comes with --frame"):
                self._figure(root, ["--video", "no-such-video", "--frame", "3"])
            with self.assertRaisesRegex(SystemExit, "no moving label starts"):
                self._figure(root, ["--video", name, "--frame", "58"])
            with self.assertRaisesRegex(SystemExit, "no frame at which 99"):
                self._figure(root, ["--min-points", "99"])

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
        cells = pointtrack.told_cells()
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
            self.assertIsNone(report["settings"]["false_clock_frames_told"])
            for layout in ("clip", "alone", pointtrack.MOTION):
                self.assertNotIn("clock", report[layout])
            for follows in (False, True):
                encoder = _Clocked(follows)
                report = self._run(root, ["--false-clock", "--tag", "check"], encoder=encoder)
                self.assertEqual(encoder.lengths, {2})  # no clip of sixteen frames is fed
                self.assertEqual(report["settings"]["layouts"], ["alone"])
                self.assertEqual(
                    report["settings"]["false_clock_frames_told"],
                    {str(pair): list(several) for pair, several in cells.items()},
                )
                self.assertNotIn("clip", report)
                for layout in ("alone", pointtrack.MOTION):
                    self.assertGreater(report[layout]["rows"], 0)
                    self.assertEqual(set(report[layout]["clock"]), {str(pair) for pair in cells})
                    for pair, several in cells.items():
                        entry = report[layout]["clock"][str(pair)]
                        self.assertEqual(
                            set(entry),
                            {
                                "told", "move", "all", "steps", "wide_steps", "first", "pairs", "frames",
                                "frames_own_time", "frames_mean", "frames_difference", "five_between_four_and_six",
                            },  # fmt: skip
                        )
                        if not follows:  # the same frames give the same feature, so the same answer
                            self.assertAlmostEqual(entry["all"]["slope"]["value"], 0.0, places=5)
                            for told in several:
                                self.assertAlmostEqual(entry["move"][str(told)], 0.0, places=5)
                written = root / "out" / "g0_pointtrack_run_latest_clockgrid_check.json"
                self.assertEqual(json.loads(written.read_text())["alone"]["rows"], report["alone"]["rows"])
                with np.load(root / "out" / "g0_pointtrack_run_latest_clockgrid_check_rows.npz") as saved:
                    self.assertNotIn("clip_prediction", saved.files)
                    self.assertEqual(saved["alone_prediction"].shape, (report["alone"]["rows"], 4, 4))
                    for layout in ("alone", pointtrack.MOTION):  # the answers under the false clocks, row by row
                        told, shown = saved[f"{layout}_told"], saved[f"{layout}_other"]
                        self.assertEqual(told.shape, (report[layout]["rows"], 4, 6))
                        self.assertEqual(shown.shape, (report[layout]["rows"], 4, 4))
                        for q, pair in enumerate(pointtrack.PAIR_FRAMES):
                            moves = report[layout]["clock"][str(pair)]["move"]
                            for told_frames in range(1, 7):
                                moved = np.nanmean(told[:, q, told_frames - 1] - saved[f"{layout}_prediction"][:, q, q])
                                self.assertAlmostEqual(float(moved), moves[str(told_frames)], places=4)
            # with the other partitions: the clock numbers get their ranges too
            dealt = self._run(root, ["--false-clock", "--partitions", "2", "--tag", "dealt"], encoder=_Clocked(True))
            for layout in ("alone", pointtrack.MOTION):
                numbers = dealt[layout]["partitions"]["numbers"]
                self.assertEqual(set(numbers), set(pointtrack.headline(dealt[layout])))
                self.assertIn("clock share over all times, pair 4", numbers)
                self.assertIn("frame share at the readout's time, pair 6", numbers)
            self.assertEqual((root / "out" / "g0_pointtrack_run_latest_check.json").read_bytes(), full)
            self.assertEqual(
                sorted(path.name for path in (root / "out").glob("*.json")),
                [
                    f"g0_pointtrack_run_latest_{tag}.json"
                    for tag in ("check", "clockgrid_check", "clockgrid_dealt", "timed")
                ],
            )

    def test_the_command_can_deal_the_videos_into_folds_other_ways(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            plain = self._run(root, ["--tag", "plain"])
            analyse = mock.Mock(wraps=pointtrack.analyse)
            with mock.patch.object(pointtrack, "analyse", analyse):
                report = self._run(root, ["--partitions", "3", "--tag", "dealt"])
            # the clip and its three places, then the lone tokens with and without the first-frame
            # feature, each followed by its three other partitions
            self.assertEqual(analyse.call_count, 4 + 2 * (1 + 3))
            self.assertEqual(report["settings"]["partitions"], 3)
            self.assertEqual(plain["settings"]["partitions"], 0)
            self.assertNotIn("partitions", report["clip"])
            self.assertNotIn("partitions", plain["alone"])
            names = [f"clip{v}" for v in range(6)]
            by_name = pointtrack.fold_of(names)
            folds, subtracted = [], []
            for call in analyse.call_args_list:
                rows, fold = call.args[:2]
                subtracted.append(pointtrack.STATIC not in rows["x"])
                per_video = {int(v): set(fold[rows["video"] == v].tolist()) for v in np.unique(rows["video"])}
                self.assertTrue(all(len(found) == 1 for found in per_video.values()))  # a video is in one fold
                folds.append(tuple(per_video[v].pop() for v in sorted(per_video)))
            as_named = tuple(by_name[name] for name in names)
            self.assertEqual([found == as_named for found in folds], [True] * 5 + [False] * 3 + [True] + [False] * 3)
            self.assertEqual(folds[5:8], folds[9:12])  # the same partitions with and without the first-frame feature
            self.assertEqual(len(set(folds[5:8])), 3)
            # the other partitions analyse the rows of their layout: without the first-frame feature where it was taken off
            self.assertEqual(subtracted, [True] * 4 + [False] * 4 + [True] * 4)
            again = [pointtrack.analyse(*call.args, **call.kwargs)[0] for call in analyse.call_args_list]
            for layout, calls in (("alone", again[5:8]), (pointtrack.MOTION, again[9:12])):
                for name, value in report[layout]["partitions"]["numbers"].items():
                    drawn = [pointtrack.headline(other)[name] for other in calls]
                    drawn = [number for number in drawn if number == number]
                    if drawn:
                        self.assertAlmostEqual(value["low"], min(drawn), places=9, msg=name)
                        self.assertAlmostEqual(value["high"], max(drawn), places=9, msg=name)
                        self.assertAlmostEqual(value["mean"], float(np.mean(drawn)), places=9, msg=name)
                        if len(set(drawn)) == 3:
                            self.assertLess(value["low"], value["mean"])
                            self.assertLess(value["mean"], value["high"])
            with self.assertRaisesRegex(SystemExit, "0 or more"):
                self._run(root, ["--partitions", "-1", "--tag", "negative"])
            self.assertFalse((root / "out" / "g0_pointtrack_run_latest_negative.json").exists())
            # a failure in the repeat does not lose the run
            with mock.patch.object(pointtrack, "fold_draw", side_effect=RuntimeError("no draw")):
                kept = self._run(root, ["--partitions", "2", "--tag", "kept"])
            self.assertIn("no draw", kept["alone"]["partitions"]["error"])
            self.assertEqual(kept["alone"]["readout"], plain["alone"]["readout"])
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_kept.json").exists())
            for layout in ("alone", pointtrack.MOTION):
                found = report[layout]["partitions"]
                self.assertEqual(found["draws"], 3)
                self.assertEqual(set(found["numbers"]), set(pointtrack.headline(report[layout])))
                for name, value in found["numbers"].items():
                    self.assertEqual(value["by_name"], pointtrack.headline(plain[layout])[name], name)
                    if value["low"] == value["low"]:
                        self.assertLessEqual(value["low"], value["mean"] + 1e-12)
                        self.assertLessEqual(value["mean"], value["high"] + 1e-12)
                # the analysis under the folds by name is the one reported
                self.assertEqual(report[layout]["readout"], plain[layout]["readout"])

    def test_the_false_clock_command_tells_a_follower_from_a_code_of_what_is_shown(self):
        """From the pixels to the report: an encoder that stretches the move
        it sees by the time it is told has clock share 1, frame share 1 and
        no slope over the pairs; one that reports the move it sees has clock
        share 0, frame share 1 and slope 1."""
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
                for pair in pointtrack.PAIR_FRAMES:  # the pair test is the frames less the clock
                    entry = clock[str(pair)]
                    rebuilt = entry["frames"]["slope"]["value"] - entry["pairs"]["slope"]["value"]
                    self.assertAlmostEqual(rebuilt, part["readout"][str(pair)]["slope"]["value"], places=6)
                self.assertAlmostEqual(clock["6"]["frames"]["share"]["value"], 1.0, delta=0.1, msg=f"{layout} {follows}")
                if follows:
                    for key in ("all", "pairs", "first"):
                        self.assertAlmostEqual(clock["6"][key]["share"]["value"], 1.0, delta=0.1, msg=f"{layout} {key}")
                    self.assertAlmostEqual(clock["6"]["steps"]["2-3"]["share"]["value"], 1.0, delta=0.1)
                    self.assertGreater(clock["6"]["move"]["3"], 0.8)  # told half the time: twice the move
                    self.assertGreater(clock["4"]["all"]["slope"]["value"], 0.5)
                    self.assertAlmostEqual(pairs["share"]["value"], 0.0, delta=0.05)
                    for pair, several in pointtrack.told_cells().items():
                        for told in several:
                            moved = clock[str(pair)]["move"][str(told)]
                            self.assertGreater(-moved * np.log2(told / pair), 0.0, f"{layout} pair {pair} told {told}")
                else:
                    for pair in pointtrack.PAIR_FRAMES:
                        self.assertAlmostEqual(clock[str(pair)]["all"]["slope"]["value"], 0.0, places=6)
                    self.assertAlmostEqual(pairs["share"]["value"], 1.0, delta=0.1)
                    self.assertGreater(pairs["slope"]["value"], 0.8)

    def test_the_past_clip_command_tells_a_rescaler_from_a_code_of_what_is_shown(self):
        """From the pixels to the report, on the clip that ends at the token:
        an encoder that stretches the move it sees by the time it is told
        has share 0 there, one that reports the move it sees share 1."""
        data = _dot_file(n_videos=10, n_frames=64)
        for follows in (True, False):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                root = Path(tmp)
                report = self._run(root, ["--layouts", "past"], data=data, size="256", encoder=_BlobSpeed(follows))
                self.assertTrue((root / "out" / "g0_pointtrack_run_latest_past.json").exists())
            self.assertEqual(report["settings"]["layouts"], ["past"])
            self.assertEqual(report["settings"]["past_frames_before_the_token"], 36)
            self.assertNotIn("clip", report)
            self.assertIsNone(report[pointtrack.MOTION])
            part = report["past"]
            self.assertEqual(part["videos"], 10)
            self.assertEqual(part["rows"], 10 * (64 - 6 - 36))  # a label at every frame with 36 before it and 6 after
            self.assertNotIn("by_place", part)
            self.assertAlmostEqual(part["readout"]["6"]["share"]["value"], 0.0 if follows else 1.0, delta=0.1)
            if not follows:
                self.assertGreater(part["readout"]["6"]["slope"]["value"], 0.8)

    def test_the_past_clip_command_leaves_the_full_run_alone(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            self._run(root, ["--tag", "check"])
            full = (root / "out" / "g0_pointtrack_run_latest_check.json").read_bytes()
            encoder = _Clocked(True)
            report = self._run(root, ["--layouts", "past", "--tag", "check"], encoder=encoder)
            self.assertEqual(encoder.lengths, {8})  # neither lone tokens nor clips of sixteen frames
            self.assertEqual((root / "out" / "g0_pointtrack_run_latest_check.json").read_bytes(), full)
            written = root / "out" / "g0_pointtrack_run_latest_past_check.json"
            self.assertEqual(json.loads(written.read_text())["past"]["rows"], report["past"]["rows"])
            self.assertGreater(report["past"]["rows"], 0)
            with np.load(root / "out" / "g0_pointtrack_run_latest_past_check_rows.npz") as saved:
                self.assertEqual(saved["past_prediction"].shape, (report["past"]["rows"], 4, 4))
                self.assertGreaterEqual(saved["past_frame"].min(), 36)
                self.assertTrue((saved["past_position"] == 3).all())
            self.assertIn("past (the token last in a clip at an even frame rate): ", pointtrack.format_table(report))
            # another shape of the clip, and other layouts with it, go to files of their own
            encoder = _Clocked(True)
            other = self._run(root, ["--layouts", "past", "--past-tokens", "8", "--past-stride", "1"], encoder=encoder)
            self.assertEqual(encoder.lengths, {16})
            self.assertEqual(other["settings"]["past_frames_before_the_token"], 42)
            self.assertLess(other["past"]["rows"], report["past"]["rows"])
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_past_tokens8stride1.json").exists())
            encoder = _Clocked(True)
            both = self._run(root, ["--layouts", "alone", "past", "--partitions", "2"], encoder=encoder)
            self.assertEqual(encoder.lengths, {2, 8})
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_alone-past.json").exists())
            for layout in ("alone", "past", pointtrack.MOTION):
                self.assertEqual(both[layout]["partitions"]["draws"], 2)
            self.assertEqual(both["past"]["rows"], report["past"]["rows"])
            # asked for by name, the usual two are the full run
            usual = self._run(root, ["--layouts", "clip", "alone", "--tag", "check"])
            self.assertEqual(usual["settings"]["layouts"], ["clip", "alone"])
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_check.json").exists())
            loaded = mock.Mock(side_effect=AssertionError("no encoder is to be loaded"))
            with mock.patch.object(run, "load_encoder", loaded):
                for extra, message in (
                    (["--layouts", "past", "--past-stride", "3"], "training drew"),
                    (["--layouts", "past", "--past-tokens", "1"], "at least one token"),
                    (["--layouts", "past", "past"], "each layout once"),
                ):
                    with self.assertRaisesRegex(SystemExit, message):
                        run.main(["pointtrack", "--run", "r", "--tapvid", str(root / "tapvid.pkl"), "--out", str(root), *extra])
            with self.assertRaisesRegex(SystemExit, "lone tokens only"):
                self._run(root, ["--false-clock", "--layouts", "past"], encoder=_Clocked(True))
            self._run(root, ["--false-clock", "--layouts", "alone", "--tag", "named"], encoder=_Clocked(True))
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_clockgrid_named.json").exists())

    def test_the_rows_command_reads_a_false_clock_run_without_an_encoder(self):
        data = _dot_file(n_videos=10)
        for follows in (True, False):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                root = Path(tmp)
                self._run(root, ["--false-clock"], data=data, size="256", encoder=_BlobSpeed(follows))
                saved = root / "out" / "g0_pointtrack_run_latest_clockgrid_rows.npz"
                loaded = mock.Mock(side_effect=AssertionError("no encoder is to be loaded"))
                with mock.patch.object(run, "load_encoder", loaded):
                    found = run.main(["pointtrack-rows", str(saved), "--bins", "2"])[str(saved)]
                    with self.assertRaisesRegex(SystemExit, "_rows.npz"):
                        run.main(["pointtrack-rows", str(root / "out" / "g0_pointtrack_run_latest_clockgrid.json")])
                written = json.loads((root / "out" / "g0_pointtrack_run_latest_clockgrid_bymotion.json").read_text())
                self.assertEqual(set(found), {"alone", pointtrack.MOTION})
                self.assertEqual(written["alone"]["bins"], 2)
                self.assertEqual(written["rows"], os.path.abspath(saved))
                for layout in found:
                    entry = found[layout]["pairs"]["6"]
                    self.assertEqual(written[layout]["pairs"]["6"]["rows"], entry["rows"])
                    self.assertEqual(len(entry["parts"]), 2)
                    for part in entry["parts"]:
                        self.assertAlmostEqual(part["response"]["all"]["value"], 1.0 if follows else 0.0, delta=0.1)
                    self.assertAlmostEqual(entry["fast_less_slow"]["all"]["value"], 0.0, delta=0.1)
                # a run without false clocks has nothing for it
                self._run(root, ["--tag", "plain"], data=data, size="256", encoder=_BlobSpeed(follows))
                with self.assertRaisesRegex(SystemExit, "no answers under false clocks"):
                    run.main(["pointtrack-rows", str(root / "out" / "g0_pointtrack_run_latest_plain_rows.npz")])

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

    def test_the_reference_command_with_a_clock(self):
        """Blobs that move steadily: every conversion follows the clock
        exactly, what was there before does not change, and the result has a
        name of its own."""
        data = _dot_file("xy")
        for record in data.values():
            record["occluded"][:, 5::16] = True
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            path = root / "tapvid.pkl"
            with open(path, "wb") as handle:
                pickle.dump(data, handle)
            argv = ["reference", "--tapvid", str(path), "--out", str(root / "out")]
            plain = run.main(argv)
            self.assertNotIn("clock", plain)
            tables = mock.Mock(wraps=pointtrack.conversion_table)
            splits = mock.Mock(wraps=pointtrack.by_motion)
            with mock.patch.object(pointtrack, "CONVERSION_ROWS", 5), mock.patch.object(pointtrack, "CONVERSION_VIDEOS", 1):
                with mock.patch.object(pointtrack, "conversion_table", tables), mock.patch.object(pointtrack, "by_motion", splits):
                    report = run.main(argv + ["--clock"])
            for kind in pointtrack.REFERENCES:
                self.assertEqual(json.dumps(report[kind], sort_keys=True), json.dumps(plain[kind], sort_keys=True))
            # a point is not read in a frame it is hidden in
            squares = tables.call_args.args[1]
            for name, record in data.items():
                np.testing.assert_array_equal(np.isnan(squares[name]).all(axis=2), record["occluded"])
                np.testing.assert_array_equal(np.isnan(squares[name]).any(axis=2), record["occluded"])
            self.assertEqual(splits.call_count, 3)
            by_name = pointtrack.fold_of(sorted(data))
            for call in splits.call_args_list:
                arrays = call.args[0]
                np.testing.assert_array_equal(arrays["alone_fold"], [by_name[f"dot{v}"] for v in arrays["alone_video"]])
            for kind in pointtrack.CONVERSIONS:
                part = report["clock"][kind]
                self.assertLess(part["error"]["6"]["1"]["value"], 0.05)
                self.assertEqual(set(part["by_motion"]["unsupported"]), {"1", "2", "4", "6"})
                for entry in part["by_motion"]["pairs"].values():
                    self.assertAlmostEqual(entry["whole"]["all"]["share"]["value"], 1.0, delta=0.05, msg=kind)
            self.assertEqual(report["clock"]["steady"]["correction"]["0"], {})
            self.assertEqual(set(report["clock"]["all points"]["correction"]["0"]), {"1", "2", "3", "4", "5", "6"})
            self.assertEqual(
                sorted(f.name for f in (root / "out").iterdir()),
                ["g0_pointtrack_reference.json", "g0_pointtrack_reference_clock.json"],
            )
            written = json.loads((root / "out" / "g0_pointtrack_reference_clock.json").read_text())
            self.assertEqual(set(written["clock"]), {"learned_from", *pointtrack.CONVERSIONS})

    def test_labels_at_every_nth_frame_and_a_folder_of_unpacked_videos(self):
        """`--every 3` analyses exactly the rows of the full run whose label
        starts at a multiple of 3 frames, and a folder `tapvid.unpack` wrote
        gives what the file it was written from gives."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            path = root / "tapvid.pkl"
            with open(path, "wb") as handle:
                pickle.dump(_dot_file("xy"), handle)
            tapvid.unpack([str(path)], str(root / "folder"), out=lambda line: None)
            reports, rows = {}, {}
            for source in (path, root / "folder"):
                for every in (1, 3):
                    argv = ["reference", "--tapvid", str(source), "--out", str(root / "out" / source.name), "--tag", "check"]
                    analyse = mock.Mock(wraps=pointtrack.analyse)
                    with mock.patch.object(run, "load_encoder", side_effect=AssertionError("no encoder is needed")):
                        with mock.patch.object(pointtrack, "analyse", analyse):
                            reports[source.name, every] = run.main(argv + (["--every", "3"] if every == 3 else []))
                    seen = analyse.call_args_list[0].args[0]
                    rows[source.name, every] = np.stack([seen["video"], seen["point"], seen["frame"]], axis=1)
                    self.assertEqual(reports[source.name, every]["settings"]["labels_at_every_nth_frame"], every)
            full, third = rows["tapvid.pkl", 1], rows["tapvid.pkl", 3]
            self.assertTrue((third[:, 2] % 3 == 0).all())
            self.assertFalse((full[:, 2] % 3 == 0).all())
            np.testing.assert_array_equal(third, full[full[:, 2] % 3 == 0])  # those rows, in that order, and no other
            self.assertEqual(
                sum(c["moving"] for c in reports["tapvid.pkl", 3]["videos"].values()), len(third)
            )
            self.assertEqual(sum(c["moving"] for c in reports["tapvid.pkl", 1]["videos"].values()), len(full))
            self.assertTrue((root / "out" / "tapvid.pkl" / "g0_pointtrack_reference_every3_check.json").exists())
            self.assertTrue((root / "out" / "tapvid.pkl" / "g0_pointtrack_reference_check.json").exists())
            for every in (1, 3):
                np.testing.assert_array_equal(rows["folder", every], rows["tapvid.pkl", every])
                one, other = reports["tapvid.pkl", every], reports["folder", every]
                self.assertEqual(one["videos"], other["videos"])
                self.assertEqual(one["settings"]["point_order"], other["settings"]["point_order"])
                for kind in pointtrack.REFERENCES:
                    self.assertEqual(json.dumps(one[kind], sort_keys=True), json.dumps(other[kind], sort_keys=True))
            with self.assertRaisesRegex(SystemExit, "--every"):
                run.main(["reference", "--tapvid", str(path), "--out", str(root / "out"), "--every", "0"])

    def test_every_nth_frame_with_an_encoder_names_its_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            full = self._run(root, ["--layouts", "alone"])
            third = self._run(root, ["--layouts", "alone", "--every", "4"])
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_alone_every4.json").exists())
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_alone.json").exists())  # not overwritten
            with np.load(root / "out" / "g0_pointtrack_run_latest_alone_every4_rows.npz") as saved:
                frames = saved["alone_frame"]
                kept = np.stack([saved["alone_video"], saved["alone_point"], frames], axis=1)
            with np.load(root / "out" / "g0_pointtrack_run_latest_alone_rows.npz") as saved:
                every = np.stack([saved["alone_video"], saved["alone_point"], saved["alone_frame"]], axis=1)
            self.assertTrue(len(frames) and (frames % 4 == 0).all())
            np.testing.assert_array_equal(kept, every[every[:, 2] % 4 == 0])
            self.assertEqual(third["settings"]["labels_at_every_nth_frame"], 4)
            self.assertEqual(full["settings"]["labels_at_every_nth_frame"], 1)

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

    def test_pairs_that_end_at_the_label_are_read_from_the_pixels_to_the_report(self):
        """`--anchor last`: on videos of one blob, an encoder that reports the
        move it sees between its two frames has share 1 and one that stretches
        it by its clock share 0, the rows are the labels with 6 frames before
        them, and the token of every row is where the blob is at the frame
        the pairs END at."""
        data = _dot_file(n_videos=10)
        for follows in (True, False):
            kept = {}

            def collect(*args, **kwargs):
                kept["anchor"] = kwargs.get("anchor")
                return pointtrack_collect(*args, **kwargs)

            pointtrack_collect = pointtrack.collect
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
                root = Path(tmp)
                with mock.patch.object(pointtrack, "collect", collect):
                    report = self._run(root, ["--anchor", "last"], data=data, size="256", encoder=_BlobSpeed(follows))
                self.assertEqual(sorted(path.name for path in (root / "out").iterdir()), [
                    "g0_pointtrack_run_latest_anchorlast_alone.json",
                    "g0_pointtrack_run_latest_anchorlast_alone_rows.npz",
                ])  # fmt: skip
                with np.load(root / "out" / "g0_pointtrack_run_latest_anchorlast_alone_rows.npz") as saved:
                    arrays = {key: saved[key] for key in saved.files}
            self.assertEqual(kept["anchor"], "last")
            self.assertEqual(report["settings"]["pairs_share_their"], "last frame")
            self.assertEqual(report["settings"]["frames_point_must_be_seen_in"], [0, -1, -2, -4, -6])
            self.assertEqual(report["settings"]["layouts"], ["alone"])
            self.assertNotIn("clip", report)
            part = report["alone"]
            self.assertEqual(part["rows"], 10 * (56 - 6))  # a label at every frame with 6 before it
            self.assertEqual(int(arrays["alone_frame"].min()), 6)
            self.assertEqual(int(arrays["alone_frame"].max()), 55)
            self.assertAlmostEqual(part["readout"]["6"]["share"]["value"], 0.0 if follows else 1.0, delta=0.1)
            if not follows:
                self.assertGreater(part["readout"]["6"]["slope"]["value"], 0.8)
            # the label is the move over the 6 frames that END at the row's frame
            names = sorted(data)
            for v, name in enumerate(names):
                centre = data[name]["points"][0].astype(np.float64) * np.array([455.0, 256.0]) - np.array([99.0, 0.0])
                rows = arrays["alone_video"] == v
                frame = arrays["alone_frame"][rows]
                moved = centre[frame] - centre[frame - 6]
                np.testing.assert_allclose(arrays["alone_dx"][rows], moved[:, 0], atol=1e-3)
                np.testing.assert_allclose(arrays["alone_dy"][rows], moved[:, 1], atol=1e-3)

    def test_pairs_that_end_at_the_label_feed_the_frames_before_it(self):
        """With `--anchor last` the token of a row holds the blob in the LATER
        frame of every pair (the frame of the label) and, when the pair is
        wide, no longer in the earlier one; the full run's files are left."""
        data = _dot_file(n_videos=6)
        kept = {}

        def collect(*args, **kwargs):
            kept["out"] = pointtrack_collect(*args, **kwargs)
            return kept["out"]

        pointtrack_collect = pointtrack.collect
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            self._run(root, data=data, size="256")
            full = (root / "out" / "g0_pointtrack_run_latest.json").read_bytes()
            with mock.patch.object(pointtrack, "collect", collect):
                self._run(root, ["--anchor", "last", "--layouts", "alone", "past"], data=data, size="256")
            self.assertEqual((root / "out" / "g0_pointtrack_run_latest.json").read_bytes(), full)
            self.assertTrue((root / "out" / "g0_pointtrack_run_latest_anchorlast_alone-past.json").exists())
            with self.assertRaisesRegex(SystemExit, 'layout "clip" is not built'):
                self._run(root, ["--anchor", "last", "--layouts", "clip"], data=data, size="256")
        for layout, least in (("alone", 6), ("past", 42)):
            rows = kept["out"][layout]
            self.assertEqual(int(rows["frame"].min()), least, layout)
            for pair in pointtrack.PAIR_FRAMES:
                first, second = rows["x"][pair][:, 0], rows["x"][pair][:, 1]  # `_FirstAndSecond`: grey of the patch
                # black is about -2 after normalising: the blob's centre is in the row's patch at the later frame
                self.assertGreater(float((second > -1.9).mean()), 0.99, f"{layout} {pair}")
            # 6 frames earlier the blob (25 px, 0.4 to 1.3 px a frame in the square) covers less of that patch
            self.assertLess(float(rows["x"][6][:, 0].mean()), float(rows["x"][6][:, 1].mean()), layout)
            self.assertLess(float(rows["x"][6][:, 0].mean()), float(rows["x"][1][:, 0].mean()), layout)
        twice = kept["out"]["alone"]["x"][pointtrack.STATIC]
        np.testing.assert_array_equal(twice[:, 0], twice[:, 1])  # the frame of the label, twice
        np.testing.assert_array_equal(twice[:, 1], kept["out"]["alone"]["x"][6][:, 1])

    def test_a_token_per_frame_with_pairs_that_end_at_the_label(self):
        """`_EachFrame`'s later-frame token is `_FirstAndSecond`'s token, with
        `--anchor last` as without; and the still command then also gives how
        far a token moves between pairs."""

        def arrays(path):
            with np.load(path) as saved:
                return {key: saved[key] for key in saved.files}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            pair, frame = Path(tmp) / "pair", Path(tmp) / "frame"
            data = _with_still_points(_moving_patch_file(n_frames=60))
            reports = {}
            for root, encoder, tubelet in ((pair, None, 2), (frame, _EachFrame(), 1)):
                root.mkdir()
                reports[root] = [
                    self._run(root, ["--anchor", "last"], data=data, size="64", encoder=encoder, tubelet=tubelet),
                    self._still(root, ["--anchor", "last"], encoder=encoder, tubelet=tubelet),
                ]
            for name in (
                "g0_pointtrack_run_latest_anchorlast_alone_rows.npz",
                "g0_pointtrack_run_latest_anchorlast_still_rows.npz",
            ):
                a, b = arrays(pair / "out" / name), arrays(frame / "out" / name)
                self.assertEqual(sorted(a), sorted(b))
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            for report in reports[frame]:
                self.assertIn("in that frame", report["settings"]["per_frame_tokens"]["token_read"])
            first = self._run(frame, ["--layouts", "alone"], data=data, size="64", encoder=_EachFrame(), tubelet=1)
            self.assertIn("in the first", first["settings"]["per_frame_tokens"]["token_read"])
            still = reports[pair][1]
            self.assertEqual(still["settings"]["pairs_share_their"], "last frame")
            self.assertEqual(still["shown"], ["1", "2", "4", "6", "last frame twice"])
            rows = arrays(pair / "out" / "g0_pointtrack_run_latest_anchorlast_still_rows.npz")
            self.assertEqual(set(rows["point"][rows["still"]]), {5, 6, 7})
            self.assertGreaterEqual(int(rows["frame"].min()), 6)
            between = still["between_pairs"]
            self.assertEqual(between["shown"], [0, 1, 2, 4, 6])
            self.assertEqual(between["counts"]["still_rows"], int(rows["still"].sum()))
            self.assertEqual(between["counts"]["moving_rows"], int((~rows["still"]).sum()))
            self.assertEqual(len(between["moving"]), 10)
            # a point on the sliding square: its patch is another picture 6 frames (12 px) earlier.  A still
            # point: mostly background, the same in every frame
            self.assertGreater(between["moving"]["1-6"]["value"], 4 * between["still"]["1-6"]["value"])
            self.assertGreater(between["moving_less_still"]["1-6"]["low"], 0.0)
            # asked for, the same command also splits that measure, in a file of its own
            for root, encoder, tubelet in ((pair, None, 2), (frame, _EachFrame(), 1)):
                parted = self._still(root, ["--anchor", "last", "--frame-means"], encoder=encoder, tubelet=tubelet)
                name = "g0_pointtrack_run_latest_anchorlast_still_framemeans.json"
                self.assertTrue((root / "out" / name).exists())
                self.assertEqual(parted["between_pairs"], reports[root][1]["between_pairs"])
                parts = parted["between_pairs_parts"]
                self.assertEqual(sorted(parts), ["frame_mean", "of_the_whole", "rest"])
                self.assertEqual(list(parts["rest"]["moving"]), list(between["moving"]))
                self.assertEqual(parts["rest"]["counts"], parted["between_pairs"]["counts"])
                scale = parted["between_pairs"]["scale_squared_distance_between_videos"]
                self.assertAlmostEqual(parts["rest"]["scale_squared_distance_between_videos"], scale, places=6)
                # one small square slides over a frame of 16 patches: the mean of the frame hardly follows it
                self.assertLess(parts["of_the_whole"]["moving"]["1-6"], 0.2)
                rest, shared = (parts[part]["moving"]["1-6"]["value"] for part in ("rest", "frame_mean"))
                self.assertGreater(rest, 4 * shared)
                self.assertNotIn("between_pairs_parts", reports[root][1])
            both = [json.loads((root / "out" / name).read_text())["between_pairs_parts"] for root in (pair, frame)]
            for key in both[0]["rest"]["moving"]:
                for part in ("frame_mean", "rest"):
                    one, two = (b[part]["moving"][key]["value"] for b in both)
                    self.assertAlmostEqual(one, two, places=6, msg=f"{part} {key}")
            # without `--anchor` the still command writes its own file and the same measure
            plain = self._still(pair)
            self.assertTrue((pair / "out" / "g0_pointtrack_run_latest_still.json").exists())
            self.assertEqual(plain["shown"][-1], pointtrack.TWICE)
            self.assertIn("between_pairs", plain)


class PairsThatEndAtTheLabel(unittest.TestCase):
    """`anchor="last"`: the pairs of a label are (s - pair, s)."""

    def test_the_labels_are_those_of_the_video_played_backwards(self):
        rng = np.random.default_rng(3)
        for n_frames in (9, 20, 41):
            points, occluded = _random_tracks(rng, 12, n_frames)
            last = pointtrack.labels_of(points, occluded, *FRAME, SIZE, PATCH, anchor="last")
            mirror = pointtrack.labels_of(points[:, ::-1], occluded[:, ::-1], *FRAME, SIZE, PATCH)
            self.assertGreater(len(last["frame"]), 20)
            self.assertEqual(last["frame"].tolist(), sorted(last["frame"].tolist()))  # by frame, then by point
            self.assertGreaterEqual(int(last["frame"].min()), 6)
            got = {(int(p), int(f)): i for i, (p, f) in enumerate(zip(last["point"], last["frame"]))}
            want = {(int(p), n_frames - 1 - int(f)): i for i, (p, f) in enumerate(zip(mirror["point"], mirror["frame"]))}
            self.assertEqual(set(got), set(want))
            a, b = np.array([got[key] for key in sorted(got)]), np.array([want[key] for key in sorted(got)])
            np.testing.assert_allclose(last["dx"][a], -mirror["dx"][b])  # backwards, the move is the other way
            np.testing.assert_allclose(last["dy"][a], -mirror["dy"][b])
            np.testing.assert_array_equal(last["token"][a], mirror["token"][b])  # the patch at the shared frame
            np.testing.assert_array_equal(last["moving"][a], mirror["moving"][b])

    def test_a_label_is_the_move_over_the_six_frames_before_it(self):
        tracks = np.stack([_line((10, 20), (1, 0)), _line((30, 55), (0, 1))])
        occluded = np.zeros(tracks.shape[:2], dtype=bool)
        labels = pointtrack.labels_of(tracks, occluded, SIZE, SIZE, SIZE, PATCH, anchor="last")
        # 12 frames leave ends 6 to 11; the second point leaves at the bottom (y = 55 + s >= 64) from s = 9 on
        got = sorted(zip(labels["point"].tolist(), labels["frame"].tolist()))
        self.assertEqual(got, [(0, f) for f in range(6, 12)] + [(1, f) for f in range(6, 9)])
        at = (labels["point"] == 0) & (labels["frame"] == 9)
        np.testing.assert_allclose(labels["dx"][at], 6.0)
        np.testing.assert_allclose(labels["dy"][at], 0.0)
        self.assertEqual(labels["token"][at].tolist(), [1 * GRID + 1])  # at frame 9: x = 19, y = 20
        np.testing.assert_allclose(labels["dy"][labels["point"] == 1], 6.0)
        # hidden in one of the frames s, s-1, s-2, s-4, s-6: no label; hidden at s-3 or s-5: kept
        for hidden, lost in ((4, {6, 8, 10}), (9, {9, 10, 11})):
            occluded = np.zeros(tracks.shape[:2], dtype=bool)
            occluded[0, hidden] = True
            kept = pointtrack.labels_of(tracks, occluded, SIZE, SIZE, SIZE, PATCH, anchor="last")
            self.assertEqual(set(kept["frame"][kept["point"] == 0].tolist()), set(range(6, 12)) - lost, hidden)
        self.assertEqual(len(pointtrack.labels_of(tracks[:, :6], occluded[:, :6], SIZE, SIZE, SIZE, PATCH, anchor="last")["frame"]), 0)
        for call in (
            lambda: pointtrack.labels_of(tracks, occluded, SIZE, SIZE, SIZE, PATCH, anchor="middle"),
            lambda: pointtrack.collect(_telling_student, [], None, True, GRID * GRID, anchor="middle"),
        ):
            with self.assertRaisesRegex(ValueError, "the frame the pairs share"):
                call()

    LENGTHS = (34, 49, 50, 55, 70)

    def _collect(self, layouts, **kw):
        rng = np.random.default_rng(0)
        self.videos = []
        for v, n_frames in enumerate(self.LENGTHS):
            points, occluded = _random_tracks(rng, 10, n_frames)
            self.videos.append((f"v{v}", pointtrack.labels_of(points, occluded, *FRAME, SIZE, PATCH, anchor="last")))
        fed = []

        def student(clip, times):
            fed.extend(clip[:, 0, :, 0, 0].tolist())
            return _telling_student(clip, times)

        load = lambda name: _telling_frames(int(name[1:]), self.LENGTHS[int(name[1:])])  # noqa: E731
        collected = pointtrack.collect(
            student, self.videos, load, True, GRID * GRID, batch_size=3, layouts=layouts, anchor="last", **kw
        )
        return collected, fed

    def _labels(self, collected, rows):
        index = {}
        for v, (_, labels) in enumerate(self.videos):
            for i in np.flatnonzero(labels["moving"]):
                index[(v, int(labels["point"][i]), int(labels["frame"][i]))] = i
        video = np.array([int(collected["videos"][v][1:]) for v in rows["video"]])
        keys = list(zip(video.tolist(), rows["point"].tolist(), rows["frame"].tolist()))
        token = np.array([self.videos[v][1]["token"][index[(v, p, f)]] for v, p, f in keys])
        return video, token, index, keys

    def test_a_token_fed_alone_is_the_pair_that_ends_at_its_label(self):
        collected, fed = self._collect(("alone",))
        rows = collected["alone"]
        self.assertIsNone(collected["clip"])
        video, token, index, keys = self._labels(collected, rows)
        self.assertEqual(set(keys), set(index))  # every moving label, once
        self.assertEqual(len(keys), len(index))
        self.assertEqual(set(rows["x"]), {0, 1, 2, 4, 6})
        for pair, x in rows["x"].items():
            where = f"pair {pair}"
            np.testing.assert_allclose(x[:, 0], rows["frame"] - pair, err_msg=where)  # the frame before
            np.testing.assert_allclose(x[:, 1], rows["frame"], err_msg=where)  # the frame of the label, last
            np.testing.assert_allclose(x[:, 2], video, err_msg=where)
            np.testing.assert_allclose(x[:, 3], token, err_msg=where)
            told = (6 if pair == pointtrack.STATIC else pair) / 24.0
            np.testing.assert_allclose(x[:, 4], 0.0, atol=1e-6, err_msg=where)
            np.testing.assert_allclose(x[:, 5], told, atol=1e-6, err_msg=where)
        self.assertGreaterEqual(min(min(clip) for clip in fed), 0.0)
        self.assertTrue(all(len(clip) == 2 and clip[0] <= clip[1] for clip in fed))
        # a false clock changes the time told and nothing else: the same two frames, ending at the label
        told, _ = self._collect(("alone",), told={6: (3,), 2: (5,)})
        for pair, frames_told in ((6, 3), (2, 5)):
            x = told["alone"]["x_told"][pair][frames_told]
            np.testing.assert_array_equal(x[:, :4], told["alone"]["x"][pair][:, :4])
            np.testing.assert_allclose(x[:, 0], told["alone"]["frame"] - pair)
            np.testing.assert_allclose(x[:, 5], frames_told / 24.0, atol=1e-6)

    def test_the_mean_over_the_patches_of_the_frame_read_is_kept_when_asked_for(self):
        """The stand-in's token holds its frames, its video, its own number
        among the patches and the times told: the mean over the patches of a
        frame has the same frames, video and times, and the middle patch."""
        collected, _ = self._collect(("alone",), frame_means=True)
        rows = collected["alone"]
        self.assertEqual(set(rows["mean"]), set(rows["x"]))
        for pair, mean in rows["mean"].items():
            x = rows["x"][pair]
            self.assertEqual(mean.shape, x.shape)
            self.assertEqual(mean.dtype, np.float32)
            np.testing.assert_allclose(mean[:, [0, 1, 2, 4, 5]], x[:, [0, 1, 2, 4, 5]], atol=1e-5, err_msg=f"{pair}")
            np.testing.assert_allclose(mean[:, 3], (GRID * GRID - 1) / 2.0, atol=1e-5)
        self.assertGreater(len(set(rows["x"][6][:, 3].tolist())), 1)  # the rows are of several patches
        plain, _ = self._collect(("alone",))
        self.assertNotIn("mean", plain["alone"])
        for pair in rows["x"]:
            np.testing.assert_array_equal(plain["alone"]["x"][pair], rows["x"][pair])
        behind, _ = self._collect(("past",), frame_means=True)  # the means are of tokens fed alone
        self.assertNotIn("mean", behind["past"])

    def test_the_past_clip_ends_at_the_frame_of_the_label(self):
        for tokens, stride in ((4, 2), (3, 2)):
            collected, fed = self._collect(("past",), past=(tokens, stride))
            rows, fed = collected["past"], np.array(fed)
            video, token, index, keys = self._labels(collected, rows)
            reach = (tokens - 1) * stride * 6 + 6  # the clip of the widest pair, and that pair itself
            self.assertEqual(set(keys), {key for key in index if key[2] >= reach})
            self.assertEqual(len(keys), len(set(keys)))
            self.assertGreater(len(keys), 20)
            for pair, x in rows["x"].items():
                np.testing.assert_allclose(x[:, 0], rows["frame"] - pair)
                np.testing.assert_allclose(x[:, 1], rows["frame"])
                np.testing.assert_allclose(x[:, 3], token)
                np.testing.assert_allclose(x[:, 6], tokens - 1)  # the last time-step of its clip
            # every clip fed ends at its last frame, shows nothing later, and is at an even frame rate
            np.testing.assert_array_equal(fed.max(axis=1), fed[:, -1])
            self.assertGreaterEqual(fed.min(), 0.0)
            pairs = fed[:, -1] - fed[:, -2]
            self.assertEqual(set(pairs.tolist()), {1.0, 2.0, 4.0, 6.0})
            np.testing.assert_array_equal(np.diff(fed, axis=1), np.repeat(pairs[:, None], 2 * tokens - 1, axis=1))
            self.assertEqual(set(fed[:, -1].tolist()), set(float(key[2]) for key in keys))
        with self.assertRaisesRegex(ValueError, 'layout "clip" is not built'):
            self._collect(("alone", "clip"))

    def test_a_still_label_stays_put_in_the_frames_before_it(self):
        rng = np.random.default_rng(5)
        n_frames = 30
        points, occluded = _random_tracks(rng, 30, n_frames)
        points[::3] = points[::3, :1]  # every third point never moves
        last = pointtrack.labels_of(points, occluded, *FRAME, SIZE, PATCH, anchor="last")
        mirror = pointtrack.labels_of(points[:, ::-1], occluded[:, ::-1], *FRAME, SIZE, PATCH)
        still = pointtrack.still_labels(points, occluded, *FRAME, SIZE, "xy", last, keep=10**6, anchor="last")
        want = pointtrack.still_labels(points[:, ::-1], occluded[:, ::-1], *FRAME, SIZE, "xy", mirror, keep=10**6)
        self.assertGreater(int(still.sum()), 10)
        self.assertLess(int(still.sum()), len(still))
        got = set(zip(last["point"][still].tolist(), last["frame"][still].tolist()))
        self.assertEqual(got, set(zip(mirror["point"][want].tolist(), (n_frames - 1 - mirror["frame"][want]).tolist())))
        # by hand: a point that jumps between frames 9 and 10 is not still at a label whose 6 frames before it
        # hold the jump, and is at the others
        k = np.arange(20)[:, None]
        tracks = np.stack([
            np.array([[8.0, 8.0]]) + [0.0, 0.0] * k,  # 0: never moves
            np.array([[24.0, 40.0]]) + [1.0, 0.0] * k,  # 1: moves, so every frame has a moving label
            np.array([[56.0, 56.0]]) + np.where(k >= 10, 3.0, 0.0) * [1.0, 0.0],  # 2: jumps once
        ]) / 64.0  # fmt: skip
        hidden = np.zeros(tracks.shape[:2], dtype=bool)
        labels = pointtrack.labels_of(tracks, hidden, 64, 64, 64, 16, anchor="last")
        quiet = pointtrack.still_labels(tracks, hidden, 64, 64, 64, "xy", labels, anchor="last")
        frames_of = lambda point: set(labels["frame"][quiet & (labels["point"] == point)].tolist())  # noqa: E731
        self.assertEqual(frames_of(0), set(range(6, 20)))
        self.assertEqual(frames_of(1), set())
        self.assertEqual(frames_of(2), {6, 7, 8, 9, 16, 17, 18, 19})
        # read as pairs that START at the label, the same arrays give other frames
        forward = pointtrack.labels_of(tracks, hidden, 64, 64, 64, 16)
        ahead = pointtrack.still_labels(tracks, hidden, 64, 64, 64, "xy", forward)
        self.assertEqual(set(forward["frame"][ahead & (forward["point"] == 2)].tolist()), {0, 1, 2, 3, 10, 11, 12, 13})


def _between_rows(seed=0):
    """Rows whose token is a point's look plus, when it moves, the pair times
    the video's own step along one direction; a still row is its look plus one
    fixed offset whenever a second frame is shown."""
    rng = np.random.default_rng(seed)
    dim, per_video = 6, (7, 12, 5, 9)
    steps = (0.5, 1.0, 2.0, 0.0)  # video 3 does not follow the pair at all
    video, still, look = [], [], []
    for v, n in enumerate(per_video):
        for k in range(n):
            video.append(v), still.append(v != 0 and k % 3 == 0), look.append(rng.normal(0, 3.0, dim))
    video, still, look = np.array(video), np.array(still), np.array(look)
    along, offset = np.eye(dim)[0], 0.3 * np.eye(dim)[1]
    x = {}
    for pair in (0, 1, 2, 4, 6):
        moved = np.array(steps)[video][:, None] * pair * along
        x[pair] = (look + np.where(still[:, None], offset * (pair > 0), moved)).astype(np.float32)
    return {"video": video, "still": still, "x": x}, np.array(steps), look


class BetweenPairs(unittest.TestCase):
    def test_the_distance_is_a_mean_over_videos_as_a_share_of_the_distance_between_videos(self):
        rows, steps, look = _between_rows()
        report = pointtrack.between_pairs(rows, seed=4)
        other = np.random.default_rng(4).permutation(len(look))
        unrelated = rows["video"] != rows["video"][other]
        scale = np.square(rows["x"][6][unrelated] - rows["x"][6][other[unrelated]]).sum(axis=1).mean()
        self.assertAlmostEqual(report["scale_squared_distance_between_videos"], scale, places=4)
        self.assertEqual(report["rows_paired_with_another_video"], int(unrelated.sum()))
        self.assertEqual(report["shown"], [0, 1, 2, 4, 6])
        self.assertEqual(list(report["moving"]), ["0-1", "0-2", "0-4", "0-6", "1-2", "1-4", "1-6", "2-4", "2-6", "4-6"])
        self.assertEqual(report["counts"], {"videos": 4, "moving_rows": 24, "still_rows": 9, "videos_with_still_rows": 3})
        for key in report["moving"]:
            a, b = (int(part) for part in key.split("-"))
            # one number per video, whatever its number of rows, then the mean of the four
            want = np.mean(np.square(steps * (b - a))) / scale
            self.assertAlmostEqual(report["moving"][key]["value"], want, places=5, msg=key)
            self.assertEqual(report["moving"][key]["groups"], 4)
            quiet = 0.09 / scale if a == 0 else 0.0  # the offset comes with any second frame
            self.assertAlmostEqual(report["still"][key]["value"], quiet, places=5, msg=key)
            self.assertEqual(report["still"][key]["groups"], 3)
            # over the three videos that have still rows: video 0 is left out
            less = np.mean(np.square(steps[1:] * (b - a))) / scale - quiet
            self.assertAlmostEqual(report["moving_less_still"][key]["value"], less, places=5, msg=key)
            self.assertEqual(report["moving_less_still"][key]["groups"], 3)
            self.assertLessEqual(report["moving"][key]["low"], report["moving"][key]["value"])
            self.assertGreaterEqual(report["moving"][key]["high"], report["moving"][key]["value"])

    def test_without_still_rows_and_what_is_refused(self):
        rows, _, _ = _between_rows()
        moving = {"video": rows["video"], "x": rows["x"]}  # no "still": every row counts as moving
        report = pointtrack.between_pairs(moving)
        self.assertEqual(report["counts"]["still_rows"], 0)
        self.assertEqual(report["still"]["1-6"]["groups"], 0)
        self.assertEqual(report["moving_less_still"]["1-6"]["groups"], 0)
        self.assertEqual(report["moving"]["1-6"]["groups"], 4)
        one = {"video": np.zeros_like(rows["video"]), "x": rows["x"]}
        with self.assertRaisesRegex(ValueError, "more than one video"):
            pointtrack.between_pairs(one)
        for missing in (0, 6):
            with self.assertRaisesRegex(ValueError, "the anchor frame twice and the pair of the label"):
                pointtrack.between_pairs({**rows, "x": {k: v for k, v in rows["x"].items() if k != missing}})

    def test_a_scale_given_replaces_the_rows_own(self):
        rows, _, _ = _between_rows()
        own = pointtrack.between_pairs(rows, seed=4)
        scale = own["scale_squared_distance_between_videos"]
        other = pointtrack.between_pairs(rows, seed=4, scale=4.0 * scale)
        self.assertAlmostEqual(other["scale_squared_distance_between_videos"], 4.0 * scale, places=4)
        for kind in ("moving", "still", "moving_less_still"):
            for key in own[kind]:
                self.assertAlmostEqual(other[kind][key]["value"], own[kind][key]["value"] / 4.0, places=6)
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaisesRegex(ValueError, "above 0"):
                pointtrack.between_pairs(rows, scale=bad)

    def _with_a_shift_of_the_frame(self):
        """`_between_rows`, and on top of every token a shift that all the
        tokens of its frame share: the pair times one more direction.  The
        mean over the patches of a frame is a look of the video and that
        shift; the rest is what the rows had."""
        rows, steps, look = _between_rows()
        shift, of_video = 0.7 * np.eye(6)[2], np.random.default_rng(9).normal(0, 2.0, (4, 6))
        mean = {pair: (of_video[rows["video"]] + pair * shift).astype(np.float32) for pair in rows["x"]}
        x = {pair: rows["x"][pair] + pair * shift.astype(np.float32) for pair in rows["x"]}
        rest = {pair: x[pair] - mean[pair] for pair in x}
        return {**rows, "x": x, "mean": mean}, {**rows, "x": rest}, steps

    def test_what_the_frame_shares_and_what_is_left_are_told_apart(self):
        rows, rest_rows, steps = self._with_a_shift_of_the_frame()
        report = pointtrack.frame_mean_parts(rows, seed=4)
        self.assertEqual(sorted(report), ["frame_mean", "of_the_whole", "rest", "whole"])
        whole = pointtrack.between_pairs({key: rows[key] for key in ("video", "still", "x")}, seed=4)
        self.assertEqual(report["whole"], whole)
        scale = whole["scale_squared_distance_between_videos"]
        for part in ("frame_mean", "rest"):
            self.assertAlmostEqual(report[part]["scale_squared_distance_between_videos"], scale, places=4)
        for key in whole["moving"]:
            a, b = (int(part) for part in key.split("-"))
            shared = 0.49 * (b - a) ** 2 / scale  # the shift, the same on moving and on still rows
            for kind in ("moving", "still"):
                self.assertAlmostEqual(report["frame_mean"][kind][key]["value"], shared, places=5, msg=key)
            self.assertAlmostEqual(report["frame_mean"]["moving_less_still"][key]["value"], 0.0, places=5)
            # the rest is what the rows held before the shift: motion on moving rows, the offset on still ones
            moving = np.mean(np.square(steps * (b - a))) / scale
            quiet = 0.09 / scale if a == 0 else 0.0
            self.assertAlmostEqual(report["rest"]["moving"][key]["value"], moving, places=5, msg=key)
            self.assertAlmostEqual(report["rest"]["still"][key]["value"], quiet, places=5, msg=key)
            # the shift is across the other two changes, so here the parts add up to the whole
            self.assertAlmostEqual(whole["moving"][key]["value"], shared + moving, places=5, msg=key)
            self.assertAlmostEqual(whole["still"][key]["value"], shared + quiet, places=5, msg=key)
            self.assertAlmostEqual(report["of_the_whole"]["moving"][key], shared / (shared + moving), places=5)
            self.assertAlmostEqual(report["of_the_whole"]["still"][key], shared / (shared + quiet), places=5)
        self.assertAlmostEqual(report["of_the_whole"]["still"]["2-4"], 1.0, places=5)  # still rows: only the shift
        self.assertLess(report["of_the_whole"]["moving"]["2-4"], 0.5)
        again = pointtrack.between_pairs(rest_rows, seed=4, scale=scale)
        self.assertEqual(report["rest"]["moving"], again["moving"])

    def test_the_parts_of_rows_with_no_still_rows_and_what_is_refused(self):
        rows, _, _ = self._with_a_shift_of_the_frame()
        with self.assertRaisesRegex(ValueError, "frame means"):
            pointtrack.frame_mean_parts({key: value for key, value in rows.items() if key != "mean"})
        fewer = {**rows, "mean": {pair: value for pair, value in rows["mean"].items() if pair != 2}}
        with self.assertRaisesRegex(ValueError, "different inputs"):
            pointtrack.frame_mean_parts(fewer)
        moving = {key: value for key, value in rows.items() if key != "still"}
        report = pointtrack.frame_mean_parts(moving)
        self.assertTrue(np.isnan(report["of_the_whole"]["still"]["1-6"]))
        self.assertGreater(report["of_the_whole"]["moving"]["1-6"], 0.0)

    def test_the_text_of_the_parts(self):
        rows, _, _ = self._with_a_shift_of_the_frame()
        report = pointtrack.frame_mean_parts(rows, seed=4)
        lines = pointtrack.format_frame_mean_parts(report, "last frame twice").split("\n")
        self.assertEqual(len(lines), 3 * 11 + 1 + 1)  # two tables with their header and title, the shares
        self.assertTrue(lines[0].startswith("the part every token of the frame shares"))
        self.assertEqual(lines[1], "  inputs | moving | still | moving less still")
        self.assertTrue(lines[12].startswith("the rest (each token less the mean"))
        self.assertEqual(lines[24], "share of the whole distance that is in the frame mean: inputs | moving | still")
        shared = pointtrack.format_between_pairs(report["frame_mean"], "last frame twice").split("\n")[1:]
        left = pointtrack.format_between_pairs(report["rest"], "last frame twice").split("\n")[1:]
        self.assertEqual(lines[1:12], shared)  # each table under its own title
        self.assertEqual(lines[13:24], left)
        self.assertNotEqual(shared, left)
        share = report["of_the_whole"]
        self.assertEqual(lines[-1], f"  4 and 6 | {share['moving']['4-6']:.2f} | {share['still']['4-6']:.2f}")
        self.assertTrue(lines[25].startswith("  0 and 1 | "))
        no_still = pointtrack.frame_mean_parts({key: value for key, value in rows.items() if key != "still"})
        self.assertTrue(pointtrack.format_frame_mean_parts(no_still).split("\n")[-1].endswith("| n/a"))

    def test_the_text_names_the_inputs(self):
        rows, _, _ = _between_rows()
        text = pointtrack.format_between_pairs(pointtrack.between_pairs(rows), "last frame twice")
        lines = text.split("\n")
        self.assertEqual(len(lines), 12)
        self.assertIn("0 = last frame twice", lines[0])
        self.assertIn("24 moving rows in 4 videos, 9 still rows in 3", lines[0])
        self.assertTrue(lines[2].startswith("  0 and 1 | "))
        self.assertTrue(lines[-1].startswith("  4 and 6 | "))
        self.assertIn("n/a", pointtrack.format_between_pairs(pointtrack.between_pairs({"video": rows["video"], "x": rows["x"]})))
        self.assertIn(pointtrack.TWICE, pointtrack.format_between_pairs(pointtrack.between_pairs(rows)))


# --------------------------------------------------------------------------- #
# the pair told to the readout and not to the encoder
# --------------------------------------------------------------------------- #


def _answers(moves, follows=0.8, n_videos=20, per_video=40, noise=0.0, seed=0):
    """Answers [rows, fitted pair, tested pair] of readouts that follow the
    label by `follows` and move by `moves` octaves per octave of the pair
    (a number, or one per fold), with the label, the video and the fold of
    every row.  Folds hold the same number of rows."""
    rng = np.random.default_rng(seed)
    video = np.repeat(np.arange(n_videos), per_video)
    fold = video % pointtrack.N_FOLDS
    target = rng.uniform(1.0, 6.0, n_videos)[video] + rng.normal(0, 0.7, len(video))
    per_fold = np.broadcast_to(np.asarray(moves, dtype=np.float64), (pointtrack.N_FOLDS,))
    shift = np.log2(PAIRS[None, :] / PAIRS[:, None])  # [fitted, tested]
    answers = 3.0 + follows * (target[:, None, None] - 3.0) + per_fold[fold][:, None, None] * shift[None]
    return answers + noise * rng.normal(size=answers.shape), target, video, fold


def _told(answers, target, video, fold, **kw):
    return pointtrack.told_at_the_readout(answers, target, video, fold, n_boot=200, **kw)


class ToldAtTheReadout(unittest.TestCase):
    def test_as_scored_is_the_test_as_it_was_run(self):
        rows, fold = _rows("displacement", noise=0.6)
        report, prediction = _analyse(rows, fold)
        target = np.log2(np.hypot(rows["dx"], rows["dy"]))
        told = pointtrack.told_at_the_readout(prediction, target, rows["video"], fold, n_boot=300)
        for key in ("rows", "videos", "pairs"):
            self.assertEqual(told[key], report[key])
        for q, fitted in enumerate(report["pairs"]):
            mine, theirs = told["fitted"][str(fitted)]["as scored"], report["readout"][str(fitted)]
            for name in ("slope", "sensitivity", "share"):
                for key in ("value", "low", "high"):
                    self.assertAlmostEqual(mine[name][key], theirs[name][key], places=4, msg=(fitted, name, key))
            self.assertEqual(mine["readable"], theirs["readable"])
            for tested in report["pairs"]:
                self.assertAlmostEqual(
                    mine["error"][str(tested)]["value"], report["error"][str(fitted)][str(tested)]["value"], places=4
                )
            # each pair with its own readout: the diagonal, not a row or a column of it
            self.assertAlmostEqual(
                told["own"][str(fitted)]["value"], report["error"][str(fitted)][str(fitted)]["value"], places=4
            )
        errors = [told["own"][str(pair)]["value"] for pair in report["pairs"]]
        self.assertLess(max(errors), 0.6)
        self.assertGreater(told["fitted"]["6"]["as scored"]["error"]["1"]["value"], 1.5)

    def test_the_offset_takes_one_off_the_slope_and_nothing_off_the_sensitivity(self):
        told = _told(*_answers(0.7, noise=0.3))
        for fitted in ("1", "2", "4", "6"):
            scored, offset = told["fitted"][fitted]["as scored"], told["fitted"][fitted]["offset"]
            for key in ("value", "low", "high"):
                self.assertAlmostEqual(offset["slope"][key], scored["slope"][key] - 1.0, places=9)
                self.assertAlmostEqual(offset["sensitivity"][key], scored["sensitivity"][key], places=12)
                self.assertAlmostEqual(
                    told["fitted"][fitted]["fitted offset"]["sensitivity"][key], scored["sensitivity"][key], places=12
                )
            self.assertAlmostEqual(
                offset["share"]["value"], scored["share"]["value"] - 1.0 / scored["sensitivity"]["value"], places=9
            )
            # at the readout's own pair nothing is taken off
            for name in pointtrack.TOLD:
                self.assertAlmostEqual(
                    told["fitted"][fitted][name]["error"][fitted]["value"], scored["error"][fitted]["value"], places=12
                )

    def test_a_displacement_code_is_put_right_and_a_speed_code_is_left_as_it_was(self):
        displacement, speed = _told(*_answers(0.8)), _told(*_answers(0.0))
        for fitted in ("1", "2", "4", "6"):
            d, s = displacement["fitted"][fitted], speed["fitted"][fitted]
            self.assertAlmostEqual(d["as scored"]["share"]["value"], 1.0, places=9)
            self.assertAlmostEqual(d["offset"]["share"]["value"], 1.0 - 1.0 / 0.8, places=9)  # too much is taken off
            self.assertAlmostEqual(d["fitted offset"]["share"]["value"], 0.0, places=9)
            self.assertAlmostEqual(s["as scored"]["share"]["value"], 0.0, places=9)
            self.assertAlmostEqual(s["offset"]["share"]["value"], -1.0 / 0.8, places=9)  # put wrong by the offset
            self.assertAlmostEqual(s["fitted offset"]["share"]["value"], 0.0, places=9)
            for k in range(pointtrack.N_FOLDS):
                self.assertAlmostEqual(d["coefficient"]["used_on_fold"][str(k)], 0.8, places=9)
                self.assertAlmostEqual(s["coefficient"]["used_on_fold"][str(k)], 0.0, places=9)
                self.assertAlmostEqual(d["coefficient"]["left_in_fold"][str(k)], 0.0, places=9)
            for tested in ("1", "2", "4", "6"):
                at_own = d["as scored"]["error"][fitted]["value"]
                self.assertAlmostEqual(d["fitted offset"]["error"][tested]["value"], at_own, places=9)
                self.assertAlmostEqual(s["as scored"]["error"][tested]["value"], at_own, places=9)
                if tested != fitted:
                    self.assertGreater(d["as scored"]["error"][tested]["value"], at_own + 0.02)
                    self.assertGreater(s["offset"]["error"][tested]["value"], at_own + 0.02)
        for fitted, tested in (("6", "1"), ("1", "6")):  # the pairs farthest apart are put wrong by the most
            at_own = displacement["fitted"][fitted]["as scored"]["error"][fitted]["value"]
            self.assertGreater(displacement["fitted"][fitted]["as scored"]["error"][tested]["value"], at_own + 1.0)
            self.assertGreater(speed["fitted"][fitted]["offset"]["error"][tested]["value"], at_own + 1.5)
        # the offset is of the logarithm of the pair over the FITTED pair: the readout of 6 frames at 1 is too low
        self.assertAlmostEqual(displacement["fitted"]["6"]["as scored"]["slope"]["value"], 0.8, places=9)
        at_one = displacement["fitted"]["6"]["as scored"]["error"]["1"]["value"]
        self.assertAlmostEqual(at_one, 0.8 * np.log2(6.0), delta=0.6)

    def test_the_coefficient_of_a_fold_is_from_the_other_folds_and_from_no_label(self):
        moves = [0.2, 0.8, 0.8, 0.8, 0.8]
        answers, target, video, fold = _answers(moves)
        told = _told(answers, target, video, fold)
        for fitted in ("1", "6"):
            found = told["fitted"][fitted]["coefficient"]
            for k in range(5):
                self.assertAlmostEqual(found["of_fold"][str(k)], moves[k], places=9)
            self.assertAlmostEqual(found["used_on_fold"]["0"], 0.8, places=9)  # its own 0.2 is not in it
            for k in range(1, 5):
                self.assertAlmostEqual(found["used_on_fold"][str(k)], (0.2 + 3 * 0.8) / 4, places=9)
            self.assertAlmostEqual(found["left_in_fold"]["0"], 0.2 - 0.8, places=9)
            self.assertAlmostEqual(found["left_in_fold"]["3"], 0.8 - 0.65, places=9)
            self.assertAlmostEqual(found["all_rows"], np.mean(moves), places=9)
            # over all folds the slope left is 0 by arithmetic, though no fold is put right: it is not a finding
            self.assertAlmostEqual(told["fitted"][fitted]["fitted offset"]["slope"]["value"], 0.0, places=9)
        # the rows of fold 0 are in fact left wrong by 0.6 octaves an octave
        only = fold == 0
        left = answers[only, 3] - 0.8 * np.log2(PAIRS / 6.0)[None, :] - target[only, None]
        centred = np.log2(PAIRS / 6.0) - np.log2(PAIRS / 6.0).mean()
        self.assertAlmostEqual(float((left * centred).sum() / (only.sum() * (centred**2).sum())), -0.6, places=9)
        # no label enters the coefficient
        other = _told(answers, target[::-1].copy(), video, fold)
        for fitted in ("1", "6"):
            self.assertEqual(other["fitted"][fitted]["coefficient"], told["fitted"][fitted]["coefficient"])
        # folds of unequal size: the others are pooled row by row, not fold by fold
        keep = (fold != 1) | (video < 10)
        fewer = _told(answers[keep], target[keep], video[keep], fold[keep])
        n = {k: int((fold[keep] == k).sum()) for k in range(5)}
        pooled = sum(n[k] * moves[k] for k in range(1, 5)) / sum(n[k] for k in range(1, 5))
        self.assertAlmostEqual(fewer["fitted"]["6"]["coefficient"]["used_on_fold"]["0"], pooled, places=9)
        without_two = sum(n[k] * moves[k] for k in (0, 1, 3, 4)) / sum(n[k] for k in (0, 1, 3, 4))
        self.assertAlmostEqual(fewer["fitted"]["6"]["coefficient"]["used_on_fold"]["2"], without_two, places=9)
        self.assertNotAlmostEqual(without_two, (0.2 + 3 * 0.8) / 4, places=3)

    def test_rows_no_readout_answered_are_left_out_and_other_shapes_are_refused(self):
        answers, target, video, fold = _answers(0.5, noise=0.2)
        whole = _told(answers, target, video, fold)
        holed = answers.copy()
        holed[video == 3, 2, 1] = np.nan  # one cell of a row is enough to leave the row out
        part = _told(holed, target, video, fold)
        keep = video != 3
        same = _told(answers[keep], target[keep], video[keep], fold[keep])
        self.assertEqual(part["rows"], int(keep.sum()))
        self.assertEqual(part["videos"], whole["videos"] - 1)
        for name in pointtrack.TOLD:
            self.assertEqual(part["fitted"]["4"][name], same["fitted"]["4"][name])
        self.assertEqual(part["fitted"]["4"]["coefficient"], same["fitted"]["4"]["coefficient"])
        self.assertEqual(part["own"], same["own"])
        with self.assertRaisesRegex(ValueError, "fitted pair, tested pair"):
            _told(answers[:, :3], target, video, fold)
        with self.assertRaisesRegex(ValueError, "fitted pair, tested pair"):
            _told(answers[:, :, :3], target, video, fold)
        with self.assertRaisesRegex(ValueError, "fitted pair, tested pair"):
            _told(answers[:-1], target, video, fold)
        # one fold alone has no other fold to take a coefficient from: nothing is invented
        alone = fold == 0
        single = _told(answers[alone], target[alone], video[alone], fold[alone])
        self.assertEqual(single["fitted"]["6"]["fitted offset"]["slope"]["groups"], 0)
        self.assertFalse(single["fitted"]["6"]["fitted offset"]["readable"])
        self.assertTrue(np.isnan(single["fitted"]["6"]["coefficient"]["used_on_fold"]["0"]))
        self.assertAlmostEqual(single["fitted"]["6"]["as scored"]["slope"]["value"], 0.5, delta=0.05)

    def test_moving_against_still_is_given_for_the_readout_of_the_label_and_for_that_of_the_pair_shown(self):
        rows, answers, moving_table, still_table, _ = _still_table()
        still = pointtrack.still_report(rows, answers, n_boot=100)
        found = pointtrack.separation_by_readout(still)
        self.assertEqual(found["pairs"], [1, 2, 4, 6])
        self.assertEqual(found["counts"], still["counts"])
        at_label = list(pointtrack.PAIR_FRAMES).index(pointtrack.CANONICAL_FRAMES)
        for name in ("separation", "same_point", "ranked_above"):
            for p, pair in enumerate(pointtrack.PAIR_FRAMES):
                self.assertEqual(found["label_readout"][name][p], still["fitted"]["6"][name][p])
                self.assertEqual(found["own_readout"][name][p], still["fitted"][str(pair)][name][p])
            self.assertEqual(len(found["own_readout"][name]), 4)  # the first frame twice is no pair
            self.assertEqual(found["own_readout"][name][at_label], found["label_readout"][name][at_label])
        # the tables differ in every cell, so a wrong cell is a wrong number
        for p in range(3):
            wanted = moving_table[p, p] - still_table[p, p]
            self.assertAlmostEqual(found["own_readout"]["separation"][p]["value"], wanted, delta=0.45)
            of_label = found["label_readout"]["separation"][p]["value"]
            self.assertNotAlmostEqual(found["own_readout"]["separation"][p]["value"], of_label, places=2)
        # a number taken off that depends on the readout and the pair shown, and on nothing else, changes none of it
        shifted = answers + np.random.default_rng(1).normal(0, 2.0, answers.shape[1:]).astype(np.float32)[None]
        again = pointtrack.separation_by_readout(pointtrack.still_report(rows, shifted, n_boot=100))
        for key in ("label_readout", "own_readout"):
            for name in ("separation", "same_point", "ranked_above"):
                for a, b in zip(found[key][name], again[key][name]):
                    self.assertAlmostEqual(a["value"], b["value"], places=4)

    def test_the_text_says_what_was_taken_off_and_what_is_not_read(self):
        told = _told(*_answers([0.2, 0.8, 0.8, 0.8, 0.8]))
        lines = pointtrack.format_told(told, "past").split("\n")
        self.assertEqual(len(lines), 1 + 4 * 4 + 1)
        self.assertTrue(lines[0].startswith("past: 800 rows in 20 videos"))
        self.assertTrue(lines[1].startswith("  fitted at 1 frames: sensitivity +0.8"))
        self.assertEqual([line.split()[0] for line in lines[2:5]], ["as", "offset", "fitted"])
        self.assertIn("left in a fold -0.60 to +0.15", lines[4])
        self.assertIn("coefficient +0.65 to +0.80 over folds", lines[4])
        self.assertNotIn("coefficient", lines[3])
        self.assertTrue(lines[-1].startswith("  each pair with the readout fitted at it: error "))
        self.assertEqual(len(lines[-1].split("error ")[1].split(", ")), 4)
        # a readout that follows the label too little has no share to give
        flat = _told(*_answers(0.5, follows=0.05, noise=0.1))
        self.assertIn("not read", pointtrack.format_told(flat))
        rows, answers, _, _, _ = _still_table()
        text = pointtrack.format_separation_by_readout(
            pointtrack.separation_by_readout(pointtrack.still_report(rows, answers, n_boot=100))
        ).split("\n")
        self.assertIn("shown 1 | 2 | 4 | 6 frames apart", text[0])
        self.assertTrue(text[1].startswith("  the readout fitted at 6 frames: separation, octaves: "))
        self.assertTrue(text[4].startswith("  the readout fitted at the pair shown: separation, octaves: "))
        self.assertEqual(text[1].count("|"), 3)
        self.assertEqual(len(text), 7)

    def test_the_command_reads_the_files_of_both_runs_and_runs_no_encoder(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            data = _with_still_points(_moving_patch_file(n_frames=60))
            report = Command._run(self, root, data=data, size="64")
            Command._still(self, root)
            test_file = str(root / "out" / "g0_pointtrack_run_latest_rows.npz")
            still_file = str(root / "out" / "g0_pointtrack_run_latest_still_rows.npz")

            def refuse(*a, **k):
                raise AssertionError("no encoder is loaded by this command")

            with mock.patch.object(run, "load_encoder", refuse):
                found = run.main(["pointtrack-told", test_file, still_file])
            self.assertEqual(sorted(found), sorted([test_file, still_file]))
            self.assertEqual(sorted(found[test_file]), ["alone", "alone_motion", "clip"])
            self.assertEqual(sorted(found[still_file]), ["alone", "moving_against_still"])
            for layout in ("alone", "clip", "alone_motion"):
                for fitted in ("1", "2", "4", "6"):
                    mine = found[test_file][layout]["fitted"][fitted]["as scored"]
                    theirs = report[layout]["readout"][fitted]
                    self.assertAlmostEqual(mine["slope"]["value"], theirs["slope"]["value"], places=4)
                    np.testing.assert_allclose(
                        mine["sensitivity"]["value"], theirs["sensitivity"]["value"], atol=1e-4, equal_nan=True
                    )
            # the still run fits the same readouts on the same moving rows: the two files give one answer
            for fitted in ("1", "6"):
                a = found[test_file]["alone"]["fitted"][fitted]
                b = found[still_file]["alone"]["fitted"][fitted]
                for name in pointtrack.TOLD:
                    self.assertAlmostEqual(a[name]["slope"]["value"], b[name]["slope"]["value"], places=4)
                self.assertAlmostEqual(a["coefficient"]["all_rows"], b["coefficient"]["all_rows"], places=4)
            self.assertEqual(found[still_file]["alone"]["rows"], found[test_file]["alone"]["rows"])
            for path in (test_file, still_file):
                with open(path[: -len("_rows.npz")] + "_told.json") as handle:
                    written = json.load(handle)
                self.assertEqual(written["rows"], os.path.abspath(path))
                self.assertEqual(sorted(k for k in written if k not in ("rows", "seed")), sorted(found[path]))
            with open(still_file[: -len("_rows.npz")] + "_told.json") as handle:
                written = json.load(handle)["moving_against_still"]
            with open(still_file[: -len("_rows.npz")] + ".json") as handle:
                still = json.load(handle)
            for p, pair in enumerate((1, 2, 4, 6)):
                for key, fitted in (("label_readout", "6"), ("own_readout", str(pair))):
                    a = written[key]["separation"][p]["value"]
                    b = still["fitted"][fitted]["separation"][p]["value"]
                    self.assertTrue(a == b or abs(a - b) < 1e-5, (key, pair, a, b))
            # a still row that moves a little has a label, and is still no row of the test
            rows, fold = _rows("displacement", noise=0.4)
            _, prediction = _analyse(rows, fold)
            quiet = np.arange(len(fold)) % 5 == 0
            made = str(root / "out" / "made_still_rows.npz")
            np.savez_compressed(
                made,
                fold=fold.astype(np.int8),
                answers=np.concatenate([prediction, prediction[:, :, :1]], axis=2).astype(np.float32),
                still=quiet,
                dx=np.where(quiet, 0.3, rows["dx"]),
                dy=np.where(quiet, 0.0, rows["dy"]),
                **{key: rows[key] for key in ("video", "point", "frame")},
            )
            of_made = run.main(["pointtrack-told", made])[made]["alone"]
            self.assertEqual(of_made["rows"], int((~quiet).sum()))
            direct = pointtrack.told_at_the_readout(
                prediction[~quiet],
                np.log2(np.hypot(rows["dx"], rows["dy"]))[~quiet],
                rows["video"][~quiet],
                fold[~quiet],
            )
            self.assertEqual(of_made["fitted"]["6"]["as scored"]["slope"], direct["fitted"]["6"]["as scored"]["slope"])
            with self.assertRaisesRegex(SystemExit, "_rows.npz"):
                run.main(["pointtrack-told", still_file[: -len("_rows.npz")] + ".json"])
            np.savez_compressed(root / "out" / "other_rows.npz", something=np.zeros(3))
            with self.assertRaisesRegex(SystemExit, "no answers"):
                run.main(["pointtrack-told", str(root / "out" / "other_rows.npz")])


# --------------------------------------------------------------------------- #
# one readout for every pair, told the pair or not
# --------------------------------------------------------------------------- #


def _joint(rows, fold):
    answers, found = pointtrack.joint_answers(rows, fold)
    return answers, found, pointtrack.joint_report(rows, fold, answers, found, n_boot=200)


class OneReadoutForEveryPair(unittest.TestCase):
    def test_the_free_coefficient_is_not_penalised_and_the_weights_are(self):
        rng = np.random.default_rng(0)
        n, d = 300, 7
        x = rng.normal(size=(n, d))
        free = rng.normal(size=n) + 0.5 * x[:, 0]  # not at right angles to the features
        y = x @ rng.normal(size=d) + 0.7 * free + 2.0 + 0.3 * rng.normal(size=n)
        for lam in (0.0, 0.3, 30.0):
            weights, coefficient, bias = pointtrack.ridge_with_free(x, y, free, lam)
            together = np.column_stack([x, free, np.ones(n)])
            penalty = np.diag([lam * n] * d + [0.0, 0.0])
            direct = np.linalg.solve(together.T @ together + penalty, together.T @ y)
            np.testing.assert_allclose(np.concatenate([weights, [coefficient, bias]]), direct, atol=1e-9)
        # with a penalty that leaves the features nothing, the free input still takes all it can
        weights, coefficient, bias = pointtrack.ridge_with_free(x, y, free, 1e9)
        self.assertLess(np.abs(weights).max(), 1e-6)
        centred = free - free.mean()
        self.assertAlmostEqual(coefficient, float(centred @ (y - y.mean()) / (centred @ centred)), places=5)
        self.assertAlmostEqual(bias, float(y.mean() - coefficient * free.mean()), places=5)
        with self.assertRaisesRegex(ValueError, "same on every row"):
            pointtrack.ridge_with_free(x, y, np.ones(n), 0.3)

    def test_told_the_pair_a_displacement_code_is_read_at_every_pair_and_a_speed_code_needs_no_telling(self):
        rows, fold = _rows("displacement", noise=0.4)
        answers, found, report = _joint(rows, fold)
        self.assertEqual(answers.shape, (1200, 2, 4))
        self.assertTrue(np.isfinite(answers).all())
        blind, told = report["readout"]["not told"], report["readout"]["told"]
        self.assertAlmostEqual(blind["share"]["value"], 1.0, delta=0.15)
        self.assertGreater(blind["slope"]["value"], 0.4)
        self.assertAlmostEqual(told["slope"]["value"], 0.0, delta=0.03)
        self.assertGreater(told["sensitivity"]["value"], blind["sensitivity"]["value"] + 0.2)
        for pair in ("1", "2", "4", "6"):
            self.assertLess(told["error"][pair]["value"], 0.4)
            self.assertGreater(blind["error"][pair]["value"], told["error"][pair]["value"] + 0.15)
        self.assertGreater(blind["error"]["1"]["value"], 0.8)
        # what the code is short by at a pair is added back: the coefficient is of log2(pair / 6), and negative
        self.assertEqual(sorted(found["coefficient"]), ["0", "1", "2", "3", "4"])
        for value in found["coefficient"].values():
            self.assertAlmostEqual(value, -0.9, delta=0.1)
        self.assertEqual(report["coefficient_by_fold"], found["coefficient"])
        self.assertNotIn("counts", report)  # no still row: nothing is said of them
        self.assertNotIn("moving_against_still", told)

        rows, fold = _rows("speed", noise=0.4)
        answers, found, report = _joint(rows, fold)
        blind, told = report["readout"]["not told"], report["readout"]["told"]
        for value in found["coefficient"].values():
            self.assertAlmostEqual(value, 0.0, delta=0.03)
        for pair in ("1", "2", "4", "6"):
            self.assertAlmostEqual(blind["error"][pair]["value"], told["error"][pair]["value"], delta=0.01)
            self.assertLess(blind["error"][pair]["value"], 0.4)
        self.assertAlmostEqual(blind["share"]["value"], 0.0, delta=0.05)

    def test_the_told_readout_is_told_the_pair_it_is_shown(self):
        rows, fold = _rows("displacement")  # no noise: the token holds the displacement exactly
        answers, found, _ = _joint(rows, fold)
        target = np.log2(np.hypot(rows["dx"], rows["dy"]))
        for p in range(4):
            np.testing.assert_allclose(answers[:, 1, p], target, atol=0.05)  # right at every pair
        # not told, the answers at two pairs differ by what the token differs by
        gap = answers[:, 0, 3] - answers[:, 0, 0]
        self.assertGreater(gap.min(), 0.5)
        # the tokens of 1 and of 6 frames under each other's name: the coefficient changes sign
        swapped = {**rows, "x": {**rows["x"], 1: rows["x"][6], 6: rows["x"][1]}}
        again, found_again, _ = _joint(swapped, fold)
        for k in range(5):
            self.assertLess(found["coefficient"][str(k)], -0.5)
            self.assertGreater(found_again["coefficient"][str(k)], 0.0)

    def test_it_is_fitted_on_the_moving_rows_of_the_other_folds_alone(self):
        rows, fold = _rows("displacement", noise=0.4)
        still = np.random.default_rng(3).random(len(fold)) < 0.2
        rows = {**rows, "still": still}
        answers, found, report = _joint(rows, fold)
        self.assertTrue(np.isfinite(answers).all())  # still rows are answered too
        self.assertEqual(report["rows"], int((~still).sum()))
        # what the still rows hold changes nothing on the moving ones
        other = {pair: np.where(still[:, None], 9.0, x).astype(np.float32) for pair, x in rows["x"].items()}
        changed, found_changed, _ = _joint({**rows, "x": other}, fold)
        np.testing.assert_array_equal(changed[~still], answers[~still])
        self.assertEqual(found_changed, found)
        self.assertFalse(np.allclose(changed[still], answers[still]))
        # nor does the label of a still row
        relabelled, _, _ = _joint({**rows, "dx": np.where(still, 500.0, rows["dx"])}, fold)
        np.testing.assert_array_equal(relabelled, answers)
        # the labels of a fold do not reach the readout that answers it
        mine = fold == 2
        hidden, found_hidden, _ = _joint({**rows, "dx": np.where(mine, rows["dx"] * 8.0, rows["dx"])}, fold)
        np.testing.assert_array_equal(hidden[mine], answers[mine])
        self.assertEqual(found_hidden["coefficient"]["2"], found["coefficient"]["2"])
        self.assertFalse(np.allclose(hidden[~mine], answers[~mine]))
        # nor do its tokens
        tokens = {pair: np.where(mine[:, None], x + 5.0, x).astype(np.float32) for pair, x in rows["x"].items()}
        moved, found_moved, _ = _joint({**rows, "x": tokens}, fold)
        self.assertEqual(found_moved["coefficient"]["2"], found["coefficient"]["2"])
        self.assertEqual(found_moved["strength"]["2"], found["strength"]["2"])

    def test_moving_against_still_is_what_the_still_report_gives_for_the_same_answers(self):
        rows, answers, moving_table, still_table, _ = _still_table()
        whole = pointtrack.still_report(rows, answers, n_boot=100)
        fold = rows["video"] % pointtrack.N_FOLDS
        table = {
            **rows,
            "dx": np.where(rows["still"], 0.1, 8.0),
            "dy": np.zeros(len(fold)),
            "x": {pair: np.zeros((len(fold), 2), dtype=np.float32) for pair in pointtrack.PAIR_FRAMES},
        }
        found = {"coefficient": {"0": 0.5}, "strength": {"0": {"not told": 1.0, "told": 1.0}}}
        report = pointtrack.joint_report(table, fold, answers[:, 1:3, :4], found, n_boot=100)
        self.assertEqual(report["counts"], whole["counts"])
        for j, (name, fitted) in enumerate(zip(pointtrack.JOINT, ("2", "4"))):
            part = report["readout"][name]["moving_against_still"]
            for key in ("separation", "same_point", "ranked_above"):
                self.assertEqual(len(part[key]), 4)
                for p in range(4):
                    self.assertEqual(part[key][p], whole["fitted"][fitted][key][p], msg=(name, key, p))
            for p in range(4):
                wanted = moving_table[j + 1, p] - still_table[j + 1, p]
                self.assertAlmostEqual(part["separation"][p]["value"], wanted, delta=0.45)
        self.assertEqual(report["rows"], int((~rows["still"]).sum()))
        # how much of the label a readout follows is read at the pair of the label, 6 frames
        rng = np.random.default_rng(5)
        moving = ~rows["still"]
        label = np.where(moving, rng.uniform(2.0, 5.0, len(fold)), 0.0)
        follows = np.zeros((len(fold), 2, 4))
        follows[:, 0, 3] = label  # the first readout follows the label at 6 frames and nowhere else
        follows[:, 1, 0] = label  # the second at 1 frame alone
        labelled = {**table, "dx": np.where(moving, 2.0**label, 0.1)}
        read = pointtrack.joint_report(labelled, fold, follows, found, n_boot=100)["readout"]
        self.assertAlmostEqual(read["not told"]["sensitivity"]["value"], 1.0, places=6)
        self.assertAlmostEqual(read["told"]["sensitivity"]["value"], 0.0, places=6)
        self.assertTrue(read["not told"]["readable"])
        self.assertFalse(read["told"]["readable"])
        with self.assertRaisesRegex(ValueError, "not told and told"):
            pointtrack.joint_report(table, fold, answers[:, :, :4], found)
        text = pointtrack.format_joint(report).split("\n")
        self.assertTrue(text[0].startswith("one readout fitted on the pairs 1, 2, 4, 6 together: "))
        self.assertTrue(text[1].startswith("  not told the pair:"))
        self.assertTrue(text[2].startswith("  told the pair:"))
        self.assertIn("coefficient of log2 of the pair +0.50 to +0.50 over folds", text[2])
        self.assertNotIn("coefficient", text[1])
        self.assertIn("separation of moving from still", text[3])
        self.assertEqual(text[3].count("|"), 3)
        self.assertEqual(len(text), 7)

    def test_the_command_fits_it_only_when_asked_and_changes_nothing_else(self):
        def arrays(path):
            with np.load(path) as saved:
                return {key: saved[key] for key in saved.files}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(_with_still_points(_moving_patch_file(n_frames=60)), handle)
            plain = Command._still(self, root)
            asked = Command._still(self, root, ["--joint"])
            self.assertNotIn("joint", plain)
            self.assertEqual(sorted(asked["joint"]["readout"]), ["not told", "told"])
            with open(root / "out" / "g0_pointtrack_run_latest_still.json") as handle:
                written = json.load(handle)
            with open(root / "out" / "g0_pointtrack_run_latest_still_joint.json") as handle:
                written_joint = json.load(handle)
            self.assertEqual(sorted(set(written_joint) - set(written)), ["joint"])
            for key in written:
                if key != "seconds":
                    self.assertEqual(written_joint[key], written[key], msg=key)
            self.assertEqual(asked["joint"]["counts"], plain["counts"])
            self.assertEqual(asked["joint"]["rows"], plain["counts"]["moving_rows"])
            before = arrays(root / "out" / "g0_pointtrack_run_latest_still_rows.npz")
            after = arrays(root / "out" / "g0_pointtrack_run_latest_still_joint_rows.npz")
            self.assertEqual(sorted(set(after) - set(before)), ["joint_answers"])
            for key in before:
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
            self.assertEqual(after["joint_answers"].shape, (len(after["still"]), 2, 4))
            self.assertTrue(np.isfinite(after["joint_answers"]).all())
            # the file of a run with the option is read by `pointtrack-told` as any other
            found = run.main(["pointtrack-told", str(root / "out" / "g0_pointtrack_run_latest_still_joint_rows.npz")])
            self.assertEqual(sorted(next(iter(found.values()))), ["alone", "moving_against_still"])


if __name__ == "__main__":
    unittest.main()
