# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage D of V3_STRING/TEACHER_FREE_DESIGN.md (app/rate_views: timed.py,
video.py, stage_d.py): a released encoder told the time between its frames,
the frames of an example, one update, the run and its readings, and the way
back into the evaluations.  The released model is stood in for by a small
one laid out the same way."""

import argparse
import copy
import fcntl
import gc
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from app.rate_views import arms as stage_a
from app.rate_views import preflight, stage_d, terms, timed, video, world
from evals.input_format_study import run as study
from evals.video_tracking_frozen import eval as tracking
from evals.input_format_study import pointtrack
from evals.video_tracking_frozen import external
from tests.probes.test_pointtrack import _moving_patch_file, _with_still_points


def generator(seed=0):
    return torch.Generator(device="cpu").manual_seed(seed)


def wake(encoder, seed=0):
    """Give the gap embedding's last layer weights, as training would."""
    torch.manual_seed(seed)
    torch.nn.init.normal_(encoder.gap.net[-1].weight, std=0.5)
    torch.nn.init.normal_(encoder.gap.none, std=0.5)


def small(is_timed=True, seed=0, patch=8):
    torch.manual_seed(seed)
    return timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=8, depth=1), 32, patch, timed=is_timed).eval()


def parts_of(arm, n=4, seed=0):
    setting = stage_d.ARMS[arm]
    encoder = small(setting["timed"])
    torch.manual_seed(1)
    head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)  # the map and the predictor are made first
    batch = video.rendered(n, generator(seed), setting["horizon"])
    return encoder, head, batch, setting


class Keeps(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []
        for name in ("takes_frame_times", "patch_size", "gap", "model", "n_summary_tokens"):
            if hasattr(inner, name):
                setattr(self, name, getattr(inner, name))

    def forward(self, *given, **how):
        self.calls.append((given, how))
        return self.inner(*given, **how)


class ToldTheTime(unittest.TestCase):
    def setUp(self):
        self.clip = torch.randn(2, 3, 3, 32, 32, generator=generator(1))
        self.times = torch.tensor([[0.0, 0.1, 0.4], [0.0, 0.05, 0.05]])

    def test_before_training_it_computes_what_the_released_model_computes(self):
        for is_timed in (True, False):
            encoder = small(is_timed)
            released = encoder.model(pixel_values=self.clip).last_hidden_state[:, 1:]
            ours = encoder(self.clip, self.times) if is_timed else encoder(self.clip)
            self.assertEqual(ours.shape, (2, 3 * 16, 32))
            self.assertTrue(torch.equal(ours, released))
            self.assertEqual(encoder.takes_frame_times, is_timed)
            self.assertEqual(encoder.gap is None, not is_timed)

    def test_what_is_added_and_to_which_frames(self):
        """To the patch embedding of every frame after the first, the vector
        of the seconds since the frame before; to the first frame nothing."""
        encoder = small()
        wake(encoder)
        seen = []
        encoder.model.encoder.patch_embed.register_forward_hook(lambda m, given, out: seen.append(out.detach()))
        encoder(self.clip, self.times)
        encoder(self.clip[:, :, :1])  # the same module, nothing told
        added = seen[0].reshape(2, 3, 16, 32) - encoder.model.encoder.patch_embed(self.clip).reshape(2, 3, 16, 32)
        self.assertEqual(added[:, 0].abs().max().item(), 0.0)
        since = torch.tensor([0.1, 0.3, 0.05, 0.0])  # [clip 0: frame 1, frame 2; clip 1: frame 1, frame 2]
        wanted = encoder.gap(since).reshape(2, 2, 1, 32).expand(2, 2, 16, 32)
        self.assertTrue(torch.allclose(added[:, 1:], wanted, atol=1e-5))
        # a frame shown twice (no time between) has the vector kept for it
        self.assertTrue(torch.allclose(added[1, 2, 0], encoder.gap.none, atol=1e-5))
        self.assertTrue(torch.equal(seen[1], encoder.model.encoder.patch_embed(self.clip[:, :, :1])))

    def test_once_trained_the_gap_moves_the_later_frames_and_not_the_first(self):
        encoder = small()
        wake(encoder)
        pair = self.clip[:, :, :2]
        near = encoder(pair, torch.tensor([[-0.0625, 0.0], [-0.0625, 0.0]]))
        far = encoder(pair, torch.tensor([[-0.25, 0.0], [-0.25, 0.0]]))
        self.assertEqual((near[:, :16] - far[:, :16]).abs().max().item(), 0.0)  # causal: the first frame is not told
        self.assertGreater((near[:, 16:] - far[:, 16:]).abs().mean().item(), 1e-3)
        # only the differences of the times count
        shifted = encoder(pair, torch.tensor([[1.0, 1.0625], [8.0, 8.0625]]))
        self.assertTrue(torch.allclose(shifted, near, atol=1e-5))

    def test_times_are_asked_for_or_refused(self):
        encoder, untimed = small(), small(False)
        with self.assertRaises(ValueError):
            encoder(self.clip)  # two or more frames and no times
        with self.assertRaises(ValueError):
            encoder(self.clip, self.times[:, :2])
        with self.assertRaises(ValueError):
            untimed(self.clip, self.times)
        with self.assertRaises(ValueError):
            encoder(self.clip[:, :, 0])  # a frame is not a clip
        with self.assertRaises(ValueError):
            encoder(self.clip, torch.tensor([[0.0, 0.2, 0.1], [0.0, 0.1, 0.2]]))  # time does not run backwards
        self.assertEqual(encoder(self.clip[:, :, :1]).shape, (2, 16, 32))  # one frame alone has no gap
        self.assertEqual(encoder(self.clip[:, :, :1], torch.zeros(2, 1)).shape, (2, 16, 32))

    def test_nothing_is_left_over_for_the_next_call(self):
        encoder = small()
        wake(encoder)
        alone = encoder(self.clip[:, :, :1])
        encoder(self.clip, self.times)
        self.assertIsNone(encoder._to_add)
        self.assertTrue(torch.equal(encoder(self.clip[:, :, :1]), alone))

        def stopped(module, given):
            raise RuntimeError("stopped")

        encoder.model.encoder.norm.register_forward_pre_hook(stopped)  # the model fails after its patch embedding
        with self.assertRaises(RuntimeError):
            encoder(self.clip, self.times)
        self.assertIsNone(encoder._to_add)

    def test_a_patch_embedding_of_another_shape_is_refused(self):
        encoder = small(patch=16)  # told patches of 16 px around a model with patches of 8
        with self.assertRaises(ValueError):
            encoder(self.clip, self.times)
        with self.assertRaises(ValueError):
            timed.TimedPatchTokens(torch.nn.Linear(2, 2), 32, 8)  # no `encoder.patch_embed`

    def test_the_summary_token_and_the_released_weights(self):
        encoder = small()
        tokens, summary = encoder(self.clip, self.times, with_summary=True)
        hidden = encoder.model(pixel_values=self.clip).last_hidden_state
        self.assertTrue(torch.equal(summary, hidden[:, 0]))
        self.assertTrue(torch.equal(tokens, hidden[:, 1:]))
        released = timed.released_weights(encoder)
        self.assertEqual(len(released), len(list(encoder.model.parameters())))
        own = {id(p) for p in encoder.gap.parameters()}
        self.assertFalse(own & {id(p) for p in released})

    def test_the_evaluations_call_it_as_they_call_our_timed_encoders(self):
        encoder = small()
        wake(encoder)
        told = tracking.encode(encoder, self.clip, self.times[0])  # [T] seconds, for every clip
        self.assertTrue(torch.allclose(told, encoder(self.clip, self.times[:1].expand(2, -1)), atol=1e-6))
        with self.assertRaises(ValueError):
            tracking.encode(encoder, self.clip)  # the caller must supply the times

    def test_the_stand_in_is_laid_out_as_the_released_model(self):
        """Patches see their own frame and earlier ones and never the summary
        token; the summary token sees every frame."""
        torch.manual_seed(0)
        model = timed.SmallReleased(dim=32, patch=8, depth=2).eval()
        out = model(pixel_values=self.clip).last_hidden_state
        self.assertEqual(out.shape, (2, 1 + 3 * 16, 32))
        later = self.clip.clone()
        later[:, :, 2] += 1.0
        moved = (model(pixel_values=later).last_hidden_state - out).abs().amax(dim=2)
        self.assertEqual(moved[:, 1:33].max().item(), 0.0)
        self.assertGreater(moved[:, 33:].min().item(), 0.0)
        self.assertGreater(moved[:, 0].min().item(), 0.0)
        with torch.no_grad():
            model.encoder.cls_token += 1.0
        again = model(pixel_values=self.clip).last_hidden_state
        self.assertEqual((again[:, 1:] - out[:, 1:]).abs().max().item(), 0.0)
        self.assertEqual(model.encoder.patch_embed(self.clip).shape, (2, 48, 32))


class TheFramesOfAnExample(unittest.TestCase):
    def test_seconds_become_the_nearest_whole_number_of_frames(self):
        cases = [(0.25, 24, 6), (1 / 7.5, 24, 3), (1 / 7.5, 12, 2), (1 / 7.5, 30, 4), (1 / 24, 12, 1), (0.001, 24, 1)]
        for seconds, fps, frames in cases:
            self.assertEqual(video.whole_frames(seconds, fps), frames, (seconds, fps))
        self.assertEqual(video.whole_frames(0.0625, 24), 2)  # 1.5 frames: halves go up, never to the even one

    def test_what_is_drawn_at_24_frames_a_second(self):
        rng = np.random.default_rng(0)
        drawn = [video.pick(200, 24.0, rng) for _ in range(4000)]
        apart = np.array([p["frames_apart"] for p in drawn])
        self.assertEqual(sorted(set(apart[:, 0])), [1, 2, 3, 4, 5, 6])  # the gaps of the point-track test and between
        self.assertEqual(set(apart[:, 1]), {3})
        self.assertEqual((apart[:, 2].min(), apart[:, 2].max()), (2, 12))
        for p in drawn:
            k, r, h = p["frames_apart"]
            s = p["frames"][2]
            self.assertEqual(p["frames"], [s - k, s - r, s, s + h])
            self.assertTrue(0 <= min(p["frames"]) and max(p["frames"]) <= 199)
            self.assertEqual((p["gap_s"], p["reference_s"], p["horizon_s"]), (k / 24.0, r / 24.0, h / 24.0))
            self.assertEqual(p["told"], p["horizon_s"])  # the predictor is told the true seconds
        self.assertLess(abs(np.corrcoef(apart[:, 0], apart[:, 2])[0, 1]), 0.05)  # horizon independent of the gap
        anchors = np.array([p["frames"][2] for p in drawn])
        self.assertLess(anchors.min(), 12)
        self.assertGreater(anchors.max(), 185)
        # log-uniform in seconds: one frame (up to 1.5 / 24 s) is drawn more often than six
        self.assertGreater((apart[:, 0] == 1).mean(), 1.5 * (apart[:, 0] == 6).mean())

    def test_the_time_told_is_that_of_the_frames_at_the_videos_own_rate(self):
        rng = np.random.default_rng(1)
        drawn = [video.pick(200, 12.0, rng) for _ in range(2000)]
        self.assertEqual(sorted({p["frames_apart"][0] for p in drawn}), [1, 2, 3])
        self.assertEqual({p["frames_apart"][1] for p in drawn}, {2})
        self.assertEqual({p["reference_s"] for p in drawn}, {2 / 12.0})
        self.assertEqual({round(p["gap_s"] * 12) for p in drawn}, {1, 2, 3})
        for p in drawn[:50]:
            self.assertEqual(p["gap_s"], p["frames_apart"][0] / 12.0)

    def test_the_baseline_counts_in_its_own_gaps(self):
        rng = np.random.default_rng(2)
        drawn = [video.pick(200, 24.0, rng, "steps") for _ in range(2000)]
        self.assertEqual(sorted({p["told"] for p in drawn}), [1.0, 2.0, 3.0, 4.0])
        for p in drawn:
            k, _, h = p["frames_apart"]
            self.assertEqual(h, int(p["told"]) * k)
            self.assertEqual(p["horizon_s"], h / 24.0)
        # the count says nothing of the frame rate: the same draws at another rate are told the same
        slow = [video.pick(200, 12.0, np.random.default_rng(3), "steps") for _ in range(5)]
        self.assertTrue(all(p["told"] in (1.0, 2.0, 3.0, 4.0) for p in slow))

    def test_a_video_too_short_for_what_was_drawn_gives_none(self):
        self.assertIsNone(video.pick(5, 24.0, np.random.default_rng(0)))
        seen = {None if (p := video.pick(9, 24.0, np.random.default_rng(seed))) is None else tuple(p["frames"])
                for seed in range(300)}  # fmt: skip
        self.assertIn(None, seen)
        for frames in seen - {None}:
            self.assertTrue(0 <= min(frames) and max(frames) <= 8)
        self.assertIn(8, {f[3] for f in seen - {None}})  # the last frame can be the later one
        self.assertIn(0, {min(f) for f in seen - {None}})  # and the first frame the earliest
        with self.assertRaises(ValueError):
            video.pick(100, 24.0, np.random.default_rng(0), "frames")
        with self.assertRaises(ValueError):
            video.pick(100, 0.0, np.random.default_rng(0))

    def test_one_crop_for_every_frame(self):
        base = np.random.default_rng(0).integers(0, 200, (1, 40, 60, 3), dtype=np.uint8)
        frames = np.concatenate([base + 10 * j for j in range(4)])  # the same picture, 10 brighter each frame
        std = torch.tensor(video.STD).view(1, 3, 1, 1)
        for seed in range(20):
            out = video.one_crop(frames, 32, np.random.default_rng(seed))
            self.assertEqual(out.shape, (4, 3, 32, 32))
            self.assertEqual(out.dtype, torch.float32)
            step = (out[1:] - out[:-1]) * std * 255.0
            self.assertLess((step - 10.0).abs().max().item(), 1e-2)
        flat = np.full((2, 16, 16, 3), 128, dtype=np.uint8)
        out = video.one_crop(flat, 8, np.random.default_rng(0))
        wanted = (128 / 255.0 - torch.tensor(video.MEAN)) / torch.tensor(video.STD)
        self.assertTrue(torch.allclose(out[0, :, 0, 0], wanted, atol=1e-5))
        # crops differ from draw to draw, and some are mirrored
        ramp = np.tile(np.arange(60, dtype=np.uint8)[None, None, :, None] * 4, (1, 40, 1, 3))
        crops = [video.one_crop(ramp, 16, np.random.default_rng(seed)) for seed in range(20)]
        rises = [float(crop[0, 0, 0, -1] - crop[0, 0, 0, 0]) for crop in crops]  # falls when mirrored
        self.assertTrue(min(rises) < 0 < max(rises))
        self.assertGreater(len({round(abs(rise), 3) for rise in rises}), 5)  # and of different widths

    def test_a_list_of_videos(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "list.csv"
            path.write_text("/a/b.webm 3\n\n/c d/e.mp4 -1\n/f/g.mp4\n/h/2020 clip.mp4\n")
            self.assertEqual(video.read_list(path), ["/a/b.webm", "/c d/e.mp4", "/f/g.mp4", "/h/2020 clip.mp4"])
            path.write_text("\n")
            with self.assertRaises(ValueError):
                video.read_list(path)

    def numbered(self, n_frames=80, fps=24.0, broken=()):
        """open_video for videos whose frame i is the value i all over."""

        def open_video(path):
            if path in broken:
                raise OSError("cannot be read")
            length = 6 if path == "short" else n_frames
            return length, fps, lambda index: np.stack([np.full((20, 24, 3), i, dtype=np.uint8) for i in index])

        return open_video

    def which_frames(self, example):
        mean, std = torch.tensor(video.MEAN)[0], torch.tensor(video.STD)[0]
        return [round(float((frame[0, 0, 0] * std + mean) * 255.0)) for frame in example["frames"]]

    def test_an_example_holds_the_four_frames_picked_and_their_true_times(self):
        torch.manual_seed(0)
        data = video.VideoMoments(["a", "b"], size=16, open_video=self.numbered())
        self.assertEqual(len(data), 2)
        for index in (0, 1, 0, 1, 0):
            example = data[index]
            self.assertEqual(example["frames"].shape, (4, 3, 16, 16))
            earlier, reference, anchor, later = self.which_frames(example)
            self.assertAlmostEqual(example["gap_s"].item(), (anchor - earlier) / 24.0, places=5)
            self.assertAlmostEqual(example["reference_s"].item(), (anchor - reference) / 24.0, places=5)
            self.assertAlmostEqual(example["horizon_s"].item(), (later - anchor) / 24.0, places=5)
            self.assertEqual(example["told"].item(), example["horizon_s"].item())
            self.assertEqual(anchor - reference, 3)
        steps = video.VideoMoments(["a"], size=16, horizon="steps", open_video=self.numbered())
        example = steps[0]
        earlier, _, anchor, later = self.which_frames(example)
        self.assertEqual(later - anchor, int(example["told"].item()) * (anchor - earlier))

    def test_a_video_that_cannot_be_used_gives_way_to_another(self):
        torch.manual_seed(0)
        data = video.VideoMoments(["bad", "short", "good"], size=16, open_video=self.numbered(broken=("bad",)))
        for index in (0, 1):
            self.assertEqual(data[index]["frames"].shape, (4, 3, 16, 16))
        self.assertGreaterEqual(data.unreadable, 1)
        hopeless = video.VideoMoments(["bad"], size=16, open_video=self.numbered(broken=("bad",)))
        with self.assertRaises(RuntimeError):
            hopeless[0]

    def test_a_loader_collates_examples_into_what_an_update_is_shown(self):
        torch.manual_seed(0)
        data = video.VideoMoments(["a", "b", "c"], size=16, open_video=self.numbered())
        batch = next(iter(torch.utils.data.DataLoader(data, batch_size=3)))
        self.assertEqual(batch["frames"].shape, (3, 4, 3, 16, 16))
        drawn, drawn_times, reference, reference_times, later = video.views(batch)
        self.assertEqual((drawn.shape, reference.shape, later.shape), ((3, 3, 2, 16, 16),) * 2 + ((3, 3, 1, 16, 16),))
        frames = batch["frames"]
        self.assertTrue(torch.equal(drawn[:, :, 0], frames[:, 0]))
        self.assertTrue(torch.equal(reference[:, :, 0], frames[:, 1]))
        self.assertTrue(torch.equal(drawn[:, :, 1], frames[:, 2]))  # both views END on the anchor frame
        self.assertTrue(torch.equal(reference[:, :, 1], frames[:, 2]))
        self.assertTrue(torch.equal(later[:, :, 0], frames[:, 3]))
        self.assertTrue(torch.equal(drawn_times, torch.stack([-batch["gap_s"], torch.zeros(3)], dim=1)))
        self.assertTrue(torch.equal(reference_times, torch.stack([-batch["reference_s"], torch.zeros(3)], dim=1)))

    def test_rendered_examples_are_the_scene_at_those_times(self):
        batch = video.rendered(5, generator(3))
        self.assertEqual(batch["frames"].shape, (5, 4, 3, world.FRAME, world.FRAME))
        again = generator(3)
        torch.randint(2**31, (1,), generator=again)
        scenes = world.draw_scenes(5, again)
        times = torch.stack([-batch["gap_s"], -batch["reference_s"], torch.zeros(5), batch["horizon_s"]], dim=1)
        self.assertTrue(torch.allclose(batch["frames"], world.render(scenes, times).transpose(1, 2), atol=1e-6))
        self.assertTrue(torch.equal(batch["told"], batch["horizon_s"]))
        steps = video.rendered(64, generator(4), "steps")
        self.assertEqual(sorted(set(steps["told"].tolist())), [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(torch.allclose(steps["horizon_s"], steps["told"] * steps["gap_s"]))
        again = generator(4)
        torch.randint(2**31, (1,), generator=again)
        later = world.render(world.draw_scenes(64, again), steps["horizon_s"][:, None])[:, :, 0]
        self.assertTrue(torch.allclose(steps["frames"][:, 3], later, atol=1e-6))  # at the seconds, not at the count


class OneUpdate(unittest.TestCase):
    def test_the_table_of_arms(self):
        self.assertEqual(set(stage_d.ARMS), set(stage_d.PURPOSE))
        full = stage_d.ARMS["D1"]
        self.assertEqual(full, dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", on="patches"))

        def differs(arm):
            return {key: value for key, value in stage_d.ARMS[arm].items() if value != full.get(key)}

        self.assertEqual(differs("D5"), {"timed": False, "rate": 0.0, "horizon": "steps"})
        self.assertEqual(differs("D8"), {"prediction": 0.0, "on": "summary"})
        self.assertEqual(differs("D9"), {"difference": "horizon"})
        self.assertEqual(differs("D10"), {"difference": "horizon", "lengths": (2, 3, 4, 6, 8)})
        arms = ["D1", "D10", "D11", "D12", "D13", "D14", "D15", "D16", "D5", "D8", "D9"]
        self.assertEqual(sorted(stage_d.ARMS), arms)
        self.assertEqual([arm for arm, setting in stage_d.ARMS.items() if "lengths" in setting],
                         ["D10", "D11", "D12", "D13", "D14", "D15", "D16"])
        self.assertEqual({k: v for k, v in stage_d.ARMS["D11"].items() if k != "changes"}, stage_d.ARMS["D10"])
        self.assertEqual(stage_d.DIFFERENCE_WEIGHT, stage_a.DIFFERENCE_WEIGHT)

    def test_the_head_of_an_arm(self):
        for arm in ("D1", "D5", "D8"):
            head = stage_d.build_head(32, 8, 16, 64, 8, stage_d.ARMS[arm], small=True)
            self.assertEqual(sorted(name for name, _ in head.named_children()), ["map", "predictor"], arm)
        head = stage_d.build_head(32, 8, 16, 64, 8, stage_d.ARMS["D9"], small=True)
        self.assertEqual(
            sorted(name for name, _ in head.named_children()),
            ["difference_encoder", "difference_predictor", "map", "predictor"],
        )
        frames = torch.randn(2, 3, 64, 64, generator=generator(3))
        self.assertEqual(head.difference_encoder(frames, frames.flip(0)).shape, (2, 64, 16))
        guessed = head.difference_predictor(torch.randn(2, 64, 16), torch.tensor([0.1, 0.3]))
        self.assertEqual(guessed.shape, (2, 64, 16))
        self.assertIsNotNone(head.difference_predictor.horizon)  # it is told a time
        # the sizes of a real run are those of the head the preflight timed
        real = stage_d.build_head(48, 4, 32, 64, 16, stage_d.ARMS["D9"])
        self.assertEqual(real.predictor.enter.out_features, 384)
        self.assertEqual(real.difference_encoder.embed.out_channels, 384)
        self.assertEqual(real.difference_encoder.embed.kernel_size, (16, 16))
        self.assertEqual(real.difference_predictor.leave.out_features, 32)
        for bad in (dict(stage_d.ARMS["D8"], difference="horizon"), dict(stage_d.ARMS["D5"], difference="horizon"),
                    dict(stage_d.ARMS["D1"], difference="shown")):  # fmt: skip
            with self.assertRaises(ValueError):
                stage_d.build_head(32, 8, 16, 64, 8, bad, small=True)

    def test_the_difference_term_of_d9(self):
        """Over the anchor frame and the frame a horizon later, predicted from
        the moment's tokens by a predictor told the horizon; the three terms
        beside it are D1's, to the last digit."""
        encoder, head, batch, setting = parts_of("D9")
        wake(encoder)
        plain_encoder, plain_head, _, plain = parts_of("D1")
        wake(plain_encoder)
        head.difference_encoder, head.difference_predictor = Keeps(head.difference_encoder), Keeps(
            head.difference_predictor
        )
        parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7)
        d1 = stage_d.loss_parts(plain_encoder, plain_head, batch, 64, plain, seed=7)
        self.assertEqual(sorted(set(parts) - set(d1)), ["difference", "difference_regulariser"])
        for key in d1:
            self.assertEqual(parts[key].item(), d1[key].item(), key)
        ((first, second), _), = head.difference_encoder.calls
        self.assertTrue(torch.equal(first, batch["frames"][:, 2]))  # the anchor frame
        self.assertTrue(torch.equal(second, batch["frames"][:, 3]))  # the frame a horizon later
        ((given, told), _), = head.difference_predictor.calls
        self.assertTrue(torch.equal(told, batch["told"]))
        self.assertTrue(torch.equal(told, batch["horizon_s"]))  # seconds
        self.assertFalse(torch.equal(told, batch["gap_s"]))
        drawn, drawn_times, _, _, _ = video.views(batch)
        at_drawn = head.map(encoder(drawn, drawn_times)[:, 64:])
        self.assertTrue(torch.allclose(given, at_drawn, atol=1e-6))  # the moment's tokens, of the drawn view
        changed = head.difference_encoder.inner(batch["frames"][:, 2], batch["frames"][:, 3])
        wanted = terms.prediction_term(head.difference_predictor.inner(at_drawn, batch["told"]), changed)
        self.assertAlmostEqual(parts["difference"].item(), wanted.item(), places=5)
        weight = stage_a.REGULARISER_PER_FRAME * 4
        own = weight * terms.token_regulariser(changed, 7 + 300)
        self.assertAlmostEqual(parts["difference_regulariser"].item(), own.item(), places=4)
        self.assertGreater(parts["difference"].item(), 0)
        # what the two frames share does not reach it: the same picture added to both changes nothing
        more = torch.randn(4, 3, 64, 64, generator=generator(5))
        shifted = head.difference_encoder.inner(batch["frames"][:, 2] + more, batch["frames"][:, 3] + more)
        self.assertTrue(torch.allclose(shifted, changed, atol=1e-4))

    def test_the_difference_term_reaches_the_encoder_and_its_own_parts(self):
        encoder, head, batch, setting = parts_of("D9")
        wake(encoder)
        for p in encoder.parameters():
            p.requires_grad_(True)
        parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
        parts["difference"].backward(retain_graph=True)
        for name, part in (("the encoder", encoder), ("its encoder", head.difference_encoder),
                           ("its predictor", head.difference_predictor), ("the map", head.map)):  # fmt: skip
            got = sum(p.grad.abs().sum().item() for p in part.parameters() if p.grad is not None)
            self.assertGreater(got, 0, name)
        self.assertTrue(all(p.grad is None for p in head.predictor.parameters()))  # term 2's predictor is not its
        head.zero_grad()
        parts["difference_regulariser"].backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in head.difference_encoder.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in head.difference_predictor.parameters()))  # only what it embeds

    def test_the_parts_are_the_terms_on_the_anchor_frames_tokens(self):
        for arm in ("D1", "D5"):
            encoder, head, batch, setting = parts_of(arm)
            if setting["timed"]:
                wake(encoder)
            parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7)
            drawn, drawn_times, reference, reference_times, later = video.views(batch)

            def anchor_tokens(clip, times):
                out = encoder(clip, times) if setting["timed"] else encoder(clip)
                return head.map(out[:, 64:])  # of the two frames fed, the later one's

            at_drawn, at_reference = anchor_tokens(drawn, drawn_times), anchor_tokens(reference, reference_times)
            target = head.map(encoder(later))
            self.assertAlmostEqual(parts["rate"].item(), terms.rate_term(at_drawn, at_reference).item(), places=5)
            wanted = terms.prediction_term(head.predictor(at_drawn, batch["told"]), target)
            self.assertAlmostEqual(parts["prediction"].item(), wanted.item(), places=5)
            shown = (at_drawn, at_reference, target)
            regulariser = sum(terms.token_regulariser(v, 7 + 100 * i) for i, v in enumerate(shown)) / 3.0
            weight = stage_a.REGULARISER_PER_FRAME * 4
            self.assertAlmostEqual(parts["regulariser"].item(), weight * regulariser.item(), places=4)
            self.assertGreater(parts["rate"].item(), 0, arm)

    def test_what_the_encoder_is_fed_and_told(self):
        for arm in ("D1", "D5"):
            encoder, head, batch, setting = parts_of(arm)
            kept = Keeps(encoder)
            stage_d.loss_parts(kept, head, batch, 64, setting, seed=0)
            drawn, drawn_times, reference, reference_times, later = video.views(batch)
            self.assertEqual(len(kept.calls), 2)
            (two_views, _), (alone, _) = kept.calls
            self.assertTrue(torch.equal(two_views[0], torch.cat([drawn, reference])))
            self.assertTrue(torch.equal(alone[0], later))
            if setting["timed"]:
                self.assertTrue(torch.equal(two_views[1], torch.cat([drawn_times, reference_times])))
                self.assertTrue((two_views[1][:, 0] < 0).all() and (two_views[1][:, 1] == 0).all())
                self.assertTrue(torch.equal(alone[1], torch.zeros(4, 1)))  # one frame: no gap to tell
            else:
                self.assertEqual((len(two_views), len(alone)), (1, 1))  # no times at all

    def test_the_predictor_is_told_the_horizon_and_never_the_gap(self):
        for arm in ("D1", "D5"):
            encoder, head, batch, setting = parts_of(arm)
            head.predictor = Keeps(head.predictor)
            stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
            ((_, told), _), = head.predictor.calls
            self.assertTrue(torch.equal(told, batch["told"]))
            self.assertFalse(torch.equal(told, batch["gap_s"]))
        self.assertTrue(torch.equal(batch["told"], batch["told"].round()))  # the baseline's is a count of steps

    def test_both_views_and_the_later_frame_carry_gradients(self):
        """No stop-gradient: with the regulariser out of the way the anchor
        frame's tokens of the reference view and the later frame's tokens
        each get a gradient from the two terms."""
        encoder, head, batch, setting = parts_of("D1")
        wake(encoder)
        seen, mapping = [], head.map

        class Map(torch.nn.Module):
            def forward(self, tokens):
                out = mapping(tokens)
                out.retain_grad()
                seen.append(out)
                return out

        head.map = Map()
        zero = lambda tokens, seed, **how: tokens.sum() * 0.0  # noqa: E731
        with mock.patch.object(terms, "token_regulariser", zero):
            parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
        stage_d.total_of(parts, setting, 10, 0).backward()
        moments, target = seen
        self.assertGreater(moments.grad[:4].abs().sum().item(), 0)  # the drawn view
        self.assertGreater(moments.grad[4:].abs().sum().item(), 0)  # the reference view
        self.assertGreater(target.grad.abs().sum().item(), 0)  # the later frame
        self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder.gap.parameters()), 0)

    def test_on_the_summary_token_only(self):
        encoder, head, batch, setting = parts_of("D8")
        wake(encoder)
        kept = Keeps(encoder)
        parts = stage_d.loss_parts(kept, head, batch, 64, setting, seed=5)
        self.assertEqual(len(kept.calls), 1)  # the later frame is not fed: there is no prediction term
        self.assertEqual(kept.calls[0][1], {"with_summary": True})
        drawn, drawn_times, reference, reference_times, _ = video.views(batch)
        at_drawn = head.map(encoder(drawn, drawn_times, with_summary=True)[1])[:, None]
        at_reference = head.map(encoder(reference, reference_times, with_summary=True)[1])[:, None]
        self.assertAlmostEqual(parts["rate"].item(), terms.rate_term(at_drawn, at_reference).item(), places=5)
        self.assertEqual(parts["prediction"].item(), 0.0)
        across = sum(
            terms.token_regulariser(v, 5 + 100 * i, within_frame=False) for i, v in enumerate((at_drawn, at_reference))
        )
        weight = stage_a.REGULARISER_PER_FRAME * 4
        self.assertAlmostEqual(parts["regulariser"].item(), weight * across.item() / 2.0, places=4)
        stage_d.total_of(parts, setting, 10, 0).backward()
        self.assertEqual(sum(p.grad.abs().sum().item() for p in head.predictor.parameters() if p.grad is not None), 0)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder.gap.parameters()), 0)

    def test_the_rate_term_is_read_in_two_parts_that_add_up_to_it(self):
        torch.manual_seed(0)
        one, other = torch.randn(4, 9, 5), torch.randn(4, 9, 5)
        shared, rest = stage_d.rate_in_two_parts(one, other)
        self.assertAlmostEqual((shared + rest).item(), terms.rate_term(one, other).item(), places=6)
        by_hand = (one - other).mean(dim=1).square().mean()
        self.assertAlmostEqual(shared.item(), by_hand.item(), places=6)
        # a shift every token of a frame shares is all in the first part; a change of one patch mostly in the second
        whole_frame = one + torch.randn(4, 1, 5)
        shared, rest = stage_d.rate_in_two_parts(whole_frame, one)
        self.assertGreater(shared.item(), 0.1)
        self.assertLess(rest.item(), 1e-10)
        one_patch = one.clone()
        one_patch[:, 3] += 1.0
        shared, rest = stage_d.rate_in_two_parts(one_patch, one)
        self.assertAlmostEqual(shared.item(), 1.0 / 81.0, places=6)
        self.assertAlmostEqual(rest.item(), 1.0 / 9.0 - 1.0 / 81.0, places=6)
        self.assertFalse(stage_d.rate_in_two_parts(one.requires_grad_(), other)[0].requires_grad)  # read, not trained

    def test_the_two_parts_are_in_every_arm_and_change_no_total(self):
        for arm in ("D1", "D5", "D8"):
            encoder, head, batch, setting = parts_of(arm)
            if setting["timed"]:
                wake(encoder)
            parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
            self.assertAlmostEqual(
                (parts["rate_frame_mean"] + parts["rate_rest"]).item(), parts["rate"].item(), places=5, msg=arm
            )
            three = {key: parts[key] for key in ("rate", "prediction", "regulariser")}
            with_them, without = (stage_d.total_of(given, setting, 10, 0).item() for given in (parts, three))
            self.assertEqual(with_them, without)
            if arm == "D8":
                self.assertEqual(parts["rate_rest"].item(), 0.0)  # one token a clip: nothing but the shared part
            else:
                self.assertGreater(parts["rate_rest"].item(), 0.0)

    def test_the_weights_of_the_terms_and_the_ramp(self):
        parts = {"rate": torch.tensor(3.0), "prediction": torch.tensor(5.0), "regulariser": torch.tensor(0.5)}
        self.assertAlmostEqual(stage_d.total_of(parts, stage_d.ARMS["D1"], 100, 0).item(), 8.5)
        self.assertAlmostEqual(stage_d.total_of(parts, stage_d.ARMS["D5"], 100, 0).item(), 5.5)
        self.assertAlmostEqual(stage_d.total_of(parts, stage_d.ARMS["D8"], 100, 0).item(), 3.5)
        for update, wanted in ((0, 5.5), (250, 6.25), (1000, 8.5), (5000, 8.5)):
            self.assertAlmostEqual(stage_d.total_of(parts, stage_d.ARMS["D1"], update, 1000).item(), wanted)
        more = {**parts, "difference": torch.tensor(2.0), "difference_regulariser": torch.tensor(0.25)}
        self.assertAlmostEqual(stage_d.total_of(more, stage_d.ARMS["D9"], 100, 0).item(), 8.5 + 2.0 + 0.25)
        self.assertAlmostEqual(stage_d.total_of(more, stage_d.ARMS["D9"], 0, 1000).item(), 5.5 + 2.0 + 0.25)  # no ramp
        self.assertAlmostEqual(stage_d.total_of(more, stage_d.ARMS["D1"], 100, 0).item(), 8.5)  # not of D1
        with self.assertRaises(KeyError):
            stage_d.total_of(parts, stage_d.ARMS["D9"], 100, 0)

    def test_two_frames_must_give_two_frames_of_tokens(self):
        encoder, head, batch, setting = parts_of("D1")
        with self.assertRaises(ValueError):
            stage_d.loss_parts(encoder, head, batch, 63, setting, seed=0)
        with self.assertRaises(ValueError):
            stage_d.tokens_of(encoder, video.views(batch)[0])  # two frames and no times

    def test_it_starts_as_the_released_model_and_the_check_sees_when_it_does_not(self):
        encoder, _, batch, _ = parts_of("D1")
        self.assertEqual(stage_d.starts_as_released(encoder, batch, torch.device("cpu")), 0.0)
        wake(encoder)
        self.assertGreater(stage_d.starts_as_released(encoder, batch, torch.device("cpu")), 1e-3)
        self.assertEqual(stage_d.starts_as_released(parts_of("D5")[0], batch, torch.device("cpu")), 0.0)


class SecondsInTheAttention(unittest.TestCase):
    def made(self, rotary=True, depth=2):
        torch.manual_seed(0)
        model = timed.SmallReleased(dim=64, patch=8, depth=depth, rotary=True)
        return timed.TimedPatchTokens(model, 64, 8, rotary=rotary).eval()

    @torch.no_grad()
    def test_the_model_s_own_step_gives_the_model_s_own_tokens(self):
        encoder, plain, clip = self.made(), self.made(rotary=False), torch.randn(3, 3, 5, 32, 32)
        own = torch.arange(5)[None].expand(3, -1) * timed.FRAME_S
        released = plain.model(pixel_values=clip).last_hidden_state[:, 1:]
        for start in (0.0, 2.0, -0.5):
            self.assertTrue(torch.equal(encoder(clip, own + start), released))
        self.assertTrue(torch.equal(encoder(clip[:, :, :1]), plain(clip[:, :, :1])))  # one frame has no gap
        self.assertTrue(torch.equal(encoder.model(pixel_values=clip).last_hidden_state[:, 1:], released))  # not told
        wake(encoder)  # the times enter at the input as well, once that is trained
        self.assertGreater(float((encoder(clip, own) - released)[:, 16:].abs().mean()), 0.01)

    @torch.no_grad()
    def test_other_times_turn_time_and_nothing_else(self):
        encoder, clip = self.made(depth=1), torch.randn(2, 3, 4, 32, 32)
        layer, seen = encoder.model.encoder.blocks[0].attn, []
        own = type(layer).__mro__[1]
        turn = own._apply_rope
        with mock.patch.object(own, "_apply_rope", lambda s, q, k, p: seen.append(p) or turn(s, q, k, p)):
            times = torch.tensor([[-0.5, -0.25, -1 / 24, 0.0], [-0.375, -0.25, -0.125, 0.0]])
            encoder(clip, times)
        along, row, column = seen[0]
        self.assertEqual(tuple(along.shape), (2, 4 * 16))
        torch.testing.assert_close(along[0, ::16], torch.tensor([-1.0, 1.0, 3 - 1 / 3, 3.0]))
        self.assertTrue(torch.equal(along[1, ::16], torch.arange(4.0)))
        self.assertTrue(torch.equal(row, torch.arange(16).repeat(4) // 4))
        self.assertTrue(torch.equal(column, torch.arange(16).repeat(4) % 4))
        self.assertIsNone(layer.seconds)  # and forgotten after

    def test_a_frozen_copy_is_not_told_the_times_of_the_one_it_was_made_from(self):
        encoder = self.made()
        frozen = copy.deepcopy(encoder)
        encoder._tell_layers(torch.zeros(1, 32))
        self.assertTrue(all(one.attn.seconds is None for one in frozen.model.encoder.blocks))
        self.assertFalse(any(one.attn.seconds is None for one in encoder.model.encoder.blocks))

    def test_what_is_refused(self):
        with self.assertRaisesRegex(ValueError, "0 rotary layers"):
            timed.TimedPatchTokens(timed.SmallReleased(dim=64, patch=8), 64, 8, rotary=True)
        encoder = self.made()
        with self.assertRaises(ValueError):
            encoder._tell_layers(torch.zeros(1, 7))
            encoder.model(pixel_values=torch.randn(1, 3, 2, 32, 32))


def arguments(folder, arm="D1", **more):
    given = dict(steps=6, batch=4, freeze=2, ramp=3, log_every=2, save_every=3, keep_every=6, width=16)
    given.update(more)
    argv = ["--arm", arm, "--toy", "--rendered", "--out", str(folder)]
    for key, value in given.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def run(folder, arm="D1", read=None, **more):
    lines = []
    report = stage_d.main(arguments(folder, arm, **more), log=lines.append, read=read)
    return report, lines


def reading(sensitivity, share=0.9):
    return {
        "sensitivity": {str(pair): sensitivity for pair in (1, 2, 4, 6)},
        "share": {str(pair): share for pair in (1, 2, 4, 6)},
        "seconds": 0.0,
    }


class TheRun(unittest.TestCase):
    def test_the_learning_rates(self):
        args = argparse.Namespace(steps=1000, lr=1.0, encoder_lr_scale=0.1, freeze=100)
        new = [stage_d.rates(update, args)[0] for update in range(1000)]
        released = [stage_d.rates(update, args)[1] for update in range(1000)]
        self.assertAlmostEqual(max(new), 1.0)
        self.assertAlmostEqual(new[0], 1.0 / 50)
        self.assertEqual(set(released[:100]), {0.0})  # not trained for the first `freeze` updates
        self.assertGreater(released[100], 0.0)
        self.assertLess(released[100], 0.01)  # and then warmed up from there
        self.assertAlmostEqual(max(released), 0.1)
        self.assertAlmostEqual(stage_d.rates(1000, args)[1], 0.01)  # a cosine to a tenth
        self.assertTrue(all(a >= b for a, b in zip(released[145:], released[146:])))

    def test_the_released_weights_wait_and_the_new_parts_do_not(self):
        def weights_after(steps):
            with tempfile.TemporaryDirectory() as folder:
                run(folder, steps=steps, freeze=4, save_every=steps, keep_every=steps)
                saved = {
                    update: torch.load(Path(folder) / "toy-D1-seed0" / f"weights_{update:06d}.pt", weights_only=True)
                    for update in (0, steps)
                }
            return saved[0], saved[steps]

        def moved(first, last, part, own):
            keys = [k for k in first[part] if k.startswith("gap.") == own] if part == "encoder" else list(first[part])
            return max((first[part][k].float() - last[part][k].float()).abs().max().item() for k in keys)

        first, last = weights_after(4)  # every update inside the wait
        self.assertEqual(moved(first, last, "encoder", own=False), 0.0)
        self.assertGreater(moved(first, last, "encoder", own=True), 0.0)  # the gap embedding is trained from the start
        self.assertGreater(moved(first, last, "head", own=False), 0.0)
        first, last = weights_after(6)  # two updates after it
        self.assertGreater(moved(first, last, "encoder", own=False), 0.0)

    def test_during_the_wait_the_released_weights_get_no_gradient(self):
        """Not a learning rate of 0 alone: no gradient is taken for them, so
        the optimiser holds nothing of the updates in which the new parts
        were still random."""
        with_gradient, clip = [], torch.nn.utils.clip_grad_norm_

        def counted(weights, most):
            with_gradient.append(sum(p.grad is not None for p in weights))
            return clip(weights, most)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(torch.nn.utils, "clip_grad_norm_", counted):
            run(folder, steps=6, freeze=4, save_every=6, keep_every=6)
        self.assertEqual(len(set(with_gradient[:4])), 1)
        self.assertEqual(len(set(with_gradient[4:])), 1)
        self.assertGreater(with_gradient[4], with_gradient[0] + 5)  # the released weights join at update 4

    def test_the_regulariser_draws_anew_at_every_update(self):
        seeds, real = [], stage_d.loss_parts

        def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            seeds.append(seed)
            return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", kept):
            stage_d.main(arguments(folder) + ["--seed", "40"], log=lambda *a: None)
        self.assertEqual(seeds, [40, 41, 42, 43, 44, 45])

    def test_an_encoder_that_does_not_start_as_the_released_one_is_not_trained(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "starts_as_released", lambda *a: 0.5):
            with self.assertRaises(SystemExit):
                run(folder)
            self.assertFalse(list(Path(folder).rglob("weights_*.pt")))

    def test_the_frames_are_drawn_as_the_arm_says(self):
        for arm, horizon in (("D1", "seconds"), ("D5", "steps"), ("D8", "seconds"), ("D9", "seconds")):
            with tempfile.TemporaryDirectory() as folder:
                with mock.patch.object(video, "rendered", wraps=video.rendered) as drawn:
                    run(folder, arm)
            self.assertEqual({call.args[2] for call in drawn.call_args_list}, {horizon}, arm)
            self.assertEqual({call.args[0] for call in drawn.call_args_list}, {4})

    def test_what_is_saved_read_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            seen = []

            def read(path, update):
                seen.append((update, os.path.exists(path)))
                return reading(0.8)

            report, lines = run(folder, read=read, steps=12, save_every=3, keep_every=6)
            where = Path(folder) / "toy-D1-seed0"
            self.assertEqual(seen, [(0, True), (3, True), (6, True), (9, True), (12, True)])
            self.assertEqual(sorted(p.name for p in where.glob("weights_*.pt")),
                             ["weights_000000.pt", "weights_000006.pt", "weights_000012.pt"])  # fmt: skip
            self.assertEqual([os.path.basename(p) for p in report["kept"]],
                             ["weights_000000.pt", "weights_000006.pt", "weights_000012.pt"])  # fmt: skip
            self.assertEqual([entry["update"] for entry in report["along"]], [0, 3, 6, 9, 12])
            self.assertEqual([entry["update"] for entry in report["loss"]], [2, 4, 6, 8, 10, 12])
            self.assertEqual(report["ended"], "ran its 12 updates")
            written = json.loads((where / "report.json").read_text())
            self.assertEqual(written["ended"], report["ended"])
            self.assertEqual(written["setting"], stage_d.ARMS["D1"])
            self.assertEqual(written["differs_from_released_before_training"], 0.0)
            self.assertEqual(written["constants"]["reference_s"], video.REFERENCE_S)
            self.assertEqual(written["arguments"]["freeze"], 2)
            self.assertTrue(any(line.startswith("  reading at update 0") for line in lines))
            self.assertTrue(any("0.80 / +0.90" in line for line in lines))
            for entry in report["loss"]:
                self.assertEqual(sorted(entry), sorted(
                    ["update", "rate", "prediction", "regulariser", "total", "seconds", "seconds_waiting_for_frames"]
                    + ["rate_frame_mean", "rate_rest"]
                ))  # fmt: skip
                self.assertAlmostEqual(entry["rate_frame_mean"] + entry["rate_rest"], entry["rate"], places=5)
            printed = [line for line in lines if line.startswith("update")]
            self.assertEqual(len(printed), len(report["loss"]))
            for line, entry in zip(printed, report["loss"]):  # each part under its own name
                parts = f"rate {entry['rate']:.4f} (frame mean {entry['rate_frame_mean']:.4f}, rest "
                self.assertIn(parts + f"{entry['rate_rest']:.4f})  prediction {entry['prediction']:.4f}", line)
            self.assertTrue(any(entry["rate_frame_mean"] != entry["rate_rest"] for entry in report["loss"]))

    def test_a_fall_of_sensitivity_stops_the_run_and_keeps_its_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            answers = iter([reading(0.80), reading(0.70), reading(0.64), reading(0.10)])
            report, lines = run(folder, read=lambda path, update: next(answers), steps=12, save_every=3, keep_every=12)
            self.assertEqual([entry["update"] for entry in report["along"]], [0, 3, 6])  # 0.70 is not a fall of 0.15
            self.assertTrue(report["ended"].startswith("stopped at update 6: sensitivity 0.64 against 0.80"))
            names = sorted(p.name for p in (Path(folder) / "toy-D1-seed0").glob("weights_*.pt"))
            self.assertEqual(names, ["weights_000000.pt", "weights_000006.pt"])
            self.assertEqual(report["loss"][-1]["update"], 6)
            self.assertTrue(any(line.startswith("stopped at update 6") for line in lines))

    def test_the_rule_of_the_fall(self):
        first = reading(0.80)
        self.assertFalse(stage_d.fallen(first, reading(0.66), 0.15))
        self.assertTrue(stage_d.fallen(first, reading(0.65), 0.15))
        self.assertFalse(stage_d.fallen(first, reading(0.99), 0.15))  # a rise is not a fall
        self.assertTrue(stage_d.fallen(reading(0.75), reading(0.5), 0.25))  # exactly the fall named
        self.assertFalse(stage_d.fallen(reading(0.75), reading(0.5), 0.375))
        mixed = {"sensitivity": {"1": 0.0, "2": 0.5, "4": 0.7, "6": 0.9}}  # the pair of one frame is not in the rule
        self.assertAlmostEqual(stage_d.mean_sensitivity(mixed), 0.7)
        self.assertEqual(stage_d.READ_PAIRS, (2, 4, 6))

    def test_without_readings_it_runs_through_and_a_fall_at_the_last_update_ends_it_as_run(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _ = run(folder)
            self.assertEqual(report["along"], [])
            self.assertEqual(report["ended"], "ran its 6 updates")
        with tempfile.TemporaryDirectory() as folder:
            answers = iter([reading(0.8), reading(0.8), reading(0.1)])
            report, _ = run(folder, read=lambda path, update: next(answers))
            self.assertEqual(report["ended"], "ran its 6 updates")
            self.assertEqual(len(report["along"]), 3)

    def test_each_arm_runs_and_trains_what_it_says(self):
        for arm, has_gap in (("D1", True), ("D5", False), ("D8", True)):
            with tempfile.TemporaryDirectory() as folder:
                report, lines = run(folder, arm)
                saved = torch.load(Path(folder) / f"toy-{arm}-seed0" / "weights_000006.pt", weights_only=True)
            self.assertEqual(saved["timed"], has_gap, arm)
            self.assertEqual(saved["arm"], arm)
            self.assertEqual(saved["update"], 6)
            self.assertEqual(any(key.startswith("gap.") for key in saved["encoder"]), has_gap, arm)
            if has_gap:
                self.assertGreater(saved["encoder"]["gap.net.2.weight"].abs().max().item(), 0.0)  # it left zero
            self.assertTrue(all(math.isfinite(entry["total"]) for entry in report["loss"]))
            if arm == "D8":
                self.assertEqual({entry["prediction"] for entry in report["loss"]}, {0.0})
            self.assertFalse(any(key.startswith("difference") for key in saved["head"]), arm)
            self.assertFalse(any("difference" in key for entry in report["loss"] for key in entry), arm)
            self.assertFalse(any("difference" in line for line in lines if line.startswith("update")), arm)
            self.assertTrue(all("frame mean" in line for line in lines if line.startswith("update")), arm)

    def test_d9_runs_and_trains_its_second_encoder_and_predictor(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines = run(folder, "D9")
            where = Path(folder) / "toy-D9-seed0"
            before, after = (
                torch.load(where / f"weights_{update:06d}.pt", weights_only=True) for update in (0, 6)
            )
            written = json.loads((where / "report.json").read_text())
        self.assertEqual(written["setting"], stage_d.ARMS["D9"])
        self.assertEqual(written["constants"]["difference_weight"], 1.0)
        for part in ("difference_encoder.", "difference_predictor.", "map.", "predictor."):
            names = [key for key in after["head"] if key.startswith(part)]
            self.assertTrue(names, part)
            moved = max((after["head"][key].float() - before["head"][key].float()).abs().max().item() for key in names)
            self.assertGreater(moved, 0.0, part)  # a new part, trained from the first update
        self.assertEqual(sorted(before["encoder"]), sorted(after["encoder"]))
        self.assertTrue(after["timed"])
        for entry in report["loss"]:
            self.assertGreater(entry["difference"], 0.0)
            self.assertGreater(entry["difference_regulariser"], 0.0)
            self.assertTrue(math.isfinite(entry["total"]))
            self.assertGreater(entry["total"], entry["difference"])  # it is in the total
        updates = [line for line in lines if line.startswith("update")]
        self.assertTrue(updates and all("  difference " in line for line in updates))
        # the same seed with and without the term: another run from the first update on
        with tempfile.TemporaryDirectory() as folder:
            plain, _ = run(folder, "D1")
        self.assertNotEqual(plain["loss"][-1]["rate"], report["loss"][-1]["rate"])

    def test_the_same_seed_gives_the_same_run_and_another_seed_another(self):
        def totals(seed):
            with tempfile.TemporaryDirectory() as folder:
                report = stage_d.main(arguments(folder) + ["--seed", str(seed)], log=lambda *a: None)
            return [entry["total"] for entry in report["loss"]]

        self.assertEqual(totals(3), totals(3))
        self.assertNotEqual(totals(3), totals(4))

    def test_a_term_that_is_not_a_number_ends_the_run(self):
        def broken(*given, **how):
            parts = real(*given, **how)
            return {**parts, "rate": parts["rate"] * float("nan")}

        real = stage_d.loss_parts
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", broken):
            with self.assertRaises(FloatingPointError):
                run(folder)

    def test_what_the_command_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            base = ["--arm", "D1", "--out", folder]
            for bad in (
                base + ["--levjepa", "/m", "--rendered"],  # rendered frames are for the small model
                base + ["--toy", "--rendered", "--tapvid", "/t"],  # readings load the released model
                base + ["--toy", "--rendered", "--batch", "1"],
                base + ["--toy", "--rendered", "--save-every", "0"],
                base + ["--toy"],  # no frames
                base + ["--rendered"],  # no model
                base + ["--toy", "--rendered", "--videos", "/v"],
            ):
                with self.subTest(argv=bad), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    stage_d.main(bad, log=lambda *a: None)

    def test_a_run_on_a_list_of_videos(self):
        """Through the loader: examples from a list, decoded by a stand-in."""

        def open_video(path):
            rng = np.random.default_rng(len(path))
            frames = rng.integers(0, 255, (60, 40, 48, 3), dtype=np.uint8)
            return 60, 12.0, lambda index: frames[list(index)]

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
            argv = ["--arm", "D1", "--toy", "--videos", str(listed), "--out", folder, "--size", "32", "--workers", "0",
                    "--steps", "4", "--batch", "3", "--freeze", "1", "--ramp", "2", "--log-every", "2",
                    "--save-every", "4", "--keep-every", "4", "--width", "16"]  # fmt: skip
            lines = []
            with mock.patch.object(video, "open_with_decord", open_video):
                report = stage_d.main(argv, log=lines.append)
                for arm, horizon in (("D5", "steps"), ("D1", "seconds")):
                    with mock.patch.object(video, "VideoMoments", wraps=video.VideoMoments) as made:
                        stage_d.main(["--arm", arm] + argv[2:] + ["--overwrite"], log=lambda *a: None)
                    self.assertEqual(made.call_args.args[1:3], (32, horizon), arm)
            self.assertEqual(report["ended"], "ran its 4 updates")
            self.assertIn("5 videos of", report["frames"])
            self.assertEqual(len(report["loss"]), 2)
            self.assertTrue(any("differs from the released one by 0.00e+00" in line for line in lines))


class TheReading(unittest.TestCase):
    def report(self, folder, name, sensitivity=(0.4, 0.5, 0.6, 0.7), share=(1.0, 0.9, 0.8, None)):
        fitted = {
            str(pair): {"sensitivity": {"value": s}, "share": {"value": v}}
            for pair, s, v in zip((1, 2, 4, 6), sensitivity, share)
        }
        path = Path(folder) / name
        path.write_text(json.dumps({"alone": {"readout": fitted}, "past": None}))
        return path

    def test_a_report_of_the_point_track_command_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            found = stage_d.read_report(self.report(folder, "r.json"))
        self.assertEqual(found["sensitivity"], {"1": 0.4, "2": 0.5, "4": 0.6, "6": 0.7})
        self.assertEqual({k: v for k, v in found["share"].items() if k != "6"}, {"1": 1.0, "2": 0.9, "4": 0.8})
        self.assertTrue(math.isnan(found["share"]["6"]))  # a share that could not be read
        self.assertAlmostEqual(stage_d.mean_sensitivity(found), 0.6)

    def test_the_command_is_the_tests_own_with_pairs_that_end_at_the_label(self):
        reader = stage_d.PointTrackReading("/m/LeVJEPA", "/d/robotap", "/o/readings", videos=40, every=12, size=256)
        command = reader.command("/o/weights_000500.pt", 500)
        self.assertEqual(command[1:4], ["-m", "evals.input_format_study.run", "pointtrack"])
        parser = study.build_parser()
        args = parser.parse_args(command[3:])  # the command's own parser takes it
        self.assertEqual((args.levjepa, args.levjepa_weights), ("/m/LeVJEPA", "/o/weights_000500.pt"))
        self.assertEqual((args.anchor, args.layouts, args.every, args.size), ("last", ["alone"], 12, 256))
        self.assertEqual((args.max_videos, args.tag), (40, "update000500"))
        self.assertEqual((args.out, args.tapvid), ("/o/readings", "/d/robotap"))
        self.assertEqual(args.partitions, 0)
        self.assertFalse(args.false_clock)

    def test_the_file_it_wrote_is_found_and_a_failure_is_not_passed_over(self):
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "readings")

            def ran(code, files):
                def run(command, stdout, stderr):
                    stdout.write("the command's own lines\n")
                    for name in files:
                        self.report(out, name)
                    return argparse.Namespace(returncode=code)

                return run

            good = ran(0, ["g0_pointtrack_LeVJEPA_weights_000500_anchorlast_alone_every12_first40_update000500.json"])
            reader = stage_d.PointTrackReading("/m", "/d", out, run=good)
            found = reader("/o/weights_000500.pt", 500)
            self.assertEqual(found["sensitivity"]["6"], 0.7)
            self.assertTrue(found["file"].endswith("update000500.json"))
            self.assertIn("the command's own lines", (Path(out) / "update000500.log").read_text())
            failed = ran(1, ["g0_pointtrack_LeVJEPA_update001000.json"])  # it left a file and still failed
            with self.assertRaisesRegex(RuntimeError, "failed"):
                stage_d.PointTrackReading("/m", "/d", out, run=failed)("/o/w.pt", 1000)
            with self.assertRaises(RuntimeError):
                stage_d.PointTrackReading("/m", "/d", out, run=ran(0, []))("/o/w.pt", 1500)  # nothing written
            two = ran(0, ["g0_pointtrack_a_update002000.json", "g0_pointtrack_b_update002000.json"])
            with self.assertRaises(RuntimeError):
                stage_d.PointTrackReading("/m", "/d", out, run=two)("/o/w.pt", 2000)


class BackIntoTheEvaluations(unittest.TestCase):
    def saved(self, folder, is_timed):
        encoder = small(is_timed, seed=3)
        if is_timed:
            wake(encoder, seed=4)
        with torch.no_grad():
            for p in encoder.model.parameters():
                p.add_(0.01)  # as if trained
        path = os.path.join(folder, "weights_000500.pt")
        stage_d.save(path, encoder, preflight.Head(32, 8, 16, 32, 4), 500, "D1" if is_timed else "D5")
        return encoder, path

    def test_saved_weights_give_the_trained_encoder_back(self):
        clip = torch.randn(2, 3, 2, 32, 32, generator=generator(2))
        times = torch.tensor([[-0.1, 0.0], [-0.2, 0.0]])
        for is_timed in (True, False):
            with tempfile.TemporaryDirectory() as folder:
                trained, path = self.saved(folder, is_timed)
                torch.manual_seed(9)
                fresh = timed.SmallReleased(dim=32, patch=8, depth=1)  # the released model, as it is downloaded
                loaded = external.with_trained_weights(fresh, 32, 8, path).eval()
            self.assertEqual(loaded.takes_frame_times, is_timed)
            given = (clip, times) if is_timed else (clip,)
            self.assertTrue(torch.equal(loaded(*given), trained(*given)))

    def test_a_file_that_is_not_this_encoders_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            _, path = self.saved(folder, True)
            saved = torch.load(path, weights_only=True)
            del saved["encoder"]["gap.none"]
            torch.save(saved, path)
            with self.assertRaises(RuntimeError):
                external.with_trained_weights(timed.SmallReleased(dim=32, patch=8, depth=1), 32, 8, path)

    def test_the_probe_loads_them_and_names_its_result_after_the_run(self):
        loaded = (small(), {"patch_size": 8, "tubelet_size": 1})
        with mock.patch.object(external, "load_levjepa", return_value=loaded) as load:
            cfg = {"feature_mode": "clip", "frames_per_clip": 16, "short_side": 64}
            args_eval = {"levjepa": "/m/LeVJEPA-1.5-Large", "levjepa_weights": "/runs/LeV-D1-seed0/weights_000500.pt"}
            encoder, name, _ = tracking.load_probe_encoder(args_eval, cfg, torch.device("cpu"))
        load.assert_called_once_with("/m/LeVJEPA-1.5-Large", weights="/runs/LeV-D1-seed0/weights_000500.pt")
        self.assertEqual(name, "LeVJEPA-1.5-Large_LeV-D1-seed0_weights_000500.pt")
        self.assertTrue(encoder.takes_frame_times)
        self.assertEqual(cfg["tubelet_size"], 1)
        with self.assertRaises(ValueError):
            tracking.load_probe_encoder({"levjepa_weights": "/w.pt", "folder": "/f"}, dict(cfg), torch.device("cpu"))

    def _command(self, root, name, extra, encoder):
        """A point-track command of `evals.input_format_study.run`, whole, on
        `encoder` in place of the one it would load."""

        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder, {"patch_size": 16, "tubelet_size": 1}, "LeV-D1-seed0_weights_000500", torch.device("cpu")

        argv = [
            name, "--levjepa", "/m/L", "--levjepa-weights", "/r/w.pt", "--tapvid", str(root / "tapvid.pkl"),
            "--out", str(root / "out"), "--size", "64", "--batch-size", "4", *extra,
        ]  # fmt: skip
        with mock.patch.object(study, "load_encoder", load_encoder):
            return study.main(argv)

    def test_every_command_that_reads_or_scores_a_run_runs_on_an_encoder_with_a_clock(self):
        """A trained stage D encoder gives a token per frame AND is told the
        time: no released model is both, so each command is run whole on a
        stand-in that is, and every clip of two or more frames must come with
        its times."""
        torch.manual_seed(0)
        inner = timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=16, depth=1), 32, 16, timed=True).eval()
        wake(inner)
        encoder = Keeps(inner)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(_with_still_points(_moving_patch_file(n_frames=60)), handle)
            # the reading on the way, as `PointTrackReading.command` asks for it
            asked = stage_d.PointTrackReading("/m/L", str(root / "tapvid.pkl"), str(root / "out"), 4, 1, 64).command(
                "/r/w.pt", 500
            )
            options = asked[asked.index("--anchor") :]
            options = [o for i, o in enumerate(options) if o not in ("--out", "--size") and options[i - 1] not in (
                "--out", "--size")]  # fmt: skip
            report = self._command(root, "pointtrack", options, encoder)
            found = list((root / "out").glob("g0_pointtrack_*_update000500.json"))
            self.assertEqual(len(found), 1)
            reading = stage_d.read_report(found[0])
            self.assertEqual(sorted(reading["sensitivity"], key=int), ["1", "2", "4", "6"])
            self.assertTrue(math.isfinite(stage_d.mean_sensitivity(reading)))
            record = report["settings"]["per_frame_tokens"]
            self.assertEqual(record["first_frame_tokens_move_when_the_later_frame_is_replaced"], 0.0)  # causal
            self.assertGreater(record["later_frame_tokens_move_when_the_later_frame_is_replaced"], 0.0)
            # what scores a finished run
            for name, extra in (
                ("pointtrack", ["--anchor", "last", "--layouts", "alone", "past", "--partitions", "1", "--tag", "a"]),
                ("pointtrack", ["--anchor", "last", "--false-clock", "--tag", "b"]),
                ("pointtrack-still", ["--anchor", "last", "--frame-means", "--tag", "c"]),
                ("pointtrack", ["--tag", "d"]),
            ):
                before = len(encoder.calls)
                self._command(root, name, extra, encoder)
                self.assertGreater(len(encoder.calls), before, extra)
            self.assertEqual(len(list((root / "out").glob("g0_pointtrack_*.json"))), 5)
        self.assertGreater(len(encoder.calls), 20)
        for given, how in encoder.calls:
            clip = given[0]
            self.assertEqual(clip.shape[2] % 2, 0)  # pairs of frames, never one alone
            times = how["frame_times"]
            self.assertEqual(tuple(times.shape), (clip.shape[0], clip.shape[2]))
            self.assertTrue((times[:, 1:] >= times[:, :-1]).all())
        # the check of what the first frame sees is told the true time between its two frames
        first, how = encoder.calls[0]
        self.assertEqual(tuple(first[0].shape[:3]), (1, 3, 2))
        self.assertAlmostEqual(float(how["frame_times"][0, 1] - how["frame_times"][0, 0]), 6 / 24.0, places=6)

    def test_the_point_track_commands_pass_them_on(self):
        loaded = (small(), "LeVJEPA-1.5-Large_LeV-D1-seed0_weights_000500.pt", None)
        args = argparse.Namespace(
            run=None, released=None, levjepa="/m/L", levjepa_weights="/r/w.pt", checkpoint=None, random_init=False
        )

        def load(args_eval, cfg, device):
            cfg.update({"patch_size": 8, "tubelet_size": 1})
            self.assertEqual(args_eval["levjepa_weights"], "/r/w.pt")
            return loaded

        with mock.patch.object(study.tracking, "load_probe_encoder", side_effect=load):
            _, geometry, stem, _ = study.load_encoder(args, 64)
        self.assertEqual(stem, "LeVJEPA-1.5-Large_LeV-D1-seed0_weights_000500")
        self.assertEqual(geometry["tubelet_size"], 1)
        args.levjepa, args.run = None, "/a/run"
        with self.assertRaises(SystemExit):
            study.load_encoder(args, 64)
        # a command built without the option (the commands that make their own arguments) still loads
        plain = argparse.Namespace(run=None, released=None, levjepa="/m/L", checkpoint=None, random_init=False)
        args.levjepa_weights = None

        def load_plain(args_eval, cfg, device):
            cfg.update({"patch_size": 8, "tubelet_size": 1})
            self.assertIsNone(args_eval["levjepa_weights"])
            return loaded

        with mock.patch.object(study.tracking, "load_probe_encoder", side_effect=load_plain) as called:
            study.load_encoder(plain, 64)
        self.assertEqual(called.call_count, 1)


class ThroughTheMap(unittest.TestCase):
    """The reading of a run's tokens after the linear map its terms acted on
    (`run pointtrack --through-map`): the map is the one the file saved, the
    control map is one no loss trained, and the encoder's own tokens keep
    their own file."""

    def _saved(self, folder, seed=3):
        torch.manual_seed(seed)
        encoder = timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=16, depth=1), 32, 16, timed=True).eval()
        wake(encoder)
        head = stage_d.build_head(32, 4, 12, 64, 16, stage_d.ARMS["D9"], small=True)
        with torch.no_grad():
            head.map.bias.normal_()  # a bias left out would otherwise go unseen
        path = os.path.join(folder, "weights_000500.pt")
        stage_d.save(path, encoder, head, 500, "D9")
        return encoder, head, path

    def test_the_map_is_the_one_the_file_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, head, path = self._saved(tmp)
            linear = external.saved_map(path)
            tokens = torch.randn(3, 5, 32, generator=generator(1))
            self.assertEqual((linear.in_features, linear.out_features), (32, 12))
            self.assertTrue(torch.equal(linear(tokens), head.map(tokens)))
            self.assertGreater(float(linear.bias.abs().max()), 0.1)
            # a file without a map says so
            torch.save({"encoder": {}, "head": {"predictor.x": torch.zeros(1)}, "timed": True}, path)
            with self.assertRaisesRegex(ValueError, "holds no linear map"):
                external.saved_map(path)

    def test_the_control_map_has_that_shape_and_was_trained_by_nothing(self):
        like = torch.nn.Linear(32, 12)
        drawn = external.random_map(like, 0)
        self.assertEqual(tuple(drawn.weight.shape), (12, 32))
        self.assertTrue(torch.allclose(drawn.weight @ drawn.weight.T, torch.eye(12), atol=1e-5))  # orthonormal rows
        self.assertEqual(float(drawn.bias.detach().abs().max()), 0.0)
        self.assertTrue(torch.equal(drawn.weight, external.random_map(like, 0).weight))  # by its seed
        self.assertFalse(torch.allclose(drawn.weight, external.random_map(like, 1).weight))
        self.assertFalse(torch.allclose(drawn.weight, like.weight))
        # nothing of `like` but its shape: another map of that shape gives the same one
        self.assertTrue(torch.equal(drawn.weight, external.random_map(torch.nn.Linear(32, 12), 0).weight))

    def test_every_token_goes_through_the_map_and_the_times_are_passed_on(self):
        for is_timed in (True, False):
            torch.manual_seed(0)
            inner = timed.TimedPatchTokens(
                timed.SmallReleased(dim=32, patch=16, depth=1), 32, 16, timed=is_timed
            ).eval()
            if is_timed:
                wake(inner)
            linear = torch.nn.Linear(32, 12)
            through = external.ThroughMap(Keeps(inner), linear).eval()
            self.assertEqual(through.takes_frame_times, is_timed)
            clip = torch.randn(2, 3, 2, 64, 64, generator=generator(2))
            times = torch.tensor([[0.0, 0.25], [0.0, 0.5]])
            how = {"frame_times": times} if is_timed else {}
            with torch.no_grad():
                out, want = through(clip, **how), linear(inner(clip, **how))
            self.assertEqual(tuple(out.shape), (2, 2 * 16, 12))
            self.assertTrue(torch.equal(out, want))
            if is_timed:  # and the time told changes what comes out: it reached the encoder
                self.assertTrue(torch.equal(through.encoder.calls[0][1]["frame_times"], times))
                with torch.no_grad():
                    other = through(clip, frame_times=times * 2)
                self.assertFalse(torch.allclose(out, other))
            # what the tracking code asks an encoder: this one is asked the same
            got = tracking.encode(through, clip, times if is_timed else None)
            self.assertTrue(torch.allclose(got, want.float()))

    def test_the_spectrum_of_a_map(self):
        even, one = torch.nn.Linear(6, 4), torch.nn.Linear(6, 4)
        with torch.no_grad():
            even.weight.copy_(3.0 * torch.eye(4, 6))
            one.weight.copy_(torch.outer(torch.tensor([1.0, 2.0, 0.0, 0.0]), torch.ones(6)))
        found = external.spectrum(even)
        self.assertEqual(len(found["singular_values"]), 4)
        self.assertTrue(np.allclose(found["singular_values"], 3.0))
        self.assertAlmostEqual(found["effective_rank"], 4.0, places=6)
        self.assertEqual(found["under_a_hundredth_of_the_largest"], 0)
        found = external.spectrum(one)
        self.assertAlmostEqual(found["singular_values"][0], math.sqrt(5.0 * 6.0), places=5)
        self.assertAlmostEqual(found["effective_rank"], 1.0, places=4)
        self.assertEqual(found["under_a_hundredth_of_the_largest"], 3)
        mixed = torch.nn.Linear(3, 3)
        with torch.no_grad():
            mixed.weight.copy_(torch.diag(torch.tensor([0.3, 4.0, 0.03])))
        found = external.spectrum(mixed)
        self.assertTrue(np.allclose(found["singular_values"], [4.0, 0.3, 0.03]))  # largest first
        self.assertEqual(found["under_a_hundredth_of_the_largest"], 1)  # 0.03 is; 0.3 is not
        share = np.array([4.0, 0.3, 0.03]) / 4.33
        self.assertAlmostEqual(found["effective_rank"], float(np.exp(-(share * np.log(share)).sum())), places=6)

    def _command(self, root, weights, encoder, extra, seen):
        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder, {"patch_size": 16, "tubelet_size": 1}, "LeV-D9-seed0_weights_000500", torch.device("cpu")

        collect = pointtrack.collect

        def spy(student, *given, **how):
            seen.append(student)
            return collect(student, *given, **how)

        argv = [
            "pointtrack", "--levjepa", "/m/L", "--tapvid", str(root / "tapvid.pkl"), "--out", str(root / "out"),
            "--size", "64", "--batch-size", "4", "--anchor", "last", "--layouts", "alone", *extra,
        ]  # fmt: skip
        if weights is not None:
            argv += ["--levjepa-weights", weights]
        with mock.patch.object(study, "load_encoder", load_encoder), mock.patch.object(pointtrack, "collect", spy):
            return study.main(argv)

    def test_the_command_reads_the_tokens_through_the_map(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            encoder, head, weights = self._saved(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(_with_still_points(_moving_patch_file(n_frames=60)), handle)
            clip = torch.randn(2, 3, 2, 64, 64, generator=generator(5))
            times = torch.tensor([[0.0, 0.25], [0.0, 1 / 24]])
            with torch.no_grad():
                own = pointtrack.later_frame_tokens(encoder(clip, frame_times=times), 2, 16)
            maps = {
                "saved": head.map,
                "random": external.random_map(head.map, 7),
            }
            names = {"saved": "_map_", "random": "_randommap_"}
            for which, linear in maps.items():
                seen = []
                report = self._command(root, weights, encoder, ["--through-map", which, "--seed", "7"], seen)
                with torch.no_grad():
                    self.assertTrue(torch.allclose(seen[0](clip, times), linear(own).float(), atol=1e-6), which)
                self.assertEqual(report["settings"]["through_map"], which)
                found = report["settings"]["map_spectrum"]
                self.assertEqual(len(found["singular_values"]), 12)
                self.assertTrue(np.allclose(found["singular_values"], external.spectrum(linear)["singular_values"]))
                self.assertTrue(report["settings"]["takes_frame_times"])
                written = [f.name for f in (root / "out").glob("g0_pointtrack_*.json") if names[which] in f.name]
                self.assertEqual(len(written), 1, which)
            # the random map's spectrum is flat, the trained one's is not: the two are not one map under two names
            self.assertAlmostEqual(external.spectrum(maps["random"])["effective_rank"], 12.0, places=3)
            self.assertLess(external.spectrum(maps["saved"])["effective_rank"], 11.9)
            # without the option: the encoder's own tokens, under their own name, and no map on record
            seen = []
            report = self._command(root, weights, encoder, [], seen)
            with torch.no_grad():
                self.assertTrue(torch.allclose(seen[0](clip, times), own.float(), atol=1e-6))
            self.assertIsNone(report["settings"]["through_map"])
            self.assertIsNone(report["settings"]["map_spectrum"])
            files = sorted(f.name for f in (root / "out").glob("g0_pointtrack_*.json"))
            self.assertEqual(len(files), 3)
            self.assertEqual(sum("map" in name for name in files), 2)
            # the false clock goes through the map as well: the encoder under it is still told the time
            seen = []
            argv = ["--through-map", "saved", "--false-clock"]
            with mock.patch.object(study, "load_encoder", lambda *a, **k: (
                encoder, {"patch_size": 16, "tubelet_size": 1}, "LeV-D9-seed0_weights_000500", torch.device("cpu")
            )):
                report = study.main([
                    "pointtrack", "--levjepa", "/m/L", "--levjepa-weights", weights, "--tapvid",
                    str(root / "tapvid.pkl"), "--out", str(root / "out"), "--size", "64", "--batch-size", "4",
                    "--anchor", "last", *argv,
                ])  # fmt: skip
            self.assertEqual(report["settings"]["through_map"], "saved")
            self.assertEqual(len(list((root / "out").glob("g0_pointtrack_*_map_anchorlast_clockgrid*.json"))), 1)

    def test_what_the_option_refuses(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            encoder, _, weights = self._saved(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(_with_still_points(_moving_patch_file(n_frames=60)), handle)
            with self.assertRaisesRegex(SystemExit, "needs --levjepa-weights"):
                self._command(root, None, encoder, ["--through-map", "saved"], [])
            with self.assertRaises(SystemExit):  # not a map this command knows
                self._command(root, weights, encoder, ["--through-map", "other"], [])
            with self.assertRaisesRegex(ValueError, "'saved' or 'random'"):
                study._through_map(encoder, weights, "other", 0, torch.device("cpu"))
            self.assertEqual(list((root / "out").glob("*")) if (root / "out").exists() else [], [])


def pick_of_two_frames(n_frames, fps, rng, horizon="seconds"):
    """`video.pick` as it was when every drawn view had two frames, kept here to hold the new one against."""
    k = video.whole_frames(video.log_uniform(*video.GAPS_S, rng), fps)
    r = video.whole_frames(video.REFERENCE_S, fps)
    if horizon == "seconds":
        h = video.whole_frames(video.log_uniform(*video.HORIZONS_S, rng), fps)
        told = h / fps
    else:
        count = int(video.STEP_HORIZONS[int(rng.integers(len(video.STEP_HORIZONS)))])
        h, told = count * k, float(count)
    first, last = max(k, r), n_frames - 1 - h
    if last < first:
        return None
    s = int(rng.integers(first, last + 1))
    return {"frames": [s - k, s - r, s, s + h], "gap_s": k / fps, "reference_s": r / fps, "horizon_s": h / fps,
            "told": told, "frames_apart": (k, r, h)}  # fmt: skip


class FrameNumbers(torch.nn.Module):
    """Stands in for an encoder: the token of every patch of frame t of a clip is t (0 for the first)."""

    takes_frame_times, patch_size, gap = True, 8, None

    def __init__(self, per_frame=4, width=3):
        super().__init__()
        self.per_frame, self.width, self.calls = per_frame, width, []

    def forward(self, clip, times=None, **how):
        self.calls.append((clip, times))
        b, t = clip.shape[0], clip.shape[2]
        number = torch.arange(t, dtype=torch.float32).repeat_interleave(self.per_frame)
        return number[None, :, None].expand(b, t * self.per_frame, self.width) + 0.0 * clip.sum()


class ClipsOfSeveralLengths(unittest.TestCase):
    """D10: the drawn view is 2 to 8 frames, evenly spaced, that END at the anchor frame; the reference view stays
    two frames; a batch is of one length; an arm of two frames does what it did."""

    numbered = TheFramesOfAnExample.numbered
    which_frames = TheFramesOfAnExample.which_frames

    def test_a_view_of_two_frames_is_picked_as_it_always_was(self):
        for horizon in ("seconds", "steps"):
            for n_frames, fps in ((200, 24.0), (9, 24.0), (60, 12.0), (40, 30.0)):
                old_rng, new_rng, default_rng = (np.random.default_rng(7) for _ in range(3))
                for _ in range(300):
                    old = pick_of_two_frames(n_frames, fps, old_rng, horizon)
                    new = video.pick(n_frames, fps, new_rng, horizon, 2)
                    self.assertEqual(new, None if old is None else {**old, "length": 2})
                    self.assertEqual(video.pick(n_frames, fps, default_rng, horizon), new)  # two is the default

    def test_a_longer_view_is_evenly_spaced_and_ends_at_the_anchor_frame(self):
        for length in (2, 3, 4, 6, 8):
            rng = np.random.default_rng(length)
            drawn = [video.pick(400, 24.0, rng, length=length) for _ in range(400)]
            for p in drawn:
                k, r, h = p["frames_apart"]
                s = p["frames"][length]
                self.assertEqual(len(p["frames"]), length + 2)
                self.assertEqual(p["frames"][: length - 1], [s - (length - 1 - i) * k for i in range(length - 1)])
                self.assertEqual(p["frames"][length - 1 :], [s - r, s, s + h])
                self.assertEqual(p["length"], length)
                self.assertEqual((p["gap_s"], p["reference_s"], p["horizon_s"]), (k / 24.0, r / 24.0, h / 24.0))
                self.assertTrue(0 <= min(p["frames"]) and max(p["frames"]) <= 399)
            gaps = sorted({p["frames_apart"][0] for p in drawn})
            self.assertEqual(gaps, [1, 2, 3, 4, 5, 6])  # every gap, at any length

    def test_a_video_too_short_for_the_view_gives_none_and_every_frame_of_it_can_be_used(self):
        # 8 frames 6 apart reach 42 frames back: a video of 30 frames has room for some gaps and not for others
        seen = {None if (p := video.pick(30, 24.0, np.random.default_rng(seed), length=8)) is None
                else tuple(p["frames"]) for seed in range(400)}  # fmt: skip
        self.assertIn(None, seen)
        for frames in seen - {None}:
            self.assertTrue(0 <= min(frames) and max(frames) <= 29)
            self.assertLessEqual(7 * (frames[1] - frames[0]), frames[8])  # the whole view lies inside the video
        self.assertIn(0, {min(f) for f in seen - {None}})  # the first frame of the video can be the earliest
        self.assertIn(29, {f[9] for f in seen - {None}})  # and its last frame the later one
        self.assertIsNone(video.pick(8, 24.0, np.random.default_rng(0), length=8))
        for bad in (1, 0, 2.5, -3):
            with self.assertRaises(ValueError):
                video.pick(100, 24.0, np.random.default_rng(0), length=bad)

    def test_the_views_of_a_batch(self):
        for length in (2, 3, 6):
            batch = video.rendered(5, generator(3), length=length)
            frames = batch["frames"]
            self.assertEqual(frames.shape, (5, length + 2, 3, world.FRAME, world.FRAME))
            drawn, drawn_times, reference, reference_times, later = video.views(batch)
            self.assertEqual(drawn.shape, (5, 3, length, world.FRAME, world.FRAME))
            self.assertEqual((reference.shape[2], later.shape[2]), (2, 1))
            for i in range(length - 1):
                self.assertTrue(torch.equal(drawn[:, :, i], frames[:, i]))
                self.assertTrue(torch.allclose(drawn_times[:, i], -(length - 1 - i) * batch["gap_s"]))
            self.assertTrue(torch.equal(drawn[:, :, length - 1], frames[:, length]))  # both views END on the anchor
            self.assertTrue(torch.equal(reference[:, :, 1], frames[:, length]))
            self.assertTrue(torch.equal(reference[:, :, 0], frames[:, length - 1]))
            self.assertTrue(torch.equal(later[:, :, 0], frames[:, length + 1]))
            self.assertTrue(torch.equal(drawn_times[:, -1], torch.zeros(5)))
            self.assertTrue(torch.equal(reference_times, torch.stack([-batch["reference_s"], torch.zeros(5)], dim=1)))
            steps = drawn_times[:, 1:] - drawn_times[:, :-1]  # the seconds each frame is told since the one before
            self.assertTrue(torch.allclose(steps, batch["gap_s"][:, None].expand_as(steps), atol=1e-6))
            # and the frames are the scene at those times
            again = generator(3)
            torch.randint(2**31, (1,), generator=again)
            times = torch.cat([drawn_times[:, :-1], -batch["reference_s"][:, None], torch.zeros(5, 1),
                               batch["horizon_s"][:, None]], dim=1)  # fmt: skip
            scene = world.render(world.draw_scenes(5, again), times).transpose(1, 2)
            # a time made by multiplying in 32 bits is a last bit off one made in 64: a few millionths of a pixel value
            self.assertTrue(torch.allclose(frames, scene, atol=1e-4))
            other = world.render(world.draw_scenes(5, generator(99)), times).transpose(1, 2)
            self.assertFalse(torch.allclose(frames, other, atol=1e-2))  # and it is this scene, not any
        with self.assertRaises(ValueError):
            video.views({"frames": torch.zeros(2, 3, 3, 8, 8), "gap_s": torch.zeros(2), "reference_s": torch.zeros(2)})

    def test_two_frames_give_the_views_they_always_gave(self):
        batch = video.rendered(4, generator(1))
        frames = batch["frames"]
        drawn, drawn_times, reference, reference_times, later = video.views(batch)
        zero = torch.zeros_like(batch["gap_s"])
        self.assertTrue(torch.equal(drawn, torch.stack([frames[:, 0], frames[:, 2]], dim=2)))
        self.assertTrue(torch.equal(reference, torch.stack([frames[:, 1], frames[:, 2]], dim=2)))
        for ours, was in ((drawn_times, torch.stack([-batch["gap_s"], zero], dim=1)),
                          (reference_times, torch.stack([-batch["reference_s"], zero], dim=1))):  # fmt: skip
            self.assertEqual(ours.numpy().tobytes(), was.numpy().tobytes())  # to the last bit, the sign of zero too
        self.assertTrue(torch.equal(later, frames[:, 3][:, :, None]))

    def test_an_example_of_a_video_has_the_length_asked_for(self):
        torch.manual_seed(0)
        data = video.VideoMoments(["a", "b"], size=16, open_video=self.numbered(n_frames=200))
        self.assertEqual(len(data), 2)  # the videos; a length is asked for with the video
        for length in (2, 4, 8):
            for index in (0, 1):
                example = data[index, length]
                self.assertEqual(example["frames"].shape, (length + 2, 3, 16, 16))
                shown = self.which_frames(example)
                anchor, gap = shown[length], round(example["gap_s"].item() * 24.0)
                self.assertEqual(shown[: length - 1], [anchor - (length - 1 - i) * gap for i in range(length - 1)])
                self.assertEqual(anchor - shown[length - 1], 3)  # the reference view's earlier frame
                self.assertAlmostEqual(example["horizon_s"].item(), (shown[length + 1] - anchor) / 24.0, places=5)
                self.assertEqual(example["passed_over"].tolist(), [0, 0])
        for bad in (2, -1, (2, 4), (-1, 4)):
            with self.assertRaises(IndexError):
                data[bad]
        with self.assertRaises(ValueError):
            data[0, 1]  # a view of one frame
        # a video alone is a view of two frames, as it always was
        self.assertEqual(data[1]["frames"].shape[0], 4)
        self.assertEqual(sorted(data[1]), ["frames", "gap_s", "horizon_s", "passed_over", "reference_s", "told"])

    def test_an_example_says_how_many_videos_gave_way_to_it(self):
        torch.manual_seed(0)
        opened = self.numbered(200, broken=("bad",))  # "short" has 6 frames: too short for any view
        other = video.VideoMoments(["bad", "good"], size=16, open_video=opened)
        example = other[0, 6]
        self.assertEqual(example["frames"].shape[0], 8)  # the length asked for stays
        too_short, unreadable = example["passed_over"].tolist()
        self.assertEqual(too_short, 0)
        self.assertGreaterEqual(unreadable, 1)
        self.assertEqual(other.unreadable, unreadable)
        short = video.VideoMoments(["short", "good"], size=16, open_video=opened)
        too_short, unreadable = short[0, 4]["passed_over"].tolist()
        self.assertGreaterEqual(too_short, 1)
        self.assertEqual(unreadable, 0)
        self.assertEqual(short[1]["passed_over"].tolist(), [0, 0])
        # a long view with a wide gap is what a short video cannot give: of 30 frames, a view of 8 keeps narrow gaps
        brief = video.VideoMoments(["a"], size=16, open_video=self.numbered(n_frames=30))
        gaps, passed = [], 0
        for _ in range(150):
            example = brief[0, 8]
            gaps.append(round(example["gap_s"].item() * 24.0))
            passed += int(example["passed_over"][0])
        self.assertLessEqual(max(gaps), 3)
        self.assertGreater(passed, 0)  # and the example says that it was drawn again
        # collated, a batch holds the counts of each of its examples
        batch = next(iter(torch.utils.data.DataLoader(short, batch_sampler=[[(0, 4), (1, 4), (0, 4)]])))
        self.assertEqual(tuple(batch["passed_over"].shape), (3, 2))
        self.assertEqual(batch["passed_over"][1].tolist(), [0, 0])
        report = {}
        stage_d.count_passed_over(report, 4, torch.tensor([[1, 0], [0, 0], [2, 1]]))
        stage_d.count_passed_over(report, 4, torch.tensor([[0, 1]]))
        stage_d.count_passed_over(report, 8, torch.tensor([[3, 0]]))
        self.assertEqual(report["passed_over"], {
            "4": {"examples": 4, "too_short": 3, "unreadable": 2},
            "8": {"examples": 1, "too_short": 3, "unreadable": 0},
        })  # fmt: skip

    def test_a_batch_is_of_one_length(self):
        lengths = (2, 4, 8)
        batches = list(video.BatchesOfOneLength(5, 4, 300, lengths, generator(0)))
        self.assertEqual((len(batches), len(video.BatchesOfOneLength(5, 4, 300, lengths, generator(0)))), (300, 300))
        seen, videos = set(), set()
        for batch in batches:
            self.assertEqual(len(batch), {2: 4, 4: 2, 8: 2}[batch[0][1]])  # fewer of longer views: `batch_of`
            self.assertEqual(len({length for _, length in batch}), 1)  # one length for the whole batch
            seen.add(batch[0][1])
            videos.update(index for index, _ in batch)
        self.assertEqual((seen, videos), ({2, 4, 8}, {0, 1, 2, 3, 4}))
        share = np.array([sum(batch[0][1] == length for batch in batches[1:]) for length in lengths]) / 299.0
        self.assertTrue((share > 0.2).all() and (share < 0.47).all())  # each length about as often as the others
        self.assertEqual(batches, list(video.BatchesOfOneLength(5, 4, 300, lengths, generator(0))))
        self.assertNotEqual(batches, list(video.BatchesOfOneLength(5, 4, 300, lengths, generator(1))))
        # the first batch is of the longest, whatever the seed and the order: a run with no room for it says so at once
        for seed in range(12):
            for order in ((2, 4, 8), (8, 2, 4), (4, 8, 2)):
                first = next(iter(video.BatchesOfOneLength(5, 4, 3, order, generator(seed))))
                self.assertEqual({length for _, length in first}, {8})
        self.assertEqual([video.drawn_length((2, 6, 3), 0, generator(seed)) for seed in range(5)], [6] * 5)
        self.assertEqual({video.drawn_length((2, 6, 3), 1, generator(seed)) for seed in range(40)}, {2, 3, 6})
        # with the size of a batch: the one of the most frames, which is what an update holds by; the longest of
        # those with as many (30 frames each at 2 and at 3 frames in a batch of 6)
        firsts = {batch: video.drawn_length(video.LENGTHS, 0, generator(0), batch) for batch in (32, 16, 8, 6, 4)}
        self.assertEqual(firsts, {32: 2, 16: 2, 8: 2, 6: 3, 4: 8})
        self.assertEqual(video.drawn_length((8, 2, 4), 0, generator(0), 32), 2)
        self.assertEqual({video.drawn_length(video.LENGTHS, 1, generator(seed), 32) for seed in range(60)},
                         set(video.LENGTHS))  # fmt: skip
        for bad in ((0, 4, 3, lengths), (5, 0, 3, lengths), (5, 1, 3, lengths), (5, 4, 0, lengths), (5, 4, 3, ()),
                    (5, 4, 3, (1, 2))):  # fmt: skip
            with self.assertRaises(ValueError):
                video.BatchesOfOneLength(*bad, generator(0))
        # at the size of the real run: 32 views of two frames, and no more frames in a batch of longer ones
        sizes, real = {}, list(video.BatchesOfOneLength(900, 32, 80, video.LENGTHS, generator(3)))
        for batch in real:
            sizes.setdefault(batch[0][1], set()).add(len(batch))
        self.assertEqual(sizes, {2: {32}, 3: {26}, 4: {22}, 6: {17}, 8: {14}})
        self.assertEqual((real[0][0][1], len(real[0])), (2, 32))  # the first is the one of the most frames
        # through a loader the examples of a batch stack, and the batches are of several lengths
        torch.manual_seed(0)
        data = video.VideoMoments(list("abcde"), size=16, open_video=self.numbered(n_frames=200))
        batches = video.BatchesOfOneLength(5, 3, 12, lengths, generator(2))
        loader = torch.utils.data.DataLoader(data, batch_sampler=batches)
        shapes = [batch["frames"].shape for batch in loader]
        self.assertEqual(len(shapes), 12)
        self.assertEqual({shape[1] for shape in shapes}, {4, 6, 10})
        self.assertEqual(shapes[0][1], 10)
        self.assertEqual({tuple(shape[2:]) for shape in shapes}, {(3, 16, 16)})
        self.assertEqual({(shape[1], shape[0]) for shape in shapes}, {(4, 3), (6, 2), (10, 2)})  # frames, examples

    def test_every_frame_is_read_once_and_in_the_order_of_the_video(self):
        asked = []

        def read(indices):
            asked.append(list(indices))
            return np.stack([np.full((2, 3, 3), i, dtype=np.uint8) for i in indices])

        ordered = video.once_and_in_order(read)
        for indices in ([40, 37, 43, 37, 40, 52], [5, 5, 5], [9, 8, 7], [3], (10, 4, 10)):
            frames = ordered(indices)
            self.assertEqual(frames.shape, (len(indices), 2, 3, 3))
            self.assertEqual(frames[:, 0, 0, 0].tolist(), list(indices))  # given back in the order asked for
            self.assertEqual(asked[-1], sorted(set(indices)))  # the decoder went forward, each frame once
            self.assertTrue(all(isinstance(i, int) for i in asked[-1]))
        # the frames an example asks for are of this kind: the reference frame lies before the view's last but one
        picks = [video.pick(200, 24.0, np.random.default_rng(seed), length=4)["frames"] for seed in range(60)]
        out_of_order = [frames for frames in picks if frames != sorted(frames)]
        twice = [frames for frames in picks if len(set(frames)) < len(frames)]
        self.assertTrue(out_of_order and twice)
        for frames in (out_of_order[0], twice[0]):
            self.assertEqual(ordered(frames)[:, 0, 0, 0].tolist(), frames)
            self.assertEqual(asked[-1], sorted(set(frames)))

    def test_the_reader_of_a_video_asks_its_decoder_for_frames_in_order(self):
        """`open_with_decord`, on a stand-in for decord (which is not on every machine)."""
        import sys
        import types

        asked = []

        class Frames:
            def __init__(self, indices):
                self.indices = indices

            def asnumpy(self):
                return np.stack([np.full((2, 3, 3), i, dtype=np.uint8) for i in self.indices])

        class VideoReader:
            def __init__(self, path, num_threads, ctx):
                self.made = (path, num_threads, ctx)

            def __len__(self):
                return 90

            def get_avg_fps(self):
                return 24.0

            def get_batch(self, indices):
                if not isinstance(indices, list) or not all(type(i) is int for i in indices):
                    raise TypeError("a list of whole numbers")
                asked.append(indices)
                return Frames(indices)

        stand_in = types.SimpleNamespace(VideoReader=VideoReader, cpu=lambda n: f"cpu{n}")
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"decord": stand_in}):
            path = Path(folder) / "a.mp4"
            path.write_bytes(b"")
            n_frames, fps, read = video.open_with_decord(str(path))
            self.assertEqual((n_frames, fps), (90, 24.0))
            frames = read([40, 37, 43, 37, 52])
            self.assertEqual(frames[:, 0, 0, 0].tolist(), [40, 37, 43, 37, 52])
            self.assertEqual(frames.dtype, np.uint8)
            self.assertEqual(asked, [[37, 40, 43, 52]])
            with self.assertRaises(FileNotFoundError):
                video.open_with_decord(str(Path(folder) / "none.mp4"))
            # and an example drawn through it holds the frames picked, in the order picked
            data = video.VideoMoments([str(path)], size=2, open_video=video.open_with_decord)
            torch.manual_seed(0)
            example = data[0, 4]
            self.assertEqual(example["frames"].shape[0], 6)
            self.assertEqual(asked[-1], sorted(set(asked[-1])))

    def test_a_longer_clip_is_told_the_time_between_its_frames_and_nothing_of_where_it_begins(self):
        """Eight frames a quarter of a second apart begin 1.75 s before the anchor: what the encoder is told is
        the 0.25 s between one frame and the next, which is what it was told of two."""
        encoder = small(True)
        wake(encoder)
        clip = torch.randn(2, 3, 8, 32, 32, generator=generator(5))
        times = torch.tensor([[-0.25 * back for back in range(7, -1, -1)]] * 2)
        told = []
        real = encoder.gap.forward
        with mock.patch.object(encoder.gap, "forward", lambda since: told.append(since.clone()) or real(since)):
            out = encoder(clip, times)
            self.assertTrue(torch.allclose(out, encoder(clip, times + 5.0), atol=1e-5))  # where it begins: nothing
            self.assertFalse(torch.allclose(out, encoder(clip, times * 0.5), atol=1e-5))  # the time between: all
            # the two frames of a short clip are told what each frame of the eight is told
            pair = encoder(clip[:, :, -2:], times[:, -2:])
        self.assertEqual(tuple(told[0].shape), (14,))
        self.assertTrue(torch.allclose(told[0], torch.full((14,), 0.25)))  # never 1.75
        self.assertEqual(tuple(told[-1].shape), (2,))
        self.assertTrue(torch.allclose(told[-1], torch.full((2,), 0.25)))
        self.assertEqual(pair.shape[1] * 4, out.shape[1])

    def test_the_moment_is_the_last_frame_of_each_view(self):
        """An encoder whose tokens are the number of their frame: the rate term is that of the last frame of a view
        of L frames (L - 1) against the last of the reference's two (1), and the difference term is given the anchor
        frame and the later one."""
        for length in (3, 4, 8):
            batch = video.rendered(4, generator(length), length=length)
            encoder, seen = FrameNumbers(), []
            head = argparse.Namespace(
                map=torch.nn.Identity(), predictor=lambda tokens, told: tokens,
                difference_encoder=lambda anchor, later: seen.append((anchor, later)) or torch.zeros(4, 4, 3),
                difference_predictor=lambda tokens, told: tokens,
            )  # fmt: skip
            parts = stage_d.loss_parts(encoder, head, batch, 4, stage_d.ARMS["D10"], seed=0)
            there, reference = torch.full((4, 4, 3), float(length - 1)), torch.ones(4, 4, 3)
            self.assertAlmostEqual(parts["rate"].item(), terms.rate_term(there, reference).item(), places=5)
            self.assertGreater(parts["rate"].item(), 0)
            wanted = terms.prediction_term(there, torch.zeros(4, 4, 3))  # the later frame is fed alone: frame 0
            self.assertAlmostEqual(parts["prediction"].item(), wanted.item(), places=5)
            drawn, drawn_times, shown_reference, reference_times, later = video.views(batch)
            (first, first_times), (second, second_times), (third, third_times) = encoder.calls
            self.assertTrue(torch.equal(first, drawn) and torch.equal(first_times, drawn_times))
            self.assertTrue(torch.equal(second, shown_reference) and torch.equal(second_times, reference_times))
            self.assertTrue(torch.equal(third, later) and torch.equal(third_times, torch.zeros(4, 1)))
            ((anchor, after),) = seen
            self.assertTrue(torch.equal(anchor, batch["frames"][:, length]))  # the anchor frame, not the one before it
            self.assertTrue(torch.equal(after, batch["frames"][:, length + 1]))

    def test_the_parts_of_a_longer_view_on_the_small_model(self):
        setting = stage_d.ARMS["D10"]
        for length in (2, 4, 6):
            encoder = small(True)
            wake(encoder)
            torch.manual_seed(1)
            head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)
            batch = video.rendered(4, generator(length), length=length)
            parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7)
            drawn, drawn_times, reference, reference_times, later = video.views(batch)
            at_drawn = head.map(encoder(drawn, drawn_times).reshape(4, length, 64, 32)[:, length - 1])
            at_reference = head.map(encoder(reference, reference_times).reshape(4, 2, 64, 32)[:, 1])
            target = head.map(encoder(later))
            self.assertAlmostEqual(parts["rate"].item(), terms.rate_term(at_drawn, at_reference).item(), places=5)
            wanted = terms.prediction_term(head.predictor(at_drawn, batch["told"]), target)
            self.assertAlmostEqual(parts["prediction"].item(), wanted.item(), places=5)
            shown = (at_drawn, at_reference, target)
            regulariser = sum(terms.token_regulariser(v, 7 + 100 * i) for i, v in enumerate(shown)) / 3.0
            weight = stage_a.REGULARISER_PER_FRAME * 4
            self.assertAlmostEqual(parts["regulariser"].item(), weight * regulariser.item(), places=4)
            changed = head.difference_encoder(drawn[:, :, -1], later[:, :, 0])
            guessed = head.difference_predictor(at_drawn, batch["told"])
            wanted = terms.prediction_term(guessed, changed)
            self.assertAlmostEqual(parts["difference"].item(), wanted.item(), places=5)
            self.assertAlmostEqual(parts["rate_frame_mean"].item() + parts["rate_rest"].item(), parts["rate"].item(),
                                   places=5)  # fmt: skip
            self.assertGreater(parts["rate"].item(), 0)

    def test_a_batch_of_longer_views_has_fewer_examples_and_no_more_frames(self):
        self.assertEqual([video.batch_of(n, 32) for n in (2, 3, 4, 6, 8, 16)], [32, 26, 22, 17, 14, 8])
        self.assertEqual([video.batch_of(n, 16) for n in (2, 3, 4, 6, 8, 16)], [16, 13, 11, 8, 7, 4])
        for batch in (2, 3, 4, 7, 16, 32, 48):
            self.assertEqual(video.batch_of(2, batch), batch)  # a batch of two-frame views is as it was
            sizes = [video.batch_of(n, batch) for n in range(2, 20)]
            self.assertEqual(sizes, sorted(sizes, reverse=True))
            for n, size in zip(range(2, 20), sizes):
                # an example is L + 3 frames: no more frames than `batch` views of two, unless two examples are more
                self.assertTrue(size * (n + 3) <= batch * 5 or size == 2, (n, batch))
                self.assertTrue((size + 1) * (n + 3) > batch * 5, (n, batch))  # and as many as that allows
                self.assertGreaterEqual(size, 2)
        for bad in ((1, 32), (2.5, 32), (4, 1), (4, 2.5), (0, 0)):
            with self.assertRaises(ValueError):
                video.batch_of(*bad)

    def test_the_regulariser_is_weighed_as_in_a_batch_of_two_frame_views(self):
        """A batch of longer views has fewer examples; the other terms are means and do not go by that."""
        setting = stage_d.ARMS["D10"]
        encoder = small(True)
        wake(encoder)
        torch.manual_seed(1)
        head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)
        for length in (4, 2):
            batch = video.rendered(3, generator(length), length=length)
            own = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7)
            as_three = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7, weighed_as=3)
            as_eight = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7, weighed_as=8)
            for name in own:
                self.assertTrue(torch.equal(own[name], as_three[name]), name)  # its own size: as it was, to the bit
            as_two = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=7, weighed_as=2)
            for name in ("regulariser", "difference_regulariser"):
                self.assertGreater(own[name].item(), 0)
                self.assertAlmostEqual(as_eight[name].item() / own[name].item(), 8 / 3, places=4)
                self.assertAlmostEqual(as_two[name].item() / own[name].item(), 2 / 3, places=4)  # under its size too
            for name in ("rate", "prediction", "difference", "rate_frame_mean", "rate_rest"):
                self.assertTrue(torch.equal(own[name], as_eight[name]), name)
        # and a run weighs it as in a batch of --batch at every update, whatever the batch has
        for arm in ("D10", "D9"):
            given, real = [], stage_d.loss_parts

            def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
                given.append((batch["frames"].shape[1] - 2, len(batch["frames"]), how.get("weighed_as")))
                return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

            lines = []
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", kept):
                report = stage_d.main(arguments(folder, arm, steps=30, save_every=30, keep_every=30, batch=8),
                                      log=lines.append)  # fmt: skip
            self.assertEqual({weighed for _, _, weighed in given}, {8}, arm)
            said = [line for line in lines if "examples a batch, by frames of the view" in line]
            if arm == "D9":
                self.assertEqual(({(n, size) for n, size, _ in given}, said), ({(2, 8)}, []))
                self.assertEqual(report["batch_by_length"], {"2": 8})
                continue
            self.assertEqual({(n, size) for n, size, _ in given}, {(2, 8), (3, 6), (4, 5), (6, 4), (8, 3)})
            self.assertEqual(given[0][:2], (2, 8))  # the first batch is the one of the most frames: 40 here
            self.assertEqual(report["batch_by_length"], {"2": 8, "3": 6, "4": 5, "6": 4, "8": 3})
            self.assertEqual(len(said), 1)
            self.assertIn("2: 8, 3: 6, 4: 5, 6: 4, 8: 3 (as many as make no more frames than 8 views of two", said[0])
            self.assertIn("and 2 at least)", said[0])
            self.assertIn("the regulariser is weighed as in a batch of 8", said[0])
            counted = {int(n): counts["examples"] for n, counts in report.get("passed_over", {}).items()}
            self.assertEqual(counted, {})  # the rendered world has no video to give way

    def test_a_longer_view_carries_gradients_as_the_two_frames_do(self):
        encoder, head, _, setting = parts_of("D1")
        wake(encoder)
        batch = video.rendered(4, generator(0), length=4)
        seen, mapping = [], head.map

        class Map(torch.nn.Module):
            def forward(self, tokens):
                out = mapping(tokens)
                out.retain_grad()
                seen.append(out)
                return out

        head.map = Map()
        zero = lambda tokens, seed, **how: tokens.sum() * 0.0  # noqa: E731
        with mock.patch.object(terms, "token_regulariser", zero):
            parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
        stage_d.total_of(parts, setting, 10, 0).backward()
        at_drawn, at_reference, target = seen
        for name, tokens in (("drawn", at_drawn), ("reference", at_reference), ("later", target)):
            self.assertGreater(tokens.grad.abs().sum().item(), 0, name)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in encoder.gap.parameters()), 0)

    def test_what_a_longer_view_refuses(self):
        encoder, head, _, setting = parts_of("D1")
        batch = video.rendered(4, generator(0), length=4)
        with self.assertRaisesRegex(ValueError, "4 frames gave shape"):
            stage_d.loss_parts(encoder, head, batch, 60, setting, seed=0)  # not a token a patch of each frame
        summary_encoder, summary_head, _, on_summary = parts_of("D8")
        with self.assertRaisesRegex(ValueError, "patch tokens"):
            stage_d.loss_parts(summary_encoder, summary_head, batch, 64, on_summary, seed=0)

    def lengths_shown(self, folder, arm, *more):
        shown, real = [], stage_d.loss_parts

        def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            shown.append(batch["frames"].shape[1] - 2)
            return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

        lines = []
        with mock.patch.object(stage_d, "loss_parts", kept):
            report = stage_d.main(arguments(folder, arm, steps=40, save_every=40, keep_every=40) + list(more),
                                  log=lines.append)  # fmt: skip
        return shown, report, lines

    def test_the_run_is_shown_every_length_and_another_arm_only_two_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            shown, report, lines = self.lengths_shown(folder, "D10")
            self.assertEqual(set(shown), {2, 3, 4, 6, 8})
            self.assertEqual(shown[0], 8)  # the first batch is of the longest
            # a mean over every length hides one that does not come down: each line of the log is also by length
            self.assertEqual(len(report["loss"]), 20)
            for i, entry in enumerate(report["loss"]):
                mine = shown[2 * i : 2 * i + 2]
                parted = entry["by_length"]
                self.assertEqual(sorted(parted, key=int), [str(n) for n in sorted(set(mine))])
                self.assertEqual(sum(of["n"] for of in parted.values()), 2)
                mean = sum(of["n"] * of["rate"] for of in parted.values()) / 2
                self.assertAlmostEqual(mean, entry["rate"], places=5)
                mean = sum(of["n"] * of["prediction"] for of in parted.values()) / 2
                self.assertAlmostEqual(mean, entry["prediction"], places=5)
                mean = sum(of["n"] * of["regulariser"] for of in parted.values()) / 2
                self.assertAlmostEqual(mean, entry["regulariser"], places=5)
                self.assertEqual({tuple(of) for of in parted.values()}, {("n", "rate", "prediction", "regulariser")})
            said = [line for line in lines if line.startswith("  by frames of the view, rate / prediction / regul")]
            self.assertEqual(len(said), 20)
            first = report["loss"][0]["by_length"]["8"]
            self.assertIn(
                f"8: {first['rate']:.4f} / {first['prediction']:.4f} / {first['regulariser']:.4f} ({first['n']})",
                said[0],
            )
            self.assertEqual(report["lengths"], [2, 3, 4, 6, 8])
            self.assertEqual(report["ended"], "ran its 40 updates")
            self.assertTrue(any("drawn views of [2, 3, 4, 6, 8] frames" in line for line in lines))
            self.assertTrue((Path(folder) / "toy-D10-seed0" / "weights_000040.pt").exists())
            self.assertIsNone(report["started_from"])
            self.assertTrue(all(math.isfinite(entry["total"]) for entry in report["loss"]))
            for arm in ("D1", "D9"):
                shown, report, lines = self.lengths_shown(folder, arm)
                self.assertEqual((set(shown), report["lengths"]), ({2}, [2]), arm)
                self.assertFalse(any("by_length" in entry for entry in report["loss"]))  # one length: as it was
                self.assertFalse(any("by frames of the view" in line for line in lines))
            shown, report, _ = self.lengths_shown(folder, "D9", "--lengths", "5", "2")  # any arm on patch tokens
            self.assertEqual((set(shown), report["lengths"], shown[0]), ({2, 5}, [2, 5], 2))  # 20 frames to 16
            shown, report, _ = self.lengths_shown(folder, "D10", "--lengths", "4")
            self.assertEqual((set(shown), report["lengths"]), ({4}, [4]))
            for bad in (["--lengths", "1", "4"], ["--lengths", "2", "2"]):
                with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    stage_d.main(arguments(folder, "D10") + bad, log=lambda *a: None)
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                stage_d.main(arguments(folder, "D8") + ["--lengths", "2", "4"], log=lambda *a: None)

    def test_the_same_seed_gives_the_same_run(self):
        def totals(seed):
            with tempfile.TemporaryDirectory() as folder:
                report = stage_d.main(arguments(folder, "D10") + ["--seed", str(seed)], log=lambda *a: None)
            return [entry["total"] for entry in report["loss"]]

        self.assertEqual(totals(3), totals(3))
        self.assertNotEqual(totals(3), totals(4))

    def test_the_new_arm_trains_the_encoder_and_every_part_of_its_head(self):
        with tempfile.TemporaryDirectory() as folder:
            run(folder, "D10", steps=8, save_every=8, keep_every=8, freeze=2)
            where = Path(folder) / "toy-D10-seed0"
            first = torch.load(where / "weights_000000.pt", weights_only=True)
            last = torch.load(where / "weights_000008.pt", weights_only=True)
        self.assertEqual((last["arm"], last["update"], last["timed"]), ("D10", 8, True))
        for part in ("encoder", "head"):
            moved = [name for name in first[part] if not torch.equal(first[part][name], last[part][name])]
            self.assertTrue(moved, part)
        was, now = first["head"], last["head"]
        moved = {name.split(".")[0] for name in was if not torch.equal(was[name], now[name])}
        self.assertEqual(moved, {"map", "predictor", "difference_encoder", "difference_predictor"})

    def test_a_run_on_a_list_of_videos_is_shown_several_lengths(self):
        def open_video(path):
            rng = np.random.default_rng(len(path))
            frames = rng.integers(0, 255, (120, 40, 48, 3), dtype=np.uint8)
            return 120, 12.0, lambda index: frames[list(index)]

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
            argv = ["--arm", "D10", "--toy", "--videos", str(listed), "--out", folder, "--size", "32", "--workers",
                    "0", "--steps", "16", "--batch", "6", "--freeze", "1", "--ramp", "2", "--log-every", "2",
                    "--save-every", "16", "--keep-every", "16", "--width", "16"]  # fmt: skip
            shown, real = [], stage_d.loss_parts

            def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
                shown.append(tuple(batch["frames"].shape[:2]))
                return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

            decoded = mock.patch.object(video, "open_with_decord", open_video)
            with decoded, mock.patch.object(stage_d, "loss_parts", kept):
                lines = []
                report = stage_d.main(argv, log=lines.append)
                again = []
                shown, first = again, shown
                stage_d.main(argv + ["--overwrite"], log=lambda *a: None)
            self.assertEqual(report["ended"], "ran its 16 updates")
            self.assertEqual(len(first), 16)
            self.assertEqual(first[0][1] - 2, 3)  # the first batch is the one of the most frames (30, as at 2)
            for n, frames in first:  # every batch whole: 6 views of two frames, fewer of longer ones
                self.assertEqual(n, {2: 6, 3: 5, 4: 4, 6: 3, 8: 2}[frames - 2])
            # the videos that gave way are counted by length, in the report and at the end of the log
            counted = report["passed_over"]
            self.assertEqual(sorted(counted, key=int), sorted({str(frames - 2) for _, frames in first}, key=int))
            self.assertEqual(sum(counts["examples"] for counts in counted.values()), sum(n for n, _ in first))
            self.assertEqual(report["batch_by_length"], {"2": 6, "3": 5, "4": 4, "6": 3, "8": 2})
            self.assertTrue(all(counts["unreadable"] == 0 for counts in counted.values()))
            said = [line for line in lines if line.startswith("views of ")]
            self.assertEqual(len(said), len(counted))
            self.assertIn(f"views of 8 frames: {counted['8']['examples']} examples; videos that gave way", said[-1])
            self.assertIn(f"{counted['8']['too_short']} too short for what was drawn, 0 unreadable", said[-1])
            self.assertGreater(len({frames for _, frames in first}), 2)  # and of several lengths
            self.assertTrue({frames - 2 for _, frames in first} <= {2, 3, 4, 6, 8})
            self.assertEqual(first, again)  # the same seed draws the same lengths

    def test_a_run_begins_from_saved_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            run(folder, "D9", steps=4, save_every=4, keep_every=4, freeze=1)
            saved = Path(folder) / "toy-D9-seed0" / "weights_000004.pt"
            argv = [a for a in arguments(folder, "D10", steps=4, save_every=4, keep_every=4)]
            for option in ("--freeze", "--ramp"):  # neither is given: a run begun from weights waits for nothing
                del argv[argv.index(option) : argv.index(option) + 2]
            lines = []
            report = stage_d.main(argv + ["--start-from", str(saved)], log=lines.append)
            self.assertEqual((report["arguments"]["freeze"], report["arguments"]["ramp"]), (0, 0))
            self.assertTrue(any("wait 0 updates and the rate term comes in over 0 " in line for line in lines))
            where = Path(folder) / "toy-D10-seed0-warm"  # never the folder of a run from the released model
            self.assertTrue(where.is_dir() and not (Path(folder) / "toy-D10-seed0").exists())
            self.assertEqual(report["started_from"], {"path": os.path.abspath(saved), "arm": "D9", "update": 4})
            self.assertTrue(any(line.startswith(f"begins from {saved}: arm D9 at update 4") for line in lines))
            source = torch.load(saved, weights_only=True)
            first = torch.load(where / "weights_000000.pt", weights_only=True)
            last = torch.load(where / "weights_000004.pt", weights_only=True)
            for part in ("encoder", "head"):
                self.assertEqual(sorted(first[part]), sorted(source[part]))
                for name, value in source[part].items():
                    self.assertTrue(torch.equal(first[part][name], value), name)  # it begins from what was saved
                self.assertTrue(any(not torch.equal(last[part][name], value) for name, value in source[part].items()))
            self.assertEqual(json.loads((where / "report.json").read_text())["started_from"]["arm"], "D9")
            # the check that the model as built is the released one is still made, before the weights are put in
            self.assertTrue(any("differs from the released one by 0.00e+00" in line for line in lines))
            # where they are given, the wait and the ramp are what was asked for
            with tempfile.TemporaryDirectory() as other:
                asked = arguments(other, "D10", steps=4, save_every=4, keep_every=4, freeze=3, ramp=2)
                rates_used, real_rates = [], stage_d.rates

                def kept_rates(update, args):
                    rates_used.append(real_rates(update, args))
                    return rates_used[-1]

                with mock.patch.object(stage_d, "rates", kept_rates):
                    waited = stage_d.main(asked + ["--start-from", str(saved)], log=lambda *a: None)
            self.assertEqual((waited["arguments"]["freeze"], waited["arguments"]["ramp"]), (3, 2))
            self.assertEqual([released == 0.0 for _, released in rates_used], [True, True, True, False])
            not_released = mock.patch.object(stage_d, "starts_as_released", lambda *a: 0.5)
            with not_released, self.assertRaisesRegex(SystemExit, "does not start as the released"):
                stage_d.main(argv + ["--start-from", str(saved), "--overwrite"], log=lambda *a: None)
            # weights of another make are refused, and so is a file that is not there
            for arm, why in (("D1", "does not fit"), ("D5", "not the make of this arm")):
                # no difference parts in the head; not told the time
                with self.assertRaisesRegex(SystemExit, why):
                    stage_d.main(arguments(folder, arm) + ["--start-from", str(saved)], log=lambda *a: None)
            with self.assertRaisesRegex(SystemExit, "no such file"):
                stage_d.main(argv + ["--start-from", str(Path(folder) / "none.pt")], log=lambda *a: None)
            # a run cannot begin from a file of the folder it writes into: it would write over it
            mine = where / "weights_000004.pt"
            before = mine.read_bytes()
            with self.assertRaisesRegex(SystemExit, "holds the weights of a run already"):
                stage_d.main(argv + ["--start-from", str(mine)], log=lambda *a: None)
            self.assertEqual(mine.read_bytes(), before)
            # what is recorded is what the file says of itself, not what was asked for
            with tempfile.TemporaryDirectory() as other:
                more = arguments(other, "D10", steps=4, save_every=4, keep_every=4, freeze=0, ramp=0)
                again = stage_d.main(more + ["--start-from", str(mine)], log=lambda *a: None)
            self.assertEqual((again["started_from"]["arm"], again["started_from"]["update"]), ("D10", 4))
            # and any arm that begins from saved weights says so in its folder
            was = saved.read_bytes()
            stage_d.main(arguments(folder, "D9") + ["--start-from", str(saved)], log=lambda *a: None)
            self.assertTrue((Path(folder) / "toy-D9-seed0-warm" / "report.json").exists())
            self.assertEqual(saved.read_bytes(), was)  # the file begun from is as it was
            plain = stage_d.main(arguments(folder, "D10"), log=lambda *a: None)
            self.assertIsNone(plain["started_from"])
            # a run from the released model, told neither, waits and ramps as it always did
            with tempfile.TemporaryDirectory() as other:
                bare = [a for a in arguments(other, "D9")]
                for option in ("--freeze", "--ramp"):
                    del bare[bare.index(option) : bare.index(option) + 2]
                usual = stage_d.main(bare, log=lambda *a: None)
                self.assertEqual((usual["arguments"]["freeze"], usual["arguments"]["ramp"]), (900, 1000))
                self.assertEqual((stage_d.FREEZE, stage_d.RAMP), (900, 1000))
                for bad in (["--freeze", "-1"], ["--ramp", "-1"]):  # the released weights would never be trained
                    with self.assertRaisesRegex(SystemExit, "0 or more"):
                        stage_d.main(bare + bad + ["--overwrite"], log=lambda *a: None)

    def test_it_is_also_read_at_the_end_of_a_clip_of_four_frames(self):
        reader = stage_d.PointTrackReading("/m/LeVJEPA", "/d/robotap", "/o/readings", in_a_clip=True)
        args = study.build_parser().parse_args(reader.command("/o/weights_000500.pt", 500)[3:])
        self.assertEqual((args.anchor, args.layouts, args.past_tokens), ("last", ["alone", "past"], 2))
        self.assertEqual((args.every, args.size, args.max_videos, args.tag), (12, 256, 40, "update000500"))
        self.assertEqual(pointtrack.past_frames(10, 2, args.past_tokens, args.past_stride).tolist(), [6, 8, 10, 12])
        plain = stage_d.PointTrackReading("/m/LeVJEPA", "/d/robotap", "/o/readings")
        self.assertEqual(study.build_parser().parse_args(plain.command("/o/w.pt", 500)[3:]).layouts, ["alone"])

        def fitted(share, sensitivity):
            return {"readout": {str(pair): {"sensitivity": {"value": sensitivity}, "share": {"value": share}}
                                for pair in (1, 2, 4, 6)}}  # fmt: skip

        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "readings")

            def ran(report):
                def run(command, stdout, stderr):
                    update = command[command.index("--tag") + 1]
                    Path(out, f"g0_pointtrack_x_{update}.json").write_text(json.dumps(report))
                    return argparse.Namespace(returncode=0)

                return run

            both = ran({"alone": fitted(0.3, 0.6), "past": fitted(0.8, 0.7)})
            found = stage_d.PointTrackReading("/m", "/d", out, run=both, in_a_clip=True)("/o/w.pt", 500)
            self.assertEqual((found["share"]["4"], found["in_a_clip"]["share"]["4"]), (0.3, 0.8))
            # the lone token's sensitivity is what the stop rule reads: never the clip's in its place
            self.assertEqual((found["sensitivity"]["4"], found["in_a_clip"]["sensitivity"]["4"]), (0.6, 0.7))
            self.assertAlmostEqual(stage_d.mean_sensitivity(found), 0.6)
            self.assertNotIn("in_a_clip", stage_d.PointTrackReading("/m", "/d", out, run=both)("/o/w.pt", 1000))
            for report in ({"alone": fitted(0.3, 0.6)}, {"alone": fitted(0.3, 0.6), "past": None}):
                with self.assertRaises(KeyError):  # asked for and not there: never passed over
                    stage_d.PointTrackReading("/m", "/d", out, run=ran(report), in_a_clip=True)("/o/w.pt", 1500)
                Path(out, "g0_pointtrack_x_update001500.json").unlink()

    def test_the_tests_own_command_gives_both_readings_in_one_file(self):
        """The real point-track command, whole, with what `PointTrackReading` asks of it for a run shown clips, on a
        stand-in that gives a token a frame and is told the time: one file, both layouts read, and the longer clip
        is four frames, evenly spaced, that end at the label."""
        torch.manual_seed(0)
        inner = timed.TimedPatchTokens(timed.SmallReleased(dim=32, patch=16, depth=1), 32, 16, timed=True).eval()
        wake(inner)
        encoder = Keeps(inner)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(_with_still_points(_moving_patch_file(n_frames=60)), handle)
            reader = stage_d.PointTrackReading("/m/L", str(root / "tapvid.pkl"), str(root / "out"), 4, 1, 64,
                                               in_a_clip=True)  # fmt: skip
            asked = reader.command("/r/w.pt", 500)
            options = asked[asked.index("--anchor") :]
            options = [o for i, o in enumerate(options) if o not in ("--out", "--size") and options[i - 1] not in (
                "--out", "--size")]  # fmt: skip
            BackIntoTheEvaluations._command(self, root, "pointtrack", options, encoder)
            found = list((root / "out").glob("g0_pointtrack_*_update000500.json"))
            self.assertEqual(len(found), 1)
            alone, clip = stage_d.read_report(found[0]), stage_d.read_report(found[0], "past")
            for reading in (alone, clip):
                self.assertEqual(sorted(reading["sensitivity"], key=int), ["1", "2", "4", "6"])
                self.assertTrue(math.isfinite(stage_d.mean_sensitivity(reading)))
            self.assertNotEqual(alone["sensitivity"], clip["sensitivity"])  # two readings, not one twice
            with self.assertRaises(KeyError):
                stage_d.read_report(found[0], "clip")  # a layout that was not run
        frames = {given[0].shape[2] for given, _ in encoder.calls}
        self.assertEqual(frames, {2, 4})
        for given, how in encoder.calls:
            times = how["frame_times"]
            if given[0].shape[2] == 4:
                steps = times[:, 1:] - times[:, :-1]
                self.assertTrue(torch.allclose(steps, steps[:, :1].expand_as(steps), atol=1e-6))  # evenly spaced
                self.assertTrue((steps > 0).all())

    def test_the_most_memory_is_reported_where_there_is_a_gpu(self):
        cpu, gpu = torch.device("cpu"), torch.device("cuda:0")
        self.assertIsNone(stage_d.gpu_memory_gb(cpu))
        self.assertEqual(stage_d.memory_note(cpu), "")
        in_use = mock.patch.object(torch.cuda, "max_memory_allocated", lambda device: 3 * 2**30)
        held = mock.patch.object(torch.cuda, "max_memory_reserved", lambda device: 4 * 2**30)
        with in_use, held:
            self.assertEqual(stage_d.gpu_memory_gb(gpu), (3.0, 4.0))  # what is held is what a reading cannot have
            self.assertEqual(stage_d.memory_note(gpu), "  GPU 3.0 GB in use, 4.0 held at most")
        with tempfile.TemporaryDirectory() as folder:
            report, lines = run(folder, "D10")
        self.assertIsNone(report["most_gpu_memory_gb"])
        self.assertFalse(any("GPU" in line for line in lines))
        # every line of the log ends with it, so that a run that dies has said it
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(stage_d, "memory_note", lambda device: "  GPU note"):
                _, lines = run(folder, "D10")
        printed = [line for line in lines if line.startswith("update")]
        self.assertTrue(printed and all(line.endswith("waiting for frames)  GPU note") for line in printed))

    def test_what_is_held_and_not_in_use_is_given_back_before_a_reading(self):
        with mock.patch.object(torch.cuda, "empty_cache") as emptied:
            stage_d.free_for_a_reading(torch.device("cpu"))
            self.assertEqual(emptied.call_count, 0)
            stage_d.free_for_a_reading(torch.device("cuda:0"))
            self.assertEqual(emptied.call_count, 1)
        order = []

        def read(path, update):
            order.append("read")
            return reading(0.8)

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(stage_d, "free_for_a_reading", lambda device: order.append("freed")):
                run(folder, "D10", read=read, steps=6, save_every=3, keep_every=6)
        self.assertEqual(order, ["freed", "read"] * 3)

    def test_the_folder_says_what_was_run_and_no_run_writes_over_another(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run(folder, "D9")
            kept = {path.name: path.read_bytes() for path in (root / "toy-D9-seed0").iterdir() if path.is_file()}
            self.assertIn("weights_000006.pt", kept)
            for arm, more, name in (
                ("D10", [], "toy-D10-seed0"),
                ("D10", ["--lengths", "8"], "toy-D10-seed0-len8"),
                ("D10", ["--lengths", "2", "3", "4", "6", "8"], "toy-D10-seed0-again"),  # the arm's own: no tag
                ("D9", ["--lengths", "2", "4"], "toy-D9-seed0-len2-4"),
                ("D9", ["--lengths", "2"], "toy-D9-seed0-again"),
                ("D1", ["--lengths", "3", "2"], "toy-D1-seed0-len2-3"),  # in order, whatever order is typed
                ("D1", ["--lengths", "2", "3"], "toy-D1-seed0-again"),
                ("D10", ["--lengths", "8", "4", "2", "6", "3"], "toy-D10-seed0-again"),
            ):
                if name.endswith("-again"):  # the folder of a run before it, which holds weights: refused
                    with self.assertRaisesRegex(SystemExit, "holds the weights of a run already"):
                        stage_d.main(arguments(folder, arm) + more, log=lambda *a: None)
                    continue
                report = stage_d.main(arguments(folder, arm) + more, log=lambda *a: None)
                self.assertEqual(report["ended"], "ran its 6 updates", name)
                self.assertTrue((root / name / "weights_000006.pt").exists(), name)
            saved = root / "toy-D9-seed0" / "weights_000006.pt"
            warm = arguments(folder, "D10") + ["--lengths", "8", "--start-from", str(saved)]
            stage_d.main(warm, log=lambda *a: None)
            self.assertTrue((root / "toy-D10-seed0-len8-warm" / "weights_000006.pt").exists())
            # through all of it the first run's folder is as it was, to the byte
            now = {path.name: path.read_bytes() for path in (root / "toy-D9-seed0").iterdir() if path.is_file()}
            self.assertEqual(now, kept)
            # asked to, a run writes over one
            again = stage_d.main(arguments(folder, "D9") + ["--overwrite"], log=lambda *a: None)
            self.assertEqual(again["ended"], "ran its 6 updates")
            # a folder with no weights in it is written into (a run that ended before its first save)
            (root / "toy-D5-seed0").mkdir()
            (root / "toy-D5-seed0" / "report.json").write_text("{}")
            self.assertEqual(stage_d.main(arguments(folder, "D5"), log=lambda *a: None)["ended"], "ran its 6 updates")
        setting = stage_d.ARMS["D10"]
        own = (2, 3, 4, 6, 8)
        for lengths, start, tag in ((own, None, ""), ((8,), None, "-len8"), ((16, 8), "/w.pt", "-len16-8-warm"),
                                    (own, "/w.pt", "-warm")):  # fmt: skip
            self.assertEqual(stage_d.folder_tag(argparse.Namespace(start_from=start), setting, lengths), tag)

    def test_an_arm_of_two_frames_draws_what_it_drew(self):
        """Through the command: the frames a two-frame arm is shown are those of the old way of drawing them, with
        no draw of a length between, and its loader of a list of videos is made as it was."""
        for arm in ("D1", "D9", "D5"):
            shown, real = [], stage_d.loss_parts

            def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
                shown.append(batch["frames"].clone())
                return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

            with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", kept):
                stage_d.main(arguments(folder, arm) + ["--seed", "3"], log=lambda *a: None)
            again = torch.Generator().manual_seed(1000 + 3)
            for frames in shown:
                wanted = video.rendered(4, again, stage_d.ARMS[arm]["horizon"])["frames"]
                self.assertTrue(torch.equal(frames, wanted), arm)
            self.assertEqual(len(shown), 6)

    def loaders_made(self, arm, workers, *more):
        """The arguments the loader of a run on a list of videos was made with (the loader itself runs in this
        program, whatever number of workers was asked for)."""
        made, real = [], torch.utils.data.DataLoader

        def loader(dataset, **how):
            made.append(dict(how))
            if how.get("worker_init_fn"):  # the file it is told of is the lock of this run
                ((number, device, inode),) = how["worker_init_fn"].args
                (lock,) = Path(folder).glob("*.lock")
                for its in (os.fstat(number), os.stat(lock)):
                    self.assertEqual((its.st_dev, its.st_ino), (device, inode))
            return real(dataset, **{**how, "num_workers": 0, "persistent_workers": False})

        def open_video(path):
            frames = np.random.default_rng(len(path)).integers(0, 255, (120, 40, 48, 3), dtype=np.uint8)
            return 120, 12.0, lambda index: frames[list(index)]

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
            argv = ["--arm", arm, "--toy", "--videos", str(listed), "--out", folder, "--size", "32", "--workers",
                    str(workers), "--steps", "4", "--batch", "3", "--freeze", "1", "--ramp", "2", "--log-every", "2",
                    "--save-every", "4", "--keep-every", "4", "--width", "16", *more]  # fmt: skip
            with mock.patch.object(video, "open_with_decord", open_video):
                with mock.patch.object(torch.utils.data, "DataLoader", loader):
                    stage_d.main(argv, log=lambda *a: None)
        (how,) = made
        return how

    def test_the_loader_of_a_list_of_videos(self):
        for arm in ("D1", "D9", "D5"):
            how = self.loaders_made(arm, 3)
            self.assertEqual(sorted(how), ["batch_size", "drop_last", "num_workers", "persistent_workers",
                                           "pin_memory", "sampler", "worker_init_fn"], arm)  # fmt: skip
            self.assertIs(how["worker_init_fn"].func, stage_d.let_go_of_the_lock)
            self.assertEqual((how["batch_size"], how["drop_last"], how["num_workers"]), (3, True, 3))
            self.assertEqual((how["persistent_workers"], how["pin_memory"]), (True, False))  # no GPU here
            sampler = how["sampler"]
            self.assertIsInstance(sampler, torch.utils.data.RandomSampler)
            self.assertEqual((sampler.replacement, sampler.num_samples), (True, 4 * 3))
            self.assertIsInstance(sampler.generator, torch.Generator)  # the run's own, so that a seed is a run
        how = self.loaders_made("D1", 0)
        self.assertEqual((how["num_workers"], how["persistent_workers"]), (0, False))
        self.assertNotIn("worker_init_fn", how)
        for arm, more, lengths in (("D10", [], (2, 3, 4, 6, 8)), ("D9", ["--lengths", "6", "2"], (2, 6))):
            how = self.loaders_made(arm, 3, *more)
            self.assertEqual(sorted(how), ["batch_sampler", "num_workers", "persistent_workers", "pin_memory",
                                           "worker_init_fn"], arm)  # fmt: skip
            self.assertEqual((how["num_workers"], how["persistent_workers"], how["pin_memory"]), (3, True, False))
            batches = how["batch_sampler"]
            self.assertIsInstance(batches, video.BatchesOfOneLength)
            self.assertEqual((batches.n_videos, batches.batch, batches.steps), (5, 3, 4))
            self.assertEqual(batches.lengths, lengths)
            self.assertIsInstance(batches.generator, torch.Generator)

    def test_an_arm_that_is_told_no_time_is_told_none_with_a_longer_view(self):
        setting = stage_d.ARMS["D5"]
        encoder = Keeps(small(False))
        torch.manual_seed(1)
        head = stage_d.build_head(32, 8, 16, 64, 8, setting, small=True)
        batch = video.rendered(4, generator(0), setting["horizon"], length=4)
        parts = stage_d.loss_parts(encoder, head, batch, 64, setting, seed=0)
        self.assertTrue(math.isfinite(parts["prediction"].item()))
        self.assertEqual([given[0].shape[2] for given, _ in encoder.calls], [4, 2, 1])
        for given, how in encoder.calls:
            self.assertEqual((len(given), how), (1, {}))  # the clip and nothing else
        with tempfile.TemporaryDirectory() as folder:
            report = stage_d.main(arguments(folder, "D5") + ["--lengths", "2", "4"], log=lambda *a: None)
        self.assertEqual((report["ended"], report["lengths"]), ("ran its 6 updates", [2, 4]))

    def test_the_reference_frame_of_a_longer_view_lies_inside_the_video(self):
        """With three frames one apart the view reaches two frames back and the reference three: the anchor frame
        may not come before the third."""
        seen = [video.pick(20, 24.0, np.random.default_rng(seed), length=3) for seed in range(600)]
        seen = [p for p in seen if p is not None]
        self.assertTrue(any(2 * p["frames_apart"][0] < p["frames_apart"][1] for p in seen))  # the case in question
        for p in seen:
            self.assertGreaterEqual(min(p["frames"]), 0, p)
        earliest_is_the_reference = [p for p in seen if p["frames"][2] == 0 and p["frames"][0] > 0]
        self.assertTrue(earliest_is_the_reference)  # and the first frame of the video can be the reference frame

    def test_the_readings_of_a_run_shown_clips_are_printed_and_kept(self):
        def read(path, update):
            return {**reading(0.8), "in_a_clip": reading(0.7, share=0.4)}

        with tempfile.TemporaryDirectory() as folder:
            report, lines = run(folder, "D10", read=read, steps=6, save_every=3, keep_every=6)
        self.assertEqual([entry["in_a_clip"]["share"]["4"] for entry in report["along"]], [0.4, 0.4, 0.4])
        clip_lines = [line for line in lines if "at the end of a clip of 4 frames" in line]
        self.assertEqual(len(clip_lines), 3)
        self.assertIn("0.70 / +0.40", clip_lines[0])
        # the rule that stops a run still reads the lone token
        with tempfile.TemporaryDirectory() as folder:
            falls = iter([0.8, 0.6])
            read = lambda path, update: {**reading(next(falls)), "in_a_clip": reading(0.9)}  # noqa: E731
            report, _ = run(folder, "D10", read=read, steps=6, save_every=3, keep_every=6)
        self.assertIn("stopped at update 3", report["ended"])

    def test_a_reading_that_is_not_a_number_stops_the_run(self):
        nan = float("nan")
        self.assertTrue(stage_d.fallen(reading(0.8), reading(nan), 0.15))
        self.assertTrue(stage_d.fallen(reading(nan), reading(0.8), 0.15))
        one_pair = {"sensitivity": {"1": 0.5, "2": 0.8, "4": nan, "6": 0.8}}
        self.assertTrue(stage_d.fallen(reading(0.8), one_pair, 0.15))  # one pair of the three the rule reads
        other_pair = {"sensitivity": {"1": nan, "2": 0.8, "4": 0.8, "6": 0.8}}
        self.assertFalse(stage_d.fallen(reading(0.8), other_pair, 0.15))  # the pair it does not read
        with tempfile.TemporaryDirectory() as folder:
            given = iter([0.8, nan])
            report, lines = run(folder, "D10", read=lambda path, update: reading(next(given)), steps=9, save_every=3,
                                keep_every=9)  # fmt: skip
            self.assertEqual(report["ended"], "stopped at update 3: the sensitivity read is not a number")
            self.assertIn(report["ended"], lines)
            self.assertTrue((Path(folder) / "toy-D10-seed0" / "weights_000003.pt").exists())  # its weights are kept
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "the first reading is not a number"):
                run(folder, "D10", read=lambda path, update: reading(nan))
        with tempfile.TemporaryDirectory() as folder:  # at the last update there is nothing to stop: it is said
            given = iter([0.8, 0.8, nan])
            report, _ = run(folder, "D10", read=lambda path, update: reading(next(given)), steps=6, save_every=3)
            self.assertEqual(report["ended"], "ran its 6 updates; the last sensitivity read is not a number")
            given = iter([0.8, 0.8, 0.8])
            report, _ = run(folder, "D9", read=lambda path, update: reading(next(given)), steps=6, save_every=3)
            self.assertEqual(report["ended"], "ran its 6 updates")
        with tempfile.TemporaryDirectory() as folder:  # the old arms too: the rule is theirs
            given = iter([0.8, 0.8, nan])
            report, _ = run(folder, "D9", read=lambda path, update: reading(next(given)), steps=9, save_every=3)
            self.assertEqual(report["ended"], "stopped at update 6: the sensitivity read is not a number")

    def test_what_an_update_held_is_let_go_before_a_reading(self):
        """A reading is another program on the same GPU.  When it is made nothing of the last update is held:
        no gradient of any weight, and (seen through the batch) nothing of what the update was given."""
        import gc
        import weakref

        held, real_parts = [], stage_d.loss_parts
        state = {}

        def parts(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            state["encoder"], state["head"] = encoder, head
            state["frames"] = weakref.ref(batch["frames"])
            out = real_parts(encoder, head, batch, tokens_per_frame, setting, seed, **how)
            state["rate"] = weakref.ref(out["rate"])
            return out

        def read(path, update):
            if update:
                gc.collect()
                grads = [p.grad for part in ("encoder", "head") for p in state[part].parameters()]
                held.append((update, sum(g is not None for g in grads), state["frames"]() is None,
                             state["rate"]() is None))  # fmt: skip
            return reading(0.8)

        for arm in ("D10", "D9"):
            held.clear()
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
                run(folder, arm, read=read, steps=6, save_every=3, keep_every=6, freeze=0)
            self.assertEqual(held, [(3, 0, True, True), (6, 0, True, True)], arm)

    def test_the_command_asks_for_the_clip_reading_only_of_a_run_shown_clips(self):
        made = []

        class Reading:
            def __init__(self, *given, **how):
                made.append(how.get("in_a_clip"))

            def __call__(self, path, update):
                return reading(0.8)

        def toy_encoder(args, setting, device, log):
            return small(setting["timed"]).train().to(device), 32, "stand-in"

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(4)))

            def open_video(path):
                frames = np.random.default_rng(len(path)).integers(0, 255, (120, 40, 48, 3), dtype=np.uint8)
                return 120, 12.0, lambda index: frames[list(index)]

            for arm, wanted in (("D10", True), ("D9", False)):
                argv = ["--arm", arm, "--levjepa", "/m/stand-in", "--videos", str(listed), "--out", folder,
                        "--size", "64", "--workers", "0", "--steps", "2", "--batch", "2", "--freeze", "1",
                        "--ramp", "1", "--log-every", "1", "--save-every", "2", "--keep-every", "2",
                        "--width", "16", "--tapvid", "/d/robotap"]  # fmt: skip
                small_head = lambda *a, **k: real_head(*a, **{**k, "small": True})  # noqa: E731
                with mock.patch.object(video, "open_with_decord", open_video), \
                        mock.patch.object(stage_d, "build_encoder", toy_encoder), \
                        mock.patch.object(stage_d, "build_head", small_head), \
                        mock.patch.object(stage_d, "PointTrackReading", Reading):
                    stage_d.main(argv, log=lambda *a: None)
                self.assertEqual(made.pop(), wanted, arm)


class Cut(BaseException):
    """The power goes: nothing in the run catches it."""


class GoingOn(unittest.TestCase):
    """`--resume`: a run that was cut off goes on from its last save."""

    STEPS = dict(steps=12, save_every=4, keep_every=8, log_every=3, freeze=5, ramp=7)  # no multiple of another

    def read(self, cut_at=None, seen=None, low_at=None):
        """A reading that goes by the weights it is given, and is cut off at one update."""

        def read(path, update):
            if seen is not None:
                seen.append(update)
            if update == cut_at:
                raise Cut
            head = torch.load(path, weights_only=True)["head"]
            total = sum(float(value.double().abs().sum()) for value in head.values())
            return reading(0.1 if update == low_at else 0.8, share=total)

        return read

    def cut_run(self, folder, arm, at=None, resume=False, read=None, **more):
        """One start of the command; with `at`, cut off when update `at` is asked for."""
        real, lines = stage_d.loss_parts, []

        def parts(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            if at is not None and seed == at:  # the seed of a term is that of the run (0) and the update
                raise Cut
            return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

        argv = arguments(folder, arm, **{**self.STEPS, **more}) + (["--resume"] if resume else [])
        with mock.patch.object(stage_d, "loss_parts", parts):
            return stage_d.main(argv, log=lines.append, read=read or self.read()), lines

    def left(self, folder, arm):
        """What a run left: its report but for clocks and paths, and every saved weight."""
        where = Path(folder) / f"toy-{arm}-seed0"
        report = json.loads((where / "report.json").read_text())
        for row in report["loss"]:
            for key in ("seconds", "seconds_waiting_for_frames"):
                self.assertGreaterEqual(row.pop(key), 0.0)
        report["kept"] = [os.path.basename(path) for path in report["kept"]]
        report.get("settings", {}).pop("out", None)  # a folder of its own for every run here
        for key in ("seconds", "went_on_at", "arguments"):
            report.pop(key, None)
        weights = {}
        for path in sorted(where.glob("weights_*.pt")):
            state = torch.load(path, weights_only=True)
            for part in ("encoder", "head"):
                weights.update({f"{path.name} {part} {name}": value for name, value in state[part].items()})
        return report, weights, sorted(path.name for path in where.iterdir() if path.is_file())

    def same(self, first, second, said):
        self.assertEqual(first[0], second[0], said)
        self.assertEqual(first[2], second[2], said)
        self.assertEqual(sorted(first[1]), sorted(second[1]), said)
        for name, value in first[1].items():
            self.assertTrue(torch.equal(value, second[1][name]), f"{said}: {name}")

    def test_a_run_that_was_cut_off_is_the_run_it_would_have_been(self):
        # every part there is: D10 has the second encoder, and views of several lengths; D11 has all its changes
        for arm in ("D1", "D10", "D11"):
            with tempfile.TemporaryDirectory() as folder:
                report, _ = self.cut_run(folder, arm)
                self.assertNotIn("went_on_at", report)
                whole = self.left(folder, arm)
            files = ["report.json", "weights_000000.pt", "weights_000008.pt", "weights_000012.pt"]
            self.assertEqual(whole[2], ["motion_batch.pt"] * (arm == "D11") + files)
            self.assertEqual([row["update"] for row in whole[0]["loss"]], [3, 6, 9, 12])
            if arm == "D11":
                self.assertEqual([row["update"] for row in whole[0]["motion"]], [0, 4, 8, 12])
            # before the first save after the start; while the released weights wait; the update they are trained
            # from; after it
            for at, begins in ((2, 0), (4, 4), (5, 4), (6, 4), (8, 8), (11, 8)):
                with tempfile.TemporaryDirectory() as folder:
                    with self.assertRaises(Cut):
                        self.cut_run(folder, arm, at=at)
                    self.assertIn("continue.pt", self.left(folder, arm)[2])
                    report, lines = self.cut_run(folder, arm, resume=True)
                    self.assertEqual(report["went_on_at"], [begins])
                    self.assertTrue(any(line.startswith(f"goes on from update {begins} of 12") for line in lines))
                    self.same(whole, self.left(folder, arm), f"{arm} cut at {at}")

    def test_the_wait_of_the_released_weights_ends_where_it_would_have(self):
        for freeze in (3, 4, 5):  # over, at and after the save at 4 it goes on from
            with tempfile.TemporaryDirectory() as folder:
                self.cut_run(folder, "D1", freeze=freeze)
                whole = self.left(folder, "D1")
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(Cut):
                    self.cut_run(folder, "D1", at=7, freeze=freeze)
                self.cut_run(folder, "D1", resume=True, freeze=freeze)
                self.same(whole, self.left(folder, "D1"), f"freeze {freeze}")

    def test_a_run_cut_off_more_than_once(self):
        with tempfile.TemporaryDirectory() as folder:
            self.cut_run(folder, "D9")
            whole = self.left(folder, "D9")
        with tempfile.TemporaryDirectory() as folder:
            for at, resume in ((6, False), (7, True), (10, True)):
                with self.assertRaises(Cut):
                    self.cut_run(folder, "D9", at=at, resume=resume)
            report, _ = self.cut_run(folder, "D9", resume=True)
            self.assertEqual(report["went_on_at"], [4, 8])  # the starts at 4 that reached no save left no mark
            self.same(whole, self.left(folder, "D9"), "three cuts")

    def test_a_reading_that_was_cut_off_is_taken_again_and_a_finished_one_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            self.cut_run(folder, "D1")
            whole = self.left(folder, "D1")
        for cut_at in (0, 4, 8, 12):  # the last one is after the last update: no update is left to do
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(Cut):
                    self.cut_run(folder, "D1", read=self.read(cut_at=cut_at))
                seen = []
                self.cut_run(folder, "D1", resume=True, read=self.read(seen=seen))
                self.assertEqual(seen, [update for update in (0, 4, 8, 12) if update >= cut_at])
                self.same(whole, self.left(folder, "D1"), f"cut in the reading at {cut_at}")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=9)
            seen = []
            self.cut_run(folder, "D1", resume=True, read=self.read(seen=seen))
            self.assertEqual(seen, [12])  # the one at 8 was finished
            self.same(whole, self.left(folder, "D1"), "cut after the reading")

    def test_which_reading_on_the_disk_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            self.assertIsNone(stage_d.reading_already_taken(folder, 4))  # no file
            for text in ("", "{}", '{"along": []}', '{"along": [{"upd'):
                path.write_text(text)
                self.assertIsNone(stage_d.reading_already_taken(folder, 4), text)
            path.write_text(json.dumps({"along": [{"update": 0, **reading(0.7)}, {"update": 4, **reading(0.8)}]}))
            self.assertEqual(stage_d.reading_already_taken(folder, 4), reading(0.8))
            self.assertIsNone(stage_d.reading_already_taken(folder, 8))
            path.write_text(json.dumps({"along": [{"update": 0, **reading(0.7)}]}))
            self.assertIsNone(stage_d.reading_already_taken(folder, 0))  # can be of a run written over
            for clip in (reading(0.6), reading(0.6, share=None)):
                path.write_text(json.dumps({"along": [{"update": 4, **reading(0.8), "in_a_clip": clip}]}))
                found = stage_d.reading_already_taken(folder, 4)
                self.assertEqual(found, None if clip["share"]["1"] is None else {**reading(0.8), "in_a_clip": clip})
            path.write_text(json.dumps({"along": [{"update": 4, **reading(None)}]}))
            self.assertIsNone(stage_d.reading_already_taken(folder, 4))

    def test_the_rule_that_stops_a_run_holds_for_one_that_goes_on(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _ = self.cut_run(folder, "D1", read=self.read(low_at=8))
            self.assertTrue(report["ended"].startswith("stopped at update 8: sensitivity 0.10 against 0.80"))
            whole = self.left(folder, "D1")
        for low_reading_done in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                if low_reading_done:  # cut off after the reading that stops it, before the run is closed
                    with mock.patch.object(stage_d.os, "remove", side_effect=self.only_the_continue_file):
                        with self.assertRaises(Cut):
                            self.cut_run(folder, "D1", read=self.read(low_at=8))
                else:
                    with self.assertRaises(Cut):
                        self.cut_run(folder, "D1", read=self.read(cut_at=8))
                seen = []
                report, lines = self.cut_run(folder, "D1", resume=True, read=self.read(seen=seen, low_at=8))
                self.assertEqual(seen, [] if low_reading_done else [8])
                self.assertEqual(sum(line.startswith("stopped at update 8") for line in lines), 2)  # and at the end
                self.same(whole, self.left(folder, "D1"), f"low reading done: {low_reading_done}")

    real_remove = staticmethod(os.remove)

    def only_the_continue_file(self, path):
        if os.path.basename(path) == "continue.pt":
            raise Cut
        self.real_remove(path)

    def test_a_run_cut_off_as_it_ends_is_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            self.cut_run(folder, "D1")
            whole = self.left(folder, "D1")
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(stage_d.os, "remove", side_effect=self.only_the_continue_file):
                with self.assertRaises(Cut):
                    self.cut_run(folder, "D1")
            seen = []
            self.cut_run(folder, "D1", at=0, resume=True, read=self.read(seen=seen))
            self.assertEqual(seen, [])
            self.same(whole, self.left(folder, "D1"), "cut as it ended")
            written = json.loads((Path(folder) / "toy-D1-seed0" / "report.json").read_text())
            self.assertEqual(written["arm"], "D1")
        with tempfile.TemporaryDirectory() as folder:  # its report is whole before what it goes on from is let go
            real = stage_d.write_json

            def last_report_cut(path, value):
                if "arm" in value:
                    raise Cut
                real(path, value)

            with mock.patch.object(stage_d, "write_json", last_report_cut), self.assertRaises(Cut):
                self.cut_run(folder, "D1")
            self.cut_run(folder, "D1", at=0, resume=True)
            self.same(whole, self.left(folder, "D1"), "cut before its last report")
        for cut in (False, True):  # a low reading after the last update stops nothing, gone on with or not
            with tempfile.TemporaryDirectory() as folder:
                if cut:
                    with self.assertRaises(Cut):
                        self.cut_run(folder, "D1", read=self.read(cut_at=12))
                report, _ = self.cut_run(folder, "D1", resume=cut, read=self.read(low_at=12))
                self.assertEqual(report["ended"], "ran its 12 updates")

    def test_the_time_a_run_took_goes_on(self):
        clock = [1000.0]

        def parts(*given, **how):
            clock[0] += 10.0  # every update takes ten seconds
            return real(*given, **how)

        real = stage_d.loss_parts
        with mock.patch.object(stage_d.time, "time", lambda: clock[0]):
            with tempfile.TemporaryDirectory() as folder:
                with mock.patch.object(stage_d, "loss_parts", parts):
                    argv = arguments(folder, "D1", **self.STEPS)
                    with self.assertRaises(Cut):
                        stage_d.main(argv, log=lambda *a: None, read=self.read(cut_at=8))
                    clock[0] += 50_000.0  # the machine is away
                    report = stage_d.main(argv + ["--resume"], log=lambda *a: None, read=self.read())
        self.assertEqual([row["seconds"] for row in report["loss"]], [30.0, 60.0, 90.0, 120.0])
        self.assertEqual(report["seconds"], 120.0)

    def test_a_cut_while_a_file_is_written_leaves_the_one_before(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "a.pt")
            stage_d.write_whole(path, lambda handle: handle.write(b"first"))

            def half(handle):
                handle.write(b"sec")
                raise Cut

            with self.assertRaises(Cut):
                stage_d.write_whole(path, half)
            self.assertEqual(Path(path).read_bytes(), b"first")
            order = []

            def synced(number):  # all of it has left the program by then
                self.assertEqual(os.fstat(number).st_size, len(b"second"))
                order.append("on the disk")

            with mock.patch.object(stage_d.os, "fsync", side_effect=synced), \
                    mock.patch.object(stage_d.os, "replace", side_effect=lambda a, b: order.append((a, b))):
                stage_d.write_whole(path, lambda handle: handle.write(b"second"))
            self.assertEqual(order, ["on the disk", (path + ".part", path)])
            stage_d.write_whole(path, lambda handle: handle.write(b"second"))  # over what the cut left
            self.assertEqual(Path(path).read_bytes(), b"second")
            self.assertEqual(os.listdir(folder), ["a.pt"])
        # the run: cut while each of its files is written at update 8
        with tempfile.TemporaryDirectory() as folder:
            self.cut_run(folder, "D1")
            whole = self.left(folder, "D1")
        real = stage_d.write_whole
        for name, begins in (("continue.pt", 4), ("weights_000008.pt", 8), ("report.json", 8)):
            with tempfile.TemporaryDirectory() as folder:
                count = [0]

                def write(path, inner):
                    count[0] += os.path.basename(path) == name
                    if os.path.basename(path) == name and count[0] == (1 if name.startswith("weights") else 3):

                        def cut_short(handle):
                            inner(handle)
                            handle.truncate(max(1, handle.tell() // 2))
                            raise Cut

                        return real(path, cut_short)
                    return real(path, inner)

                with mock.patch.object(stage_d, "write_whole", write), self.assertRaises(Cut):
                    self.cut_run(folder, "D1")
                self.assertIn(name + ".part", self.left(folder, "D1")[2])
                report, _ = self.cut_run(folder, "D1", resume=True)
                self.assertEqual(report["went_on_at"], [begins], name)
                self.same(whole, self.left(folder, "D1"), name)

    def test_other_settings_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=6)
            before = {path.name: path.read_bytes() for path in (Path(folder) / "toy-D1-seed0").iterdir()}
            for more, said in (
                (dict(steps=16), "steps was 12 and is 16"),  # the learning rate goes by the number of updates
                (dict(batch=5), "batch was 4 and is 5"),
                (dict(lr=0.001), "lr was 0.0002 and is 0.001"),
                (dict(freeze=6, ramp=8), "freeze was 5 and is 6; ramp was 7 and is 8"),
                (dict(save_every=3), "save_every was 4 and is 3"),
            ):
                with self.assertRaisesRegex(SystemExit, said):
                    self.cut_run(folder, "D1", resume=True, **more)
            other = {"D1": {**stage_d.ARMS["D1"], "rate": 2.0}}  # the arm itself, changed in the code
            with mock.patch.dict(stage_d.ARMS, other), self.assertRaisesRegex(SystemExit, "setting was"):
                self.cut_run(folder, "D1", resume=True)
            with mock.patch.object(video, "GAPS_S", (0.1, 0.2)), self.assertRaisesRegex(SystemExit, "constants was"):
                self.cut_run(folder, "D1", resume=True)
            with self.assertRaisesRegex(SystemExit, "one of the two"):
                stage_d.main(arguments(folder, "D1", **self.STEPS) + ["--resume", "--overwrite"], log=lambda *a: None)
            # without --resume the folder is refused as it was, and the message says what can be done
            with self.assertRaisesRegex(SystemExit, "holds the weights of a run already.*--resume"):
                self.cut_run(folder, "D1")
            now = {path.name: path.read_bytes() for path in (Path(folder) / "toy-D1-seed0").iterdir()}
            self.assertEqual(now, before)  # nothing refused has touched it
            # how frames are loaded may differ, and how a path is spelled
            report, _ = self.cut_run(os.path.join(folder, ".", ""), "D1", resume=True, workers=3)
            self.assertEqual((report["went_on_at"], report["ended"]), ([4], "ran its 12 updates"))

    def test_what_is_compared(self):
        free = {"workers", "resume", "overwrite", "folder", "pause_at", "davis", "track_every"}
        self.assertEqual(set(stage_d.FREE_TO_DIFFER), free)
        args = stage_d.build_parser().parse_args(
            ["--arm", "D9", "--levjepa", "m/", "--videos", "list.csv", "--out", "o", "--tapvid", "./t"]
        )
        args.folder = "o/m-D9-seed0"
        said = stage_d.settings_of(args, torch.device("cpu"), ["/v/1", "/v/2"])
        every = set(vars(args)) - free - {"without", "looks"}  # the last two are of an arm with changes
        self.assertEqual(set(said), every | {"setting", "constants", "device", "list_of_videos"})
        self.assertEqual((said["device"], said["setting"]["difference"]), ("cpu", "horizon"))
        self.assertEqual(said["levjepa"], os.path.abspath("m"))
        self.assertEqual(said["tapvid"], os.path.abspath("t"))
        self.assertIsNone(said["start_from"])
        self.assertEqual(said["constants"]["difference_weight"], stage_d.DIFFERENCE_WEIGHT)
        self.assertEqual(said, json.loads(json.dumps(said)))
        args.stop_fall = float("inf")  # never stopped: a report has no number for it
        self.assertIsNone(stage_d.settings_of(args, torch.device("cpu"))["stop_fall"])

    def test_one_run_at_a_time_works_in_a_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=6)
            where = os.path.join(folder, "toy-D1-seed0")
            before = {path.name: path.read_bytes() for path in Path(where).iterdir()}
            other = stage_d.one_run_at_a_time(where)
            for resume in (True, False):
                with self.assertRaisesRegex(SystemExit, "another run is at work in"):
                    self.cut_run(folder, "D1", resume=resume)
            with self.assertRaisesRegex(SystemExit, "another run is at work in"):
                stage_d.main(arguments(folder, "D1", **self.STEPS) + ["--overwrite"], log=lambda *a: None)
            self.assertEqual({path.name: path.read_bytes() for path in Path(where).iterdir()}, before)
            # a program the run began holds the lock with it: a reading that outlives the run is waited for
            wait = "import sys; print('up', flush=True); sys.stdin.read()"
            child = subprocess.Popen([sys.executable, "-c", wait], pass_fds=[other.fileno()],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)  # fmt: skip
            try:
                self.assertEqual(child.stdout.readline().strip(), b"up")
                other.close()  # the run is gone, as when it is killed: nothing is unlocked by hand
                with self.assertRaisesRegex(SystemExit, "another run is at work in"):
                    self.cut_run(folder, "D1", resume=True)
            finally:
                child.communicate()
            report, _ = self.cut_run(folder, "D1", resume=True)
            self.assertEqual(report["went_on_at"], [4])
            # a disk that knows no locks is not another run
            with mock.patch.object(stage_d.fcntl, "flock", side_effect=OSError(77, "No locks available")):
                with self.assertRaisesRegex(SystemExit, "cannot be locked on this disk .*No locks available"):
                    stage_d.one_run_at_a_time(where)
            # the lock is let go of when a run ends, also by an error that is still at hand
            handle = open(where + ".lock", "a")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.close()
            try:
                self.cut_run(folder, "D5", at=2)
            except Cut:
                self.cut_run(folder, "D5", resume=True)

    def test_a_reading_is_begun_with_the_lock_of_the_run(self):
        made = []

        class Reading:
            def __init__(self, *given, **how):
                made.append(how["run"])

            def __call__(self, path, update):
                return reading(0.8)

        def open_video(path):
            frames = np.random.default_rng(0).integers(0, 255, (120, 40, 48, 3), dtype=np.uint8)
            return 120, 12.0, lambda index: frames[list(index)]

        def toy_encoder(args, setting, device, log):
            return small(setting["timed"]).train().to(device), 32, "stand-in"

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("/v/0.webm 0\n/v/1.webm 0\n")
            argv = ["--arm", "D1", "--levjepa", "/m/stand-in", "--videos", str(listed), "--out", folder, "--size",
                    "64", "--workers", "0", "--steps", "2", "--batch", "2", "--freeze", "1", "--ramp", "1",
                    "--save-every", "2", "--width", "16", "--tapvid", "/d/robotap"]  # fmt: skip
            small_head = lambda *a, **k: real_head(*a, **{**k, "small": True})  # noqa: E731
            with mock.patch.object(video, "open_with_decord", open_video), \
                    mock.patch.object(stage_d, "PointTrackReading", Reading), \
                    mock.patch.object(stage_d, "build_encoder", toy_encoder), \
                    mock.patch.object(stage_d, "build_head", small_head):
                stage_d.main(argv, log=lambda *a: None)
        self.assertIs(made[0].func, subprocess.run)
        self.assertEqual(len(made[0].keywords["pass_fds"]), 1)

    def test_nothing_to_go_on_from_a_run_that_has_ended_and_one_that_left_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            report, lines = self.cut_run(folder, "D1", resume=True)  # nothing there: it begins
            self.assertTrue(any("nothing in" in line and "the run begins" in line for line in lines))
            self.assertEqual(report["ended"], "ran its 12 updates")
            self.assertNotIn("went_on_at", report)
            where = Path(folder) / "toy-D1-seed0"
            before = {path.name: path.read_bytes() for path in where.iterdir()}
            again, lines = self.cut_run(folder, "D1", at=0, resume=True, read=self.read(cut_at=0))  # it has ended
            self.assertEqual(again["ended"], report["ended"])
            self.assertIn("has ended (ran its 12 updates); nothing is done", lines[-1])
            self.assertEqual({path.name: path.read_bytes() for path in where.iterdir()}, before)
            # it has ended, and it is not the run that is asked for now
            with self.assertRaisesRegex(SystemExit, "steps was 12 and is 16"):
                self.cut_run(folder, "D1", resume=True, steps=16)
            self.assertEqual({path.name: path.read_bytes() for path in where.iterdir()}, before)
            old = json.loads((where / "report.json").read_text())
            del old["settings"]  # a run from before there was --resume does not say what it was run with
            (where / "report.json").write_text(json.dumps(old))
            with self.assertRaisesRegex(SystemExit, "from before a run could go on"):
                self.cut_run(folder, "D1", resume=True)
            (where / "report.json").unlink()  # weights alone, as a run cut off before there was --resume left
            with self.assertRaisesRegex(SystemExit, "holds weights and no continue.pt"):
                self.cut_run(folder, "D1", resume=True)

    def test_a_run_written_over_does_not_use_the_reading_of_the_one_before(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=2)  # its report holds the reading at 0
            argv = arguments(folder, "D1", **{**self.STEPS, "lr": 0.001}) + ["--overwrite"]
            with self.assertRaises(Cut):
                stage_d.main(argv, log=lambda *a: None, read=self.read(cut_at=0))
            seen = []
            self.cut_run(folder, "D1", resume=True, lr=0.001, read=self.read(seen=seen))
            self.assertEqual(seen, [0, 4, 8, 12])
        # cut before its first save: the run that was to be written over is not gone on with
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=6)
            argv = arguments(folder, "D1", **self.STEPS) + ["--overwrite"]
            with mock.patch.object(stage_d, "train", side_effect=Cut), self.assertRaises(Cut):
                stage_d.main(argv, log=lambda *a: None, read=self.read())
            self.assertFalse((Path(folder) / "toy-D1-seed0" / "report.json").exists())
            with self.assertRaisesRegex(SystemExit, "holds weights and no continue.pt.*--overwrite"):
                self.cut_run(folder, "D1", resume=True)
            report = stage_d.main(argv, log=lambda *a: None, read=self.read())
            self.assertEqual((report["encoder"], report["ended"]), ("toy", "ran its 12 updates"))

    def test_the_scale_of_the_loss_goes_on(self):
        """16-bit training on a GPU: the scale grows as updates go well, and is part of what a run is."""
        made, real = [], torch.amp.GradScaler

        def scaler(kind, enabled):
            made.append(real("cpu", init_scale=4.0, growth_factor=2.0, growth_interval=3, enabled=True))
            return made[-1]

        with mock.patch.object(stage_d.torch.amp, "GradScaler", scaler):
            with tempfile.TemporaryDirectory() as folder:
                self.cut_run(folder, "D1")
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(Cut):
                    self.cut_run(folder, "D1", at=9)
                held, real_state, loaded, real_load = [], stage_d.to_go_on_from, [], torch.load

                def kept(*given):
                    held.append(real_state(*given))
                    return held[-1]

                def load(path, **how):
                    loaded.append((os.path.basename(path), how))
                    return real_load(path, **how)

                with mock.patch.object(stage_d, "to_go_on_from", kept), mock.patch.object(torch, "load", load):
                    self.cut_run(folder, "D1", resume=True)
                self.assertEqual(held, [8])  # where it was, and no more: the rest is as large as the run itself
                how = [how for name, how in loaded if name == "continue.pt"]  # not put on the GPU a second time
                self.assertEqual(how, [dict(map_location="cpu", weights_only=True, mmap=True)] * 2)
        self.assertEqual([one.get_scale() for one in made], [4.0 * 2**4, 4.0 * 2**3, 4.0 * 2**4])
        self.assertEqual(made[0].state_dict(), made[2].state_dict())

    def test_what_is_drawn_at_random_in_the_model_goes_on(self):
        """As dropout would, which the small model has none of."""
        real = stage_d.loss_parts

        def parts(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            if seed == cut_at[0]:
                raise Cut
            out = real(encoder, head, batch, tokens_per_frame, setting, seed, **how)
            return {**out, "rate": out["rate"] * (1.0 + torch.rand(()))}

        argv = [arguments(folder, "D1", **self.STEPS) for folder in ("whole", "cut")]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(stage_d, "loss_parts", parts):
            whole, cut = ([os.path.join(folder, word) if word in ("whole", "cut") else word for word in one]
                          for one in argv)  # fmt: skip
            cut_at = [None]
            stage_d.main(whole, log=lambda *a: None, read=self.read())
            cut_at = [10]
            with self.assertRaises(Cut):
                stage_d.main(cut, log=lambda *a: None, read=self.read())
            torch.rand(5)  # what is drawn meanwhile is not the run's
            cut_at = [None]
            stage_d.main(cut + ["--resume"], log=lambda *a: None, read=self.read())
            self.same(self.left(os.path.join(folder, "whole"), "D1"), self.left(os.path.join(folder, "cut"), "D1"), "")

    def test_nothing_is_left_of_the_file_a_run_went_on_from(self):
        """It is as large as the run, and would else stay on the disk until the run ends, though it is replaced."""
        real_load, real_optimizer = torch.load, torch.optim.AdamW
        given, where, made = [], set(), []

        def load(path, **how):
            out = real_load(path, **how)
            if os.path.basename(str(path)) == "continue.pt":
                several = [v for part in ("encoder", "head") for v in out[part].values()]
                several += [v for its in out["optimizer"]["state"].values() for v in its.values()]
                given.extend(weakref.ref(value) for value in several)
                where.update(value.untyped_storage().data_ptr() for value in several)
            return out

        def optimizer(*args, **how):
            made.append(real_optimizer(*args, **how))
            return made[-1]

        def moments(*args, **how):  # just before the loader and its workers are made
            gc.collect()
            self.assertTrue(given)
            self.assertEqual(sum(value() is not None for value in given), 0)
            return real_moments(*args, **how)

        def open_video(path):
            frames = np.random.default_rng(0).integers(0, 255, (300, 40, 48, 3), dtype=np.uint8)
            return 300, 24.0, lambda index: frames[list(index)]

        real_moments = video.VideoMoments
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(video, "open_with_decord", open_video):
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
            argv = ["--arm", "D1", "--toy", "--videos", str(listed), "--out", folder, "--size", "32", "--workers",
                    "0", "--steps", "6", "--batch", "3", "--save-every", "2", "--width", "16", "--freeze", "1"]
            with self.assertRaises(Cut):
                stage_d.main(argv, log=lambda *a: None, read=self.read(cut_at=4))
            with mock.patch.object(torch, "load", load), mock.patch.object(torch.optim, "AdamW", optimizer), \
                    mock.patch.object(video, "VideoMoments", moments):
                stage_d.main(argv + ["--resume"], log=lambda *a: None, read=self.read())
        held = [value for its in made[-1].state.values() for value in its.values()]
        self.assertGreater(len(held), 100)
        self.assertFalse(where & {value.untyped_storage().data_ptr() for value in held})

    def test_what_is_on_the_gpu_is_not_copied_again(self):
        class Takes(dict):
            state = {}

            def load_state_dict(self, given):
                pass

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=6)
            optimizer, there, here = Takes(), torch.zeros(3, device="meta"), torch.zeros(3)  # "meta": any but the CPU
            optimizer.state = {0: {"step": here, "exp_avg": there, "name": "x"}}
            stage_d.take_up(os.path.join(folder, "toy-D1-seed0"), Takes(), Takes(), optimizer, Takes())
            its = optimizer.state[0]
            self.assertIs(its["exp_avg"], there)
            self.assertIsNot(its["step"], here)
            self.assertNotEqual(its["step"].data_ptr(), here.data_ptr())
            self.assertEqual(its["name"], "x")

    def test_a_reading_that_outlives_its_run_keeps_the_lock(self):
        """The run ends by an error, and lets go of its own hold on the lock; a program it began still has one."""
        begun, handles, real = [], [], stage_d.one_run_at_a_time

        def kept(folder):
            handles.append(real(folder))
            return handles[-1]

        def read(path, update):
            if update:
                wait = "import sys; print('up', flush=True); sys.stdin.read()"
                begun.append(subprocess.Popen([sys.executable, "-c", wait], pass_fds=[handles[-1].fileno()],
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE))  # fmt: skip
                begun[-1].stdout.readline()
                raise Cut
            return reading(0.8)

        with tempfile.TemporaryDirectory() as folder:
            try:
                with mock.patch.object(stage_d, "one_run_at_a_time", kept), self.assertRaises(Cut):
                    self.cut_run(folder, "D1", read=read)
                self.assertTrue(handles[0].closed)
                with self.assertRaisesRegex(SystemExit, "another run is at work"):
                    self.cut_run(folder, "D1", resume=True)
            finally:
                for one in begun:
                    one.communicate()
            report, _ = self.cut_run(folder, "D1", resume=True)
            self.assertEqual((len(begun), report["went_on_at"]), (1, [4]))

    def test_half_a_file_is_cleared_away_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Cut):
                self.cut_run(folder, "D1", at=6)
            where = Path(folder) / "toy-D1-seed0"
            for name in ("continue.pt.part", "weights_000500.pt.part"):
                (where / name).write_bytes(b"half")
            with self.assertRaises(SystemExit):  # refused: nothing is touched
                self.cut_run(folder, "D1", resume=True, lr=0.5)
            self.assertTrue((where / "continue.pt.part").exists())
            (where / "notes.txt").write_text("mine")
            with self.assertRaises(Cut):  # it stops before its first save
                self.cut_run(folder, "D1", at=5, resume=True)
            self.assertEqual(list(where.glob("*.part")), [])
            self.assertEqual((where / "notes.txt").read_text(), "mine")

    def test_a_worker_lets_go_of_the_lock_and_of_nothing_else(self):
        with tempfile.TemporaryDirectory() as folder:
            handle = stage_d.one_run_at_a_time(os.path.join(folder, "run"))
            its = os.fstat(handle.fileno())
            number = os.dup(handle.fileno())  # as a forked worker has it
            other = os.open(os.path.join(folder, "other"), os.O_CREAT)
            stage_d.let_go_of_the_lock((other, its.st_dev, its.st_ino), 0)  # that number is another file
            os.fstat(other)
            os.close(other)
            stage_d.let_go_of_the_lock((number, its.st_dev, its.st_ino), 0)
            with self.assertRaises(OSError):
                os.fstat(number)
            stage_d.let_go_of_the_lock((number, its.st_dev, its.st_ino), 0)  # no such number: a worker not forked
            with self.assertRaisesRegex(SystemExit, "another run is at work"):  # the run itself still has it
                stage_d.one_run_at_a_time(os.path.join(folder, "run"))
            handle.close()

    def test_a_killed_run_is_gone_with_its_lock_though_a_worker_lives(self):
        code = (
            "import os, sys, time\n"
            "from app.rate_views import stage_d\n"
            "handle = stage_d.one_run_at_a_time(sys.argv[1])\n"
            "its = os.fstat(handle.fileno())\n"
            "worker = os.fork()\n"
            "if worker == 0:\n"
            "    if sys.argv[2] == 'lets go':\n"
            "        stage_d.let_go_of_the_lock((handle.fileno(), its.st_dev, its.st_ino), 0)\n"
            "    print('up', os.getpid(), flush=True)\n"
            "    time.sleep(60)\n"  # it hangs
            "    os._exit(0)\n"
            "time.sleep(60)\n"
        )
        for how, free in (("lets go", True), ("keeps", False)):
            with tempfile.TemporaryDirectory() as folder:
                where, worker = os.path.join(folder, "run"), None
                run_of_it = subprocess.Popen([sys.executable, "-W", "ignore", "-c", code, where, how],
                                             stdout=subprocess.PIPE, text=True)  # fmt: skip
                try:
                    worker = int(run_of_it.stdout.readline().split()[1])
                    with self.assertRaisesRegex(SystemExit, "another run is at work"):
                        stage_d.one_run_at_a_time(where)
                    run_of_it.kill()
                    run_of_it.wait()
                    os.kill(worker, 0)  # it lives
                    if free:
                        stage_d.one_run_at_a_time(where).close()
                    else:  # and that is what it is for
                        with self.assertRaisesRegex(SystemExit, "another run is at work"):
                            stage_d.one_run_at_a_time(where)
                finally:
                    run_of_it.kill()
                    if worker:
                        os.kill(worker, 9)
                    run_of_it.stdout.close()
                    run_of_it.wait()

    def test_on_videos_it_is_shown_the_same_videos_and_lengths_and_other_moments(self):
        def open_video(path):
            opened.append(path)
            frames = np.random.default_rng(len(path)).integers(0, 255, (400, 40, 48, 3), dtype=np.uint8)
            return 400, 24.0, lambda index: frames[list(index)]

        def kept(encoder, head, batch, tokens_per_frame, setting, seed, **how):
            if seed == cut_at[0]:
                raise Cut
            shown[seed] = (batch["frames"].shape, batch["gap_s"].tolist())
            return real(encoder, head, batch, tokens_per_frame, setting, seed, **how)

        real = stage_d.loss_parts
        for arm in ("D1", "D10"):  # an arm of two frames has a loader of another make
            runs = []
            with tempfile.TemporaryDirectory() as folder:
                listed = Path(folder) / "videos.csv"
                listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(9)))
                for out, cut in (("whole", None), ("cut", 8), ("cut", None)):
                    argv = ["--arm", arm, "--toy", "--videos", str(listed), "--out", os.path.join(folder, out),
                            "--size", "32", "--workers", "0", "--steps", "12", "--batch", "4", "--freeze", "1",
                            "--ramp", "2", "--log-every", "3", "--save-every", "6", "--keep-every", "6",
                            "--width", "16"] + (["--resume"] if len(runs) == 2 else [])  # fmt: skip
                    opened, shown, cut_at = [], {}, [cut]
                    with mock.patch.object(video, "open_with_decord", open_video), \
                            mock.patch.object(stage_d, "loss_parts", kept):
                        if cut is None:
                            report = stage_d.main(argv, log=lambda *a: None)
                        else:
                            with self.assertRaises(Cut):
                                stage_d.main(argv, log=lambda *a: None)
                    runs.append((opened, shown))
                self.assertEqual(report["went_on_at"], [6])
                counted = sum(counts["examples"] for counts in report["passed_over"].values())
                whole, _, went_on = runs
                self.assertEqual(counted, len(whole[0]))  # every example once, over the two starts
                self.assertEqual(sorted(went_on[1]), list(range(6, 12)))
                examples = sum(whole[1][update][0][0] for update in range(6))
                self.assertEqual(went_on[0], whole[0][examples:])  # the same videos, in the same order
                for update in range(6, 12):
                    self.assertEqual(went_on[1][update][0], whole[1][update][0])  # the same length and batch
                    self.assertNotEqual(went_on[1][update][1], whole[1][update][1])
                    self.assertNotEqual(went_on[1][update][1], whole[1][update - 6][1])  # nor those of its start

    def test_another_list_of_videos_is_refused(self):
        def open_video(path):
            frames = np.random.default_rng(len(path)).integers(0, 255, (400, 40, 48, 3), dtype=np.uint8)
            return 400, 24.0, lambda index: frames[list(index)]

        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "videos.csv"
            listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
            argv = ["--arm", "D1", "--toy", "--videos", str(listed), "--out", folder, "--size", "32", "--workers",
                    "0", "--steps", "4", "--batch", "3", "--save-every", "2", "--width", "16"]  # fmt: skip
            with mock.patch.object(video, "open_with_decord", open_video):
                with self.assertRaises(Cut):
                    stage_d.main(argv, log=lambda *a: None, read=self.read(cut_at=2))
                listed.write_text("".join(f"/v/{i}.webm 0\n" for i in (1, 0, 2, 3, 4)))  # the same, in another order
                with self.assertRaisesRegex(SystemExit, "list_of_videos was"):
                    stage_d.main(argv + ["--resume"], log=lambda *a: None, read=self.read())
                listed.write_text("".join(f"/v/{i}.webm 0\n" for i in range(5)))
                report = stage_d.main(argv + ["--resume"], log=lambda *a: None, read=self.read())
            self.assertEqual((report["went_on_at"], report["ended"]), ([2], "ran its 4 updates"))
            for arm in ("D1", "D10"):  # cut in the reading after the last update: no video is left to be shown
                last = [arm if word == "D1" else word for word in argv] + ["--seed", "1"]
                with mock.patch.object(video, "open_with_decord", open_video):
                    with self.assertRaises(Cut):
                        stage_d.main(last, log=lambda *a: None, read=self.read(cut_at=4))
                    report = stage_d.main(last + ["--resume"], log=lambda *a: None, read=self.read())
                self.assertEqual((report["went_on_at"], report["ended"]), ([4], "ran its 4 updates"))
                self.assertEqual([row["update"] for row in report["along"]], [0, 2, 4])

    def test_the_first_of_a_sampler_are_drawn_and_let_go(self):
        self.assertEqual(list(video.AfterTheFirst(range(7), 3)), [3, 4, 5, 6])
        self.assertEqual(len(video.AfterTheFirst(range(7), 3)), 4)
        self.assertEqual(list(video.AfterTheFirst(range(3), 0)), [0, 1, 2])
        for n in (-1, 7, 8):
            with self.assertRaisesRegex(ValueError, "nothing is left"):
                video.AfterTheFirst(range(7), n)


real_head = stage_d.build_head


if __name__ == "__main__":
    unittest.main()
