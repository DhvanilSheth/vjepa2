# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test S3 of V3_STRING/EVAL_PROTOCOL.md (evals/input_format_study/arrow.py):
forward against backward, on stand-in encoders and worlds whose answers are
known."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evals.input_format_study import arrow, run

SIZE = 32


class _Change(torch.nn.Module):
    """A token is (how much its patch brightened inside the tubelet, its mean
    brightness): the first flips sign when a clip is played backward."""

    takes_frame_times = False

    def forward(self, clip):
        gray = clip.mean(dim=1)
        change = F.avg_pool2d(gray[:, 1::2] - gray[:, 0::2], 16).flatten(1)
        level = F.avg_pool2d((gray[:, 1::2] + gray[:, 0::2]) / 2, 16).flatten(1)
        return torch.stack([change, level], dim=2)


class _Level(_Change):
    """Knows only the mean brightness: the same played either way."""

    def forward(self, clip):
        return super().forward(clip)[:, :, 1:].repeat(1, 1, 2)


class _Timed(_Change):
    takes_frame_times = True

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, clip, frame_times=None):
        self.seen.append(frame_times.clone())
        return super().forward(clip)


def _video(n_frames, seed, drift=0.0, trace=0.0, size=SIZE):
    """uint8 [n, size, size, 3]: a fixed texture whose brightness rises by
    `drift` per frame (an event with a direction), plus `trace` per frame of
    a second pattern that grows along the order given (a codec's trace)."""
    rng = np.random.default_rng(seed)
    texture = rng.uniform(60, 120, size=(size, size, 1))
    k = np.arange(n_frames, dtype=np.float64)[:, None, None, None]
    frames = texture[None] + drift * k + trace * k
    return np.clip(frames, 0, 255).repeat(3, axis=3).astype(np.uint8)


def _write_frames(folder, frames):
    folder.mkdir(parents=True)
    for t, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"{t:05d}.png")


def _write_davis(root, names, drift, n_frames=48):
    (root / "ImageSets" / "2017").mkdir(parents=True)
    (root / "ImageSets" / "2017" / "train.txt").write_text("\n".join(names) + "\n")
    for number, name in enumerate(names):
        _write_frames(root / "JPEGImages" / "480p" / name, _video(n_frames, number, drift=drift))


def _write_set(root, n_videos, drift=0.0, trace=0.0, index=None, n_frames=16, seed=100):
    for v in range(n_videos):
        _write_frames(root / f"{v:04d}_clip", _video(n_frames, seed + v, drift=drift, trace=trace))
    if index is not None:
        (root / "index.json").write_text(json.dumps({f"{v:04d}_clip": index for v in range(n_videos)}))


def _encode(encoder):
    def encode(clip, times):
        return encoder(clip, frame_times=times) if encoder.takes_frame_times else encoder(clip)

    return encode


class TestFrameSets(unittest.TestCase):
    def test_sixteen_frames_are_taken_as_consecutive(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 2)
            videos = arrow.read_frame_set(tmp)
        self.assertEqual([v["name"] for v in videos], ["0000_clip", "0001_clip"])
        self.assertEqual(videos[0]["source_frames"], list(range(16)))
        self.assertEqual([Path(p).name for p in videos[0]["paths"]][:2], ["00000.png", "00001.png"])

    def test_frame_numbers_come_from_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"frame_indices": list(range(0, 48, 3)), "num_source_frames": 48})
            video = arrow.read_frame_set(tmp)[0]
        self.assertEqual(video["source_frames"], list(range(0, 48, 3)))
        self.assertEqual(len(video["paths"]), 16)

    def test_sampled_frames_of_a_longer_video(self):
        picks = [int(round(i * 71 / 15)) for i in range(16)]
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": picks}, n_frames=72)
            video = arrow.read_frame_set(tmp)[0]
        self.assertEqual(video["source_frames"], picks)
        self.assertEqual([Path(p).name for p in video["paths"]], [f"{i:05d}.png" for i in picks])

    def test_sampled_frames_keep_their_source_numbers(self):
        # the folder holds every third frame of its source; 16 of those are taken
        picks = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18, 20, 21, 23]
        numbers = list(range(0, 72, 3))
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": picks, "frame_indices": numbers}, n_frames=24)
            video = arrow.read_frame_set(tmp)[0]
        self.assertEqual(video["source_frames"], [3 * i for i in picks])
        self.assertEqual([Path(p).name for p in video["paths"]], [f"{i:05d}.png" for i in picks])
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": picks, "frame_indices": numbers[:20]}, n_frames=24)
            with self.assertRaises(ValueError):
                arrow.read_frame_set(tmp)  # a frame number for every frame, or none

    def test_sixteen_stored_frames_with_the_positions_they_were_sampled_at(self):
        picks = list(range(0, 64, 4))
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": picks})
            video = arrow.read_frame_set(tmp)[0]
        self.assertEqual(video["source_frames"], picks)
        self.assertEqual([Path(p).name for p in video["paths"]], [f"{i:05d}.png" for i in range(16)])

    def test_frame_numbers_win_over_sampling_positions_when_the_frames_are_stored(self):
        index = {"sampled_indices": list(range(0, 64, 4)), "frame_indices": list(range(0, 32, 2))}
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index=index)
            video = arrow.read_frame_set(tmp)[0]
        self.assertEqual(video["source_frames"], list(range(0, 32, 2)))

    def test_bad_folders_are_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                arrow.read_frame_set(tmp)  # no videos
            _write_set(Path(tmp), 1, n_frames=15)
            with self.assertRaises(ValueError):
                arrow.read_frame_set(tmp)  # not 16 frames
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": list(range(16))}, n_frames=10)
            with self.assertRaises(ValueError):
                arrow.read_frame_set(tmp)  # the index asks for frames that are not there
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"sampled_indices": [-1] + list(range(1, 16))}, n_frames=20)
            with self.assertRaisesRegex(ValueError, "from -1 to 15"):
                arrow.read_frame_set(tmp)  # a negative position would count from the end
        with tempfile.TemporaryDirectory() as tmp:
            _write_set(Path(tmp), 1, index={"frame_indices": [0] * 16})
            with self.assertRaises(ValueError):
                arrow.read_frame_set(tmp)  # frame numbers must increase

    def test_times_and_whether_training_drew_them(self):
        times = arrow.clip_times(list(range(5, 21)), fps=10.0)
        np.testing.assert_allclose(times[:3], [0.0, 0.1, 0.2], rtol=1e-6)
        self.assertEqual(times.dtype, np.float32)
        told = arrow.timing(times)
        self.assertAlmostEqual(told["pair_interval_s"], 0.1, places=6)
        self.assertAlmostEqual(told["token_spacing_s"], 0.2, places=6)
        self.assertTrue(told["inside_trained_range"])
        self.assertFalse(arrow.timing(arrow.clip_times(range(16), fps=3.0))["inside_trained_range"])  # 0.33 s pairs
        self.assertFalse(arrow.timing(arrow.clip_times(range(16), fps=30.0))["inside_trained_range"])  # 0.033 s
        self.assertTrue(arrow.timing(arrow.clip_times(range(16), fps=24.0))["inside_trained_range"])
        widest = arrow.clip_times(range(0, 96, 6), fps=24.0)  # pairs of 0.25 s, tokens 0.5 s apart
        self.assertTrue(arrow.timing(widest)["inside_trained_range"])
        # pairs of 0.1 s but tokens 0.6 s apart: further than training went
        apart = np.repeat(np.arange(8) * 0.6, 2) + np.tile([0.0, 0.1], 8)
        self.assertAlmostEqual(arrow.timing(apart)["token_spacing_s"], 0.6, places=6)
        self.assertFalse(arrow.timing(apart)["inside_trained_range"])


class TestFeatures(unittest.TestCase):
    def test_both_ways_share_one_clock(self):
        encoder = _Timed()
        frames = torch.from_numpy(_video(16, 0, drift=2.0)).permute(0, 3, 1, 2).float()
        times = arrow.clip_times(range(16), 10.0)
        forward, backward = arrow.both_ways(_encode(encoder), frames, times)
        self.assertEqual(tuple(forward.shape), (2,))
        self.assertGreater(float(forward[0]), 0)  # it brightens
        self.assertAlmostEqual(float(backward[0]), -float(forward[0]), places=4)
        self.assertAlmostEqual(float(backward[1]), float(forward[1]), places=4)
        told = encoder.seen[0]
        self.assertEqual(tuple(told.shape), (2, 16))
        torch.testing.assert_close(told[0], told[1])  # the clip played backward is not told so
        self.assertTrue(bool((told[0, 1:] > told[0, :-1]).all()))

    def test_uneven_frames_cannot_be_told_apart_by_the_clock(self):
        # frames 0 .. 14 and then 16: the last gap is twice the others
        times = arrow.clip_times(list(range(15)) + [16], 10.0)
        back = arrow.reversed_times(times)  # the true times of the clip played backward
        np.testing.assert_allclose(back[:3].numpy(), [0.0, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(float(back[-1]), 1.6, atol=1e-6)
        self.assertTrue(bool((back[1:] > back[:-1]).all()))
        # the long gap is the first one played backward and the last one played
        # forward: a timed encoder would know which it is.  Both are told the mean
        shared = arrow.shared_times(times)
        np.testing.assert_allclose(shared[:3].numpy(), [0.0, 0.15, 0.25], atol=1e-6)
        np.testing.assert_allclose(shared[-2:].numpy(), [1.45, 1.6], atol=1e-6)
        gaps = (shared[1:] - shared[:-1]).numpy()
        np.testing.assert_allclose(gaps, gaps[::-1], atol=1e-6)  # the same from either end
        self.assertLessEqual(float((shared - torch.from_numpy(times)).abs().max()), 0.05 + 1e-6)  # half a gap's excess
        encoder = _Timed()
        arrow.both_ways(_encode(encoder), torch.zeros(16, 3, SIZE, SIZE), times)
        told = encoder.seen[0]
        torch.testing.assert_close(told[0], told[1])
        torch.testing.assert_close(told[0], shared)
        # evenly spaced frames, and any spacing that reads the same from either end, are told their true times
        even = arrow.clip_times(range(0, 32, 2), 24.0)
        torch.testing.assert_close(arrow.shared_times(even), torch.from_numpy(even))
        rounded = arrow.clip_times([int(round(i * 71 / 15)) for i in range(16)], 48.0)
        torch.testing.assert_close(arrow.shared_times(rounded), torch.from_numpy(rounded))
        floored = arrow.clip_times([int(i * 71 / 15) for i in range(16)], 48.0)
        self.assertGreater(float((arrow.shared_times(floored) - torch.from_numpy(floored)).abs().max()), 0.005)

    def test_a_set_reports_how_far_its_times_were_moved(self):
        with tempfile.TemporaryDirectory() as tmp:
            uneven = list(range(15)) + [16]
            _write_set(Path(tmp) / "uneven", 2, index={"frame_indices": uneven, "num_source_frames": 17})
            _write_set(Path(tmp) / "even", 2)
            encoder = _Timed()
            test = arrow.collect_test(
                _encode(encoder), arrow.read_frame_set(str(Path(tmp) / "uneven")), SIZE, 10.0, True, "cpu"
            )
            self.assertAlmostEqual(test["timing"]["largest_time_adjustment_s"], 0.05, places=6)
            self.assertAlmostEqual(test["timing"]["pair_interval_s"], 0.1, places=6)  # the median of what was told
            for told in encoder.seen:
                torch.testing.assert_close(told[0], told[1])
            test = arrow.collect_test(
                _encode(_Timed()), arrow.read_frame_set(str(Path(tmp) / "even")), SIZE, 10.0, True, "cpu"
            )
            self.assertLess(test["timing"]["largest_time_adjustment_s"], 1e-6)  # rounding only

    def test_an_untimed_encoder_is_given_no_times(self):
        seen = []

        def encode(clip, times):
            seen.append(times)
            return _Change()(clip)

        arrow.both_ways(encode, torch.zeros(16, 3, SIZE, SIZE), None)
        self.assertEqual(seen, [None])

    def test_training_clips(self):
        self.assertEqual(arrow.stride_for(0.1, 24.0), 2)
        self.assertEqual(arrow.stride_for(0.1, 10.0), 1)
        self.assertEqual(arrow.stride_for(0.01, 24.0), 1)
        self.assertEqual(arrow.clip_starts(31, 2, 8), [0])  # frames 0 .. 30
        self.assertEqual(arrow.clip_starts(30, 2, 8), [])
        self.assertEqual(arrow.clip_starts(48, 2, 8), [0, 8, 16])

    def test_collect_frames(self):
        encoder = _Timed()
        videos = {f"v{i}": torch.from_numpy(_video(40, i, drift=1.0)).permute(0, 3, 1, 2).float() for i in range(3)}
        x, y, group = arrow.collect_frames(_encode(encoder), list(videos), videos.get, 24.0, [0.1], 8, timed=True)
        self.assertEqual(tuple(x.shape), (3 * 2 * 2, 2))  # 2 clips per video, both ways
        self.assertEqual(y.tolist(), [1, 0] * 6)
        self.assertEqual(group.tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        np.testing.assert_allclose(encoder.seen[0][0, :3].numpy(), [0, 2 / 24, 4 / 24], rtol=1e-6)
        self.assertTrue(bool((x[y == 1, 0] > 0).all()) and bool((x[y == 0, 0] < 0).all()))
        with self.assertRaises(ValueError):
            arrow.collect_frames(
                _encode(_Change()), ["v0"], lambda name: videos[name][:20], 24.0, [0.1], 8, timed=False
            )

    def test_training_clips_at_several_spacings(self):
        encoder = _Timed()
        videos = {f"v{i}": torch.from_numpy(_video(50, i, drift=1.0)).permute(0, 3, 1, 2).float() for i in range(2)}
        # 2 frames apart: frames 0 .. 30, starts 0, 8, 16; 3 apart: 0 .. 45, start 0.
        # A spacing given twice (0.09 s is 2 frames as well) counts once
        x, y, group = arrow.collect_frames(
            _encode(encoder), list(videos), videos.get, 24.0, [1 / 12, 1 / 8, 0.09], 8, timed=True
        )
        self.assertEqual(group.tolist(), [0] * 8 + [1] * 8)
        steps = [round(float(times[0, 1]) * 24) for times in encoder.seen]
        self.assertEqual(steps, [2, 2, 2, 3] * 2)

    def test_collect_videos(self):
        opened = []

        def open_video(path):
            opened.append(path)
            if path == "broken":
                raise OSError("cannot read")
            n = 20 if path == "short" else 80
            frames = _video(n, len(path), drift=1.0)

            def get(index):
                if path == "torn":
                    raise OSError("cannot decode")
                return frames[np.asarray(index)]

            return n, 30.0 if path == "fast" else 24.0, get

        paths = ["a", "bb", "broken", "short", "fast", "dddd", "eeeee", "torn"]
        encoder = _Timed()
        x, y, group, info = arrow.collect_videos(
            _encode(encoder), paths, open_video, SIZE, [0.1], 2, 5, True, "cpu", np.random.default_rng(0)
        )
        self.assertEqual(info["used"], 5)
        self.assertEqual(info["skipped"], len(opened) - 5)
        self.assertEqual(tuple(x.shape), (5 * 2 * 2, 2))
        self.assertEqual(group.tolist(), [g for g in range(5) for _ in range(4)])
        self.assertEqual(info["frame_rates"], [24.0, 30.0])
        self.assertEqual(info["pair_intervals_s"], [round(2 / 24, 4), 0.1])  # 2 frames at 24 fps, 3 at 30 fps
        for times in encoder.seen:
            self.assertIn(round(float(times[0, 1]), 4), {round(2 / 24, 4), round(3 / 30, 4)})
        again = arrow.collect_videos(
            _encode(_Change()), paths, open_video, SIZE, [0.1], 2, 5, False, "cpu", np.random.default_rng(0)
        )
        torch.testing.assert_close(again[0], x)  # the same seed reads the same clips
        with self.assertRaises(ValueError):
            arrow.collect_videos(
                _encode(_Change()), ["broken", "short", "torn"], open_video, SIZE, [0.1], 2, 4, False, "cpu",
                np.random.default_rng(0),
            )

    def test_video_clips_alternate_between_the_spacings(self):
        encoder = _Timed()

        def open_video(path):
            frames = _video(80, 1, drift=1.0)
            return 80, 24.0, lambda index: frames[np.asarray(index)]

        _, _, group, info = arrow.collect_videos(
            _encode(encoder), ["a", "b"], open_video, SIZE, [1 / 12, 1 / 8], 3, 2, True, "cpu",
            np.random.default_rng(0),
        )  # fmt: skip
        # the second file starts where the first left off in the list of spacings
        self.assertEqual([round(float(times[0, 1]) * 24) for times in encoder.seen], [2, 3, 2, 3, 2, 3])
        encoder = _Timed()
        arrow.collect_videos(
            _encode(encoder), ["a", "b", "c"], open_video, SIZE, [1 / 12, 1 / 8], 1, 3, True, "cpu",
            np.random.default_rng(0),
        )  # fmt: skip
        # one clip per file: the files take turns
        self.assertEqual([round(float(times[0, 1]) * 24) for times in encoder.seen], [2, 3, 2])
        self.assertEqual(info["pair_intervals_s"], [round(2 / 24, 4), 0.125])
        self.assertEqual(group.tolist(), [0] * 6 + [1] * 6)

    def test_a_file_too_short_for_the_widest_spacing_is_skipped(self):
        def open_video(path):
            n = 40 if path == "short" else 80  # 16 frames 3 apart span 46 frames
            frames = _video(n, 1, drift=1.0)
            return n, 24.0, lambda index: frames[np.asarray(index)]

        _, _, group, info = arrow.collect_videos(
            _encode(_Change()), ["short", "a", "short", "b"], open_video, SIZE, [1 / 12, 1 / 8], 2, 2, False, "cpu",
            np.random.default_rng(0),
        )  # fmt: skip
        self.assertEqual((info["used"], info["skipped"]), (2, 2))
        self.assertEqual(group.tolist(), [0] * 4 + [1] * 4)

    def test_a_video_clip_may_end_on_the_last_frame_and_no_later(self):
        asked = []

        def open_video(path):
            frames = _video(32, 1, drift=1.0)  # 16 frames 2 apart span 31 frames: starts 0 and 1 only

            def get(index):
                asked.append(list(index))
                return frames[np.asarray(index)]  # a frame past the end is an error, and the file would be skipped

            return 32, 24.0, get

        _, _, _, info = arrow.collect_videos(
            _encode(_Change()), [f"v{i}" for i in range(40)], open_video, SIZE, [1 / 12], 1, 40, False, "cpu",
            np.random.default_rng(0),
        )  # fmt: skip
        self.assertEqual((info["used"], info["skipped"]), (40, 0))
        self.assertEqual({frames[0] for frames in asked}, {0, 1})
        self.assertEqual({frames[-1] for frames in asked}, {30, 31})

    def test_a_mistake_in_the_code_is_not_a_skipped_file(self):
        def open_video(path):
            frames = _video(40, 1)
            return 40, 24.0, lambda index: frames[np.asarray(index)]

        def encode(clip, times):
            raise RuntimeError("the encoder failed")

        with self.assertRaisesRegex(RuntimeError, "the encoder failed"):
            arrow.collect_videos(
                encode, ["a"], open_video, SIZE, [1 / 12], 1, 1, False, "cpu", np.random.default_rng(0)
            )

    def test_thumbnails_tell_the_two_orders_apart(self):
        frames = torch.from_numpy(_video(16, 0, drift=2.0)).permute(0, 3, 1, 2).float()
        small = arrow.thumbnails(frames)
        self.assertEqual(tuple(small.shape), (16, 16))
        self.assertGreater(float((small - small.flip(0)).abs().max()), 10.0)


def _examples(n_videos, signal, noise=1.0, seed=0, dim=6):
    """Features whose first coordinate is +signal for forward and -signal for
    backward, plus noise: 2 clips per video, both ways."""
    rng = np.random.default_rng(seed)
    x, y, group = [], [], []
    for v in range(n_videos):
        for _ in range(2):
            for label in (1, 0):
                row = rng.normal(0, noise, size=dim)
                row[0] += signal if label else -signal
                x.append(row)
                y.append(label)
                group.append(v)
    return torch.tensor(np.array(x)), np.array(y), np.array(group)


class TestProbe(unittest.TestCase):
    def test_a_separable_direction_is_found(self):
        x, y, group = _examples(20, signal=3.0, noise=0.3)
        probe = arrow.fit_probe(x, y, group)
        self.assertEqual(probe["validation_accuracy"], 1.0)
        self.assertEqual((probe["examples"], probe["videos"]), (80, 20))
        self.assertIn(probe["strength"], arrow.STRENGTHS)
        self.assertEqual(int(probe["weight"].abs().argmax()), 0)
        test_x, test_y, _ = _examples(10, signal=3.0, noise=0.3, seed=9)
        np.testing.assert_array_equal(arrow.says_forward(probe, test_x), test_y == 1)

    def test_no_signal_gives_chance(self):
        x, y, group = _examples(40, signal=0.0)
        probe = arrow.fit_probe(x, y, group)
        self.assertLess(abs(probe["validation_accuracy"] - 0.5), 0.2)

    def test_features_are_standardised(self):
        x, y, group = _examples(20, signal=3.0, noise=0.3)
        scaled = x * torch.tensor([1e-3, 1e3, 1, 1, 1, 1]) + 50.0
        a, b = arrow.fit_probe(x, y, group), arrow.fit_probe(scaled, y, group)
        torch.testing.assert_close(a["weight"], b["weight"], rtol=1e-4, atol=1e-6)
        self.assertEqual(a["strength"], b["strength"])

    def test_the_penalty_is_chosen_on_held_out_videos(self):
        # the signal sits in one coordinate of 40 and there are few videos:
        # a weak penalty fits the noise of the training videos
        x, y, group = _examples(10, signal=0.6, noise=1.0, dim=40, seed=3)
        probe = arrow.fit_probe(x, y, group)
        held = np.isin(group, np.unique(group)[4::5])
        z = (x - probe["mean"]) / probe["std"]
        y_t = torch.tensor(y, dtype=torch.float64)
        losses = {}
        for strength in arrow.STRENGTHS:
            w, b = arrow._fit_logistic(z[~torch.from_numpy(held)], y_t[~torch.from_numpy(held)], strength)
            losses[strength] = arrow._loss(z[torch.from_numpy(held)], y_t[torch.from_numpy(held)], w, b)
        self.assertEqual(probe["strength"], min(losses, key=losses.get))
        self.assertAlmostEqual(probe["validation_loss"], min(losses.values()), places=9)

    def test_the_probe_is_refitted_on_every_video(self):
        x, y, group = _examples(10, signal=1.0)
        sizes = []
        fit = arrow._fit_logistic

        def recording(z, target, strength, **options):
            sizes.append((len(z), strength))
            return fit(z, target, strength, **options)

        with mock.patch.object(arrow, "_fit_logistic", recording):
            probe = arrow.fit_probe(x, y, group)
        # 8 of the 10 videos (4 examples each) for every penalty, then all 10
        self.assertEqual(sizes[:-1], [(32, strength) for strength in arrow.STRENGTHS])
        self.assertEqual(sizes[-1], (40, probe["strength"]))

    def test_too_few_videos_is_an_error(self):
        x, y, group = _examples(4, signal=1.0)
        with self.assertRaises(ValueError):
            arrow.fit_probe(x, y, group)

    def test_logistic_fit_is_the_penalised_minimum(self):
        x, y, _ = _examples(15, signal=1.0, seed=2)
        y_t = torch.tensor(y, dtype=torch.float64)
        w, b = arrow._fit_logistic(x, y_t, 0.1)

        def objective(weight, bias):
            return arrow._loss(x, y_t, weight, bias) + 0.05 * float(weight.pow(2).sum())

        best = objective(w, b)
        rng = torch.Generator().manual_seed(0)
        for _ in range(20):
            step = 0.01 * torch.randn(w.shape, generator=rng, dtype=torch.float64)
            self.assertGreaterEqual(objective(w + step, b) + 1e-9, best)


def _test_set(forward_scores, backward_scores, names=None):
    """A test set whose only feature is the score the probe reads."""
    forward = torch.tensor(forward_scores, dtype=torch.float32)[:, None]
    backward = torch.tensor(backward_scores, dtype=torch.float32)[:, None]
    names = names or [f"v{i}" for i in range(len(forward))]
    small = torch.rand(len(forward), 16, 16, generator=torch.Generator().manual_seed(len(forward)))
    return {
        "names": names,
        "forward": forward,
        "backward": backward,
        "thumbnails": small,
        "timing": {"inside_trained_range": True},
    }


PROBE = {
    "mean": torch.zeros(1, dtype=torch.float64),
    "std": torch.ones(1, dtype=torch.float64),
    "weight": torch.ones(1, dtype=torch.float64),
    "bias": torch.zeros(1, dtype=torch.float64),
}


class TestScores(unittest.TestCase):
    def test_accuracy_counts_both_ways_of_playing(self):
        test = _test_set([1, 1, 1, -1], [-1, 1, -1, 1])
        np.testing.assert_array_equal(arrow.per_video_accuracy(PROBE, test), [1.0, 0.5, 1.0, 0.0])
        result = arrow.score(PROBE, test, n_boot=200)
        self.assertEqual(result["accuracy"]["value"], 0.625)
        self.assertEqual(result["accuracy"]["videos"], 4)
        self.assertEqual(result["called_forward_when_forward"], 0.75)
        self.assertEqual(result["called_forward_when_backward"], 0.5)
        self.assertLess(result["accuracy"]["low"], 0.625)
        self.assertGreater(result["accuracy"]["high"], 0.625)

    def test_a_probe_that_cannot_tell_scores_a_half_exactly(self):
        test = _test_set([1, -1, 1, 1], [1, -1, 1, 1])  # the same answer played either way
        result = arrow.score(PROBE, test, n_boot=100)
        self.assertEqual(result["accuracy"], {"value": 0.5, "low": 0.5, "high": 0.5, "videos": 4})

    def test_contrast_of_two_codings_of_the_same_videos(self):
        coded_forward = _test_set([1, 1, 1, 1], [-1, -1, -1, 1])
        coded_backward = _test_set([-1, -1, -1, 1], [1, 1, 1, 1])
        d = arrow.contrast(PROBE, coded_forward, coded_backward, n_boot=300)
        self.assertTrue(d["paired"])
        self.assertAlmostEqual(d["value"], 0.875 - 0.125)
        # every video changes by 1 except the last (0): resampling videos, kept in pairs
        self.assertGreaterEqual(d["low"], 0.25)
        self.assertLessEqual(d["high"], 1.0)
        self.assertEqual(arrow.contrast(PROBE, coded_forward, coded_forward, n_boot=50)["high"], 0.0)
        self.assertEqual(d["stored_order"], {"same": 4, "reversed": 0, "unclear": 0})

    def test_the_same_number_of_other_videos_is_not_a_pair(self):
        # per video the two sets score the same: paired, the difference never moves
        first = _test_set([1, 1, -1, -1, 1, -1], [-1, -1, 1, 1, -1, 1])
        second = _test_set([1, 1, -1, -1, 1, -1], [-1, -1, 1, 1, -1, 1])
        d = arrow.contrast(PROBE, first, second, n_boot=200)
        self.assertEqual((d["paired"], d["value"], d["low"], d["high"]), (True, 0.0, 0.0, 0.0))
        second["names"] = [f"other{i}" for i in range(6)]
        d = arrow.contrast(PROBE, first, second, n_boot=200)
        self.assertFalse(d["paired"])
        self.assertIsNone(d["stored_order"])
        self.assertEqual(d["value"], 0.0)
        self.assertLess(d["low"], 0.0)  # drawn apart, it does
        self.assertGreater(d["high"], 0.0)

    def test_videos_that_are_another_one_backward(self):
        test = _test_set([1, 1, 1, 1], [-1, -1, -1, -1])
        self.assertEqual(arrow.mirrored_videos(test), 0)
        self.assertEqual(arrow.score(PROBE, test, n_boot=10)["videos_that_are_another_backward"], 0)
        test["thumbnails"][3] = test["thumbnails"][1].flip(0)  # the fourth is the second backward
        self.assertEqual(arrow.mirrored_videos(test), 2)
        test["thumbnails"][0] = test["thumbnails"][0][:1].expand(16, -1)  # a clip that never changes
        self.assertEqual(arrow.mirrored_videos(test), 2)
        test["thumbnails"][2] = test["thumbnails"][0]  # two such clips with the same picture
        self.assertEqual(arrow.mirrored_videos(test), 4)

    def test_a_copy_stored_in_the_other_order_is_seen(self):
        first = _test_set([1, 1, 1], [-1, -1, -1])
        second = _test_set([1, 1, 1], [-1, -1, -1])
        second["thumbnails"] = first["thumbnails"] + 0.01  # a coded copy: nearly the same pictures
        self.assertEqual(arrow.stored_order(first, second), {"same": 3, "reversed": 0, "unclear": 0})
        second["thumbnails"][1] = first["thumbnails"][1].flip(0) + 0.01
        second["thumbnails"][2] = first["thumbnails"][2][:1] + 0.01  # a clip that never changes
        first["thumbnails"][2] = first["thumbnails"][2][:1].expand(16, -1)
        self.assertEqual(arrow.stored_order(first, second), {"same": 1, "reversed": 1, "unclear": 1})
        second["names"] = ["a", "b", "c"]
        self.assertIsNone(arrow.stored_order(first, second))

    def test_a_copy_only_a_little_nearer_one_order_is_unclear(self):
        first = _test_set([1], [-1])
        first["thumbnails"] = torch.zeros(1, 16, 16)
        first["thumbnails"][0, 0, 0] = 1.0
        second = _test_set([1], [-1])
        second["thumbnails"] = torch.zeros(1, 16, 16)
        second["thumbnails"][0, 0, 0] = 0.1  # 0.90 away as stored, 1.005 away reversed: a ratio of 0.9
        self.assertEqual(arrow.stored_order(first, second), {"same": 0, "reversed": 0, "unclear": 1})
        second["thumbnails"][0, 0, 0] = 0.5  # 0.50 against 1.12
        self.assertEqual(arrow.stored_order(first, second), {"same": 1, "reversed": 0, "unclear": 0})

    def test_contrast_of_different_videos_is_unpaired(self):
        a = _test_set([1, 1], [-1, -1], names=["a", "b"])
        b = _test_set([1, -1, 1], [-1, -1, 1], names=["c", "d", "e"])
        d = arrow.contrast(PROBE, a, b, n_boot=100)
        self.assertFalse(d["paired"])
        self.assertAlmostEqual(d["value"], 1.0 - 2.0 / 3.0)  # b: videos score 1, 0.5 and 0.5

    def test_the_interval_is_reproducible(self):
        test = _test_set([1, 1, -1, -1, 1], [-1, 1, -1, 1, -1])
        self.assertEqual(arrow.score(PROBE, test, n_boot=100, seed=3), arrow.score(PROBE, test, n_boot=100, seed=3))


class TestCommandLine(unittest.TestCase):
    def _main(self, argv, encoder=None, open_video=None):
        encoder = encoder or _Change()

        def load_encoder(args, resolution, frames_per_clip=16):
            return encoder, {"patch_size": 16, "tubelet_size": 2}, "run_latest", torch.device("cpu")

        with mock.patch.object(run, "load_encoder", load_encoder):
            if open_video is None:
                return run.main(argv)
            args = run.build_parser().parse_args(argv)
            return run.run_arrow(args, open_video=open_video)

    def _world(self, root):
        """Training videos brighten (an event with a direction).  Test sets:
        `event` brightens too; `still` does not change; `coded_forward` and
        `coded_backward` do not change either but carry a trace that grows
        along, or against, the order filmed."""
        _write_davis(root / "DAVIS", [f"t{i}" for i in range(8)], drift=1.5)
        _write_set(root / "event", 6, drift=1.5, index={"frame_indices": list(range(16)), "num_source_frames": 16})
        _write_set(root / "still", 6)
        _write_set(root / "coded_forward", 6, trace=1.5)
        _write_set(root / "coded_backward", 6, trace=-1.5, seed=100)
        return [
            "arrow", "--run", str(root / "run"), "--out", str(root / "out"), "--size", str(SIZE),
            "--train-davis", str(root / "DAVIS"), "--tag", "davis",
            "--test", f"event={root / 'event'}@10", "--test", f"still={root / 'still'}@10",
            "--test", f"coded_forward={root / 'coded_forward'}@10",
            "--test", f"coded_backward={root / 'coded_backward'}@10",
            "--contrast", "coded_forward,coded_backward",
        ]  # fmt: skip

    def test_arrow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self._world(root)
            record = {"direction": "forward", "encoder_arguments": ["-crf", "23"]}
            (root / "coded_forward" / "copy.json").write_text(json.dumps(record))
            report = self._main(argv)
            self.assertEqual(report["tests"]["coded_forward"]["frames_copy"], record)
            self.assertIsNone(report["tests"]["event"]["frames_copy"])
            self.assertLess(report["tests"]["event"]["timing"]["largest_time_adjustment_s"], 1e-6)
            self.assertEqual(report["train"]["kind"], "frames")
            self.assertEqual(report["probe"]["videos"], 8)
            self.assertEqual(report["probe"]["validation_accuracy"], 1.0)
            tests = report["tests"]
            self.assertEqual(tests["event"]["accuracy"]["value"], 1.0)  # the probe reads the brightening
            self.assertEqual(tests["still"]["accuracy"]["value"], 0.5)  # nothing to read
            # a trace that runs with the order filmed passes for the event; against it, for its reverse
            self.assertEqual(tests["coded_forward"]["accuracy"]["value"], 1.0)
            self.assertEqual(tests["coded_backward"]["accuracy"]["value"], 0.0)
            d = report["contrasts"]["coded_forward - coded_backward"]
            self.assertEqual((d["value"], d["paired"]), (1.0, True))
            self.assertEqual(report["train"]["pair_intervals_s"], [round(2 / 24, 4), 0.125])
            self.assertEqual(report["settings"]["train_spacings_asked_s"], [1 / 12, 1 / 8])
            self.assertEqual(tests["event"]["videos_that_are_another_backward"], 0)
            # the two coded sets hold the same 6 clips; their traces run opposite ways
            self.assertEqual(report["stored_order"]["coded_forward / coded_backward"], d["stored_order"])
            self.assertEqual(sum(d["stored_order"].values()), 6)
            self.assertEqual(len(report["stored_order"]), 6)  # the four sets carry the same names
            self.assertEqual(tests["event"]["fps"], 10.0)
            self.assertAlmostEqual(tests["event"]["timing"]["pair_interval_s"], 0.1, places=6)
            written = json.loads((root / "out" / "g0_arrow_run_latest_davis.json").read_text())
            self.assertEqual(written["tests"], tests)
            self.assertFalse(written["settings"]["takes_frame_times"])
            with np.load(root / "out" / "g0_arrow_run_latest_davis_features.npz") as saved:
                self.assertEqual(saved["event_names"].tolist(), [f"{v:04d}_clip" for v in range(6)])
                self.assertEqual(saved["train_x"].shape[0], len(saved["train_y"]))
                self.assertEqual(saved["event_forward"].shape, (6, 2))

    def test_an_encoder_that_cannot_tell_scores_a_half(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self._main(self._world(root), encoder=_Level())
            for name in ("event", "still", "coded_forward", "coded_backward"):
                self.assertEqual(report["tests"][name]["accuracy"]["value"], 0.5)

    def test_a_timed_encoder_is_told_the_times_of_the_source_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder = _Timed()
            argv = self._world(root)
            report = self._main(argv, encoder=encoder)
            self.assertTrue(report["settings"]["takes_frame_times"])
            steps = {round(float(times[0, 1] - times[0, 0]), 4) for times in encoder.seen}
            # training clips 2 and 3 frames apart at 24 fps, then the 10 fps test sets
            self.assertEqual(steps, {round(2 / 24, 4), 0.125, 0.1})
            for times in encoder.seen:
                torch.testing.assert_close(times[0], times[1])

    def test_training_on_video_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self._world(root)
            paths = [f"/videos/{i}.mp4" for i in range(12)]
            (root / "list.csv").write_text("".join(f"{p} 0\n" for p in paths))
            (root / "seen.csv").write_text("".join(f"{p} 0\n" for p in paths[:4]))
            opened = []

            def open_video(path):
                opened.append(path)
                frames = _video(60, int(Path(path).stem), drift=1.5)
                return 60, 24.0, lambda index: frames[np.asarray(index)]

            start = argv.index("--train-davis")
            argv = argv[:start] + argv[start + 2 :]
            argv[argv.index("--tag") + 1] = "sav"
            argv += ["--train-videos", str(root / "list.csv"), "--exclude", str(root / "seen.csv"), "--n-videos", "6"]
            report = self._main(argv, open_video=open_video)
            self.assertEqual(report["train"]["kind"], "video files")
            train = report["train"]
            self.assertEqual((train["listed"], train["excluded"], train["used"]), (12, 4, 6))
            self.assertFalse(set(opened) & set(paths[:4]))  # the excluded files are never opened
            self.assertEqual(report["probe"]["examples"], 6 * 2 * 2)
            self.assertEqual(train["pair_intervals_s"], [round(2 / 24, 4), 0.125])
            self.assertEqual(report["tests"]["event"]["accuracy"]["value"], 1.0)
            self.assertTrue((root / "out" / "g0_arrow_run_latest_sav.json").exists())

    def test_bad_arguments(self):
        base = ["arrow", "--run", "r", "--out", "o", "--tag", "t"]
        for extra in (
            ["--test", "a=/x@10"],  # no training source
            ["--train-davis", "d", "--train-videos", "v", "--test", "a=/x@10"],  # two
            ["--train-davis", "d", "--test", "a=/x"],  # no frame rate
            ["--train-davis", "d", "--test", "a=/x@fast"],
            ["--train-davis", "d", "--test", "=/x@10"],
            ["--train-davis", "d", "--test", "a=/x@10", "--test", "a=/y@10"],  # one name twice
            ["--train-davis", "d", "--test", "a=/x@10", "--contrast", "a,b"],  # b is not a test set
            ["--train-davis", "d", "--test", "a=/x@10", "--contrast", "a"],
        ):
            with self.assertRaises(SystemExit, msg=str(extra)):
                self._main(base + extra)

    def test_test_set_specs(self):
        parsed = run.parse_test_sets(["a=/data/x@y/z@10", "b=rel@2.5"])
        self.assertEqual(parsed, [("a", "/data/x@y/z", 10.0), ("b", "rel", 2.5)])


if __name__ == "__main__":
    unittest.main()
