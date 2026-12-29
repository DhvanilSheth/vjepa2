# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""Gates for the interval sampler (app/vjepa_3/intervals.py, experiment G1).

No video is decoded: the sampler works on frame numbers, and `read_clip` is
exercised with a stand-in reader.  NOT covered: decord, and a real file.
"""

import math
import unittest

import numpy as np
import torch

from app.vjepa_3 import data, intervals

SETTINGS = {
    "mode": "varied",
    "p_reference": 0.25,
    "p_static_pair": 0.25,
    "max_pair_s": 0.25,
    "max_spacing_s": 0.5,
    "reference_fps": 4,
}


def _v21_indices(n_video, fpc, fstp, end):
    """Literal transcription of src/datasets/video_dataset.py:loadvideo_decord
    for num_clips = 1, with the random window end passed in."""
    clip_len = int(fpc * fstp)
    partition_len = n_video
    if partition_len > clip_len:
        end_indx = end
        start_indx = end_indx - clip_len
        indices = np.linspace(start_indx, end_indx, num=fpc)
        indices = np.clip(indices, start_indx, end_indx - 1).astype(np.int64)
    else:
        indices = np.linspace(0, partition_len, num=partition_len // fstp)
        indices = np.concatenate((indices, np.ones(fpc - partition_len // fstp) * partition_len))
        indices = np.clip(indices, 0, partition_len - 1).astype(np.int64)
    return indices


class _Reader:
    """Frames are 2 x 2 images holding their own number."""

    def __init__(self, length, fps=24.0):
        self.length, self.fps, self.asked = length, fps, []

    def __len__(self):
        return self.length

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        self.asked.append(list(indices))
        frames = np.stack([np.full((2, 2, 3), i % 251, dtype=np.uint8) for i in indices])

        class _Batch:
            def asnumpy(_self):
                return frames

        return _Batch()


class TestSettings(unittest.TestCase):
    def test_none_is_none(self):
        self.assertIsNone(intervals.resolve_interval_settings({"fps": 4}))
        self.assertIsNone(intervals.resolve_interval_settings({"interval_sampling": "none"}))
        self.assertIsNone(intervals.resolve_interval_settings({"interval_sampling": None}))

    def test_values_and_checks(self):
        settings = intervals.resolve_interval_settings({"interval_sampling": "varied", "fps": 4})
        # canonical_s: no canonical frames unless the run asks (test_vjepa3_canonical.py)
        off = dict(canonical_s=None, canonical_anchor="first", p_clock=0.0, clock_max=2.0, p_reverse=0.0)
        self.assertEqual(settings, dict(SETTINGS, **off))
        signed = intervals.resolve_interval_settings(
            {"interval_sampling": "varied", "fps": 4, "interval_p_reverse": 0.5}
        )
        self.assertEqual(signed["p_reverse"], 0.5)
        unset = intervals.resolve_interval_settings(
            {"interval_sampling": "varied", "fps": 4, "interval_p_reverse": None}
        )
        self.assertEqual(unset["p_reverse"], 0.0)
        for bad in (
            {"interval_sampling": "random", "fps": 4},
            {"interval_sampling": "varied"},
            {"interval_sampling": "varied", "fps": 4, "interval_p_reference": 0.8, "interval_p_static_pair": 0.3},
            {"interval_sampling": "varied", "fps": 4, "interval_p_static_pair": -0.1},
            {"interval_sampling": "varied", "fps": 4, "interval_max_pair_s": 0.6},
            {"interval_sampling": "varied", "fps": 4, "interval_max_pair_s": 0.0},
            {"interval_sampling": "varied", "fps": 4, "interval_p_clock": 1.5},
            {"interval_sampling": "varied", "fps": 4, "interval_p_clock": 0.5, "interval_clock_max": 0.5},
            {"interval_sampling": "reference", "fps": 4, "interval_p_clock": 0.5},
            {"interval_sampling": "varied", "fps": 4, "interval_clock_max": 0},
            {"interval_sampling": "varied", "fps": 4, "interval_p_reverse": 1.5},
            {"interval_sampling": "varied", "fps": 4, "interval_p_reverse": -0.1},
            {"interval_sampling": "reference", "fps": 4, "interval_p_reverse": 0.5},
            {"interval_sampling": "varied", "fps": 4, "interval_p_reverse": 0.5, "interval_p_clock": 0.5},
            # an option of the interval sampler without the sampler is refused, not ignored
            {"interval_sampling": "none", "fps": 4, "interval_p_reverse": 0.5},
            {"fps": 4, "interval_p_reverse": 0.5},
            {"interval_sampling": "none", "fps": 4, "interval_p_clock": 0.5},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                intervals.resolve_interval_settings(bad)


class TestReferenceChoice(unittest.TestCase):
    def test_equals_v_jepa_2_1(self):
        for n_video, end in ((400, 96), (400, 250), (400, 399), (97, 96)):
            self.assertTrue(
                np.array_equal(
                    intervals.reference_indices(n_video, 16, 6, end=end), _v21_indices(n_video, 16, 6, end)
                ),
                (n_video, end),
            )
        for n_video in (96, 50, 13):  # shorter than the window: 2.1 pads with the last frame
            self.assertTrue(
                np.array_equal(intervals.reference_indices(n_video, 16, 6), _v21_indices(n_video, 16, 6, None)),
                n_video,
            )

    def test_what_2_1_s_spacing_really_is(self):
        """16 points over 96 frames: steps of 6 and 7, 6.4 on average."""
        indices = intervals.reference_indices(400, 16, 6, end=200)
        steps = np.diff(indices)
        self.assertEqual(sorted(set(steps.tolist())), [6, 7])
        self.assertAlmostEqual(float(steps.mean()), 96 / 15, delta=0.1)
        self.assertEqual(int(indices[0]), 104)
        self.assertLess(int(indices[-1]), 200)

    def test_the_window_is_drawn_inside_the_video(self):
        rng = np.random.default_rng(0)
        starts = set()
        for _ in range(200):
            indices = intervals.reference_indices(150, 16, 6, rng=rng)
            self.assertGreaterEqual(int(indices.min()), 0)
            self.assertLess(int(indices.max()), 150)
            starts.add(int(indices[0]))
        self.assertGreater(len(starts), 20)


class TestStrides(unittest.TestCase):
    def test_strided_indices(self):
        self.assertEqual(
            intervals.strided_indices(10, 4, 2, 3, 5).tolist(), [10, 13, 15, 18, 20, 23, 25, 28]
        )
        self.assertEqual(intervals.strided_indices(0, 3, 2, 0, 4).tolist(), [0, 0, 4, 4, 8, 8])
        self.assertEqual(intervals.strided_indices(7, 3, 1, 9, 2).tolist(), [7, 9, 11])

    def test_log_uniform_int(self):
        rng = np.random.default_rng(0)
        draws = np.array([intervals.log_uniform_int(1, 12, rng) for _ in range(20000)])
        self.assertEqual((int(draws.min()), int(draws.max())), (1, 12))
        self.assertEqual(sorted(set(draws.tolist())), list(range(1, 13)))
        # uniform in the logarithm: 1 is drawn far more often than 12
        share = lambda k: float((draws == k).mean())  # noqa: E731
        self.assertAlmostEqual(share(1), math.log(2) / math.log(13), delta=0.02)
        self.assertAlmostEqual(share(12), math.log(13 / 12) / math.log(13), delta=0.01)
        self.assertEqual(intervals.log_uniform_int(5, 5, rng), 5)
        self.assertEqual(intervals.log_uniform_int(5, 3, rng), 5)


class TestSampleClip(unittest.TestCase):
    def _draw(self, n=4000, n_video=400, fps=24.0, settings=SETTINGS, seed=0):
        rng = np.random.default_rng(seed)
        return [intervals.sample_clip(n_video, fps, 16, 2, settings, rng) for _ in range(n)]

    def test_reference_mode_is_always_2_1_s_choice(self):
        for indices, times, kind in self._draw(50, settings=dict(SETTINGS, mode="reference")):
            self.assertEqual(kind, "reference")
            self.assertEqual(sorted(set(np.diff(indices).tolist())), [6, 7])
            self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0))
            self.assertEqual(times.dtype, np.float32)

    def test_the_three_kinds_and_their_shares(self):
        clips = self._draw()
        kinds = [kind for _, _, kind in clips]
        # no clip is shown backward unless data.interval_p_reverse asks (test_vjepa3_canonical.py)
        self.assertEqual(sorted(set(kinds)), sorted(set(intervals.KINDS) - {"reversed"}))
        self.assertAlmostEqual(kinds.count("reference") / len(kinds), 0.25, delta=0.03)
        self.assertAlmostEqual(kinds.count("static") / len(kinds), 0.25, delta=0.03)
        seen_pairs, seen_tokens = set(), set()
        for indices, times, kind in clips:
            self.assertEqual(len(indices), 16)
            self.assertGreaterEqual(int(indices.min()), 0)
            self.assertLess(int(indices.max()), 400)
            self.assertTrue((np.diff(indices) >= 0).all())  # time never runs backwards
            self.assertEqual(float(times[0]), 0.0)
            self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0))
            if kind == "reference":
                continue
            pair = indices[1::2] - indices[0::2]
            token = np.diff(indices[0::2])
            self.assertEqual(len(set(pair.tolist())), 1)
            self.assertEqual(len(set(token.tolist())), 1)
            pair, token = int(pair[0]), int(token[0])
            if kind == "static":
                self.assertEqual(pair, 0)
                self.assertTrue(1 <= token <= 12)
            else:
                self.assertTrue(1 <= pair <= 6)  # 0.25 s at 24 fps
                self.assertTrue(pair <= token <= 12)  # 0.5 s at 24 fps
                seen_pairs.add(pair)
            seen_tokens.add(token)
        self.assertEqual(seen_pairs, set(range(1, 7)))
        self.assertEqual(seen_tokens, set(range(1, 13)))

    def test_intervals_are_decoupled(self):
        """The reason for the design: clips exist whose token spacing is not
        twice the interval inside a token, static tokens with real time
        between them among them."""
        ratios = set()
        for indices, _, kind in self._draw(2000):
            if kind == "free":
                ratios.add((int(indices[1] - indices[0]), int(indices[2] - indices[0])))
        self.assertGreater(len(ratios), 30)
        self.assertTrue(any(token != 2 * pair for pair, token in ratios))
        self.assertTrue(any(token == pair for pair, token in ratios))

    def test_seconds_follow_the_frame_rate(self):
        for indices, times, kind in self._draw(600, n_video=900, fps=60.0):
            self.assertTrue(np.allclose(times, (indices - indices[0]) / 60.0))
            if kind == "free":
                self.assertLessEqual(float(times[1] - times[0]), 0.25 + 1e-6)
                self.assertLessEqual(float(times[2] - times[0]), 0.5 + 1e-6)

    def test_a_short_video_is_never_overrun(self):
        for n_video in (8, 9, 20, 40):
            for indices, _, kind in self._draw(300, n_video=n_video):
                self.assertGreaterEqual(int(indices.min()), 0)
                self.assertLess(int(indices.max()), n_video)
        # eight frames cannot hold eight tokens of two different frames each:
        # nothing but static pairs and 2.1's padded choice remain
        self.assertNotIn("free", {kind for _, _, kind in self._draw(300, n_video=8)})

    def test_same_seed_same_clips(self):
        a, b = self._draw(50, seed=3), self._draw(50, seed=3)
        self.assertTrue(all(np.array_equal(x[0], y[0]) for x, y in zip(a, b)))
        c = self._draw(50, seed=4)
        self.assertFalse(all(np.array_equal(x[0], y[0]) for x, y in zip(a, c)))


class TestReadClip(unittest.TestCase):
    def test_frames_match_the_drawn_numbers_and_repeats_are_decoded_once(self):
        static_only = dict(SETTINGS, p_reference=0.0, p_static_pair=1.0)
        reader = _Reader(300)
        frames, times, kind = intervals.read_clip(reader, 16, 2, static_only, np.random.default_rng(1))
        self.assertEqual(kind, "static")
        item = intervals.timing_item(times, kind)
        self.assertTrue(np.array_equal(item[0], times))
        # the flag has one entry per frame, because the frozen 2.1 collator
        # takes the clip length from the last entry of this item
        self.assertEqual(item[1].tolist(), [0] * 16)
        self.assertEqual(intervals.timing_item(times, "reference")[1].tolist(), [1] * 16)
        self.assertEqual(frames.shape, (16, 2, 2, 3))
        self.assertEqual(len(reader.asked), 1)
        asked = reader.asked[0]
        self.assertEqual(len(asked), 8)  # 16 frames, 8 distinct
        self.assertEqual(asked, sorted(set(asked)))
        numbers = frames[:, 0, 0, 0].astype(int)
        self.assertTrue(np.array_equal(numbers[0::2], numbers[1::2]))
        self.assertTrue(np.array_equal(numbers[0::2], np.array(asked) % 251))
        self.assertTrue(np.allclose(times[0::2], (np.array(asked) - asked[0]) / 24.0))
        self.assertTrue(np.array_equal(times[0::2], times[1::2]))

    def test_summary(self):
        times = torch.tensor(
            [[0.0, 0.0, 0.5, 0.5, 1.0, 1.0], [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]]
        )
        pair, spacing, static = intervals.timing_summary(times, 2)
        self.assertAlmostEqual(pair, 0.125)
        self.assertAlmostEqual(spacing, 0.5)
        self.assertAlmostEqual(static, 0.5)


class _Videos(torch.utils.data.Dataset):
    """Stands in for TimedVideoDataset where no decoder is installed: takes
    the same arguments and serves random clips with drawn times."""

    def __init__(self, data_paths=None, datasets_weights=None, dataset_fpcs=None, fps=None,
                 frame_step=None, transform=None, interval_settings=None, tubelet_size=2):  # fmt: skip
        self.kwargs = dict(data_paths=data_paths, fps=fps, frame_step=frame_step, transform=transform)
        self.settings, self.tubelet_size, self.fpc = interval_settings, tubelet_size, dataset_fpcs[0]
        self.sample_weights = None if datasets_weights is None else [datasets_weights[0] / 12] * 12

    def __len__(self):
        return 12

    def __getitem__(self, index):
        _, times, kind = intervals.sample_clip(
            400, 24.0, self.fpc, self.tubelet_size, self.settings, np.random.default_rng(index)
        )
        return [torch.zeros(3, self.fpc, 32, 32)], 0, intervals.timing_item(times, kind)


class TestLoaderConstruction(unittest.TestCase):
    """`init_timed_data` with the arguments train.py passes for a real arm.
    The training-loop tests replace this function, so nothing else calls it."""

    def setUp(self):
        self._real = data.TimedVideoDataset
        data.TimedVideoDataset = _Videos
        self.addCleanup(setattr, data, "TimedVideoDataset", self._real)

    def _arm(self, name):
        import yaml
        from pathlib import Path

        path = Path(__file__).resolve().parents[2] / "configs" / "train_3" / "ladder" / f"{name}.yaml"
        return yaml.safe_load(path.read_text())["data"]

    def _build(self, cfg, **overrides):
        kwargs = dict(
            root_path=cfg["datasets"],
            batch_size=4,
            dataset_fpcs=cfg["dataset_fpcs"],
            interval_settings=intervals.resolve_interval_settings(cfg),
            tubelet_size=cfg["tubelet_size"],
            transform=None,
            rank=0,
            world_size=1,
            datasets_weights=cfg.get("datasets_weights"),
            collator=None,
            num_workers=0,
            pin_mem=False,
            persistent_workers=cfg.get("persistent_workers", False),
        )
        kwargs.update(overrides)
        return data.init_timed_data(**kwargs)

    def test_the_shipped_arms_build_a_loader(self):
        from src.datasets.utils.weighted_sampler import DistributedWeightedSampler

        for name in ("w8-warm-varied", "w9-warm-varied-timed"):
            cfg = self._arm(name)
            # every shipped config sets dataset weights; the 2.1 loader then
            # samples with the weighted sampler, and so must this one
            self.assertEqual(cfg["datasets_weights"], [1.0], name)
            loader, sampler = self._build(cfg)
            self.assertIsInstance(sampler, DistributedWeightedSampler, name)
            self.assertEqual(loader.dataset.kwargs["fps"], cfg["fps"])
            self.assertIsNone(loader.dataset.kwargs["frame_step"])
            clips, labels, timing = next(iter(loader))
            self.assertEqual(tuple(clips[0].shape), (4, 3, 16, 32, 32))
            self.assertEqual(tuple(timing[0].shape), (4, 16))  # frame times
            self.assertEqual(tuple(timing[1].shape), (4, 16))  # native flag, per frame
            self.assertTrue(loader.drop_last)

    def test_without_weights_the_plain_sampler_is_used(self):
        loader, sampler = self._build(self._arm("w8-warm-varied"), datasets_weights=None)
        self.assertIs(type(sampler), torch.utils.data.distributed.DistributedSampler)
        self.assertIsNone(loader.dataset.sample_weights)


class TestDataset(unittest.TestCase):
    @unittest.skipIf(data.VideoDataset is not None, "decord is installed")
    def test_without_a_decoder_the_module_imports_and_says_why_it_cannot_load(self):
        with self.assertRaisesRegex(ImportError, "decord"):
            data.TimedVideoDataset(data_paths=[], interval_settings=SETTINGS)


if __name__ == "__main__":
    unittest.main()
