# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""scripts/check_timed_loader.py, and through it the whole canonical loader
path on pretend videos: the real sampler, the real transform, the real item
path and a real DataLoader.  Only the video decoder is replaced, by one whose
frames are random pictures seeded by their frame number, so that two frames
are equal only if they are the same frame under the same crop and flip.
"""

import contextlib
import io
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_timed_loader as check  # noqa: E402

from app.vjepa_3 import data, intervals  # noqa: E402

LADDER = REPO_ROOT / "configs" / "train_3" / "ladder"


class _Reader:
    def __init__(self, path, num_threads=-1, ctx=None):
        self.seed = int(Path(path).stem[1:])

    def __len__(self):
        return 400

    def get_avg_fps(self):
        return 24.0

    def get_batch(self, indices):
        frames = np.stack(
            [
                np.random.default_rng(1000 * self.seed + i).integers(0, 255, (80, 100, 3), dtype=np.uint8)
                for i in indices
            ]
        )

        class _Batch:
            def asnumpy(_self):
                return frames

        return _Batch()


class _Videos(data.TimedVideoDataset):
    """TimedVideoDataset over files that exist but hold no video; built
    without the frozen constructor, which needs the decoder."""

    files = []

    def __init__(self, data_paths=None, datasets_weights=None, dataset_fpcs=None, fps=None,
                 frame_step=None, transform=None, interval_settings=None, tubelet_size=2):  # fmt: skip
        self.samples, self.labels = [str(f) for f in self.files], [0] * len(self.files)
        self.per_dataset_indices = [(0, i) for i in range(len(self.files))]
        self.dataset_fpcs, self.shared_transform, self.transform = dataset_fpcs, None, transform
        self.filter_long_videos, self.num_clips, self.sample_weights = 10**9, 1, None
        self.interval_settings, self.tubelet_size, self._rng = interval_settings, tubelet_size, None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.get_item_video(index)


class TestCheckTimedLoader(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        _Videos.files = []
        for i in range(16):
            path = self.tmp / f"v{i}.mp4"
            path.write_bytes(b"not a video")
            _Videos.files.append(path)
        real = data.TimedVideoDataset, data.VideoReader, data.cpu
        data.TimedVideoDataset, data.VideoReader, data.cpu = _Videos, _Reader, lambda index: None
        self.addCleanup(setattr, data, "TimedVideoDataset", real[0])
        self.addCleanup(setattr, data, "VideoReader", real[1])
        self.addCleanup(setattr, data, "cpu", real[2])
        torch.manual_seed(0)

    def _more_videos(self, n):
        for i in range(len(_Videos.files), n):
            path = self.tmp / f"v{i}.mp4"
            path.write_bytes(b"not a video")
            _Videos.files.append(path)

    def _run(self, arm, batches=2, **loss):
        cfg = yaml.safe_load((LADDER / f"{arm}.yaml").read_text())
        cfg["data"]["crop_size"] = 64
        cfg["loss"].update(loss)
        path = self.tmp / f"{arm}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            code = check.main([str(path), "--batches", str(batches), "--workers", "0"])
        return code, out.getvalue()

    def test_the_canonical_arms_load_and_their_frames_line_up(self):
        for arm in ("w11-warm-canonical-timed", "w12-warm-canonical", "w13-warm-canonical-fixed"):
            with self.subTest(arm=arm):
                code, text = self._run(arm)
                self.assertEqual(code, 0, text)
                self.assertIn("(8, 3, 16, 64, 64)  (8, 3, 8, 64, 64)", text)
                self.assertIn("LOADER OK", text)
                summary = next(line for line in text.splitlines() if line.startswith("tokens whose"))
                compared, equal, static = (int(part.split()[-1]) for part in summary.split(";"))
                self.assertGreater(compared, 0)
                self.assertEqual(equal, compared)
                self.assertEqual(static, 0)
        # 2.1's frames are 6 or 7 apart: 5 of every clip's 8 tokens are at 0.25 s
        self.assertIn("40 of 40", text)

    def test_the_pair_that_ends_at_the_token_is_compared_with_its_first_frame(self):
        code, text = self._run("w17-warm-canonical-past", batches=4)
        self.assertEqual(code, 0, text)
        self.assertIn("the token's own first frame", text)
        summary = next(line for line in text.splitlines() if line.startswith("tokens whose"))
        compared, equal, _ = (int(part.split()[-1]) for part in summary.split(";"))
        self.assertGreater(compared, 0)
        self.assertEqual(equal, compared)
        real = intervals.canonical_indices  # frames that lie ahead, as for w14
        self.addCleanup(setattr, intervals, "canonical_indices", real)
        intervals.canonical_indices = lambda indices, fps, tubelet, settings, step=None: indices[::tubelet] + step
        code, text = self._run("w17-warm-canonical-past", batches=4)
        self.assertEqual(code, 1, text)

    def test_frames_that_do_not_line_up_are_reported(self):
        real = data.split_canonical

        def misaligned(buffer, fpc, transform):
            clip, extra = real(buffer, fpc, transform)
            return [clip, extra.roll(1, dims=1)]  # each canonical frame on the next token

        data.split_canonical = misaligned
        self.addCleanup(setattr, data, "split_canonical", real)
        code, text = self._run("w13-warm-canonical-fixed")
        self.assertEqual(code, 1)
        self.assertIn("FAIL  canonical frames do not line up", text)

    def test_a_separate_crop_is_reported(self):
        def separate(buffer, fpc, transform):
            return [transform(buffer[:fpc]), transform(buffer[fpc:])]

        real = data.split_canonical
        data.split_canonical = separate
        self.addCleanup(setattr, data, "split_canonical", real)
        code, text = self._run("w13-warm-canonical-fixed")
        self.assertEqual(code, 1)
        self.assertIn("FAIL", text)

    def test_clips_shown_backward_are_checked_too(self):
        self._more_videos(96)
        code, text = self._run("w16-warm-canonical-signed", batches=12)
        self.assertEqual(code, 0, text)
        self.assertIn("LOADER OK", text)
        summary = next(line for line in text.splitlines() if line.startswith("tokens of clips shown backward"))
        compared, equal = (int(part.split()[-1]) for part in summary.split(";"))
        self.assertGreater(compared, 0)
        self.assertEqual(equal, compared)
        # an arm without the option prints no such line and needs no such token
        self.assertNotIn("shown backward", self._run("w14-warm-canonical-instant")[1])

    def test_a_wrong_canonical_frame_of_a_backward_clip_is_reported(self):
        """Three ways to get it wrong that leave every forward clip right."""
        self._more_videos(96)
        real = intervals.canonical_indices

        def backward(indices):
            return indices[0] > indices[-1]

        def before(indices, fps, tubelet_size, settings, step=None):  # before the first frame, not after
            right = real(indices, fps, tubelet_size, settings, step)
            return np.maximum(2 * indices[::tubelet_size] - right, 0) if backward(indices) else right

        def as_filmed(indices, fps, tubelet_size, settings, step=None):  # in the order of the video, not the clip
            right = real(indices, fps, tubelet_size, settings, step)
            return right[::-1].copy() if backward(indices) else right

        def earliest(indices, fps, tubelet_size, settings, step=None):  # after the token's earlier frame
            right = real(indices, fps, tubelet_size, settings, step)
            return right - (indices[::tubelet_size] - indices[1::tubelet_size]) if backward(indices) else right

        for wrong in (before, as_filmed, earliest):
            with self.subTest(wrong=wrong.__name__):
                intervals.canonical_indices = wrong
                try:
                    code, text = self._run("w16-warm-canonical-signed", batches=12)
                finally:
                    intervals.canonical_indices = real
                self.assertEqual(code, 1, text)
                self.assertIn("clips shown backward do not line up", text)

    def test_a_config_without_interval_sampling_is_turned_away(self):
        code, text = self._run("w0-warm-control")
        self.assertEqual(code, 1)
        self.assertIn("V-JEPA 2.1's loader", text)


if __name__ == "__main__":
    unittest.main()
