# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A video loader that returns the time of every frame (V-JEPA 3, G1).

`src/datasets/video_dataset.py` is frozen, so this subclasses its dataset and
replaces one method: which frames are read.  A sample keeps V-JEPA 2.1's shape
`(clips, label, third)`; where 2.1 put the frame numbers, `third` now holds
the frames' times in seconds and a flag saying whether the clip is 2.1's own
choice of frames (`intervals.timing_item`).  The frame choice itself is in
app/vjepa_3/intervals.py.

With canonical targets (`interval_settings["canonical_s"]`, G1b) a sample's
first item is two tensors in place of one: the clip, and one canonical frame
per token.  Both went through the transform as ONE buffer, so they share its
random crop and flip and a token of one lies on the same token of the other.

train.py uses this loader only when `data.interval_sampling` is not "none";
otherwise it calls V-JEPA 2.1's `init_data` exactly as before.
"""

import os
import warnings

import numpy as np
import torch

from app.vjepa_3.intervals import read_clip, timing_item

try:  # the frozen module imports decord at import time
    from decord import VideoReader, cpu

    from src.datasets.video_dataset import VideoDataset
except ImportError:  # no decoder on this machine: the class below cannot be built
    VideoReader = cpu = None
    VideoDataset = None


class TimedVideoDataset(VideoDataset if VideoDataset is not None else torch.utils.data.Dataset):
    """V-JEPA 2.1's VideoDataset with interval sampling and frame times."""

    def __init__(self, *args, interval_settings=None, tubelet_size=2, **kwargs):
        if VideoDataset is None:
            raise ImportError('Unable to import "decord", which is required to read videos.')
        super().__init__(*args, **kwargs)
        if interval_settings is None:
            raise ValueError("TimedVideoDataset needs interval settings; use init_data otherwise")
        if self.num_clips != 1:
            raise ValueError("interval sampling draws one clip per video (num_clips = 1)")
        self.interval_settings = interval_settings
        self.tubelet_size = tubelet_size
        self._rng = None

    def _generator(self):
        """A numpy generator per worker process, seeded from the seed PyTorch
        gives that worker.  numpy's global state is copied unchanged into
        every worker, so drawing from it would give all of them one stream."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else torch.initial_seed()
            self._rng = np.random.default_rng(seed % (2**63))
        return self._rng

    def loadvideo_decord(self, sample, fpc):
        if not os.path.exists(sample):
            warnings.warn(f"video path not found fname={sample!r}")
            return [], None
        if os.path.getsize(sample) > self.filter_long_videos:
            warnings.warn(f"skipping long video {sample!r}")
            return [], None
        try:
            reader = VideoReader(sample, num_threads=-1, ctx=cpu(0))
            frames, times, kind = read_clip(
                reader, fpc, self.tubelet_size, self.interval_settings, self._generator()
            )
        except Exception as error:  # an unreadable file is skipped, as in 2.1
            warnings.warn(f"skipping {sample!r}: {error}")
            return [], None
        return frames, timing_item(times, kind)

    def get_item_video(self, index):
        """V-JEPA 2.1's, unless canonical frames travel with the clip: 2.1
        keeps the first `fpc` frames of what was decoded and drops the rest."""
        if self.interval_settings.get("canonical_s") is None:
            return super().get_item_video(index)
        dataset_idx, _ = self.per_dataset_indices[index]
        fpc = self.dataset_fpcs[dataset_idx]
        buffer, timing = self.loadvideo_decord(self.samples[index], fpc)  # [fpc + extra, H, W, 3]
        if len(buffer) == 0:
            return
        if self.shared_transform is not None:
            buffer = self.shared_transform(buffer)
        return split_canonical(buffer, fpc, self.transform), self.labels[index], timing


def split_canonical(buffer, fpc, transform):
    """[clip, canonical frames] from one decoded buffer [fpc + extra, H, W, 3].

    The transform is applied ONCE to the whole buffer, so one crop and one
    flip serve both; it returns [C, T, H, W].  Without a transform the split
    is along the first axis, as 2.1 splits clips."""
    if transform is None:
        return [buffer[:fpc], buffer[fpc:]]
    buffer = transform(buffer)
    return [buffer[:, :fpc], buffer[:, fpc:]]


def build_loader(dataset, batch_size, collator, rank, world_size, num_workers, pin_mem, persistent_workers):
    """(data loader, sampler) around `dataset`, exactly as `make_videodataset`
    builds them: the weighted sampler when the dataset carries per-sample
    weights (every shipped config sets `datasets_weights`, so that is the
    usual case and the one the control arms run with), else the plain
    distributed sampler."""
    if getattr(dataset, "sample_weights", None) is not None:
        from src.datasets.utils.weighted_sampler import DistributedWeightedSampler

        sampler = DistributedWeightedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
    loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,
        sampler=sampler,
        batch_size=batch_size,
        drop_last=True,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0) and persistent_workers,
    )
    return loader, sampler


def init_timed_data(
    batch_size,
    root_path,
    dataset_fpcs,
    interval_settings,
    tubelet_size,
    transform=None,
    collator=None,
    rank=0,
    world_size=1,
    datasets_weights=None,
    num_workers=8,
    pin_mem=True,
    persistent_workers=False,
):
    """(data loader, sampler) for interval sampling: V-JEPA 2.1's videos,
    weights, transform, collator and sampler; only the choice of frames, and
    what travels with them, differ."""
    dataset = TimedVideoDataset(
        data_paths=root_path,
        datasets_weights=datasets_weights,
        dataset_fpcs=dataset_fpcs,
        fps=interval_settings["reference_fps"],
        frame_step=None,
        transform=transform,
        interval_settings=interval_settings,
        tubelet_size=tubelet_size,
    )
    return build_loader(
        dataset, batch_size, collator, rank, world_size, num_workers, pin_mem, persistent_workers
    )
