# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The frames of one training example of stage D
(V3_STRING/TEACHER_FREE_DESIGN.md), from real video.

An example is four frames of one video around an anchor frame s:

  s - k   the earlier frame of the drawn view, (s - k, s);
  s - r   the earlier frame of the reference view, (s - r, s);
  s       the anchor: both views END on it, as section 5 of the design has
          it for an encoder whose token describes its own frame;
  s + h   the single frame a horizon later.

Times are drawn in SECONDS and turned into whole frames of the video at
hand, and what the encoder and the predictor are told is the time those
frames are really apart (frames / frame rate), never the time drawn.  So a
video at 12 frames a second and one at 24 are told different things for the
same count of frames.  Frame times are frame index / frame rate, exact for
files of a constant frame rate.

`pick` is plain arithmetic and is tested without a decoder; `VideoMoments`
reads the frames with decord (the reader the rest of the repository uses) and
cuts all four with one crop; `rendered` gives the same from the rendered
world of stage A, for tests and for checking the command without a video.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from app.rate_views import world

GAPS_S = (1.0 / 24.0, 1.0 / 4.0)  # seconds between the frames of the drawn view, log-uniform: the test's 1 to 6 frames
REFERENCE_S = 1.0 / 7.5  # seconds: LeVJEPA's own frame step
HORIZONS_S = (1.0 / 12.0, 1.0 / 2.0)  # seconds to the later frame, log-uniform, drawn independently of the gap
STEP_HORIZONS = (1, 2, 3, 4)  # the baseline arm: the later frame is this many of the drawn view's own gaps on
CROP_SCALE = (0.5, 1.0)  # share of the frame's area one crop keeps
CROP_RATIO = (3.0 / 4.0, 4.0 / 3.0)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet's, as every evaluation here feeds
TRIES = 20  # other videos tried when one cannot be read or is too short


def whole_frames(seconds, fps):
    """The whole number of frames nearest to `seconds` at `fps`, 1 at least."""
    return max(1, int(math.floor(seconds * fps + 0.5)))


def log_uniform(low, high, rng):
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def pick(n_frames, fps, rng, horizon="seconds"):
    """Which four frames of a video of `n_frames` at `fps` make an example,
    or None if the video is too short for what was drawn.

    Returns {"frames": [s - k, s - r, s, s + h], "gap_s", "reference_s",
    "horizon_s" (real seconds, from the frames), "told": what the predictor
    is told, "frames_apart": (k, r, h)}.  horizon "seconds": h frames from a
    time drawn in seconds, and the predictor is told the seconds.  "steps"
    (the baseline arm): h is 1 to 4 times k, and the predictor is told that
    count, which says nothing of the frame rate."""
    if horizon not in ("seconds", "steps"):
        raise ValueError(f"horizon is 'seconds' or 'steps', got {horizon!r}")
    if not fps > 0:
        raise ValueError(f"a frame rate above 0 is needed, got {fps}")
    k = whole_frames(log_uniform(*GAPS_S, rng), fps)
    r = whole_frames(REFERENCE_S, fps)
    if horizon == "seconds":
        h = whole_frames(log_uniform(*HORIZONS_S, rng), fps)
        told = h / fps
    else:
        count = int(STEP_HORIZONS[int(rng.integers(len(STEP_HORIZONS)))])
        h, told = count * k, float(count)
    first, last = max(k, r), n_frames - 1 - h
    if last < first:
        return None
    s = int(rng.integers(first, last + 1))
    return {
        "frames": [s - k, s - r, s, s + h],
        "gap_s": k / fps,
        "reference_s": r / fps,
        "horizon_s": h / fps,
        "told": told,
        "frames_apart": (k, r, h),
    }


def one_crop(frames, size, rng):
    """uint8 [n, H, W, 3] -> float32 [n, 3, size, size], ImageNet-normalised:
    one random crop (area and shape from CROP_SCALE and CROP_RATIO) and one
    coin for a mirror, the same for every frame, so a patch of one frame lies
    on the same patch of the others."""
    n, height, width, _ = frames.shape
    area = height * width * rng.uniform(*CROP_SCALE)
    ratio = math.exp(rng.uniform(math.log(CROP_RATIO[0]), math.log(CROP_RATIO[1])))
    w = int(min(width, max(8, round(math.sqrt(area * ratio)))))
    h = int(min(height, max(8, round(math.sqrt(area / ratio)))))
    top, left = int(rng.integers(0, height - h + 1)), int(rng.integers(0, width - w + 1))
    cut = torch.from_numpy(np.ascontiguousarray(frames[:, top : top + h, left : left + w])).permute(0, 3, 1, 2)
    cut = F.interpolate(cut.float() / 255.0, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    if rng.uniform() < 0.5:
        cut = cut.flip(-1)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (cut - mean) / std


def as_example(frames, picked):
    return {
        "frames": frames,
        "gap_s": torch.tensor(picked["gap_s"], dtype=torch.float32),
        "reference_s": torch.tensor(picked["reference_s"], dtype=torch.float32),
        "horizon_s": torch.tensor(picked["horizon_s"], dtype=torch.float32),
        "told": torch.tensor(picked["told"], dtype=torch.float32),
    }


def read_list(path):
    """Video paths from a list in V-JEPA's form: one `path label` a line,
    the label optional."""
    out = []
    with open(path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            head, _, tail = line.rpartition(" ")
            out.append(head if head and tail.lstrip("-").isdigit() else line)
    if not out:
        raise ValueError(f"{path} names no video")
    return out


class VideoMoments(torch.utils.data.Dataset):
    """Examples from the videos of a list.  Item i is drawn from video i; a
    video that cannot be read, or is too short for what was drawn, gives way
    to another, drawn at random (`TRIES` times at most)."""

    def __init__(self, paths, size=224, horizon="seconds", seed=0, open_video=None):
        self.paths, self.size, self.horizon, self.seed = list(paths), int(size), horizon, int(seed)
        self.open_video = open_video or open_with_decord
        self._rng = None
        self.unreadable = 0

    def __len__(self):
        return len(self.paths)

    def _generator(self):
        """A generator per worker process, from the seed PyTorch gives it:
        numpy's global state is copied unchanged into every worker."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            seed = info.seed if info is not None else torch.initial_seed()
            self._rng = np.random.default_rng((seed + self.seed) % (2**63))
        return self._rng

    def __getitem__(self, index):
        rng = self._generator()
        for _ in range(TRIES):
            try:
                n_frames, fps, read = self.open_video(self.paths[index])
                picked = pick(n_frames, fps, rng, self.horizon)
                if picked is not None:
                    return as_example(one_crop(read(picked["frames"]), self.size, rng), picked)
            except Exception:  # an unreadable file is passed over, as the repository's loaders do
                self.unreadable += 1
            index = int(rng.integers(len(self.paths)))
        raise RuntimeError(f"{TRIES} videos in a row could not be used; the last was {self.paths[index]!r}")


def open_with_decord(path):
    """(number of frames, frames a second, read(indices) -> uint8 [n, H, W, 3])."""
    from decord import VideoReader, cpu  # not on every machine: imported where it is used

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    reader = VideoReader(path, num_threads=1, ctx=cpu(0))
    return len(reader), float(reader.get_avg_fps()), lambda indices: reader.get_batch(list(indices)).asnumpy()


def rendered(batch, generator, horizon="seconds", fps=24.0, n_frames=10_000):
    """A batch of examples from the rendered world of stage A, in the form
    `VideoMoments` gives after collation: the anchor frame is at time 0."""
    rng = np.random.default_rng(int(torch.randint(2**31, (1,), generator=generator)))
    picked = [pick(n_frames, fps, rng, horizon) for _ in range(batch)]
    scenes = world.draw_scenes(batch, generator)
    times = torch.tensor(
        [[-p["gap_s"], -p["reference_s"], 0.0, p["horizon_s"]] for p in picked], dtype=torch.float32
    )
    frames = world.render(scenes, times).transpose(1, 2)  # [B, 4, 3, H, W]
    told = [as_example(None, p) for p in picked]
    return {"frames": frames, **{key: torch.stack([t[key] for t in told]) for key in told[0] if key != "frames"}}


def views(batch):
    """What one update shows, from a collated batch: (drawn [B, 3, 2, H, W],
    its times [B, 2], reference, its times, later [B, 3, 1, H, W]).  The
    anchor frame is at time 0 in both views."""
    frames = batch["frames"]  # [B, 4, 3, H, W]: s - k, s - r, s, s + h
    zero = torch.zeros_like(batch["gap_s"])
    drawn = torch.stack([frames[:, 0], frames[:, 2]], dim=2)
    reference = torch.stack([frames[:, 1], frames[:, 2]], dim=2)
    return (
        drawn,
        torch.stack([-batch["gap_s"], zero], dim=1),
        reference,
        torch.stack([-batch["reference_s"], zero], dim=1),
        frames[:, 3][:, :, None],
    )
