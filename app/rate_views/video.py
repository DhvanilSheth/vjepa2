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

import itertools
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from app.rate_views import world

GAPS_S = (1.0 / 24.0, 1.0 / 4.0)  # seconds between the frames of the drawn view, log-uniform: the test's 1 to 6 frames
LAST_GAPS_S = (1.0 / 24.0, 1.0 / 2.0)  # uneven views (D11): seconds from the frame before the last to the last
OLDER_GAPS_S = (1.0 / 24.0, 1.0)  # and between any two before it, each drawn by itself; both log-uniform
REFERENCE_S = 1.0 / 7.5  # seconds: LeVJEPA's own frame step
HORIZONS_S = (1.0 / 12.0, 1.0 / 2.0)  # seconds to the later frame, log-uniform, drawn independently of the gap
STEP_HORIZONS = (1, 2, 3, 4)  # the baseline arm: the later frame is this many of the drawn view's own gaps on
CROP_SCALE = (0.5, 1.0)  # share of the frame's area one crop keeps
CROP_RATIO = (3.0 / 4.0, 4.0 / 3.0)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet's, as every evaluation here feeds
TRIES = 20  # other videos tried when one cannot be read or is too short
LENGTHS = (2, 3, 4, 6, 8)  # frames of the drawn view, for an arm that is shown clips of several lengths
# D16: drawn views of one moment beside the first, each with gaps of its own, by their length.  Fewer of longer ones:
# an update holds as many frames as it did, and a batch enough examples for the regulariser
MORE_VIEWS = {2: 3, 3: 1, 4: 1, 6: 0, 8: 0}


def whole_frames(seconds, fps):
    """The whole number of frames nearest to `seconds` at `fps`, 1 at least."""
    return max(1, int(math.floor(seconds * fps + 0.5)))


def log_uniform(low, high, rng):
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def pick(n_frames, fps, rng, horizon="seconds", length=2, uneven=False, more=0):
    """Which frames of a video of `n_frames` at `fps` make an example, or
    None if the video is too short for what was drawn.

    Returns {"frames": [s - (length - 1) k, ..., s - k, s - r, s, s + h],
    "gap_s", "reference_s", "horizon_s" (real seconds, from the frames),
    "told": what the predictor is told, "frames_apart": (k, r, h), "length"}.
    The drawn view is `length` frames k apart that END at s; with a length
    of 2 the frames are [s - k, s - r, s, s + h].  horizon "seconds": h
    frames from a time drawn in seconds, and the predictor is told the
    seconds.  "steps" (the baseline arm): h is 1 to 4 times k, and the
    predictor is told that count, which says nothing of the frame rate.

    uneven: every gap of the drawn view is drawn by itself, the last from
    `LAST_GAPS_S` and the older ones from `OLDER_GAPS_S`; "gap_s" is then the
    last, and "times" [length] says when each frame of the view was, in
    seconds, the last at 0.

    more: so many further drawn views of the same moment, uneven and of the
    same length, each with gaps of its own.  "more" holds, for each, its
    frames before s, and "more_times" its times."""
    if horizon not in ("seconds", "steps"):
        raise ValueError(f"horizon is 'seconds' or 'steps', got {horizon!r}")
    if not fps > 0:
        raise ValueError(f"a frame rate above 0 is needed, got {fps}")
    if int(length) != length or length < 2:
        raise ValueError(f"the drawn view is two frames or more, got {length!r}")
    length = int(length)
    if uneven and horizon != "seconds":
        raise ValueError("uneven views are for a horizon in seconds: there is no one gap to count in")
    if more and not uneven:
        raise ValueError("more drawn views of a moment are for uneven ones: each has its own times")

    def view():
        k = whole_frames(log_uniform(*(LAST_GAPS_S if uneven else GAPS_S), rng), fps)
        older = [whole_frames(log_uniform(*OLDER_GAPS_S, rng), fps) if uneven else k for _ in range(length - 2)]
        before = [k]  # frames from each of the view to its last, the nearest first
        for gap in older:
            before.append(before[-1] + gap)
        return k, before

    k, before = view()
    r = whole_frames(REFERENCE_S, fps)
    if horizon == "seconds":
        h = whole_frames(log_uniform(*HORIZONS_S, rng), fps)
        told = h / fps
    else:
        count = int(STEP_HORIZONS[int(rng.integers(len(STEP_HORIZONS)))])
        h, told = count * k, float(count)
    others = [view()[1] for _ in range(more)]
    first, last = max([before[-1], r, *(other[-1] for other in others)]), n_frames - 1 - h
    if last < first:
        return None
    s = int(rng.integers(first, last + 1))
    return {
        **({"times": [-back / fps for back in reversed(before)] + [0.0]} if uneven else {}),
        **({"more": [[s - back for back in reversed(other)] for other in others],
            "more_times": [[-back / fps for back in reversed(other)] + [0.0] for other in others]} if more else {}),
        "frames": [s - back for back in reversed(before)] + [s - r, s, s + h],
        "gap_s": k / fps,
        "reference_s": r / fps,
        "horizon_s": h / fps,
        "told": told,
        "frames_apart": (k, r, h),
        "length": length,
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
    """frames: those of `picked`, and after them those of its further views, as `every_frame` asks for them."""
    more = picked.get("more")
    n = len(picked["frames"])
    return {
        "frames": None if frames is None else frames[:n],
        **({"more_times": torch.tensor(picked["more_times"], dtype=torch.float32)} if more else {}),
        **({"more": frames[n:].reshape(len(more), -1, *frames.shape[1:])} if more and frames is not None else {}),
        "gap_s": torch.tensor(picked["gap_s"], dtype=torch.float32),
        "reference_s": torch.tensor(picked["reference_s"], dtype=torch.float32),
        "horizon_s": torch.tensor(picked["horizon_s"], dtype=torch.float32),
        "told": torch.tensor(picked["told"], dtype=torch.float32),
        **({"times": torch.tensor(picked["times"], dtype=torch.float32)} if "times" in picked else {}),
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


def every_frame(picked):
    return picked["frames"] + [frame for other in picked.get("more", ()) for frame in other]


class VideoMoments(torch.utils.data.Dataset):
    """Examples from the videos of a list.  Item i is drawn from video i,
    with a drawn view of two frames; item (i, L) from video i with a drawn
    view of L frames, which is how `BatchesOfOneLength` asks for a batch
    whose examples stack.  A video that cannot be read, or is too short for
    what was drawn, gives way to another, drawn at random (`TRIES` times at
    most), and the example says how many did ("passed_over": too short,
    unreadable), since a long view with a wide gap is the one a short video
    cannot give."""

    def __init__(self, paths, size=224, horizon="seconds", seed=0, open_video=None, uneven=False, more=None):
        self.more = dict(more or {})  # by length: how many further drawn views an example has
        self.paths, self.size, self.horizon, self.seed = list(paths), int(size), horizon, int(seed)
        self.uneven = bool(uneven)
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
        index, length = index if isinstance(index, tuple) else (index, 2)
        index, too_short, unreadable = int(index), 0, 0
        if not 0 <= index < len(self.paths):
            raise IndexError(f"video {index} of {len(self.paths)}")
        if int(length) != length or length < 2:  # said here: below, an error is taken for a video that cannot be read
            raise ValueError(f"the drawn view is two frames or more, got {length!r}")
        for _ in range(TRIES):
            try:
                n_frames, fps, read = self.open_video(self.paths[index])
                more = self.more.get(int(length), 0)
                picked = pick(n_frames, fps, rng, self.horizon, length, self.uneven, more)
                if picked is not None:
                    example = as_example(one_crop(read(every_frame(picked)), self.size, rng), picked)
                    example["passed_over"] = torch.tensor([too_short, unreadable])
                    return example
                too_short += 1
            except Exception:  # an unreadable file is passed over, as the repository's loaders do
                self.unreadable += 1
                unreadable += 1
            index = int(rng.integers(len(self.paths)))
        raise RuntimeError(f"{TRIES} videos in a row could not be used; the last was {self.paths[index]!r}")


def batch_of(length, batch, more=None):
    """How many examples a batch of views of `length` frames has, where one
    of two-frame views has `batch`: as many as make no more frames.  An
    example is its view, the reference view of two frames and the frame a
    horizon later, L + 3 frames; and what an update holds on the GPU goes by
    the frames of its batch (measured: 4.5 GB and 0.184 GB a frame, the
    released ViT-L at 224 px, from views of 2 frames to 16).  Two at least:
    the regulariser is over the examples of a batch.  more: further drawn
    views of an example by their length, each of them `length` frames more."""
    if int(length) != length or length < 2 or int(batch) != batch or batch < 2:
        raise ValueError(f"a view of {length} frames in a batch of {batch}: whole numbers, 2 or more of each")
    return max(2, int(batch) * 5 // frames_of(length, more))


def frames_of(length, more=None):
    """How many frames the encoder is given for one example."""
    return int(length) * (1 + (more or {}).get(int(length), 0)) + 3


class BatchesOfOneLength(torch.utils.data.Sampler):
    """`steps` batches of items (video, length) of a `VideoMoments` of
    `n_videos` videos: videos drawn with replacement, and one of `lengths`
    drawn for each batch, so that every example of a batch has a drawn view
    of the same number of frames and the batch stacks.  `batch` is the size
    of a batch of two-frame views; one of longer views has fewer examples,
    `batch_of` them.  The first batch is the one of the most frames: a run
    that has no room for it says so at once."""

    def __init__(self, n_videos, batch, steps, lengths, generator, more=None):
        self.more = more
        self.lengths = tuple(int(length) for length in lengths)
        if min(n_videos, steps) < 1 or batch < 2 or not self.lengths or min(self.lengths) < 2:
            raise ValueError("videos and steps: 1 or more of each; batch: 2 or more; lengths: two frames or more")
        self.n_videos, self.batch, self.steps, self.generator = int(n_videos), int(batch), int(steps), generator

    def __len__(self):
        return self.steps

    def __iter__(self):
        for step in range(self.steps):
            length = drawn_length(self.lengths, step, self.generator, self.batch, self.more)
            n = batch_of(length, self.batch, self.more)
            videos = torch.randint(self.n_videos, (n,), generator=self.generator)
            yield [(int(video), length) for video in videos]


class AfterTheFirst(torch.utils.data.Sampler):
    """What `sampler` gives after its first `n`, which are drawn and let go: a run that was cut off is shown the
    videos it would have been shown."""

    def __init__(self, sampler, n):
        if not 0 <= n < len(sampler):
            raise ValueError(f"the first {n} of {len(sampler)}: nothing is left")
        self.sampler, self.n = sampler, int(n)

    def __len__(self):
        return len(self.sampler) - self.n

    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.n, None)


def drawn_length(lengths, step, generator, batch=None, more=None):
    """The length of the drawn view of batch `step`.  For the first, the one whose batch has the most frames
    (what an update holds goes by them), the longest of those that have as many, and the longest where no
    `batch` is given; one drawn evenly after it."""
    if step == 0:
        if batch is None:
            return max(lengths)
        return max(lengths, key=lambda length: (batch_of(length, batch, more) * frames_of(length, more), length))
    return lengths[int(torch.randint(len(lengths), (1,), generator=generator))]


def once_and_in_order(read):
    """`read(indices)` for a decoder that is quicker going forward: every frame is asked for once, in the order
    the frames lie in the video, and given back in the order asked for.  The frames of an example are not in
    order (s - r can lie before s - k) and can hold one twice (r equal to k)."""

    def ordered(indices):
        unique, back = np.unique(np.asarray(list(indices), dtype=np.int64), return_inverse=True)
        return np.asarray(read(unique.tolist()))[back]

    return ordered


def open_with_decord(path):
    """(number of frames, frames a second, read(indices) -> uint8 [n, H, W, 3])."""
    from decord import VideoReader, cpu  # not on every machine: imported where it is used

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    reader = VideoReader(path, num_threads=1, ctx=cpu(0))
    read = once_and_in_order(lambda indices: reader.get_batch(indices).asnumpy())
    return len(reader), float(reader.get_avg_fps()), read


def rendered(batch, generator, horizon="seconds", fps=24.0, n_frames=10_000, length=2, uneven=False, more=0):
    """A batch of examples from the rendered world of stage A, in the form
    `VideoMoments` gives after collation: the anchor frame is at time 0."""
    rng = np.random.default_rng(int(torch.randint(2**31, (1,), generator=generator)))
    picked = [pick(n_frames, fps, rng, horizon, length, uneven, more) for _ in range(batch)]
    scenes = world.draw_scenes(batch, generator)
    times = torch.tensor(
        [
            (p["times"][:-1] if uneven else [-back * p["gap_s"] for back in range(length - 1, 0, -1)])
            + [-p["reference_s"], 0.0, p["horizon_s"]]
            + [time for other in p.get("more_times", ()) for time in other[:-1]]
            for p in picked
        ],
        dtype=torch.float32,
    )
    frames = world.render(scenes, times).transpose(1, 2)  # [B, length + 2, 3, H, W]
    told = [as_example(None, p) for p in picked]
    n = length + 2
    beside = {"more": frames[:, n:].reshape(batch, more, length - 1, *frames.shape[2:])} if more else {}
    rest = {key: torch.stack([t[key] for t in told]) for key in told[0] if key != "frames"}
    return {"frames": frames[:, :n], **beside, **rest}


def views(batch):
    """What one update shows, from a collated batch: (drawn [B, 3, L, H, W],
    its times [B, L], reference [B, 3, 2, H, W], its times [B, 2], later
    [B, 3, 1, H, W]).  L is the length of the drawn view, read off the number
    of frames; both views END at the anchor frame, which is at time 0.  The
    times are those the batch says ("times"), or even ones from its "gap_s"."""
    frames = batch["frames"]  # [B, L + 2, 3, H, W]: s - (L - 1) k, ..., s - k, s - r, s, s + h
    length = frames.shape[1] - 2
    if length < 2:
        raise ValueError(f"{frames.shape[1]} frames an example: four or more are needed")
    zero = torch.zeros_like(batch["gap_s"])
    drawn = torch.stack([frames[:, i] for i in range(length - 1)] + [frames[:, length]], dim=2)
    reference = torch.stack([frames[:, length - 1], frames[:, length]], dim=2)
    even = torch.stack([-back * batch["gap_s"] for back in range(length - 1, 0, -1)] + [zero], dim=1)
    return (
        drawn,
        batch.get("times", even),
        reference,
        torch.stack([-batch["reference_s"], zero], dim=1),
        frames[:, length + 1][:, :, None],
    )


def more_views(batch):
    """[(clip [B, 3, L, H, W], its times [B, L])] of the further drawn views of a batch, which end at the anchor frame
    as the first does; none for a batch that has none."""
    if "more" not in batch:
        return []
    anchor = batch["frames"][:, -2][:, None]
    clips = [torch.cat([its, anchor], dim=1).transpose(1, 2) for its in batch["more"].unbind(dim=1)]
    return list(zip(clips, batch["more_times"].unbind(dim=1)))
