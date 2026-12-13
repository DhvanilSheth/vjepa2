# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests R1 and R2 of V3_STRING/EVAL_PROTOCOL.md: on real video, without labels
and without a readout of speed, does an encoder's feature of two frames
describe the motion over a fixed 0.25 s, and does it follow the clock it is
given?

The instrument is a frozen teacher (the released encoder).  For a token that
starts at frame s, the teacher's feature of the pair (s, s + k), fed alone as a
clip of two frames, is a CANDIDATE for every k in `CANDIDATE_FRAMES`.  The
student is fed a clip of 8 tokens whose pairs are `pair` frames apart, with its
frame times multiplied by a dial c.  A linear map M, fitted where student and
teacher see the same pair (pair = 0.25 s, c = 1: no conversion to learn), takes
the student's feature into the teacher's space, and the nearest candidate is
the READING: the interval of real video the student's feature describes.

  R1 (c = 1)   a speed code reads 0.25 s whatever the pair; a displacement
               code reads the pair it was shown.  Slope of log2 reading
               against log2 pair: 0 and 1.
  R2 (dial)    a model told its frames are c times further apart describes a
               video c times slower, whose 0.25 s is 0.25 / c s of the real
               one.  Slope of log2 reading against -log2 c: 1 if it follows
               the clock, 0 if it follows the content.

Other layouts (`Layout`, EVAL_PROTOCOL.md section 11, 2026-12-13).  In the
clip above tokens start 0.25 s apart, so the frame 0.25 s after a token's
first frame, the second half of its target, is the first frame of the next
token: a student can find it by its time and need not rescale what its own
pair shows.  Two layouts take that frame away:

  alone       the same tokens, each fed by itself as a clip of two frames
              with its two times.  Nothing else to use.  Rows, candidates
              and cells are those of the clip layout, so the two files can
              be compared token by token.
  stride 8    tokens 1/3 s apart: no frame shown lies 0.25 s after a token's
              first frame (for a pair below 0.25 s), but frames on either
              side of it are shown, so it can still be interpolated.

Every clip stays inside the ranges training drew (app/vjepa_3/intervals.py):
pair 1 to 6 frames, token spacing from the pair up to 12 frames, in true and
in claimed time.  Training times were whole frames of 24 fps video, so a cell
whose claimed pair or spacing is not a whole number of frames (dial 0.75, and
dial 1.5 on a pair of 1) gives the model times it never saw: such a cell is
run and reported but marked `on_grid: False`, and R2 is judged on the on-grid
cells only (EVAL_PROTOCOL.md section 11).  Nothing here imports a decoder or a
model: `collect` takes the encoders as functions.
"""

from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from evals.video_tracking_frozen.davis import IMAGENET_MEAN, IMAGENET_STD

FPS = 24.0  # DAVIS
N_TOKENS = 8
TUBELET = 2
PAIR_FRAMES = (1, 2, 4, 6)  # frames between the two frames of a student token
CANDIDATE_FRAMES = (1, 2, 3, 4, 6, 8, 12)  # teacher pairs a reading can name
CANONICAL_FRAMES = 6  # 0.25 s: the pair training aimed at, and where M is fitted
TOKEN_STRIDE = 6  # frames between token starts: never less than a pair
CLIP_STEP = 12  # frames between the clips taken from one video
DIALS = (0.5, 0.75, 1.0, 1.5, 2.0)
TRAINED_PAIR_FRAMES = (1.0, 6.0)  # the range of pair intervals training drew
TRAINED_SPACING_FRAMES = 12.0  # the longest token spacing training drew
RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
VALIDATION_EVERY = 5  # every fifth fit video chooses the ridge strength
VALID_SHARE = 0.5  # of moving tokens reading 0.25 s where the map was fitted (chance: 1 in 7)


class Layout(NamedTuple):
    """How the student is shown the tokens it is scored on.

    n_tokens, stride: tokens per clip and frames between their first frames.
    alone: each token is fed by itself (two frames, times 0 and the claimed
    pair) in place of the clip.  The tokens, their candidates and the cells
    are those of the clip with the same n_tokens and stride."""

    n_tokens: int = N_TOKENS
    stride: int = TOKEN_STRIDE
    alone: bool = False

    @property
    def name(self):
        """What a result file of this layout is called; "" for the default."""
        parts = ["alone"] if self.alone else []
        parts += [f"stride{self.stride}"] if self.stride != TOKEN_STRIDE else []
        parts += [f"tokens{self.n_tokens}"] if self.n_tokens != N_TOKENS else []
        return "_".join(parts)


DEFAULT = Layout()


def check_layout(layout):
    """Refuse a layout whose true-clock clip training could not have drawn."""
    if layout.n_tokens < 1:
        raise ValueError("a clip needs at least one token")
    if layout.stride < max(PAIR_FRAMES):
        raise ValueError(f"tokens {layout.stride} frames apart would overlap: the widest pair is {max(PAIR_FRAMES)}")
    if layout.stride > TRAINED_SPACING_FRAMES:
        raise ValueError(f"training drew token spacings up to {TRAINED_SPACING_FRAMES:g} frames")
    return layout


# --------------------------------------------------------------------------- #
# which frames
# --------------------------------------------------------------------------- #


def clip_starts(n_frames, layout=DEFAULT):
    """First frames of the clips a video of `n_frames` gives: every student
    frame (up to the widest pair of the last token) must exist."""
    last = (layout.n_tokens - 1) * layout.stride + max(PAIR_FRAMES)
    return list(range(0, n_frames - last, CLIP_STEP))


def student_frames(start, pair, layout=DEFAULT):
    """[2 * n_tokens] frame numbers: token i is (start + i * stride, + pair)."""
    first = start + layout.stride * np.arange(layout.n_tokens)
    return np.stack([first, first + pair], axis=1).reshape(-1)


def scored_tokens(start, n_frames, layout=DEFAULT):
    """bool [n_tokens]: tokens all of whose candidate pairs exist in the video."""
    first = start + layout.stride * np.arange(layout.n_tokens)
    return first + max(CANDIDATE_FRAMES) <= n_frames - 1


def wanted_frame_shown(pair, layout=DEFAULT):
    """bool [n_tokens]: is the frame 0.25 s after a token's first frame among
    the frames the student is shown with it, other than as the token's own
    second frame?  Under the true clock that frame is the second half of the
    token's target."""
    if layout.alone:
        return np.zeros(layout.n_tokens, dtype=bool)
    frames = student_frames(0, pair, layout).reshape(-1, 2)
    wanted = frames[:, 0] + CANONICAL_FRAMES
    own = frames[:, 1] == wanted
    return np.isin(wanted, frames) & ~own


def settings(timed, layout=DEFAULT):
    """The (pair, dial) cells to run, in a fixed order.  A cell is kept when
    the claimed pair and the claimed token spacing are inside what training
    drew and the reading a clock-follower should give is a candidate.  An
    encoder that takes no time gets the dial-1 cells only.  Tokens fed alone
    get the cells of the clip they are taken from, so that the two can be
    compared cell by cell."""
    cells = []
    for pair in PAIR_FRAMES:
        for dial in DIALS:
            if not timed and dial != 1.0:
                continue
            claimed_pair, claimed_spacing = dial * pair, dial * layout.stride
            expected = CANONICAL_FRAMES / dial
            in_range = (
                TRAINED_PAIR_FRAMES[0] - 1e-9 <= claimed_pair <= TRAINED_PAIR_FRAMES[1] + 1e-9
                and claimed_spacing <= TRAINED_SPACING_FRAMES + 1e-9
            )
            named = any(abs(expected - k) < 1e-9 for k in CANDIDATE_FRAMES)
            on_grid = all(abs(v - round(v)) < 1e-9 for v in (claimed_pair, claimed_spacing))
            if in_range and named:
                cells.append(
                    {"pair": pair, "dial": dial, "expected": int(round(expected)), "on_grid": on_grid}
                )
    return cells


def claimed_times(frames, dial):
    """Seconds told to the student for frame numbers `frames`: true time from
    the clip's first frame, multiplied by the dial."""
    frames = np.asarray(frames, dtype=np.float64)
    return ((frames - frames[0]) / FPS * dial).astype(np.float32)


def square_image(image, size):
    """PIL image -> [3, size, size] float32, ImageNet-normalised: short side
    resized to `size`, then the centre square."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = image.convert("RGB")
    scale = size / min(image.width, image.height)
    width, height = max(size, round(image.width * scale)), max(size, round(image.height * scale))
    image = image.resize((width, height), Image.BICUBIC)
    left, top = (width - size) // 2, (height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    return (pixels.permute(2, 0, 1) - mean) / std


def load_square(paths, size):
    """[N, 3, size, size] float32, ImageNet-normalised: short side resized to
    `size`, then the centre square."""
    return torch.stack([square_image(Image.open(path), size) for path in paths])


# --------------------------------------------------------------------------- #
# the linear map
# --------------------------------------------------------------------------- #


class NormalEquations:
    """Running sums for a ridge map x -> y with an intercept, so the features
    of a whole split never have to be held at once."""

    def __init__(self, dim_in, dim_out, device="cpu"):
        kw = {"dtype": torch.float64, "device": device}
        self.n = 0
        self.sx, self.sy = torch.zeros(dim_in, **kw), torch.zeros(dim_out, **kw)
        self.xx, self.xy = torch.zeros(dim_in, dim_in, **kw), torch.zeros(dim_in, dim_out, **kw)
        self.yy = 0.0

    def add(self, x, y):
        x, y = x.to(self.xx), y.to(self.xx)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xx += x.T @ x
        self.xy += x.T @ y
        self.yy += float((y * y).sum())

    def merged(self, other):
        out = NormalEquations(len(self.sx), len(self.sy), self.xx.device)
        out.n = self.n + other.n
        for name in ("sx", "sy", "xx", "xy"):
            setattr(out, name, getattr(self, name) + getattr(other, name))
        out.yy = self.yy + other.yy
        return out

    def solve(self, strength):
        """(W [dim_in, dim_out], b [dim_out]) minimising squared error plus
        `strength` x (mean variance of x) x |W|^2."""
        mean_x, mean_y = self.sx / self.n, self.sy / self.n
        cov_xx = self.xx - self.n * torch.outer(mean_x, mean_x)
        cov_xy = self.xy - self.n * torch.outer(mean_x, mean_y)
        penalty = strength * cov_xx.diagonal().mean().clamp_min(1e-12)
        weight = torch.linalg.solve(cov_xx + penalty * torch.eye(len(mean_x)).to(cov_xx), cov_xy)
        return weight, mean_y - mean_x @ weight

    def mse(self, weight, bias):
        """Mean squared error of x @ W + b against y over these sums' data."""
        total = (
            self.yy
            - 2 * float((weight * self.xy).sum())
            - 2 * float(bias @ self.sy)
            + float((weight * (self.xx @ weight)).sum())
            + 2 * float((self.sx @ weight) @ bias)
            + self.n * float(bias @ bias)
        )
        return total / (self.n * len(self.sy))


def fit_map(train, validation, grid=RIDGE_GRID):
    """The ridge map with the strength that predicts the validation videos
    best, refitted on all fit videos.  Returns (W, b, {"strength", "mse"})."""
    scored = [(validation.mse(*train.solve(strength)), strength) for strength in grid]
    error, strength = min(scored)
    weight, bias = train.merged(validation).solve(strength)
    return weight, bias, {"strength": strength, "validation_mse": error}


def nearest_candidate(mapped, candidates):
    """mapped [n, D], candidates [n, K, D] -> (index [n] of the nearest
    candidate by squared Euclidean distance, squared distances [n, K])."""
    distances = (mapped[:, None, :] - candidates).pow(2).sum(dim=2)
    return distances.argmin(dim=1), distances


def margin(distances):
    """How clearly the nearest candidate wins: 1 - nearest / second nearest
    squared distance, [n] in [0, 1].  0 is a tie."""
    two = distances.topk(2, dim=1, largest=False).values
    return 1.0 - two[:, 0] / two[:, 1].clamp_min(1e-12)


# --------------------------------------------------------------------------- #
# running the encoders
# --------------------------------------------------------------------------- #


def _tokens(features, n_tokens):
    """[1, n_tokens * P, D] -> [n_tokens, P, D] (time-steps come first)."""
    if features.shape[1] % n_tokens:
        raise ValueError(f"{features.shape[1]} features do not divide into {n_tokens} time-steps")
    return features.reshape(n_tokens, features.shape[1] // n_tokens, features.shape[2])


def _student_tokens(student, frames, start, pair, dial, timed, layout=DEFAULT):
    """Student features of the tokens of one clip: [n_tokens, P, D]."""
    index = student_frames(start, pair, layout)
    if layout.alone:
        pairs = index.reshape(-1, 2)
        clip = frames[torch.as_tensor(pairs)].permute(0, 2, 1, 3, 4)  # [n_tokens, 3, 2, H, W]
        times = torch.from_numpy(np.stack([claimed_times(two, dial) for two in pairs])) if timed else None
        out = student(clip, times)
        if out.ndim != 3 or len(out) != layout.n_tokens:
            raise ValueError(f"{tuple(out.shape)} features for {layout.n_tokens} tokens fed alone")
        return out
    clip = frames[torch.as_tensor(index)].permute(1, 0, 2, 3)[None]  # [1, 3, T, H, W]
    times = torch.from_numpy(claimed_times(index, dial))[None] if timed else None
    return _tokens(student(clip, times), layout.n_tokens)


def _teacher_pairs(teacher, frames, firsts, gaps):
    """Teacher features of the pairs (first, first + gap) for every first in
    `firsts` and gap in `gaps`: [len(firsts), len(gaps), P, D]."""
    first = np.repeat(np.asarray(firsts), len(gaps))
    second = first + np.tile(np.asarray(gaps), len(firsts))
    first, second = torch.as_tensor(first), torch.as_tensor(second)
    pairs = torch.stack([frames[first], frames[second]], dim=2)  # [m, 3, 2, H, W]
    out = teacher(pairs)
    return out.reshape(len(firsts), len(gaps), out.shape[1], out.shape[2])


def fit_canonical_map(student, teacher, fit_videos, load, timed, device="cpu", log=None, layout=DEFAULT):
    """The map M from the student's feature to the teacher's, fitted where
    both see the same pair (0.25 s, true clock, frames in filmed order).
    Returns (W float32, b float32, {"strength", "validation_mse"}, videos
    used, videos skipped)."""
    train = validation = None
    used, skipped = 0, []
    for number, video in enumerate(fit_videos):
        frames = load(video)
        starts = clip_starts(len(frames), layout)
        if not starts:
            skipped.append(video)
            continue
        used += 1
        for start in starts:
            x = _student_tokens(student, frames, start, CANONICAL_FRAMES, 1.0, timed, layout)
            firsts = start + layout.stride * np.arange(layout.n_tokens)
            y = _teacher_pairs(teacher, frames, firsts, [CANONICAL_FRAMES])[:, 0]
            if train is None:
                train = NormalEquations(x.shape[-1], y.shape[-1], device)
                validation = NormalEquations(x.shape[-1], y.shape[-1], device)
            sums = validation if number % VALIDATION_EVERY == VALIDATION_EVERY - 1 else train
            sums.add(x.flatten(0, 1), y.flatten(0, 1))
        if log:
            log(f"fit {number + 1}/{len(fit_videos)} {video}: {len(starts)} clips")
    if train is None or train.n == 0 or validation.n == 0:
        raise ValueError("no fit video is long enough for a clip and a validation split")
    weight, bias, chosen = fit_map(train, validation)
    return weight.float(), bias.float(), chosen, used, skipped


def collect(student, teacher, fit_videos, test_videos, load, timed, device="cpu", log=None, layout=DEFAULT):
    """Run both encoders over the videos.

    student(clip [1, 3, 16, H, W], times [1, 16] seconds or None) -> [1, 8 * P, D]
        with `layout.alone`: (clip [8, 3, 2, H, W], times [8, 2] or None) -> [8, P, D]
    teacher(pairs [m, 3, 2, H, W]) -> [m, P, D]
    load(video) -> frames [n, 3, H, W] on `device`
    timed: the student takes frame times.

    Returns {"cells", "layout", "map", "video", "videos", "position", "clip",
    "motion", "choice" [tokens, cells], "margin" [tokens, cells], "distance"
    [cells, K], "used", "skipped"}: one row per scored patch token of the
    test videos; "video" indexes "videos", the test videos that gave a token;
    "position" is the row's token in its clip, 0 to n_tokens - 1, and "clip"
    numbers the clips of the test set.  The map M is fitted in the same
    layout the test uses.
    """
    check_layout(layout)
    cells = settings(timed, layout)
    weight, bias, chosen, fit_used, fit_skipped = fit_canonical_map(
        student, teacher, fit_videos, load, timed, device, log, layout
    )
    used, skipped = {"fit": fit_used, "test": 0}, {"fit": fit_skipped, "test": []}

    video_ids, positions, clip_ids, motion, choice, margins, names = [], [], [], [], [], [], []
    n_clips = 0
    distance = torch.zeros(len(cells), len(CANDIDATE_FRAMES), dtype=torch.float64, device=device)
    for number, video in enumerate(test_videos):
        frames = load(video)
        clips = [(s, scored_tokens(s, len(frames), layout)) for s in clip_starts(len(frames), layout)]
        clips = [(s, keep) for s, keep in clips if keep.any()]
        if not clips:
            skipped["test"].append(video)
            continue
        used["test"] += 1
        names.append(video)
        for start, keep in clips:
            firsts = (start + layout.stride * np.arange(layout.n_tokens))[keep]
            candidates = _teacher_pairs(teacher, frames, firsts, CANDIDATE_FRAMES)  # [t, K, P, D]
            candidates = candidates.permute(0, 2, 1, 3).flatten(0, 1).float()  # [t * P, K, D]
            motion.append((candidates[:, 0] - candidates[:, -1]).norm(dim=1).cpu())
            video_ids.append(torch.full((len(candidates),), len(names) - 1, dtype=torch.long))
            positions.append(np.repeat(np.flatnonzero(keep), len(candidates) // int(keep.sum())))
            clip_ids.append(np.full(len(candidates), n_clips, dtype=np.int32))
            n_clips += 1
            keep_t = torch.from_numpy(keep).to(device)
            picks, clear = [], []
            for c, cell in enumerate(cells):
                x = _student_tokens(student, frames, start, cell["pair"], cell["dial"], timed, layout)
                mapped = x[keep_t].flatten(0, 1).float() @ weight + bias
                index, d = nearest_candidate(mapped, candidates)
                picks.append(index.cpu())
                clear.append(margin(d).cpu())
                distance[c] += d.sum(0).double()
            choice.append(torch.stack(picks, dim=1))
            margins.append(torch.stack(clear, dim=1))
        if log:
            log(f"test {number + 1}/{len(test_videos)} {video}: {len(clips)} clips")
    if not choice:
        raise ValueError("no test video is long enough for a scored token")
    choice = torch.cat(choice).numpy().astype(np.int8)
    return {
        "cells": cells,
        "layout": layout,
        "map": chosen,
        "video": torch.cat(video_ids).numpy(),
        "videos": names,
        "position": np.concatenate(positions).astype(np.int8),
        "clip": np.concatenate(clip_ids),
        "motion": torch.cat(motion).numpy(),
        "choice": choice,
        "margin": torch.cat(margins).numpy().astype(np.float16),
        "distance": (distance / len(choice)).cpu().numpy(),
        "used": used,
        "skipped": skipped,
    }


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #


def _slope(counts, x, group):
    """Least-squares slope of log2 reading on x from a histogram.

    counts [cells, K]: tokens of each cell that chose each candidate.
    x [cells]; group [cells]: x and the reading are taken relative to their
    mean within a group, so cells of different groups share only a slope.
    """
    y = np.log2(np.asarray(CANDIDATE_FRAMES, dtype=np.float64) / FPS)
    n = counts.sum(axis=1).astype(np.float64)
    sum_y = counts @ y
    top = bottom = 0.0
    for g in np.unique(group):
        cells = (group == g) & (n > 0)
        if cells.sum() < 2:
            continue
        mean_x = (n[cells] * x[cells]).sum() / n[cells].sum()
        mean_y = sum_y[cells].sum() / n[cells].sum()
        top += ((x[cells] - mean_x) * (sum_y[cells] - n[cells] * mean_y)).sum()
        bottom += (n[cells] * (x[cells] - mean_x) ** 2).sum()
    return top / bottom if bottom > 0 else float("nan")


def _bootstrap_slope(per_video, x, group, n_boot, seed):
    """per_video [videos, cells, K].  Slope with a 95% interval from
    resampling videos."""
    value = _slope(per_video.sum(axis=0), x, group)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(per_video), size=len(per_video))
        draw = _slope(per_video[picked].sum(axis=0), x, group)
        if np.isfinite(draw):
            draws.append(draw)
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return {"value": float(value), "low": float(low), "high": float(high), "videos": len(per_video)}


def _median_candidate(histogram):
    """The candidate (frames) at the median of a histogram over candidates."""
    total = histogram.sum()
    if total == 0:
        return None
    return int(CANDIDATE_FRAMES[int(np.searchsorted(np.cumsum(histogram), total / 2.0))])


def analyse(data, n_boot=1000, seed=0, only=None, rows=None):
    """Slopes of R1 and R2 and, per cell, what was read.

    only: names of test videos; when given, only their tokens are counted.
    Which tokens move is still decided over all scored tokens, so a subset
    counts exactly the tokens the whole set counted for those videos.
    rows: bool [tokens]; when given, only those rows are counted, under the
    same rule.

    Only tokens that move are counted: those whose teacher features of the
    shortest and the longest candidate pair differ by more than the median
    over all scored test tokens (a rule that does not look at the student).

    "r2" is the judged slope, over the cells whose claimed times are whole
    frames; "r2_all_cells" also uses the others.  Both are taken within a
    pair: the reading and the dial relative to their means over that pair's
    cells, so that what a pair looks like does not pass for an effect of the
    clock.  "valid" says whether the instrument resolves anything for this
    model: at the cell the map was fitted on, at least half of the moving
    tokens must read 0.25 s (chance is 1 in 7).
    """
    cells = data["cells"]
    moving = data["motion"] > np.median(data["motion"])
    counted = np.ones(len(moving), dtype=bool) if rows is None else np.asarray(rows, dtype=bool).copy()
    if counted.shape != moving.shape:
        raise ValueError("rows must hold one entry per scored token")
    if not counted.any():
        raise ValueError("no token left: the rows chosen are empty")
    if rows is not None:
        moving = moving & counted
    if only is not None:
        names = np.array([str(name) for name in data["videos"]])
        unknown = sorted(set(only) - set(names.tolist()))
        if unknown:
            raise ValueError(f"not among the test videos that gave a token: {unknown}")
        counted = counted & np.isin(names[data["video"].astype(np.int64)], sorted(set(only)))
        if not counted.any():
            raise ValueError("no token left: name at least one test video")
        moving = moving & counted
    videos = np.unique(data["video"][counted])
    k = len(CANDIDATE_FRAMES)
    per_video = np.zeros((len(videos), len(cells), k), dtype=np.int64)
    for v, video in enumerate(videos):
        rows = moving & (data["video"] == video)
        for c in range(len(cells)):
            per_video[v, c] = np.bincount(data["choice"][rows, c], minlength=k)
    pair = np.array([cell["pair"] for cell in cells], dtype=np.float64)
    dial = np.array([cell["dial"] for cell in cells], dtype=np.float64)

    table = []
    total = per_video.sum(axis=0)
    for c, cell in enumerate(cells):
        n = int(total[c].sum())
        expected = CANDIDATE_FRAMES.index(cell["expected"])
        shown = CANDIDATE_FRAMES.index(cell["pair"]) if cell["pair"] in CANDIDATE_FRAMES else None
        table.append(
            {
                **cell,
                "tokens": n,
                "median_frames": _median_candidate(total[c]),
                "share_expected": float(total[c, expected] / n) if n else None,
                "share_shown": float(total[c, shown] / n) if n and shown is not None else None,
                "median_margin": float(np.median(data["margin"][moving, c].astype(np.float64))) if n else None,
                "histogram": total[c].tolist(),
                "mean_distance": data["distance"][c].tolist(),
            }
        )

    true_time = dial == 1.0
    fitted = next(row for row in table if row["pair"] == CANONICAL_FRAMES and row["dial"] == 1.0)
    report = {
        "tokens": int(counted.sum()),
        "moving_tokens": int(moving.sum()),
        "valid": bool(fitted["share_expected"] is not None and fitted["share_expected"] >= VALID_SHARE),
        "share_at_fitted_cell": fitted["share_expected"],
        "cells": table,
        "r1": _bootstrap_slope(
            per_video[:, true_time], np.log2(pair[true_time] / FPS), np.zeros(true_time.sum()), n_boot, seed
        ),
        "r2": None,
        "r2_all_cells": None,
        "tokens_per_video": {
            str(data["videos"][int(video)]): int(per_video[v, 0].sum()) for v, video in enumerate(videos)
        },
    }
    if (~true_time).any():
        on_grid = np.array([cell["on_grid"] for cell in cells])
        report["r2"] = _bootstrap_slope(per_video[:, on_grid], -np.log2(dial[on_grid]), pair[on_grid], n_boot, seed)
        report["r2_all_cells"] = _bootstrap_slope(per_video, -np.log2(dial), pair, n_boot, seed)
    return report


def raw_arrays(data):
    """What `analyse` was computed from, for a later reanalysis without the
    encoders: one row per scored token."""
    layout = data.get("layout", DEFAULT)
    clip = {"clip": data["clip"].astype(np.int32)} if data.get("clip") is not None else {}
    return {
        "layout": np.array([layout.n_tokens, layout.stride, int(layout.alone)], dtype=np.int16),
        "video": data["video"].astype(np.int16),
        "videos": np.array(data["videos"]),
        "position": data["position"].astype(np.int8),
        **clip,
        "motion": data["motion"].astype(np.float32),
        "choice": data["choice"],
        "margin": data["margin"],
        "pair": np.array([cell["pair"] for cell in data["cells"]], dtype=np.int16),
        "dial": np.array([cell["dial"] for cell in data["cells"]], dtype=np.float32),
        "candidate_frames": np.array(CANDIDATE_FRAMES, dtype=np.int16),
    }


def from_arrays(arrays):
    """The reverse of `raw_arrays`: what `analyse` needs, from a saved
    `_tokens.npz`.  The mean distances were not saved and come back as NaN.
    "position" and "clip" are None for a file written before they were
    saved (see `token_layout`); such a file is of the default layout."""
    layout = DEFAULT
    if "layout" in arrays:
        n_tokens, stride, alone = (int(v) for v in arrays["layout"])
        layout = check_layout(Layout(n_tokens, stride, bool(alone)))
    known = {(cell["pair"], cell["dial"]): cell for cell in settings(True, layout)}
    cells = []
    for pair, dial in zip(arrays["pair"].tolist(), arrays["dial"].tolist()):
        key = (int(pair), float(dial))
        if key not in known:
            raise ValueError(f"the file holds a cell this code does not run: pair {pair}, dial {dial}")
        cells.append(known[key])
    if tuple(int(k) for k in arrays["candidate_frames"]) != CANDIDATE_FRAMES:
        raise ValueError("the file was written with other candidate pairs")
    return {
        "cells": cells,
        "layout": layout,
        "video": np.asarray(arrays["video"]),
        "videos": [str(name) for name in arrays["videos"]],
        "position": np.asarray(arrays["position"]) if "position" in arrays else None,
        "clip": np.asarray(arrays["clip"]) if "clip" in arrays else None,
        "motion": np.asarray(arrays["motion"]),
        "choice": np.asarray(arrays["choice"]),
        "margin": np.asarray(arrays["margin"]),
        "distance": np.full((len(cells), len(CANDIDATE_FRAMES)), np.nan),
    }


def token_layout(video, videos, lengths, layout=DEFAULT):
    """The ("position", "clip") of every row of a saved file that lacks
    them, rebuilt from the number of frames of each test video (`lengths`:
    name -> frames).  The rows of a video are its clips in order, each clip
    its scored tokens in order, each token its patches; refused when the row
    counts do not fit that."""
    video = np.asarray(video).astype(np.int64)
    out = np.full(len(video), -1, dtype=np.int8)
    clip = np.full(len(video), -1, dtype=np.int32)
    patches = None
    n_clips = 0
    for v, name in enumerate(videos):
        rows = np.flatnonzero(video == v)
        n_frames = int(lengths[str(name)])
        kept = [np.flatnonzero(scored_tokens(s, n_frames, layout)) for s in clip_starts(n_frames, layout)]
        kept = [k for k in kept if len(k)]
        tokens = np.concatenate(kept or [np.zeros(0, dtype=np.int64)])
        if not len(rows) or not len(tokens) or len(rows) % len(tokens):
            raise ValueError(f"{name}: {len(rows)} rows do not fit a video of {n_frames} frames")
        if not np.array_equal(rows, np.arange(rows[0], rows[0] + len(rows))):
            raise ValueError(f"{name}: its rows are not in one block")
        per_token = len(rows) // len(tokens)
        patches = per_token if patches is None else patches
        if per_token != patches:
            raise ValueError(f"{name}: {per_token} patches per token, {patches} in the videos before it")
        out[rows] = np.repeat(tokens, per_token)
        clip[rows] = np.repeat(np.concatenate([np.full(len(k), n_clips + i) for i, k in enumerate(kept)]), per_token)
        n_clips += len(kept)
    if (out < 0).any():
        raise ValueError("some rows belong to no named video")
    return out, clip


def token_positions(video, videos, lengths, layout=DEFAULT):
    """The "position" part of `token_layout`."""
    return token_layout(video, videos, lengths, layout)[0]


# Where a token sits in its clip.  The last token is the only one with no
# later token in the clip, so the frame 0.25 s after its first frame, the
# second half of its target, is not among the frames the student was shown
# (for a pair shorter than 0.25 s).  For every other token that frame is the
# first frame of the next token.
def places(n_tokens=N_TOKENS):
    """((name, position -> bool rows), ...); nothing for a clip too short to
    have a middle."""
    if n_tokens < 3:
        return ()
    return (
        ("first token", lambda position: position == 0),
        ("middle tokens", lambda position: (position > 0) & (position < n_tokens - 1)),
        ("last token", lambda position: position == n_tokens - 1),
    )


PLACES = places()


def in_clips_with_a_last_token(position, clip, n_tokens=N_TOKENS):
    """bool [rows]: rows of the clips whose last token was scored.  The last
    token is scored in fewer clips than the others (its longest candidate
    pair must exist), so a comparison of places is fair only inside these."""
    position, clip = np.asarray(position), np.asarray(clip)
    return np.isin(clip, np.unique(clip[position == n_tokens - 1]))


def video_names(lines):
    """Video names from the lines of a list file: one name per line (DAVIS
    `ImageSets/2016/val.txt`), or paths that hold the name as the folder of a
    frame (`/JPEGImages/480p/bear/00000.jpg ...`)."""
    names = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        pieces = [piece for piece in parts[0].strip("/").split("/") if piece]
        name = pieces[-2] if len(pieces) > 1 and "." in pieces[-1] else pieces[-1]
        if name not in names:
            names.append(name)
    return names


def format_table(report):
    lines = [
        f"{report['moving_tokens']} moving tokens of {report['tokens']} scored",
        f"at the cell the map was fitted on, {100 * (report['share_at_fitted_cell'] or 0):.0f}% read 0.25 s: "
        + ("the readings can be used" if report["valid"] else "TOO FEW, the slopes below mean nothing"),
        "pair s |  dial | should read s | median read s | share at should | share at the pair shown | margin",
    ]
    for cell in report["cells"]:
        median = "-" if cell["median_frames"] is None else f"{cell['median_frames'] / FPS:.3f}"
        share = lambda value: "    -" if value is None else f"{100 * value:5.1f}"  # noqa: E731
        lines.append(
            f" {cell['pair'] / FPS:.3f} | {cell['dial']:5.2f} |         {cell['expected'] / FPS:.3f} |"
            f"         {median} |           {share(cell['share_expected'])} |                   {share(cell['share_shown'])} |"
            f"   {cell['median_margin']:.2f}" + ("" if cell["on_grid"] else "  (off the frame grid)")
        )
    r1 = report["r1"]
    lines.append(
        f"R1  slope of the reading against the pair shown: {r1['value']:+.2f} "
        f"[{r1['low']:+.2f}, {r1['high']:+.2f}]   (speed code 0, displacement code 1)"
    )
    if report["r2"] is None:
        lines.append("R2  not run: this encoder takes no time")
    else:
        r2, every = report["r2"], report["r2_all_cells"]
        lines.append(
            f"R2  slope of the reading against the clock: {r2['value']:+.2f} "
            f"[{r2['low']:+.2f}, {r2['high']:+.2f}]   (follows the clock 1, the content 0)"
        )
        lines.append(f"    with the cells off the frame grid: {every['value']:+.2f} [{every['low']:+.2f}, {every['high']:+.2f}]")
    return "\n".join(lines)

