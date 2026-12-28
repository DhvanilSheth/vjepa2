# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What the figures of the paper are drawn from: nothing here is a test, and no number of a table comes from it.

`run pointtrack-pictures` takes the tokens `pointtrack-future` kept of an encoder and writes one small file:
  scenes   frames with annotated points, drawn at random (`drawn`), the speed that the test's own probe reads from
           every patch of each at every gap, and the first three directions of the tokens of the still frame, for a
           picture of what the tokens tell apart;
  plane    where the motion part of the tokens of many points lies at every gap (`plane`), to see what changing the
           gap alone does to a point; and `course`, the same points where a probe puts them.
The same points and scenes are taken for every encoder, so that their pictures can stand side by side."""

import numpy as np

from evals.input_format_study import pointtrack

POINTS, KEPT = 3000, 4  # points of the plane; directions kept of it


def drawn(videos, number, min_points, seed=0, tries=200):
    """[(video, frame)]: scenes of `number` different videos, drawn one seed after another (`figure_sample`)."""
    found = []
    for one in range(seed, seed + tries):
        name, frame = pointtrack.figure_sample(videos, one, min_points)
        if name not in [video for video, _ in found]:
            found.append((name, frame))
        if len(found) == number:
            break
    return found


def directions(x, keep):
    """(mean [D], directions [D, keep], the share of the variance along each).  x [n, D].  The sign of a direction is
    set so that its largest number is over 0: a direction has none of its own."""
    x = np.asarray(x, dtype=np.float64)
    middle = x.mean(axis=0)
    spread, along = np.linalg.eigh((x - middle).T @ (x - middle) / len(x))
    along, share = along[:, ::-1][:, :keep], spread[::-1][:keep] / max(spread.sum(), 1e-12)
    along = along * np.sign(along[np.abs(along).argmax(axis=0), np.arange(along.shape[1])])
    return middle, along, share


def plane(x, video, points=POINTS, keep=KEPT, seed=0):
    """The motion part of a token is the token less that of the last frame shown twice.  An encoder that is told the
    time adds the same vector to every token of a gap; that says nothing of any point, and it is taken out as the mean
    of the gap, for every encoder, and its size is given.  The directions of most variance are found over every row at
    every gap; the points kept are drawn, as many from each video as there are to be had.  x {gap: [rows, D]}, with
    pointtrack.STATIC.  Returns {"plane" [points, gaps, keep], "plane_share" [keep], "plane_row" [points], and by gap,
    in all directions: "plane_wide", how far the points lie from the mean of the gap (root mean square), and
    "plane_shift", how far that mean lies from the mean at the last gap}."""
    gaps = list(pointtrack.PAIR_FRAMES)
    draw = np.random.default_rng(seed)
    turn = np.empty(len(video), dtype=np.int64)  # the how-many-th of its video a row is, in an order drawn
    for one in np.unique(video):
        some = np.flatnonzero(video == one)
        turn[some] = draw.permutation(len(some))
    row = np.sort(np.lexsort((draw.random(len(video)), turn))[:points])
    moving = {gap: x[gap] - x[pointtrack.STATIC] for gap in gaps}
    middle = {gap: moving[gap].mean(axis=0, dtype=np.float64) for gap in gaps}
    moving = {gap: moving[gap] - middle[gap].astype(np.float32) for gap in gaps}
    _, along, share = directions(np.concatenate([moving[gap] for gap in gaps]), keep)
    return {
        "plane": np.stack([moving[gap][row] @ along for gap in gaps], axis=1).astype(np.float32),
        "plane_share": share,
        "plane_row": row,
        "plane_wide": np.array([np.sqrt((moving[gap].astype(np.float64) ** 2).sum(axis=1).mean()) for gap in gaps]),
        "plane_shift": np.array([np.linalg.norm(middle[gap] - middle[gaps[-1]]) for gap in gaps]),
    }


def course(x, dx, dy, fold, row):
    """[rows picked, gaps, 2]: which way and how far each point goes, read from its token at every gap by one linear
    probe that is fitted at CANONICAL_FRAMES apart on other videos, as the test's own is.  The length is log2 of 1 and
    the pixels in 0.25 s, so that a point that stands still is at the middle.  x {gap: [rows, D]}.  row: the rows
    picked.  NaN where no probe is fitted."""
    gaps, long = list(pointtrack.PAIR_FRAMES), np.hypot(dx, dy)
    target = np.stack([dx, dy], axis=1) * (np.log2(1 + long) / np.maximum(long, 1e-9))[:, None]
    out = np.full((len(row), len(gaps), 2), np.nan, dtype=np.float32)
    for test, validation, train in pointtrack._folds(fold, pointtrack.N_FOLDS):
        mine = test[row]
        predict, _ = pointtrack._readout(x[pointtrack.CANONICAL_FRAMES], target, train, validation)
        for g, gap in enumerate(gaps):
            out[mine, g] = predict(x[gap][row[mine]])
    return out


def same_tokens(fresh, kept, most=0.05):
    """Refuses when tokens just made are not those that were kept: other weights, or another size, under one name.
    [n, D] each.  `most`: how far apart they may be, as a part of their length; the median over the tokens is taken."""
    fresh, kept = np.asarray(fresh, dtype=np.float64), np.asarray(kept, dtype=np.float64)
    off = np.median(np.linalg.norm(fresh - kept, axis=1) / np.linalg.norm(kept, axis=1))
    if not off <= most:
        raise SystemExit(f"the tokens kept are not those of this encoder at this size: {off:.3f} of a length apart")
    return float(off)


def looks(tokens):
    """[P, 3] in 0 to 1: the tokens of one frame along their first three directions, each stretched between its 2nd
    and 98th percentile."""
    middle, along, _ = directions(tokens, 3)
    at = (np.asarray(tokens, dtype=np.float64) - middle) @ along
    low, high = np.percentile(at, [2, 98], axis=0)
    return ((at - low) / np.maximum(high - low, 1e-12)).clip(0, 1).astype(np.float32)
