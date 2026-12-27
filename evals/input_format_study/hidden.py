# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Is a thing still in the token of a place that is covered, and does it come from older frames?  (M5 and M3 of
V3_STRING/D11_DESIGN.md.)

A point people marked is at a place at frame s.  An encoder is shown the frames before s, `STEP_S` apart, and s with a
grey block over that place.  Nothing is trained and no readout is fitted: the token under the block is held against
the token the same encoder gives for s with nothing covered.

  M5-A  the last frame is covered; clips of 2, 3, 4 and 8 frames.
  M5-B  the last two are; clips of 3, 4 and 8.

The block is `SIDE` patches a side, on whole patches, and lies at random about the point, which is never in its outer
ring: the place of the block says no more than that.  It is the same for every clip of a row.  The shortest clip of
each kind has seen the frame in which the point was last clear, so that copying what was there is open to every clip,
and what a clip of 8 has over it comes from older frames.

THE NUMBERS, of every row.  With m(q) the token under the block at patch q and c the clear token of the point's patch,
both of length 1:
  margin   m(point) . c, less the mean of m(q) . c over the other patches of the block.  Is it there and not elsewhere?
           0 for tokens that say nothing of what is behind the block.
  shift    m(point) . c less m(where it was last clear) . c, for a point that has left its patch and whose old patch is
           in the block too.  Over 0: its look went with it.
  copied   the margin of what copying gives: the clear tokens of the last clear frame at those same patches.
A thing is larger than a patch, so that copying has a margin on points that moved as well.  An encoder that copies
better in a longer clip gains by it with no older frame used for where the thing went: what tells the two apart is the
gain in `shift`.
A token says where in the picture it is as well.  That is no memory, and it is taken off first: from every covered
token the mean covered token of its patch over the OTHER videos in clips of that kind, and from every clear one the
mean clear token of its patch over the other videos.  Left in, tokens that know nothing have a margin of 0.5 where the
place is as strong as the look.  The mean clear token is over whole frames of each video and not over the rows: on
DAVIS a fifth of the rows or so have a patch that no other video's rows have, and would be left with nothing.

Points that moved a patch or more since they were last clear and points that moved under a quarter are never put
together: what stands still is given by copying the ground.

THE SIZE OF MOTION (M3), of points that move: how far the point's token lies from itself when the frame before is
replaced by the frame itself, over how far tokens of different points lie from each other.  A model that meets a loss
by making motion small shows it here; a readout, which can turn a small signal up, may not.
"""

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import follow

STEP_S = 0.25  # seconds between the frames of a clip
SIDE = 6  # patches a side of the block
MOVED, STILL = 1.0, 0.25  # patches: a row at or over the one, under the other; between them it is in neither
KINDS = tuple(("A", 1, length) for length in (2, 3, 4, 8)) + tuple(("B", 2, length) for length in (3, 4, 8))
LONGEST = max(length for _, _, length in KINDS)
MOST = 150  # rows of a video at most, drawn at random
SHORTEST = {"A": 2, "B": 3}  # the clip each kind's longest is held against
LEAST = 30  # rows under which a gain is not read


def pick_rows(tracks, seen, step, size, patch, every, rng):
    """Rows of one video: {"point", "frame", "corner" [n, 2] (row, column) of the block, "at", "was" (A), "was2" (B)
    [n, 2] patches (row, column), "moved", "moved2" patches}, or None.  tracks [points, T, 2] pixels of the square."""
    grid, before = size // patch, (LONGEST - 1) * step
    frames = np.arange(before, tracks.shape[1])
    frames = frames[(frames - before) % every == 0]
    if len(frames) == 0:
        return None
    clear = seen[:, frames] & seen[:, frames - step] & seen[:, frames - 2 * step]
    point, index = np.nonzero(clear)
    frame = frames[index]

    def cell(place):  # (row, column) of pixels (x, y)
        return np.minimum(place[:, ::-1] // patch, grid - 1).astype(int)

    here, once, twice = (tracks[point, frame - back * step] for back in (0, 1, 2))
    at = cell(here)
    inside = ((at >= 1) & (at < grid - 1)).all(axis=1)  # else it would be in the outer ring of any block
    order = rng.permutation(np.flatnonzero(inside))[:MOST]
    order.sort()
    if len(order) == 0:
        return None
    at = at[order]
    # the block's corner, so that the point is in it and not in its outer ring, and the block in the picture
    low, high = np.maximum(at - (SIDE - 2), 0), np.minimum(at - 1, grid - SIDE)
    corner = low + np.floor(rng.uniform(size=at.shape) * (high - low + 1)).astype(int)
    return {
        "point": point[order],
        "frame": frame[order],
        "corner": corner,
        "at": at,
        "was": cell(once)[order],
        "was2": cell(twice)[order],
        "moved": np.linalg.norm(here - once, axis=1)[order] / patch,
        "moved2": np.linalg.norm(here - twice, axis=1)[order] / patch,
    }


def covered_clips(frames, rows, some, length, covered, step, patch):
    """[n, 3, length, H, W]: the clips of rows `some` with the block grey in the last `covered` frames."""
    index = rows["frame"][some][:, None] - np.arange(length - 1, -1, -1)[None] * step
    clip = frames[torch.as_tensor(index, device=frames.device)].transpose(1, 2).clone()
    for i, (top, left) in enumerate(rows["corner"][some] * patch):
        clip[i, :, length - covered :, top : top + SIDE * patch, left : left + SIDE * patch] = 0.0
    return clip


def under_the_block(encode, frames, rows, length, covered, step, patch, batch_size):
    """[n, SIDE^2, D] on the CPU at half precision: the tokens of the last frame's covered patches.  encode(clip [b, 3,
    L, H, W], frames back from the last [L]) -> [b, P, D], the tokens of the last frame."""
    grid, out = frames.shape[-1] // patch, []
    back = np.arange(length - 1, -1, -1) * step
    for i in range(0, len(rows["frame"]), batch_size):
        some = np.arange(i, min(i + batch_size, len(rows["frame"])))
        tokens = encode(covered_clips(frames, rows, some, length, covered, step, patch), back)
        out.append(_of_block(tokens, rows["corner"][some], grid).half().cpu())
    return torch.cat(out)


def _of_block(tokens, corner, grid):
    """tokens [n, P, D], corner [n, 2] -> [n, SIDE^2, D], row by row."""
    numbers = _numbers(corner, grid).to(tokens.device)
    return torch.gather(tokens, 1, numbers[:, :, None].expand(-1, -1, tokens.shape[2]))


def _numbers(corner, grid):
    """[n, SIDE^2]: the numbers in the picture of the patches of each block."""
    off = np.arange(SIDE)
    across = (corner[:, 0, None, None] + off[None, :, None]) * grid + corner[:, 1, None, None] + off[None, None]
    return torch.as_tensor(across.reshape(len(corner), -1))


def of_video(encode, alone, frames, tracks, seen, step, patch, every, batch_size, rng):
    """(rows, tokens) of one video, or None.  encode: as in `under_the_block`; alone(numbers of frames, back) -> [n, P,
    D], the tokens of each of those frames after the frame `back` before it (0: after itself)."""
    size = frames.shape[-1]
    grid = size // patch
    rows = pick_rows(tracks, seen, step, size, patch, every, rng)
    if rows is None:
        return None
    tokens = {
        f"{kind}{length}": under_the_block(encode, frames, rows, length, covered, step, patch, batch_size)
        for kind, covered, length in KINDS
    }
    at = torch.as_tensor(rows["at"][:, 0] * grid + rows["at"][:, 1])

    def shown(back_in_time, before=0):
        """The tokens of each row's frame, so many steps back: ([frames, P, D], each once; which of them a row has)."""
        some, which = np.unique(rows["frame"] - back_in_time * step, return_inverse=True)
        return alone(some, before * step).cpu(), torch.as_tensor(which.reshape(-1))

    clear, which = shown(0)
    tokens["clear"] = clear[which, at]
    place = clear.float().mean(dim=0)  # [P, D]: what a clear token of each patch is in this video
    moving, which = shown(0, before=1)
    tokens["after"] = moving[which, at]
    for kind, back in (("A", 1), ("B", 2)):  # what copying gives: the last clear frame at the patches of the block
        last, which = shown(back)
        tokens[f"copied_{kind}"] = last[which[:, None], _numbers(rows["corner"], grid)]
    return rows, {**{key: value.half() for key, value in tokens.items()}, "place": place[None]}


def of_others(tokens, numbers, video, places):
    """Every token less the mean of the tokens of its patch over the OTHER videos (of all of its own patch's, where no
    other video has any).  tokens [n, k, D]; numbers [n, k], the patch of each; video [n]."""
    n, k, dim = tokens.shape
    videos = int(video.max()) + 1
    total, count = torch.zeros(videos, places, dim), torch.zeros(videos, places)
    for v in range(videos):
        mine = torch.as_tensor(video == v)
        its = numbers[mine].reshape(-1)
        total[v].index_add_(0, its, tokens[mine].float().reshape(-1, dim))
        count[v].index_add_(0, its, torch.ones(len(its)))
    every, number = total.sum(dim=0), count.sum(dim=0)
    out = torch.empty(n, k, dim)
    for v in range(videos):
        mine = torch.as_tensor(video == v)
        left, how_many = every - total[v], number - count[v]
        alone = how_many == 0
        mean = torch.where(alone[:, None], every, left) / torch.where(alone, number, how_many).clamp_min(1)[:, None]
        out[mine] = tokens[mine].float() - mean[numbers[mine]]
    return out


def scores(under, clear, at, was, corner):
    """(margin [n], shift [n], NaN where the old patch is this one or lies outside the block).  under [n, SIDE^2, D],
    the tokens of the block; clear [n, D], of the point's patch; at, was [n, 2] patches."""
    alike = torch.einsum("nkd,nd->nk", F.normalize(under, dim=2), F.normalize(clear, dim=1)).numpy().astype(np.float64)
    row = np.arange(len(at))

    def number(place):
        inside = place - corner
        return inside[:, 0] * SIDE + inside[:, 1], ((inside >= 0) & (inside < SIDE)).all(axis=1)

    here, _ = number(at)
    there, inside = number(was)
    own = alike[row, here]
    margin = own - (alike.sum(axis=1) - own) / (SIDE * SIDE - 1)
    gone = inside & (at != was).any(axis=1)
    shift = np.where(gone, own - alike[row, np.where(inside, there, 0)], np.nan)
    return margin, shift


def score(rows, tokens, places):
    """The rows of every video together, with "video" (0, 1, ... in the order of tokens["place"]), and their tokens ->
    the rows and every number of them."""
    grid, video = round(places**0.5), rows["video"]
    numbers = _numbers(rows["corner"], grid)
    at = torch.as_tensor(rows["at"][:, 0] * grid + rows["at"][:, 1])
    place = follow.places(tokens["place"])  # [videos, P, D]: of a clear token, over the other videos
    clear = tokens["clear"].float() - place[torch.as_tensor(video), at]
    out = dict(rows)
    for kind, _, length in KINDS:
        under = of_others(tokens[f"{kind}{length}"], numbers, video, places)
        was = rows["was" if kind == "A" else "was2"]
        margin, shift = scores(under, clear, rows["at"], was, rows["corner"])
        out[f"margin_{kind}{length}"], out[f"shift_{kind}{length}"] = margin, shift
    for kind in ("A", "B"):
        under = tokens[f"copied_{kind}"].float() - place[torch.as_tensor(video)[:, None], numbers]
        out[f"margin_copied_{kind}"], _ = scores(under, clear, rows["at"], rows["at"], rows["corner"])
    return out


def read_hidden(rows, n_boot=1000, seed=0):
    """rows: {"video", "moved", "moved2" [n]; "margin_A8", "shift_A8", ... and "margin_copied_A", "margin_copied_B"
    [n]}.  By kind, over the points that moved and those that did not: every number; the gain of the longest clip over
    the shortest, with 95% and 80% intervals from resampling videos."""
    report = {}
    for kind in ("A", "B"):
        moved = rows["moved" if kind == "A" else "moved2"]
        lengths = [length for one, _, length in KINDS if one == kind]
        report[kind] = {}
        for name, some in (("moving", moved >= MOVED), ("still", moved < STILL)):

            def mean(values, some=some):
                there = some & np.isfinite(values)
                return {**follow._mean(np.where(there, values, 0.0), rows["video"], there, n_boot, seed),
                        "rows": int(there.sum())}  # fmt: skip

            long, short = f"{kind}{max(lengths)}", f"{kind}{SHORTEST[kind]}"
            entry = {
                "rows": int(some.sum()),
                "margin": {str(n): mean(rows[f"margin_{kind}{n}"]) for n in lengths},
                "copied": mean(rows[f"margin_copied_{kind}"]),
                "gain": gain(rows[f"margin_{long}"] - rows[f"margin_{short}"], some, rows["video"], n_boot, seed),
            }
            if name == "moving":
                entry["shift"] = {str(n): mean(rows[f"shift_{kind}{n}"]) for n in lengths}
                entry["shift_gain"] = gain(
                    rows[f"shift_{long}"] - rows[f"shift_{short}"], some, rows["video"], n_boot, seed
                )
            report[kind][name] = entry
    return report


def against(rows, other, n_boot=1000, seed=0):
    """Two models on the same rows: how much more the longest clip has over the shortest in the first than in the
    second, by kind, in `margin` and `shift`, moving points.  Refused if the rows are not the same."""
    for key in ("names", "point", "frame", "corner", "at", "was", "was2"):
        if not np.array_equal(rows[key], other[key]):
            raise ValueError(f"the two were not read on the same rows: {key} differs")
    out = {}
    for kind in ("A", "B"):
        some = rows["moved" if kind == "A" else "moved2"] >= MOVED
        for name in ("margin", "shift"):
            one, two = (
                r[f"{name}_{kind}8"].astype(np.float64) - r[f"{name}_{kind}{SHORTEST[kind]}"] for r in (rows, other)
            )
            out[f"{name}_{kind}"] = gain(one - two, some, rows["video"], n_boot, seed)
    return out


def gain(values, some, video, n_boot, seed):
    """The mean over the rows picked, its 95% interval ("low", "high") and its 80% one ("low80", "high80").  With the
    videos there are they are too narrow: on made-up rows without a gain the 80% one is above 0 in 12 of 100 draws of
    30 videos and 15 of 100 of 18, where 10 are meant, and the 95% one in 5 and 6, where 2.5 are."""
    some = some & np.isfinite(values)
    names, code = np.unique(video[some], return_inverse=True)
    out = {"rows": int(some.sum()), "groups": len(names)}
    if some.sum() < LEAST or len(names) < 2:
        return {**out, **dict.fromkeys(("value", "low", "high", "low80", "high80"), float("nan"))}
    total, count = np.bincount(code, weights=values[some]), np.bincount(code).astype(np.float64)
    picks = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    draws = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    low, low80, high80, high = np.percentile(draws, [2.5, 10, 90, 97.5])
    return {**out, "value": float(total.sum() / count.sum()), "low": float(low), "high": float(high),
            "low80": float(low80), "high80": float(high80)}  # fmt: skip


def motion_size(real, stood, moved, video, n_boot=1000, seed=0):
    """How large motion is in the tokens [n, D] of points that moved a patch or more: the squared distance between the
    token after the frame before (`real`) and after itself (`stood`), over the spread of `real` over those points."""
    some = moved >= MOVED
    if some.sum() < LEAST:
        return {"value": float("nan"), "low": float("nan"), "high": float("nan"), "rows": int(some.sum())}
    real, stood = real[torch.as_tensor(some)].float(), stood[torch.as_tensor(some)].float()
    each = (real - stood).square().sum(dim=1).numpy().astype(np.float64) / float(real.var(dim=0).sum())
    return {**follow._mean(each, video[some], np.ones(len(each), dtype=bool), n_boot, seed), "rows": int(some.sum())}


def format_report(report):
    def span(one):
        if not np.isfinite(one["value"]):
            return "not read"
        return f"{one['value']:+.3f} [{one['low']:+.3f}, {one['high']:+.3f}]"

    lines = []
    for kind, what in (("A", "the last frame covered"), ("B", "the last two covered")):
        for name, entry in report[kind].items():
            lines.append(f"M5-{kind}, {what}, {name} points: {entry['rows']} rows")
            lines.append(
                "   margin, by frames of the clip: "
                + ", ".join(f"{n}: {span(one)}" for n, one in entry["margin"].items())
                + f"; copying gives {span(entry['copied'])}"
            )
            for key, said in (("gain", "margin"), ("shift_gain", "shift")):
                if key in entry:
                    one = entry[key]
                    lines.append(
                        f"   {said} of 8 frames over {SHORTEST[kind]}: {span(one)}, 80% "
                        f"[{one['low80']:+.3f}, {one['high80']:+.3f}], {one['rows']} rows of {one['groups']} videos"
                    )
            if "shift" in entry:
                lines.append("   shift: " + ", ".join(f"{n}: {span(one)}" for n, one in entry["shift"].items()))
    if "motion" in report:
        lines.append(f"M3, the size of motion in the tokens, moving points: {span(report['motion'])}")
    return "\n".join(lines)
