# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The same motion at another frame rate, with no reader (V3_STRING/EVAL_PROTOCOL.md, 2026-12-30, 13 h).

A reader fitted on tokens can be told the gap between the frames.  Two moments that are held against each other cannot.
So: a moving point shown at a gap a asks for the points of OTHER videos, shown at a gap b, whose tokens are most like
its own.  How far off are their speed and direction?

  same     a = b, the mean over the shortest and the longest gap: how well motion is matched at all
  far      the shortest gap against the longest, both ways
  other    every a that is not b
  cost     far less same: what another frame rate costs
  chance   points of other videos at random
  typical  the speed in the middle of all points of other videos, whatever is asked.  Points of ordinary speed are
           less far off than points at random, though nothing was recognised: who is not under this knows no speed

Two ways to match:

  plain    the tokens as they are, every number over its mean and spread over all points and gaps.  No label is used
  aligned  first a linear map from the tokens at a to those at b, fitted on the same points of other videos.  The
           counterpart of telling a reader the gap: it needs no label of motion, but every point at both gaps, and a
           map for every two of them
"""

import numpy as np
import torch

from evals.input_format_study import pointtrack

NEAREST = 10  # points that are taken as alike
LEAST_MOVE = 4.0  # px over the label's span: under it speed in octaves and direction say little
WAYS = ("plain", "aligned")
RIDGES = (1e-3, 1e-2, 1e-1, 1.0)  # of the map, for features of spread 1, times the rows: chosen on videos held out
ERRORS = ("octaves", "degrees")


def moving(rows, least=LEAST_MOVE):
    return np.hypot(rows["dx"], rows["dy"]) >= least


def features(x, gaps, still=None):
    """{gap: [rows, D]} of spread 1 and mean 0 over all rows and gaps; `still`, taken off first, is the token of the
    frame shown twice."""
    x = {gap: np.asarray(x[gap], dtype=np.float32) - (0.0 if still is None else still) for gap in gaps}
    every = np.concatenate([x[gap] for gap in gaps])
    mean, spread = every.mean(axis=0), every.std(axis=0)
    spread = np.where(spread > 1e-6, spread, 1.0)
    return {gap: torch.from_numpy(((value - mean) / spread).astype(np.float32)) for gap, value in x.items()}


def map_between(x, y, strengths):
    """[(W, b)] for every strength: y is near x W + b, by ridge."""
    mean_x, mean_y = x.mean(dim=0), y.mean(dim=0)
    a, b = (x - mean_x).double(), (y - mean_y).double()
    square, both, one = a.T @ a, a.T @ b, torch.eye(x.shape[1], dtype=torch.float64, device=x.device)
    out = []
    for strength in strengths:
        weight = torch.linalg.solve(square + strength * len(x) * one, both).float()
        out.append((weight, mean_y - mean_x @ weight))
    return out


def best_map(x, y, fold):
    """(W, b, strength): the strength is the one that does best on the videos of one fold, fitted on the others; the
    map is then fitted on all of them."""
    out = torch.as_tensor(fold == np.unique(fold)[0], device=x.device)
    tried = map_between(x[~out], y[~out], RIDGES)
    off_by = [float((x[out] @ weight + add - y[out]).square().mean()) for weight, add in tried]
    strength = RIDGES[int(np.argmin(off_by))]
    return (*map_between(x, y, (strength,))[0], strength)


def nearest(ask, among, video_ask, video_among, k=NEAREST, chunk=2048):
    """[asked, k]: the rows of `among` most like each row of `ask` (cosine), none of the same video."""
    among = torch.nn.functional.normalize(among, dim=1)
    out = []
    for i in range(0, len(ask), chunk):
        like = torch.nn.functional.normalize(ask[i : i + chunk], dim=1) @ among.T
        like[video_ask[i : i + chunk, None] == video_among[None]] = -torch.inf
        value, index = like.topk(k, dim=1)
        if not torch.isfinite(value).all():
            raise ValueError(f"fewer than {k} points of other videos for some")
        out.append(index)
    return torch.cat(out).cpu().numpy()


def off(found, octave, way):
    """(octaves, degrees) [asked]: the median over the points found of how far their speed and direction are off."""
    speed = np.abs(octave[found] - octave[:, None])
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (way[found] - way[:, None])))))
    return np.median(speed, axis=1), np.median(turn, axis=1)


def match(rows, fold, gaps, part="whole", k=NEAREST, device="cpu", seed=0, log=None):
    """rows: "x" {gap: tokens}, "dx", "dy", "video", all of points that move.  fold: [rows], by video, three or more,
    for the maps.  {way: {"octaves", "degrees", "said" (the speed in the middle of the points found, log2 px)}} of
    [rows, asked at, looked for at], "chance" and "typical" of [rows], and "strengths" of the maps."""
    if part not in ("whole", "motion"):
        raise ValueError(f"part is 'whole' or 'motion', got {part!r}")
    x = features(rows["x"], gaps, rows["x"][pointtrack.STATIC] if part == "motion" else None)
    x = {gap: value.to(device) for gap, value in x.items()}
    video = torch.as_tensor(np.asarray(rows["video"]), device=device)
    octave, way = np.log2(np.hypot(rows["dx"], rows["dy"])), np.arctan2(rows["dy"], rows["dx"])
    n, g = len(octave), len(gaps)
    out = {name: {error: np.full((n, g, g), np.nan) for error in (*ERRORS, "said")} for name in WAYS}
    out["strengths"] = []
    for i, a in enumerate(gaps):
        for j, b in enumerate(gaps):
            near = nearest(x[a], x[b], video, video, k)
            for error, value in zip((*ERRORS, "said"), (*off(near, octave, way), np.median(octave[near], axis=1))):
                out["plain"][error][:, i, j] = value
            if a != b:
                mapped = torch.empty_like(x[a])
                for held_out in np.unique(fold):  # a point is mapped by what other videos say
                    here = torch.as_tensor(fold == held_out, device=device)
                    weight, add, strength = best_map(x[a][~here], x[b][~here], fold[fold != held_out])
                    mapped[here] = x[a][here] @ weight + add
                    out["strengths"].append(strength)
                near = nearest(mapped, x[b], video, video, k)
            # at one gap there is nothing to map
            for error, value in zip((*ERRORS, "said"), (*off(near, octave, way), np.median(octave[near], axis=1))):
                out["aligned"][error][:, i, j] = value
        if log is not None:
            log(f"{part}: asked at a gap of {a}")
    draw, other, middle = np.random.default_rng(seed), np.empty((n, k), dtype=int), np.empty(n)
    where = np.asarray(rows["video"])
    for one in np.unique(where):
        here, beside = np.flatnonzero(where == one), np.flatnonzero(where != one)
        other[here] = draw.choice(beside, size=(len(here), k))
        middle[here] = np.median(octave[beside])
    out["chance"] = dict(zip(ERRORS, off(other, octave, way)))
    out["typical"] = np.abs(middle - octave)
    return out


def parts_of(errors):
    """{"same", "other", "far", "cost"} [rows] of errors [rows, gaps, gaps]."""
    g = errors.shape[1]
    diagonal = np.eye(g, dtype=bool)
    same, far = (errors[:, 0, 0] + errors[:, -1, -1]) / 2, (errors[:, 0, -1] + errors[:, -1, 0]) / 2
    return {"same": same, "other": errors[:, ~diagonal].mean(axis=1), "far": far, "cost": far - same}


def read(found, video, n_boot=1000, seed=0):
    """Every number as the mean over videos of a video's mean, with an interval over videos."""
    mean = lambda values: pointtrack._video_mean(values, video, n_boot, seed)
    out = {way: {e: {key: mean(v) for key, v in parts_of(found[way][e]).items()} for e in ERRORS} for way in WAYS}
    out["chance"] = {error: mean(found["chance"][error]) for error in ERRORS}
    out["typical"] = mean(found["typical"])
    for way in WAYS:  # point by point: under 0, what is found at another frame rate says something of the speed
        out[way]["octaves"]["over_typical"] = mean(parts_of(found[way]["octaves"])["far"] - found["typical"])
    return out


def against(one, other, video, n_boot=1000, seed=0):
    """`other` less `one`, point by point, both on the same rows: {error: {part: number}} of two [rows, gaps, gaps]."""
    out = {}
    for error in ERRORS:
        a, b = parts_of(one[error]), parts_of(other[error])
        out[error] = {key: pointtrack._video_mean(b[key] - a[key], video, n_boot, seed) for key in a}
    return out


def _span(one, digits):
    return f"{one['value']:.{digits}f} [{one['low']:.{digits}f}, {one['high']:.{digits}f}]"


def format_report(report, gaps):
    lines = [f"off in speed (octaves) and direction (degrees); far: gaps of {gaps[0]} and {gaps[-1]} frames"]
    for part, its in report.items():
        for name in WAYS:
            for error, digits in zip(ERRORS, (2, 0)):
                row = "  ".join(f"{key} {_span(its[name][error][key], digits)}" for key in ("same", "far", "cost"))
                lines.append(f"{part:6s} {name:7s} {error:7s} {row}")
            lines.append(f"{part:6s} {name:7s} far less typical {_span(its[name]['octaves']['over_typical'], 2)}")
        speed, turn = (its["chance"][error]["value"] for error in ERRORS)
        lines.append(f"{part:6s} by chance {speed:.2f} and {turn:.0f}; typical {_span(its['typical'], 2)}")
    return "\n".join(lines)


def format_against(found):
    lines = ["the other less the one, on the same points: under 0 the other is less far off"]
    for part, ways in found.items():
        for way, its in ways.items():
            for error, digits in zip(ERRORS, (2, 0)):
                row = "  ".join(f"{key} {_span(its[error][key], digits)}" for key in ("same", "far", "cost"))
                lines.append(f"{part:6s} {way:18s} {error:7s} {row}")
    return "\n".join(lines)
