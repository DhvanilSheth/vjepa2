# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Does a state that holds speed help to say where things go next, when the frame rate is another?

A state that holds how FAR a thing moved between two frames does not say where it will be h seconds later: that hangs
on the time between the frames, which the state does not hold.  One that holds how FAST it moves does.  Here this is
asked of real video, with points people marked.

A small network is given the frozen token of a moving point at frame s, made from a clip that ends at s, and a time h,
and says how far and which way the point goes from s to h later.  It is fitted on clips with ONE time between the
frames and tested at the others, on videos it was not fitted on.  Nothing of the encoder is trained.  An encoder that
takes the times of its frames is told them, as any video file has them; the network after it is told nothing of them
but where that is said.  So what is compared is telling the encoder with telling every user of its features.

WAYS OF FITTING:
  one        at one gap, and told nothing of it: a predictor that was built at one frame rate.
  told       at every gap, and told which: what somebody who knows the gap can have of these tokens.
  corrected  `one`, its answer times fitted gap / gap shown.  It multiplies the noise as well: a weak rival.
  still      on the token of the last frame shown twice, which holds no motion (pairs only): what the look of a point
             and the drift of all points give.  Only skill over this is of motion.

WHAT IS READ, for every way and every gap shown in the test ("drawn": a gap drawn for every row):
  skill   1 less the error of the network over the error of saying that nothing moves, both summed over rows and
          horizons.  1: every point is found; 0: no better than standing still; under 0: worse.  Long moves count more.
  cost    `told` less `one`: what is lost by a predictor that meets a frame rate it was not built at.  THE CLAIM IS ON
          THIS.  An encoder that is only better at every gap has more skill and not less of a cost.
  length  how long the moves it foretells are, over those for the same points at the gap it was fitted on (median, a
          factor).  A clean state of distance gives gap / fitted gap and one of speed 1; but so does a state with no
          motion at all: to be read only where the skill is over that of `still`.
Every network is fitted from SEEDS starts, and errors are means over them: from one start alone the skill moves by up
to 0.08 on 30 videos.

REFERENCES, from the tracks and with no encoder: `speed`, the move of the last quarter second carried on at its pace,
whatever gap is shown; `distance`, the same times gap / fitted gap, which is what a state of distance makes of it.
How far the two are apart is about what can be shown on these tracks.  The pace is not taken from the move over the
gap itself: over one frame that is mostly the hand of who drew the track, which an encoder does not see.

Rows: points that moved 2 px or more in the quarter second BEFORE s (nothing of what comes after picks a row), seen at
s + h.  A video is in one part only: fitted on, stopped by, or tested."""

import numpy as np
import torch
import torch.nn as nn

from evals.input_format_study import pointtrack

HORIZONS = (2, 4, 6)  # frames ahead that are asked for
TRAINED = 4  # frames between the two of a pair in training, where not said otherwise
WAYS = ("one", "told", "corrected", "still")
REFERENCES = ("speed", "distance")
DRAWN = "drawn"
SEEDS = 5
PATCH = 16.0
WIDTH, STEPS, BATCH, LOOK_EVERY, PATIENCE = 256, 3000, 1024, 100, 5


def what_comes(square, seen, point, frame, horizons=HORIZONS):
    """(moves [rows, horizons, 2] px from `frame` to so many frames later, there [rows, horizons] whether the point is
    seen then).  square [points, T, 2]; seen [points, T]."""
    point, frame = np.asarray(point, dtype=np.int64), np.asarray(frame, dtype=np.int64)
    moves, there = np.zeros((len(point), len(horizons), 2)), np.zeros((len(point), len(horizons)), dtype=bool)
    for i, ahead in enumerate(horizons):
        if ahead < 1:
            raise ValueError(f"{ahead} frames ahead: 1 or more")
        inside = np.flatnonzero(frame + ahead < square.shape[1])
        then = frame[inside] + ahead
        there[inside, i] = seen[point[inside], then]
        moves[inside, i] = square[point[inside], then] - square[point[inside], frame[inside]]
    moves[~there] = 0.0
    return moves, there


class Foretells(nn.Module):
    """(token, seconds ahead, and, where it is told, the gap) -> the move, in patches."""

    def __init__(self, dim, told, width=WIDTH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1 + int(told), width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(width, 2),
        )  # fmt: skip

    def forward(self, *given):
        return self.net(torch.cat(given, dim=1))


def _off(said, true):
    return (said - true).square().sum(dim=1).add(1e-8).sqrt()


def fit(x, gaps, moves, there, train, stop, horizons, told, seed, device, steps=STEPS):
    """A network fitted on rows `train` and stopped by rows `stop`, shown each of them at `gaps`.
    x {gap: [rows, D]}.  Returns (say(tokens [n, D], horizon's index, gap) -> [n, 2] px, {"step" kept, "loss" of the
    rows it was stopped by, "last" step taken})."""
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    first = np.concatenate([x[gap][train] for gap in gaps])
    middle = torch.as_tensor(first.mean(axis=0), device=device)
    spread = torch.as_tensor(first.std(axis=0), device=device).clamp_min(1e-6)
    ahead = [h / pointtrack.CANONICAL_FRAMES for h in horizons]

    def given(tokens, h, gap):  # h, gap: arrays, one a row
        parts = [(torch.as_tensor(tokens, device=device) - middle) / spread]
        parts.append(torch.as_tensor(np.array(ahead, dtype=np.float32)[h], device=device)[:, None])
        if told:
            parts.append(torch.as_tensor(np.log2(np.asarray(gap, dtype=np.float32)), device=device)[:, None])
        return parts

    def every(rows):
        """(row, horizon's index) of all that can be asked of these rows."""
        at, h = np.nonzero(there[rows])
        return rows[at], h

    def batch(rows, h, gap):
        tokens = np.empty((len(rows), len(middle)), dtype=np.float32)
        for one in gaps:
            tokens[gap == one] = x[one][rows[gap == one]]
        return given(tokens, h, gap), torch.as_tensor(moves[rows, h] / PATCH, dtype=torch.float32, device=device)

    fits, stops = every(np.flatnonzero(train)), every(np.flatnonzero(stop))
    if not len(fits[0]) or not len(stops[0]):
        raise ValueError("no row to fit on or to stop by")
    net = Foretells(len(middle), told).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pick = draw.permutation(len(stops[0]))[: 8 * BATCH]
    held = batch(stops[0][pick], stops[1][pick], np.array(gaps)[draw.integers(0, len(gaps), len(pick))])
    best, kept, waited, at = float("inf"), None, 0, 0
    for step in range(steps):
        pick = draw.integers(0, len(fits[0]), BATCH)
        inputs, true = batch(fits[0][pick], fits[1][pick], np.array(gaps)[draw.integers(0, len(gaps), BATCH)])
        optimizer.zero_grad()
        _off(net(*inputs), true).mean().backward()
        optimizer.step()
        if (step + 1) % LOOK_EVERY == 0 or step + 1 == steps:
            net.eval()
            with torch.no_grad():
                now = float(_off(net(*held[0]), held[1]).mean())
            net.train()
            waited += 1
            if now < best:
                best, waited, at = now, 0, step + 1
                kept = {key: value.clone() for key, value in net.state_dict().items()}
            if waited >= PATIENCE:
                break
    if kept is None:
        raise ValueError("the error of the network is not a number")
    net.load_state_dict(kept)
    net.eval()

    def say(tokens, h, gap):
        with torch.no_grad():
            n = len(tokens)
            return PATCH * net(*given(tokens, np.full(n, h), np.full(n, gap))).cpu().double().numpy()

    return say, {"step": at, "loss": best, "last": step + 1}


def foretell(rows, moves, there, fold, trained=TRAINED, horizons=HORIZONS, seed=0, device="cpu", steps=STEPS,
             seeds=SEEDS, log=None):  # fmt: skip
    """{"said" [starts, rows, (one, told, still), gaps, horizons, 2] px, "gap" [rows] the index of the gap drawn for
    each, "fits" of every network}.  rows["x"] {gap: [rows, D]}, and at STATIC the still token, if there is one.
    fold [rows], of each row's video.  What no network said is NaN."""
    gaps, x = list(pointtrack.PAIR_FRAMES), rows["x"]
    if trained not in gaps:
        raise ValueError(f"fitted at {trained} frames, which is not among the gaps {gaps}")
    bad = [gap for gap, tokens in x.items() if not np.isfinite(tokens).all()]
    if bad:
        raise ValueError(f"tokens that are not numbers, at gaps {bad}")
    said, fits = np.full((seeds, len(fold), 3, len(gaps), len(horizons), 2), np.nan), []
    shown = {"one": [trained], "told": gaps, "still": [pointtrack.STATIC]}
    for k, (test, stop, train) in enumerate(pointtrack._folds(fold, pointtrack.N_FOLDS)):
        for start in range(seeds):
            for way, name in enumerate(("one", "told", "still")):
                if name == "still" and pointtrack.STATIC not in x:
                    continue
                say, its = fit(
                    x, shown[name], moves, there, train, stop, horizons, name == "told", seed + 1000 * start, device,
                    steps,
                )  # fmt: skip
                fits.append({"fold": k, "start": start, "way": name, **its})
                for g, gap in enumerate(gaps):
                    gap = pointtrack.STATIC if name == "still" else gap
                    for h in range(len(horizons)):
                        said[start, test, way, g, h] = say(x[gap][test], h, gap)
        if log:
            steps_kept = [one["step"] for one in fits if one["fold"] == k]
            log(f"fold {k + 1}: networks fitted, kept at steps {steps_kept}")
    return {"said": said, "gap": np.random.default_rng(seed + 1).integers(0, len(gaps), len(fold)), "fits": fits}


def _with_drawn(every, gap):
    """[..., rows, ways, gaps, horizons, 2] with one more gap: for every row the one drawn for it."""
    at = np.asarray(gap, dtype=np.int64).reshape((1,) * (every.ndim - 5) + (-1, 1, 1, 1, 1))
    return np.concatenate([every, np.take_along_axis(every, at, axis=-3)], axis=-3)


def errors(found, moves, there, past, trained=TRAINED, horizons=HORIZONS):
    """{"error", "length" [rows, WAYS, gaps and drawn, horizons] px, means over the starts; "by_start" [starts, rows,
    gaps and drawn, horizons], the errors of `one`; "reference" [rows, REFERENCES, gaps and drawn, horizons]; "stays"
    [rows, horizons]}, NaN where the point is not seen.  past [rows, 2]: the move of the quarter second up to s."""
    gaps = np.array(pointtrack.PAIR_FRAMES, dtype=np.float64)
    said, gap = found["said"], found["gap"]
    corrected = said[:, :, 0] * (trained / gaps)[None, None, :, None, None]
    every = _with_drawn(np.stack([said[:, :, 0], said[:, :, 1], corrected, said[:, :, 2]], axis=2), gap)
    ahead = np.array(horizons, dtype=np.float64)[None, None, :, None]
    steady = past[:, None, None] / pointtrack.CANONICAL_FRAMES * ahead
    steady = np.repeat(steady, len(gaps), axis=1)
    tracks = np.stack([steady, steady * (gaps / trained)[None, :, None, None]], axis=1)
    unseen = ~there[:, None, None]

    def off(what):
        return np.where(unseen, np.nan, np.linalg.norm(what - moves[:, None, None], axis=-1))

    away = off(every)
    return {
        "error": away.mean(axis=0), "by_start": away[:, :, 0],
        "length": np.where(unseen, np.nan, np.linalg.norm(every, axis=-1)).mean(axis=0),
        "reference": off(_with_drawn(tracks, gap)),
        "stays": np.where(there, np.linalg.norm(moves, axis=2), np.nan),
    }  # fmt: skip


def _skill(error, stays, video, n_boot, seed):
    """1 less the sum of errors over the sum of standing still, with an interval from resampling videos.  error, stays
    [rows, horizons].  Returns (entry, the draws)."""
    some = np.isfinite(error) & np.isfinite(stays)
    names, code = np.unique(video, return_inverse=True)
    above = np.bincount(code, weights=np.where(some, error, 0.0).sum(axis=1), minlength=len(names))
    below = np.bincount(code, weights=np.where(some, stays, 0.0).sum(axis=1), minlength=len(names))
    picks = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    if not below.sum() > 0:  # nothing moves, or nothing is seen: there is no error to be less than
        return pointtrack._interval(float("nan"), np.array([]), 0), np.full(n_boot, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = 1.0 - above[picks].sum(axis=1) / below[picks].sum(axis=1)
    return pointtrack._interval(1.0 - above.sum() / below.sum(), draws[np.isfinite(draws)], len(names)), draws


def _names():
    return [str(gap) for gap in pointtrack.PAIR_FRAMES] + [DRAWN]


def _cost(its, g, n_boot, seed):
    """`told` less `one` at a gap, and its draws: the same draws of videos for both."""
    (one, a), (told, b) = (
        _skill(its["error"][:, WAYS.index(way), g], its["stays"], its["video"], n_boot, seed)
        for way in ("one", "told")
    )
    return pointtrack._interval(told["value"] - one["value"], b - a, one["groups"]), b - a


def read(rows, trained=TRAINED, horizons=HORIZONS, n_boot=1000, seed=0):
    """rows: `errors`'s, and "video"."""
    gaps = _names()
    home = gaps.index(str(trained))
    out = {"trained": trained, "horizons": list(horizons), "rows": len(rows["video"]), "ways": {}, "references": {}}
    for w, way in enumerate(WAYS):
        if not np.isfinite(rows["error"][:, w]).any():
            continue  # no still token in this layout
        out["ways"][way] = {}
        for g, gap in enumerate(gaps):
            error = rows["error"][:, w, g]
            with np.errstate(divide="ignore", invalid="ignore"):
                factor = rows["length"][:, w, g] / rows["length"][:, w, home]
            out["ways"][way][gap] = {
                "skill": _skill(error, rows["stays"], rows["video"], n_boot, seed)[0],
                "by_horizon": {
                    str(h): _skill(error[:, [i]], rows["stays"][:, [i]], rows["video"], n_boot, seed)[0]
                    for i, h in enumerate(horizons)
                },
                "length": float(np.nanmedian(factor)) if gap != DRAWN else float("nan"),
            }
    for w, name in enumerate(REFERENCES):
        out["references"][name] = {
            gap: _skill(rows["reference"][:, w, g], rows["stays"], rows["video"], n_boot, seed)[0]
            for g, gap in enumerate(gaps)
        }
    out["cost"] = {gap: _cost(rows, g, n_boot, seed)[0] for g, gap in enumerate(gaps)} if "told" in out["ways"] else {}
    out["one_by_start"] = {
        gap: [_skill(one[:, g], rows["stays"], rows["video"], 2, seed)[0]["value"] for one in rows["by_start"]]
        for g, gap in enumerate(gaps)
    }
    return out


HELD = (
    ("one", "one", "one"),
    ("told", "told", "told"),
    ("one over told", "told", "one"),
)  # (name, how the first is read, how the other is)


def against(rows, other, n_boot=1000, seed=0):
    """The other encoder less the first, on the same rows, the intervals from the same draws of videos for both.
    "one", "told": in skill.  "one over told": the other, its predictor told nothing, less the first with one that is
    told the gap.  "cost": how much LESS the other loses at a frame rate its predictor was not built at."""
    for key in ("video", "point", "frame", "gap"):
        if len(rows[key]) != len(other[key]) or not np.array_equal(rows[key], other[key]):
            raise ValueError(f"the rows are not the same ({key}): the same videos, --every, --seed and layout?")
    if not np.array_equal(np.nan_to_num(rows["stays"]), np.nan_to_num(other["stays"])):
        raise ValueError("the rows are not of the same tracks")
    out = {name: {} for name, _, _ in HELD} | {"cost": {}}
    for g, gap in enumerate(_names()):
        for name, a, b in HELD:
            (x, dx), (y, dy) = (
                _skill(its["error"][:, WAYS.index(way), g], its["stays"], its["video"], n_boot, seed)
                for its, way in ((rows, a), (other, b))
            )
            out[name][gap] = pointtrack._interval(y["value"] - x["value"], dy - dx, x["groups"])
        (x, dx), (y, dy) = (_cost(its, g, n_boot, seed) for its in (rows, other))
        out["cost"][gap] = pointtrack._interval(x["value"] - y["value"], dx - dy, x["groups"])
    return out


def _span(one):
    if not np.isfinite(one["value"]):
        return "not read"
    return f"{one['value']:+.3f} [{one['low']:+.3f}, {one['high']:+.3f}]"


def format_report(report):
    lines = [
        f"fitted at a gap of {report['trained']} frames; {report['rows']} rows; skill, over {report['horizons']} "
        "frames ahead"
    ]
    for name, found in report["references"].items():
        lines.append(f"  tracks, {name:<9}" + "   ".join(f"{gap}: {_span(one)}" for gap, one in found.items()))
    for way, found in report["ways"].items():
        for gap, one in found.items():
            lines.append(
                f"  {way:<9} shown {gap:>5}: skill {_span(one['skill'])}   by horizon "
                + ", ".join(f"{h}: {entry['value']:+.3f}" for h, entry in one["by_horizon"].items())
                + (f"   length x {one['length']:.2f}" if np.isfinite(one["length"]) else "")
            )
    for gap, one in report["cost"].items():
        starts = report["one_by_start"][gap]
        lines.append(
            f"  cost      shown {gap:>5}: {_span(one)}   `one` from its {len(starts)} starts {min(starts):+.3f} to "
            f"{max(starts):+.3f}"
        )
    return "\n".join(lines)


def format_against(found):
    return "\n".join(
        f"  {name:<14} shown {gap:>5}: {_span(one)}" for name, its in found.items() for gap, one in its.items()
    )
