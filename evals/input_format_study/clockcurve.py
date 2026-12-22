# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Does a lone token follow its clock less where a point moves little, when
the move is known exactly?  (V3_STRING/EVAL_PROTOCOL.md, section 11.)

On real video the answer of a readout moves too little with the time told
where a point moves by 1 to 2 px between the two frames, and more than it
should from 4 to 11 px (pointtrack.by_motion).  There the move is read off an
annotation, motion is not steady, and slow and fast points sit in different
videos.  Here one still image is moved by an exact number of pixels, the pair
is fed alone, and the encoder is told that 1 to 6 frames lie between the two.

A rendered pair has no time of its own: a move of D px told t frames IS a
speed of D / t.  So no clock is false here, and a code of speed answers
(D, t) as it answers (D k / t, k) for every k, whatever the shape of its
answer.  That gives the response to the clock two divisors:

  response     the clock's effect at one size over how much the readout
               follows the move over ALL sizes: what the real test divides by;
  same change  the clock's effect at one size over what the readout answers
               when the MOVE itself changes by as much, the time told held:
               1 for any code of speed, also for one that hardly tells a slow
               move from a slower one.

A response that is low with a "same change" of 1 is a readout that answers
little to small moves however they come about.  One that is low in both is a
clock that is not followed there.
"""

import numpy as np

from evals.input_format_study import kinematics, pointtrack, probes, stimuli

SIZES = tuple(2.0 ** (half / 2) for half in range(-8, 13))  # px between the two frames: 1/16 to 64 in half octaves
FITTED = (0.5, 32.0)  # px: the sizes a readout is fitted on, both ends included
READ = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # px: the sizes reported
SMALL = 1.0  # px: the slowest third of the pair of 1 frame on both sets of real videos
MIDDLE = (4.0, 8.0)  # px: where the response is highest there
TIMES = tuple(range(1, pointtrack.CANONICAL_FRAMES + 1))  # frames told
PAIRS = tuple(pointtrack.PAIR_FRAMES)  # the time told under which a readout is fitted
STEPS = pointtrack.MOTION_STEPS
MIN_FOLLOWED = 0.1  # octaves per octave: a readout that follows a move by less has no "same change" to speak of
RISE = 0.3  # the rule: half of the smaller of the two rises on real video (0.73 and 0.58)
SAME = (0.8, 1.25)  # the rule: a "same change" in here is a clock followed as a move is
DECIDING = tuple(  # the pairs k that are compared, at SMALL, with moves of the range fitted on alone: 4 and 6
    k for k in PAIRS if SMALL * k / TIMES[-1] >= FITTED[0] and SMALL * k / TIMES[0] <= FITTED[1]
)

_MATCHED = ("scene", "test", "d", "direction", "object", "token")


def collect(features, sources, scenes, family, size=256, patch_size=16, n_tokens=4, n_static=4, batch_size=64,
            device="cpu", seed=0, sizes=SIZES):  # fmt: skip
    """Lone pairs of every size in every direction, and `n_static` still ones,
    of every scene, under every time told.  Returns the rows of
    `kinematics.collect` without its features, and "x": {frames told: [rows,
    D]}.  Row i is the same token of the same pair under every time."""
    if not getattr(features, "takes_frame_times", False):
        raise ValueError("this encoder takes no frame times, so there is no clock to tell")

    def output_only(clip, frame_times):
        return {"output": features(clip, frame_times)["output"], "embed": None}

    output_only.takes_frame_times = True
    conditions = kinematics.scene_conditions(sizes, stimuli.N_DIRECTIONS, n_static)
    rows = {"x": {}}
    for told in TIMES:
        found = kinematics.collect(
            output_only, sources, scenes, family, "R", size=size, n_frames=2, patch_size=patch_size, tubelet_size=2,
            n_tokens=n_tokens, batch_size=batch_size, device=device, seed=seed, conditions=conditions,
            frame_interval_s=told / pointtrack.FPS,
        )  # fmt: skip
        for key in _MATCHED:
            if key not in rows:
                rows[key] = found[key]
            elif not np.array_equal(rows[key], found[key]):
                raise RuntimeError(f"the rows told {told} frames are not those told {TIMES[0]}: {key} differs")
        rows["x"][told] = found["output"]
    return rows


def answers(rows, sizes=SIZES, seed=0):
    """One ridge readout per pair k of `PAIRS`: fitted on the training scenes,
    told k frames, for log2 of the move over 0.25 s at that time, D 6 / k; its
    strength chosen on training scenes held out.  Then asked for the test
    scenes under every time.

    Returns {"scenes": [n], "table": {k: [n, 1 + sizes, times]}, the mean
    answer of each test scene, still pairs first, "error": {k: [n]}, the mean
    absolute error at the time fitted, "error_of_mean": [n], "strength"}.
    A scene that lacks a size (an object that covers no whole token) is left
    out, and "left_out" counts them."""
    d, scene = rows["d"].astype(np.float64), rows["scene"]
    moving = rows["object"] == 1
    train, test = rows["test"] == 0, rows["test"] == 1
    use = moving & (d >= FITTED[0] * 0.999) & (d <= FITTED[1] * 1.001)
    held = np.zeros(len(d), dtype=bool)
    held[train] = kinematics._validation_scenes(scene[train], seed=seed)
    fit, choose = use & train & ~held, use & train & held
    if not fit.any() or not choose.any() or not (use & test).any():
        raise ValueError("no rows to fit, choose or score a readout on")
    log_d = np.log2(np.where(d > 0, d, 1.0))
    cell = np.zeros(len(d), dtype=np.int64)  # 0 still, then the sizes
    for i, value in enumerate(sizes):
        cell[np.isclose(d, value, rtol=1e-4)] = i + 1
    if ((cell == 0) & (d > 0)).any():
        raise ValueError("a move that is none of the sizes")
    asked = moving & test
    names = np.unique(scene[asked])
    place = np.searchsorted(names, scene[asked]) * (len(sizes) + 1) + cell[asked]
    cells = len(names) * (len(sizes) + 1)
    count = np.bincount(place, minlength=cells).reshape(len(names), -1)
    whole = (count > 0).all(axis=1)
    if not whole.any():
        raise ValueError("no test scene holds every size")

    def by_scene(values, pick):
        spot = np.searchsorted(names, scene[pick])
        return np.bincount(spot, values, len(names)) / np.maximum(np.bincount(spot, minlength=len(names)), 1)

    out = {"scenes": names[whole], "left_out": int((~whole).sum()), "table": {}, "error": {}, "strength": {}}
    scored = use & test
    out["error_of_mean"] = by_scene(np.abs(log_d[scored] - log_d[fit].mean()), scored)[whole]
    for pair in PAIRS:
        x = rows["x"][pair]
        scaler = probes.fit_scaler(x[fit])
        target = log_d + np.log2(pointtrack.CANONICAL_FRAMES / pair)
        model, out["strength"][pair] = probes.ridge_select(
            probes.scale(x[fit], scaler), target[fit], probes.scale(x[choose], scaler), target[choose]
        )
        table = np.empty((len(names), len(sizes) + 1, len(TIMES)))
        for j, told in enumerate(TIMES):
            said = probes.ridge_predict(probes.scale(rows["x"][told][asked], scaler), model)[:, 0]
            table[:, :, j] = np.bincount(place, said, cells).reshape(len(names), -1) / np.maximum(count, 1)
            if told == pair:
                off = np.abs(said - target[asked])[scored[asked]]
                out["error"][pair] = by_scene(off, scored)[whole]
        out["table"][pair] = table[whole]
    return out


def _slope(times):
    """Weights over TIMES whose sum with the answers is minus their slope on
    log2 of the time told, over the times chosen: 1 for a perfect clock."""
    log_t = np.log2(np.array(times, dtype=np.float64))
    centred = log_t - log_t.mean()
    out = np.zeros(len(TIMES))
    out[[TIMES.index(t) for t in times]] = -centred / (centred**2).sum()
    return out


def _same_change(pair, times, sizes, read):
    """Weights [read, sizes] on the answers under the time `pair` that give
    what `_slope` gives for a code of speed: the pair of D px told t frames is
    replaced by the pair of D pair / t px told `pair`, whose answer is taken
    on a line between the two nearest sizes.  NaN where such a pair was not
    rendered."""
    grid, weights = np.log2(np.array(sizes)), _slope(times)
    out = np.zeros((len(read), len(sizes)))
    for r, value in enumerate(read):
        for t in times:
            at = np.log2(value * pair / t)
            if at < grid[0] - 1e-9 or at > grid[-1] + 1e-9:
                out[r] = np.nan
                break
            out[r] += weights[TIMES.index(t)] * np.array([np.interp(at, grid, row) for row in np.eye(len(grid))])
    return out


def _numbers(mean, pair, sizes):
    """Every number of one readout from its mean answers [..., 1 + sizes,
    times]: a dict of arrays with the leading axes of `mean`."""
    grid = np.log2(np.array(sizes))
    fitted = (grid >= np.log2(FITTED[0]) - 1e-9) & (grid <= np.log2(FITTED[1]) + 1e-9)
    centred = np.where(fitted, grid - grid[fitted].mean(), 0.0)
    own = mean[..., 1:, TIMES.index(pair)]  # [..., sizes]: the time told held at the one fitted under
    at = [int(np.argmin(np.abs(np.array(sizes) - value))) for value in READ]
    out = {"sensitivity": own @ (centred / (centred**2).sum())}
    for name, times in {"all": TIMES, **{f"{a}-{b}": (a, b) for a, b in STEPS}}.items():
        clock = mean @ _slope(times)  # [..., 1 + sizes]
        followed = own @ _same_change(pair, times, sizes, READ).T
        out[f"clock {name}"] = clock[..., 1:][..., at]
        out[f"followed {name}"] = followed
        out[f"response {name}"] = clock[..., 1:][..., at] / out["sensitivity"][..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"same {name}"] = np.where(followed > 0, clock[..., 1:][..., at] / followed, np.nan)
        out[f"still {name}"] = clock[..., 0]
    middle = [READ.index(value) for value in MIDDLE]
    response = out["response all"]
    out["rise"] = response[..., middle].mean(axis=-1) - response[..., READ.index(SMALL)]
    return out


def analyse(found, sizes=SIZES, n_boot=1000, seed=0):
    """The report of `answers`: per pair k, with intervals from resampling the
    test scenes,

      sensitivity    slope of the answer on log2 of the move over the sizes
                     fitted on, told k (1: follows it in full); "readable"
                     from pointtrack.MIN_SENSITIVITY;
      cells          for each size of `READ`: clock (octaves of the answer per
                     octave of the time told, over all six times), followed
                     (the same when the move changes instead), response =
                     clock / sensitivity, same_change = clock / followed
                     (None where the interval of `followed` goes under
                     MIN_FOLLOWED, a ratio over next to nothing, or where
                     the pair was not rendered), and the last two over
                     `STEPS`;
      still          clock on a pair that does not move, in octaves;
      rise           mean response at `MIDDLE` less that at `SMALL`;
      reading        `reading` of this readout;
      answers        the mean answers [still and sizes, times];

    and over the pairs `verdict`."""
    n = len(found["scenes"])
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot) / n
    report = {"scenes": n, "scenes_left_out": found["left_out"], "pairs": {}}
    report["error_of_mean"] = probes.bootstrap_mean(found["error_of_mean"], n_boot, seed)
    for pair, table in found["table"].items():
        value = _numbers(table.mean(axis=0), pair, sizes)
        draws = _numbers(np.einsum("bs,sdt->bdt", counts, table), pair, sizes)

        def entry(name, r=None, value=value, draws=draws):
            v, drawn = (value[name], draws[name]) if r is None else (value[name][r], draws[name][:, r])
            return pointtrack._interval(float(v), drawn, n)

        def same_change(name, r):
            found = entry(f"same {name}", r)
            if entry(f"followed {name}", r)["low"] >= MIN_FOLLOWED:
                return found
            return {**found, "value": float("nan"), "low": float("nan"), "high": float("nan")}

        sensitivity = entry("sensitivity")
        part = {
            "sensitivity": sensitivity,
            "readable": bool(sensitivity["value"] >= pointtrack.MIN_SENSITIVITY and sensitivity["low"] > 0),
            "error": probes.bootstrap_mean(found["error"][pair], n_boot, seed),
            "ridge_strength": found["strength"][pair],
            "cells": [
                {
                    "px": px,
                    "clock": entry("clock all", r),
                    "followed": entry("followed all", r),
                    "response": entry("response all", r),
                    "same_change": same_change("all", r),
                    "steps": {
                        f"{a}-{b}": {
                            "response": entry(f"response {a}-{b}", r),
                            "same_change": same_change(f"{a}-{b}", r),
                        }
                        for a, b in STEPS
                    },
                }
                for r, px in enumerate(READ)
            ],
            "still": entry("still all"),
            "rise": entry("rise"),
            "answers": table.mean(axis=0).tolist(),
        }
        part["reading"] = reading(part)
        report["pairs"][str(pair)] = part
    report["verdict"] = verdict(report["pairs"])
    return report


def _side(entry, line):
    """1 over the line, -1 under it, 0 if the interval holds it or is none."""
    if not np.isfinite([entry["value"], entry["low"], entry["high"]]).all():
        return 0
    return 0 if entry["low"] <= line <= entry["high"] else (1 if entry["value"] > line else -1)


def _same_reading(part):
    """What the "same change" at SMALL says under one readout, in words."""
    if not part["readable"]:
        return "not read: the readout follows the move too little"
    same = next(cell for cell in part["cells"] if cell["px"] == SMALL)["same_change"]
    if not np.isfinite(same["value"]):
        return "not decided: the readout hardly follows a small move"
    low, high = _side(same, SAME[0]), _side(same, SAME[1])
    if low < 0:
        return "the clock: a small move is followed more than the time told"
    if low > 0 and high < 0:
        return "the move: a small move is followed as little as the time told"
    if high > 0:
        return "the other way: the time told is followed more than a small move"
    return "not decided: the interval of the same change holds a line"


def reading(part):
    """One readout by itself, in words: its rise, then its "same change".  An
    interval that holds the line decides nothing.  The rule of the protocol is
    `verdict`, over the readouts."""
    rise = _side(part["rise"], RISE)
    if not part["readable"] or rise > 0:
        return _same_reading(part)
    if rise == 0:
        return "not decided: the interval of the rise holds the line"
    return "not here: the response is not weaker on small moves"


def verdict(pairs):
    """The rule of the protocol over the readouts of one family.

    Whether the response is weaker on small moves is read where the real test
    found it, under the readout of 1 frame, and there alone.  Whether that is
    the clock is asked of all: a code of speed has a "same change" of 1 under each.  Two
    things are known to raise that number and none to lower it.  Under 1 and 2
    frames 1 px is compared with moves down to 1/6 px, and if those cannot be
    seen the move is followed less; under 4 and 6 frames it is compared with
    moves up to 6 px, where a clock that fails on small moves alone is
    followed again.  So one readout under the lines is enough for the clock,
    and the move needs every readout of `DECIDING`, whose moves were all
    fitted on, between them."""
    first = pairs[str(PAIRS[0])]
    if not first["readable"] or _side(first["rise"], RISE) <= 0:
        return first["reading"]
    found = {k: _same_reading(pairs[str(k)]) for k in PAIRS}
    if any(words.startswith("the clock") for words in found.values()):
        return "the clock: a small move is followed more than the time told"
    if all(found[k].startswith("the move") for k in DECIDING):
        return "the move: a small move is followed as little as the time told"
    return "as found: " + "; ".join(f"told {k}, {words}" for k, words in found.items())


def format_report(report, title):
    """A report of `analyse` as text."""

    def cell(entry):
        if not np.isfinite(entry["value"]):
            return "n/a"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    lines = [
        f"{title}: {report['scenes']} test scenes ({report['scenes_left_out']} left out); "
        f"answering the mean is off by {report['error_of_mean']['value']:.2f} octaves"
    ]
    for pair, part in report["pairs"].items():
        lines.append(
            f"  fitted told {pair}: sensitivity {cell(part['sensitivity'])}, error {part['error']['value']:.2f} octaves"
        )
        for name, key in (("response", "response"), ("followed", "followed"), ("same change", "same_change")):
            lines.append(f"    {name}: " + "; ".join(f"{c['px']:g} px {cell(c[key])}" for c in part["cells"]))
        for step in part["cells"][0]["steps"]:
            told = step.replace("-", " to ")
            lines.append(
                f"    told {told}, response / same change: "
                + "; ".join(
                    f"{c['px']:g} px "
                    + " / ".join(
                        "n/a" if not np.isfinite(c["steps"][step][key]["value"]) else f"{c['steps'][step][key]['value']:+.2f}"
                        for key in ("response", "same_change")
                    )
                    for c in part["cells"]
                )
            )
        lines.append(f"    still, octaves per octave told: {cell(part['still'])}")
        middle = " and ".join(f"{value:g}" for value in MIDDLE)
        lines.append(f"    response at {middle} px less at {SMALL:g} px: {cell(part['rise'])}")
        lines.append(f"    reading: {part['reading']}")
    lines.append(f"  verdict: {report['verdict']}")
    return "\n".join(lines)
