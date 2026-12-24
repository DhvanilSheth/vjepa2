# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""How far can a point move between two frames before a token loses which way it
went and how far?  Read on the point tracks of the R3 test (`pointtrack.py`), on an
encoder as it is.

Why.  A motion part that is a velocity can only be made of what the token holds.  In
the rendered world the small encoder lost the way past a patch between the two
frames, and everything built on it ended there (V3_STRING/EVAL_PROTOCOL.md 11a,
2026-12-23).  For a released encoder this is not known.

What.  The lone tokens of the test: the two frames 1, 2, 4 or 6 frames apart.  For
every token and pair, the move between those two frames, taken from the track itself.
One linear readout for all four pairs together, from the token to the way (cosine
and sine) and to the logarithm of the distance, fitted on other videos as the test's
readouts are.  Tokens whose point moved under `MIN_PIXELS` are left out: a label is
then mostly the annotator's hand.  By how far the point moved, in patches:

  way      mean cosine between the way answered and the true one; 0 for one that knows
           nothing, 1 for one without fault;
  off      median of |octaves| the distance is off by;
  control  the way again, answered by a readout of its own from the token of one frame
           shown twice.  Which way things tend to go can be guessed from what they are
           and where they are.  Only what `way` has over this is motion;
  over     that difference, token by token, with an interval of its own.

Intervals are from resampling videos and do not fit the readout again.
"""

import numpy as np

from evals.input_format_study import pointtrack

MIN_PIXELS = 1.0  # between the two frames shown
EDGES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)  # patches; the last has no end, None in the file


def moves(tracks, rows, sign):
    """[rows, pairs, 2] pixels each row's point moved from the first of its two frames
    to the second, for every pair of `pointtrack.PAIR_FRAMES`.

    tracks: [points, frames, 2] in pixels of the square, one a video, in the order
    `rows["video"]` counts them.  sign: 1 if a row's frame is the first of the two, -1
    if it is the last."""
    out = np.zeros((len(rows["video"]), len(pointtrack.PAIR_FRAMES), 2))
    for number, track in enumerate(tracks):
        mine = np.flatnonzero(rows["video"] == number)
        point, frame = rows["point"][mine], rows["frame"][mine]
        for k, pair in enumerate(pointtrack.PAIR_FRAMES):
            out[mine, k] = sign * (track[point, frame + sign * pair] - track[point, frame])
    return out


def _answers(x, wanted, fold):
    """Each row's answer [rows, 3] of a readout fitted on the other folds."""
    out = np.full(wanted.shape, np.nan)
    for test, validation, train in pointtrack._folds(fold, pointtrack.N_FOLDS):
        predict, _ = pointtrack._readout(x, wanted, train, validation)
        out[test] = predict(x[test])
    return out


def _cosine(answer, way):
    length = np.linalg.norm(answer, axis=1)
    return (answer * way).sum(axis=1) / np.where(length > 0, length, 1.0)


def read(rows, move, fold, patch, n_boot=1000, seed=0):
    """rows: `pointtrack.collect`'s "alone"; move: `moves`; fold [rows]; patch: its
    side in pixels.  Returns (report, {"way", "off", "control", "patches", "pair",
    "video"}: one number a token and pair used)."""
    length = np.linalg.norm(move, axis=2)
    used = [np.flatnonzero(length[:, k] >= MIN_PIXELS) for k in range(len(pointtrack.PAIR_FRAMES))]
    row = np.concatenate(used)
    which = np.concatenate([np.full(len(index), k) for k, index in enumerate(used)])
    if len(np.unique(fold[row])) < 3:
        raise ValueError("fewer than 3 folds of videos have a point that moved: nothing can be fitted")
    far = length[row, which]
    way = move[row, which] / far[:, None]
    wanted = np.concatenate([way, np.log2(far)[:, None]], axis=1)
    x = np.concatenate([rows["x"][pair][index] for pair, index in zip(pointtrack.PAIR_FRAMES, used)])
    answer = _answers(x, wanted, fold[row])
    once = _answers(np.concatenate([rows["x"][pointtrack.STATIC][index] for index in used]), wanted, fold[row])
    each = {
        "way": _cosine(answer[:, :2], way),
        "off": np.abs(answer[:, 2] - wanted[:, 2]),
        "control": _cosine(once[:, :2], way),
        "patches": far / patch,
        "pair": np.array(pointtrack.PAIR_FRAMES)[which],
        "video": rows["video"][row],
    }
    read_here = np.isfinite(answer).all(axis=1)
    report = {"min_pixels": MIN_PIXELS, "patch_pixels": patch, "tokens": int(read_here.sum()), "by_move": []}
    ones = np.ones(len(far))
    for low, high in zip(EDGES, EDGES[1:]):
        some = read_here & (each["patches"] >= low) & (each["patches"] < high)
        entry = {"from": low, "to": high if np.isfinite(high) else None}
        entry.update(tokens=int(some.sum()), videos=len(np.unique(each["video"][some])))
        for name in ("way", "control", "over"):
            values = each["way"] - each["control"] if name == "over" else each[name]
            entry[name] = pointtrack._ratio(values, ones, each["video"], some, n_boot, seed)
        entry["off"] = float(np.median(each["off"][some])) if some.any() else float("nan")
        entry["by_pair"] = {
            str(pair): float(each["way"][some & (each["pair"] == pair)].mean())
            for pair in pointtrack.PAIR_FRAMES
            if (some & (each["pair"] == pair)).any()
        }
        report["by_move"].append(entry)
    return report, each


def format_report(report):
    def span(entry):
        if not np.isfinite(entry["value"]):
            return "not read"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    lines = [
        f"by how far the point moved between the two frames, in patches of {report['patch_pixels']} px "
        f"(moves of {report['min_pixels']:g} px or more, {report['tokens']} tokens)"
    ]
    for r in report["by_move"]:
        name = f"{r['from']:g} to {r['to']:g}" if r["to"] is not None else f"{r['from']:g} or more"
        pairs = "  ".join(f"{pair}: {value:+.2f}" for pair, value in r["by_pair"].items())
        lines.append(
            f"{name:<12} {r['tokens']:>7} tokens, {r['videos']:>3} videos   way {span(r['way'])}   "
            f"one frame twice {span(r['control'])}   over it {span(r['over'])}   "
            f"distance off by {r['off']:.2f} octaves   way by frames apart {pairs}"
        )
    return "\n".join(lines)
