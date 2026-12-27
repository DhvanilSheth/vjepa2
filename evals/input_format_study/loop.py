# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Foretell, compare, put right: does foreseeing help to stay with a thing, and at what rate of looks?

`follow.py` asked whether a velocity helps a memory to stay on a thing, looking at EVERY frame of the video, and found
nothing.  It could not have: between two frames of DAVIS under one point in a hundred goes a patch, and a thing is
looked for up to 2.5 patches from where it was.  A model of a stream need not look at every frame (V-JEPA 2.1
is taught at four a second), and between its looks things go further.

So the same videos are looked at every `RATES` frames.  A point is given once and followed to the end by the memories
of `follow.follow`, each five ways: looked for about where it was; about where the velocity of `follow.py` takes it;
about where it was and about where its path takes it (`path`, `foresee.py`), since a thing may turn; the same with the
place foreseen turned about where it was (`mirror`), which looks at as much and the other way, so that what `path` has
over `mirror` is had by foreseeing; and about where it was in a window of twice the area (`wide`: 3.5 patches about it
for 2.5), the plain rival: to look further and foresee nothing.  What is found puts right what was foreseen, and the
next look starts from there.  The windows are the same at every rate.  Nothing is trained.

Every rate starts from the same frames and is scored on the same frames, those that `BEAT` divides, so that rates and
ways can be set side by side, row by row.

  followed   share of the scored frames in which the place found is within 16 px of a 256-pixel square of the point;
  gains      the difference between two ways, row by row, with an interval from resampling videos.

Over the rows in which the point is a patch or more from where it was given (`moved`); over those of them in which,
between two looks since, it went further than the larger window reaches (`leaps`), which without foreseeing are found
by luck; and over the rest of them (`steps`).  A thing that leaps from the first look on is lost to all: it has no path
yet.  How far it goes between looks is read off the
track and is the same for every way."""

import numpy as np
import torch

from evals.input_format_study import follow, foresee

BEAT = 12  # frames: what every rate divides
RATES = (1, 2, 4, 6, 12)  # frames from one look to the next
MEMORIES = ("fixed", "views")
WAYS = (False, "wide", True, "path", "mirror")
LEAP = 2**0.5 * follow.NEAR  # patches: how far the window of `wide` reaches
KINDS = tuple((memory, way) for memory in MEMORIES for way in WAYS)
SAID = {False: "", "wide": ", wide", True: ", velocity", "path": ", path", "mirror": ", mirror"}
NAMES = tuple(memory + SAID[way] for memory, way in KINDS) + ("still",)
GAINS = tuple(
    (f"{memory}{SAID[way]}", f"{memory}{SAID[other]}")
    for memory in MEMORIES
    for way, other in (
        ("path", "mirror"), ("path", "wide"), ("path", False), ("path", True), ("wide", False), (True, False)
    )  # fmt: skip
)
# (name, rate, gain, rows, way, value): the predictions; "over" asks it of the lower end of the interval, "below" of
# the upper
ASKED = (
    ("138", 6, ("fixed, path", "fixed, mirror"), "moved", "over", 0.0),
    ("139", 6, ("fixed, path", "fixed, mirror"), "leaps", "least", 0.05),
    ("140", 1, ("fixed, path", "fixed"), "moved", "below", 0.02),
    ("141", 6, ("fixed, path", "fixed, wide"), "moved", "over", 0.0),
    ("143", 6, ("fixed, wide", "fixed"), "moved", "over", 0.0),
)


def foretells(learned, rate, scale):
    """What `follow.follow` asks where a thing is by its path, for looks every `rate` frames.  learned: `sizes` and
    `found` of `ahead.learned_for`; every place is taken to be off as one found by token is, the last of the sizes,
    the one that was given too."""
    size = float(learned["sizes"][2])

    def where(places, frames, t):
        at, when = places.cpu().double().numpy() * scale, frames.cpu().numpy()
        there = when[:, 1:] >= 0
        error = np.where(there, size, np.inf)
        times = np.where(there, (when[:, 1:] - when[:, :1]) * float(rate), 0.0)
        before = np.where(there[..., None], at[:, 1:] - at[:, :1], 0.0)
        goes = foresee.foretell(learned["found"], before, times, error, (t - when[:, 0]) * float(rate), now=size)
        return torch.as_tensor((at[:, 0] + goes) / scale, dtype=places.dtype, device=places.device)

    return where


def of_video(looks, tracks, seen, patch, learned, rates=RATES):
    """The rows of one video, or None: {"error" [rates, ways and still, rows] px of 256; "leap" [rates, rows]: the
    furthest it went from one look to the next since it was given, patches, of the looks it is seen in; "away",
    "ahead" [rows]}.  looks [T, G, G, D]; tracks [points, T, 2] pixels of the square; seen [points, T]."""
    if any(BEAT % rate for rate in rates):
        raise ValueError(f"looks every {rates} frames: each has to divide {BEAT}, or they are not scored together")
    scale, n_frames = 256.0 / (looks.shape[1] * patch), looks.shape[0]
    beats = np.arange(0, n_frames, BEAT)
    given = np.flatnonzero(seen[:, beats].any(axis=1))
    start = beats[seen[given][:, beats].argmax(axis=1)] if len(given) else given
    rows, frame = np.nonzero(seen[given][:, beats] & (beats[None] > start[:, None])) if len(given) else (given, given)
    frame = beats[frame]
    if len(rows) == 0:
        return None
    true, point = tracks[given], tracks[given, start]
    away = np.linalg.norm(true[rows, frame] - point[rows], axis=1)
    out = {"error": [], "leap": [], "away": away / patch, "ahead": frame - start[rows]}
    for rate in rates:
        some = looks[::rate]
        found, _ = follow.follow(
            some, torch.as_tensor(start // rate, device=looks.device),
            torch.as_tensor(point, device=looks.device, dtype=torch.float32), patch, KINDS,
            foretells(learned, rate, scale),
        )  # fmt: skip
        places = found.cpu().double().numpy()[:, rows, frame // rate]
        error = np.linalg.norm(places - true[rows, frame], axis=2)
        out["error"].append(np.concatenate([error, away[None]]) * scale)
        # the furthest step so far, of those between two looks in both of which it is seen
        at, there = true[:, ::rate], seen[given][:, ::rate]
        step = np.where(there[:, 1:] & there[:, :-1], np.linalg.norm(at[:, 1:] - at[:, :-1], axis=2), 0.0) / patch
        after = np.arange(1, at.shape[1])[None] > (start // rate)[:, None]
        furthest = np.maximum.accumulate(np.where(after, step, 0.0), axis=1)
        out["leap"].append(furthest[rows, frame // rate - 1])
    return {**out, "error": np.stack(out["error"]), "leap": np.stack(out["leap"])}


def read_loop(rows, rates=RATES, n_boot=1000, seed=0):
    """rows: `of_video`'s of every video together, and "video"."""
    on, moved = (rows["error"] <= follow.WITHIN[-1]).astype(np.float64), rows["away"] >= 1.0
    report = {"rates": {}, "asked": []}
    for i, rate in enumerate(rates):
        leaps = moved & (rows["leap"][i] > LEAP)
        of = {"moved": moved, "leaps": leaps, "steps": moved & ~leaps}

        def mean(values, some):
            return {**follow._mean(values, rows["video"], some, n_boot, seed), "rows": int(some.sum())}

        report["rates"][str(rate)] = {
            "followed": {
                name: {key: mean(on[i, k], some) for key, some in of.items()} for k, name in enumerate(NAMES)
            },
            "gains": {
                f"{a} over {b}": {
                    key: mean(on[i, NAMES.index(a)] - on[i, NAMES.index(b)], some) for key, some in of.items()
                }
                for a, b in GAINS
            },
        }
    for name, rate, (a, b), key, way, value in ASKED:
        if rate not in rates:
            continue
        got = report["rates"][str(rate)]["gains"][f"{a} over {b}"][key]
        met = {"least": got["value"] >= value, "below": got["high"] < value, "over": got["low"] > value}[way]
        report["asked"].append(
            {"name": name, "rate": rate, "gain": f"{a} over {b}", "of": key, "asked": f"{way} {value:g}",
             "met": bool(met) if np.isfinite([got["value"], got["low"], got["high"]]).all() else None, **got}
        )  # fmt: skip
    return report


def format_report(report):
    def span(entry):
        if not np.isfinite(entry["value"]):
            return "not read"
        return f"{entry['value']:+.3f} [{entry['low']:+.3f}, {entry['high']:+.3f}]"

    lines = []
    for rate, found in report["rates"].items():
        still = found["followed"]["still"]
        lines.append(
            f"a look every {rate} frames: "
            + ", ".join(f"{key} {still[key]['rows']} rows of {still[key]['groups']} videos" for key in still)
        )
        for name, entry in found["followed"].items():
            lines.append(f"   {name:<16} followed: " + "   ".join(f"{key} {span(one)}" for key, one in entry.items()))
        for name, entry in found["gains"].items():
            lines.append(f"   {name}: " + "   ".join(f"{key} {span(one)}" for key, one in entry.items()))
    for one in report["asked"]:
        verdict = {True: "MET", False: "FAILED", None: "NOT READ"}[one["met"]]
        lines.append(
            f"{one['name']}: a look every {one['rate']} frames, {one['gain']}, {one['of']}, {one['asked']} asked: "
            f"{span(one)} on {one['rows']} rows of {one['groups']} videos: {verdict}"
        )
    return "\n".join(lines)
