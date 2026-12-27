# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What moving alone is worth on real video, on the point tracks of the R3 test: a thing is
taken to go on as it goes now; is it there a little later, and is its look there?  Nothing
is trained and no readout is fitted.  V3_STRING/EVAL_PROTOCOL.md, section 11, 2026-12-24,
night (`pointtrack-ahead`), and STATE_AND_STEP_DESIGN.md, section 23.

A frozen encoder shows every frame alone.  For a point that people saw at the frames t - g,
t and t + h (`GAPS`, `AHEAD`) its velocity is had in four ways:

  true     from its track, over the g frames before t;
  tokens   from where it was g frames before, found by its token (`follow.match_tokens`);
  pixels   the same by the pixels about it (`follow.match_pixels`);
  both     the pixels' answer where going back ends within 4 px of where it set out, else
           the tokens' where that ends within 16 px, else it is taken to stay.  A window
           without a pattern has no answer by pixels, though going back from it ends where it
           began;

and `stays`, a velocity of none, beside them.  The place foreseen is where it is at t and h
times its velocity (constant velocity: the path before t says nothing else).  Of each:

  on       share of the rows in which that place is within `NEAR` px of where it is at t + h:
           foreseen to within a token, and no closer.  A velocity wrong by half has it for a
           point that goes one to two patches;
  off_by   the median distance between the two, px, and as a share of how far it went;
  carried  how alike its look at t is to the look at t + h at the place foreseen.  Beside it
             watched    the same at the place it was at t, which is what `stays` has
             followed   the same at the place it truly is: the most there is to be had
  gets     carried less watched over followed less watched, of the sums.  1 as good as the
           place it truly is at, 0 no better than not moving.  Where followed is hardly over
           watched (under `WORTH`, or 0 inside the interval of the two's difference, `to_be_had`)
           there is nothing to get a share of, and it is not given;
  over_stays   carried less watched, the mean: what moving gains, or costs.

By how far the point goes the rows are chosen by what is asked: among those that went a patch
or more `stays` is never within a patch, and among those that did not it always is.  Whether
moving pays at all is asked over EVERY row (`everywhere`), still points among them, since a
step moves every place and one that sends still things off pays for it there.

`true` is a velocity from tracks, with the hand of who drew them: an error of a pixel is one
of h / g pixels at the place foreseen, which a velocity found by matching has not, since the
error of where the point is at t goes with it.  So the others can be over `true`, and gets
over 1.  Time is counted in frames: this foretells by going on, and no step is told a time.

Lengths are in pixels of a 256-pixel square, whatever the square used.  A place foreseen
outside of the picture is read at the nearest tokens and counted (`outside`).  Everything is
given by how far the point goes from t to t + h, in patches, and by h.  Intervals are from
resampling videos; with few videos of very unlike size they are too narrow (95% ones held 83
to 89 of 100 times on made-up rows of 30 videos), so the mean over videos and the share of the
largest are given too.  The lines asked of it before any run are in the code (`ASKED`)."""

import numpy as np
import torch

from evals.input_format_study import follow, foresee, pointtrack

GAPS = (2, 4)  # frames before t from which its velocity is taken
AHEAD = (1, 2, 4, 6, 12, 24)  # frames ahead
SOON = 6  # frames: the furthest ahead that the readings by distance moved take in
NEAR = 16.0  # px: a patch
KINDS = ("true", "tokens", "pixels", "both", "stays")
PATH = ("path_true", "path")  # foreseen from the whole of the last frames, and trusted as far as such paths go on
LAGS = (1, 2, 4)  # frames before t at which a point is searched for
AFTER = (1, 2, 4, 6)  # frames after t by which it is learned how things move, in other videos
LESSON = 400  # rows of a video, at most, that this is learned from
WORTH = 0.05  # followed less watched, under which `gets` is a share of nothing
# (name, encoder: "pair" of frames a token, "frame" a token, or any, kind, measure, least, under or over, value,
# frames ahead, patches moved): the predictions, with g of 4 frames.  "over" asks for the interval too.
ASKED = (
    ("114", "any", "true", "on", "least", 0.80, (1, 6), (1.0, 2.0)),
    ("115", "pair", "both", "on", "least", 0.60, (1, 6), (1.0, 2.0)),
    ("116", "pair", "both", "gets", "least", 0.50, (1, 6), (1.0, 2.0)),
    ("117", "any", "true", "on", "under", 0.50, (24, 24), (2.0, np.inf)),
    ("131", "frame", "both", "gets", "least", 0.50, (1, 6), (1.0, 2.0)),
    ("132", "pair", "true", "gets", "least", 0.70, (1, 6), (1.0, 2.0)),
    ("133", "any", "both", "over_stays", "over", 0.0, (1, 6), (0.0, np.inf)),
    ("134", "any", "path", "over_stays", "over", 0.0, (2, 4), (0.0, np.inf)),
    ("135", "any", "path", "gets", "least", 0.50, (2, 4), (1.0, np.inf)),
    ("136", "any", "path", "over_stays", "least", -0.01, (2, 4), (0.0, 0.5)),
    ("137", "any", "path", "over_both", "over", 0.0, (2, 4), (0.0, np.inf)),
    ("142", "any", "path_true", "over_stays", "over", 0.0, (2, 4), (0.0, np.inf)),
)
ASKED_GAP = 4


def before(looks, frames, tracks, seen, patch, every, pixels=True):
    """Where every point was found `LAGS` frames before each `every`th frame in which it is seen, by the match both
    ways: {"point", "now" [n]; "row" [points, T], which of the n, or -1; "way": the ways of matching; "from"
    [ways, n, lags, 2]: where it is less where it was found, pixels of the square; "sure" [ways, n, lags]}."""
    scale = 256.0 / frames.shape[-1]
    point, now = np.nonzero(seen)
    keep = (now % every == 0) & (now >= GAPS[0])
    point, now = point[keep], now[keep]
    row = np.full(seen.shape, -1)
    row[point, now] = np.arange(len(point))
    ways = {"tokens": lambda f, p, o: follow.match_tokens(looks, f, p, o, patch)}
    if pixels:
        ways["pixels"] = lambda f, p, o: follow.match_pixels(frames, f, p, o, patch)
    gone = np.full((len(ways), len(point), len(LAGS), 2), np.nan)
    sure = np.zeros((len(ways), len(point), len(LAGS)), dtype=bool)
    for j, lag in enumerate(LAGS):
        some = np.flatnonzero(now >= lag)
        if len(some) == 0:
            continue
        here, then = (torch.as_tensor(x, device=looks.device) for x in (now[some], now[some] - lag))
        where = torch.as_tensor(tracks[point[some], now[some]], device=looks.device, dtype=torch.float32)
        for i, (name, search) in enumerate(ways.items()):
            place, alike, back = follow.match(search, here, where, then)
            gone[i, some, j] = (where - place).cpu().numpy().astype(np.float64)
            sure[i, some, j] = (back.cpu().numpy() * scale <= follow.WRONG[name]) & (alike.cpu().numpy() != 0)
    return {"point": point, "now": now, "row": row, "way": tuple(ways), "from": gone, "sure": sure}


def _said(found, rows, lag):
    """By which way `both` goes of the rows, at one of `LAGS`: 0 pixels, 1 tokens, 2 none."""
    sure = dict(zip(found["way"], found["sure"][:, rows, LAGS.index(lag)]))
    return np.where(sure.get("pixels", False), 0, np.where(sure["tokens"], 1, 2))


def velocities(found, rows, tracks, gap):
    """The velocity of `rows` of `before`'s, [rows, 2] pixels a frame, in every way: {kind: array}, and for `both`
    which way answered ("pixels", "tokens", "none": 0, 1, 2)."""
    point, now = found["point"][rows], found["now"][rows]
    at = tracks[point, now]
    out = {"true": (at - tracks[point, now - gap]) / gap, "stays": np.zeros_like(at)}
    for name, gone in zip(found["way"], found["from"]):
        out[name] = gone[rows, LAGS.index(gap)] / gap
    said = _said(found, rows, gap)
    out["both"] = np.where(said[:, None] == 0, out.get("pixels", out["stays"]), out["tokens"])
    out["both"][said == 2] = 0.0
    return out, said


def paths(found, rows, tracks, seen, scale, lags=LAGS):
    """The places of `rows` before, relative to where they are now, in pixels of 256: {"places" [n, lags, 2] as `both`
    found them, "way" [n, lags]: by 0 pixels, 1 tokens, 2 none; "true" [n, lags, 2] and "seen" [n, lags]: as people
    marked them}."""
    point, now = found["point"][rows], found["now"][rows]
    way = np.stack([_said(found, rows, lag) for lag in lags], axis=1)
    here = [LAGS.index(lag) for lag in lags]
    by = {name: -gone[rows][:, here] * scale for name, gone in zip(found["way"], found["from"])}
    places = np.where(way[..., None] == 0, by.get("pixels", by["tokens"]), by["tokens"])
    then = now[:, None] - np.array(lags)[None]
    marked = seen[point[:, None], np.maximum(then, 0)] & (then >= 0)
    true = (tracks[point[:, None], np.maximum(then, 0)] - tracks[point, now][:, None]) * scale
    return {"places": np.where(way[..., None] < 2, places, 0.0), "way": way, "true": true, "seen": marked}


def lesson(found, tracks, seen, scale):
    """What one video has to teach of how things move: `paths` of `LESSON` of its rows at most, evenly; where those
    points were marked after: "after" [n, `AFTER`, 2] and "later" [n, `AFTER`], whether they were; and how far off
    their matches by token are, whichever way `both` goes: "off" [n, lags, 2], and "sure" [n, lags] of them."""
    n = len(found["point"])
    rows = np.unique(np.linspace(0, n - 1, min(n, LESSON)).round().astype(int)) if n else np.arange(0)
    out = paths(found, rows, tracks, seen, scale)
    tokens = found["way"].index("tokens")
    out["sure"] = found["sure"][tokens][rows] & out["seen"]
    out["off"] = np.where(out["sure"][..., None], -found["from"][tokens][rows] * scale - out["true"], 0.0)
    point, now = found["point"][rows], found["now"][rows]
    then = now[:, None] + np.array(AFTER)[None]
    inside = np.minimum(then, seen.shape[1] - 1)
    out["later"] = seen[point[:, None], inside] & (then < seen.shape[1])
    out["after"] = (tracks[point[:, None], inside] - tracks[point, now][:, None]) * scale
    return out


def _errors(way, sizes):
    return np.array([*sizes[:2], np.inf])[way]


def _size(off):
    """The size of an error from the middle one, as of a bell curve, so that a few wrong matches do not make it."""
    return max(1.4826 * float(np.median(off)), foresee.HAND) if len(off) else follow.WRONG["tokens"]


def learn(lessons, names):
    """How things move and how far off the matches are, for every video from the others and for any other video from
    all: {"names"; "sizes" [videos + 1, 3], px: how far off a match is that `both` has by pixels, one that it has by
    tokens (the pixels having failed), and any sure one by tokens; "found", "true" [videos + 1, grid]: `foresee.fit`
    for places found so and for places marked}."""
    all_ = {key: np.concatenate([one[key] for one in lessons]) for key in lessons[0]}
    video = np.repeat(np.arange(len(lessons)), [len(one["way"]) for one in lessons])
    n = len(video)
    times = np.tile(np.array([-lag for lag in LAGS] + list(AFTER), dtype=np.float64), (n, 1))
    after = np.where(all_["later"], foresee.HAND, np.inf)
    by_hand = [False] * len(LAGS) + [True] * len(AFTER)
    by_eye = np.concatenate([np.where(all_["seen"], foresee.HAND, np.inf), after], axis=1)
    true = foresee.explains(np.concatenate([all_["true"], all_["after"]], axis=1), times, by_eye)
    found = np.concatenate([all_["places"], all_["after"]], axis=1)
    off = np.abs(all_["places"] - all_["true"])
    out = {"names": list(names), "sizes": [], "found": [], "true": []}
    for leave in [*range(len(lessons)), None]:
        others = np.ones(n, dtype=bool) if leave is None else video != leave
        there = all_["seen"] & others[:, None]
        sizes = [_size(off[(all_["way"] == way) & there]) for way in (0, 1)]
        sizes.append(_size(np.abs(all_["off"][all_["sure"] & others[:, None]])))
        errors = np.concatenate([_errors(all_["way"], sizes), after], axis=1)
        logs = foresee.explains(found[others], times[others], errors[others], marked=by_hand)
        out["sizes"].append(sizes)
        out["found"].append(foresee.fit(logs, video[others]))
        out["true"].append(foresee.fit(true, video, leave))
    return {key: value if key == "names" else np.array(value) for key, value in out.items()}


def learned_for(learned, name):
    """What `learn` has for the video `name`: from the others, if it was among those learned from."""
    names = [str(one) for one in learned["names"]]
    row = names.index(name) if name in names else len(names)
    return {key: learned[key][row] for key in ("sizes", "found", "true")}


def of_video(looks, frames, tracks, seen, patch, every, pixels=True, found=None, learned=None):
    """The rows of one video: {name: array [rows], or [kinds, rows] for "off", "carried" and "outside"}, or None.
    seen [points, T]: visible and inside the square.  Every `every`th frame is a t.  found: `before`'s, if it is
    there already.  learned: `learned_for` this video, and then the kinds of `PATH` are read too."""
    scale, size = 256.0 / frames.shape[-1], frames.shape[-1]
    kinds = [kind for kind in KINDS if pixels or kind != "pixels"] + (list(PATH) if learned is not None else [])
    n_frames, parts = tracks.shape[1], []
    if found is None:
        found = before(looks, frames, tracks, seen, patch, every, pixels)
    for gap in GAPS:
        point, now = np.nonzero(seen[:, gap:] & seen[:, : n_frames - gap])
        now = now + gap
        keep = now % every == 0
        point, now = point[keep], now[keep]
        if len(point) == 0:
            continue
        rows = found["row"][point, now]
        velocity, said = velocities(found, rows, tracks, gap)
        if learned is not None:
            lags = [lag for lag in LAGS if lag <= gap]
            path = paths(found, rows, tracks, seen, scale, lags)
            times = np.tile(-np.array(lags, dtype=np.float64), (len(rows), 1))
            errors = {
                "path": _errors(path["way"], learned["sizes"]),
                "path_true": np.where(path["seen"], foresee.HAND, np.inf),
            }
        for ahead in AHEAD:
            some = np.flatnonzero(now + ahead < n_frames)
            some = some[seen[point[some], now[some] + ahead]]
            if len(some) == 0:
                continue
            p, q = tracks[point[some], now[some]], tracks[point[some], now[some] + ahead]
            first, then = (torch.as_tensor(x, device=looks.device) for x in (now[some], now[some] + ahead))

            def look(frame, places):
                places = torch.as_tensor(places, device=looks.device, dtype=torch.float32)
                return follow.look_at(looks, frame, places, patch)

            mine = look(first, p)

            def alike(places):
                return (mine * look(then, places)).sum(dim=1).float().cpu().numpy().astype(np.float64)

            foreseen = {kind: p + ahead * velocity[kind][some] for kind in kinds if kind not in PATH}
            if learned is not None:
                h = np.full(len(some), float(ahead))
                for kind, places, weights in (("path_true", "true", "true"), ("path", "places", "found")):
                    goes = foresee.foretell(
                        learned[weights], path[places][some], times[some], errors[kind][some], h
                    )  # fmt: skip
                    foreseen[kind] = p + goes / scale
            parts.append(
                {
                    "gap": np.full(len(some), gap),
                    "ahead": np.full(len(some), ahead),
                    "patches": np.linalg.norm(q - p, axis=1) / patch,
                    "watched": alike(p),
                    "followed": alike(q),
                    "said": said[some],
                    "off": np.stack([np.linalg.norm(foreseen[kind] - q, axis=1) for kind in kinds]) * scale,
                    "carried": np.stack([alike(foreseen[kind]) for kind in kinds]),
                    "outside": np.stack([((foreseen[k] < 0) | (foreseen[k] >= size)).any(axis=1) for k in kinds]),
                }
            )
    if not parts:
        return None
    return {key: np.concatenate([part[key] for part in parts], axis=-1) for key in parts[0]}


def _ratio(above, below, video, some, n_boot, seed):
    """The sum of `above` over the sum of `below` over the rows picked, with an interval from resampling videos."""
    names, code = np.unique(video[some], return_inverse=True)
    if len(names) == 0:
        return pointtrack._interval(float("nan"), np.array([]), 0)
    top, under = (np.bincount(code, weights=x[some], minlength=len(names)) for x in (above, below))
    picks = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    with np.errstate(divide="ignore", invalid="ignore"):
        value, draws = top.sum() / under.sum(), top[picks].sum(axis=1) / under[picks].sum(axis=1)
    return pointtrack._interval(float(value), draws, len(names))


def _mean_of_videos(values, video, some):
    """The mean over videos of each video's mean, over the rows picked."""
    _, code = np.unique(video[some], return_inverse=True)
    if len(code) == 0:
        return float("nan")
    return float((np.bincount(code, weights=values[some]) / np.bincount(code)).mean())


def reading(rows, some, kinds, n_boot=1000, seed=0, patch=16.0):
    """What the rows picked say, of every kind.  `patch`: px of the 256-pixel square, as `off` is."""
    video, one = rows["video"], np.ones(len(rows["video"]))
    count = np.unique(video[some], return_counts=True)[1]
    out = {"rows": int(some.sum()), "videos": len(count)}
    out["largest_video"] = float(count.max() / count.sum()) if len(count) else float("nan")
    for name in ("watched", "followed"):
        out[name] = _ratio(rows[name], one, video, some, n_boot, seed)
    to_be_had = rows["followed"] - rows["watched"]
    out["to_be_had"] = _ratio(to_be_had, one, video, some, n_boot, seed)
    worth = out["to_be_had"]["value"] >= WORTH and out["to_be_had"]["low"] > 0
    went = np.maximum(rows["patches"] * patch, 1.0)  # px of 256; under one a share of it says nothing
    for k, kind in enumerate(kinds):
        on, gain = (rows["off"][k] <= NEAR).astype(np.float64), rows["carried"][k] - rows["watched"]
        out[kind] = {
            "on": _ratio(on, one, video, some, n_boot, seed),
            "on_mean_of_videos": _mean_of_videos(on, video, some),
            "off_by": float(np.median(rows["off"][k][some])) if some.any() else float("nan"),
            "off_by_share": float(np.median((rows["off"][k] / went)[some])) if some.any() else float("nan"),
            "carried": _ratio(rows["carried"][k], one, video, some, n_boot, seed),
            "over_stays": _ratio(gain, one, video, some, n_boot, seed),
            "gets": _ratio(gain, to_be_had, video, some if worth else np.zeros_like(some), n_boot, seed),
            "outside": float(rows["outside"][k][some].mean()) if some.any() else float("nan"),
        }
        if kind in PATH:
            more = rows["carried"][k] - rows["carried"][list(kinds).index("both")]
            out[kind]["over_both"] = _ratio(more, one, video, some, n_boot, seed)
    out["both_answered_by"] = {
        name: float((rows["said"][some] == i).mean()) if some.any() else float("nan")
        for i, name in enumerate(("pixels", "tokens", "none"))
    }
    return out


def read_ahead(rows, kinds, n_boot=1000, seed=0, encoder="pair", patch=16.0):
    """rows: `of_video`'s of every video together, and "video".  Over every row, up to `SOON` frames ahead; by how
    far the point goes; by how far ahead, where it goes a patch or more, and two; and the lines asked of this
    `encoder` ("pair" or "frame": what a token is of), which are for patches of 16 px of the 256-pixel square
    (`patch`) and for `both` with the pixels in it."""
    soon = rows["ahead"] <= SOON
    report = {"everywhere": {}, "every_ahead": {}, "by_move": {}, "by_ahead": {}, "asked": []}
    for gap in GAPS:
        mine = rows["gap"] == gap
        report["everywhere"][str(gap)] = reading(rows, mine & soon, kinds, n_boot, seed, patch)
        report["every_ahead"][str(gap)] = [
            {"frames": ahead, **reading(rows, mine & (rows["ahead"] == ahead), kinds, n_boot, seed, patch)}
            for ahead in AHEAD
        ]
        report["by_move"][str(gap)] = [
            {**name, **reading(rows, mine & soon & some, kinds, n_boot, seed, patch)}
            for name, some in follow._bins(rows["patches"])
        ]
        report["by_ahead"][str(gap)] = [
            {"frames": ahead, "from": least, **reading(rows, here, kinds, n_boot, seed, patch)}
            for least in (1.0, 2.0)
            for ahead in AHEAD
            for here in [mine & (rows["ahead"] == ahead) & (rows["patches"] >= least)]
        ]
    for name, of_encoder, kind, measure, way, value, (near, far), (low, high) in ASKED:
        without = kind not in kinds or (kind in ("both", "path") and "pixels" not in kinds)
        if of_encoder not in ("any", encoder) or patch != NEAR or without:
            continue  # another encoder's line, or not the reading it was written for
        some = (rows["gap"] == ASKED_GAP) & (rows["ahead"] >= near) & (rows["ahead"] <= far)
        found = reading(rows, some & (rows["patches"] >= low) & (rows["patches"] < high), kinds, n_boot, seed, patch)
        got = found[kind][measure]
        met = {"least": got["value"] >= value, "under": got["value"] < value, "over": got["low"] > value}[way]
        met = bool(met) if np.isfinite([got["value"], got["low"], got["high"]]).all() else None
        report["asked"].append(
            {"name": name, "kind": kind, "measure": measure, "asked": f"{way} {value:g}", "met": met,
             "rows": found["rows"], "videos": found["videos"], "largest_video": found["largest_video"],
             "on_mean_of_videos": found[kind]["on_mean_of_videos"], **got}
        )  # fmt: skip
    return report


def format_report(report, kinds):
    def span(entry):
        if not np.isfinite(entry["value"]):
            return "not read"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    def count(entry):
        return f"{entry['rows']} rows, {entry['videos']} videos, the largest {entry['largest_video']:.2f} of the rows"

    def of(entry):
        out = [
            f"      {kind:<9} on it {span(entry[kind]['on'])}, mean of videos "
            f"{entry[kind]['on_mean_of_videos']:.2f}   off by {entry[kind]['off_by']:5.1f} px, "
            f"{entry[kind]['off_by_share']:.2f} of the way, out of the picture {entry[kind]['outside']:.2f}   "
            f"carried {span(entry[kind]['carried'])}   gets {span(entry[kind]['gets'])}   "
            f"over staying {span(entry[kind]['over_stays'])}"
            for kind in kinds
        ]
        by = entry["both_answered_by"]
        return out + [
            f"      its look: watched {span(entry['watched'])}, followed {span(entry['followed'])}, to be had "
            f"{span(entry['to_be_had'])}; both answered by "
            f"pixels {by['pixels']:.2f}, tokens {by['tokens']:.2f}, none {by['none']:.2f}"
        ]

    lines = []
    for gap, entry in report["everywhere"].items():
        lines += [
            f"every point, moved or not, velocity over the {gap} frames before, up to {SOON} frames ahead: "
            f"{count(entry)}",
            *(of(entry) if entry["rows"] else []),
        ]
        for one in report["every_ahead"][gap]:
            if one["rows"]:
                lines.append(
                    f"   every point, {one['frames']} frames ahead ({one['rows']} rows), over staying: "
                    + ", ".join(f"{kind} {span(one[kind]['over_stays'])}" for kind in kinds if kind != "stays")
                    + f"; to be had {span(one['to_be_had'])}"
                )
    for gap, bins in report["by_move"].items():
        lines.append(f"velocity over the {gap} frames before, foreseen up to {SOON} frames ahead, by patches moved")
        for entry in bins:
            if entry["rows"]:
                to = f"to {entry['to']:g}" if entry["to"] is not None else "or more"
                lines += [f"   {entry['from']:g} {to}: {count(entry)}", *of(entry)]
        for entry in report["by_ahead"][gap]:
            if entry["rows"]:
                lines += [
                    f"   {entry['frames']} frames ahead, {entry['from']:g} patches or more: {count(entry)}",
                    *of(entry),
                ]
    for one in report["asked"]:
        verdict = {True: "MET", False: "FAILED", None: "NOT READ"}[one["met"]]
        lines.append(
            f"{one['name']}: {one['kind']}, {one['measure']}, {one['asked']} asked: {span(one)} on {one['rows']} rows "
            f"of {one['videos']} videos (the largest {one['largest_video']:.2f} of them): {verdict}"
        )
    return "\n".join(lines)
