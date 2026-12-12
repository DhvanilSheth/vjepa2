# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests V0, S1 and S2 of V3_STRING/EVAL_PROTOCOL.md (section 11, 2026-12-12):
the sign of the clock on real video.

Same instrument as realvideo.py (a frozen teacher's features of lone pairs as
candidates, one linear map M fitted where student and teacher see the same
pair), with three changes:

  candidates   14 instead of 7.  For a token whose first frame is at position
               a of the clip as SHOWN, the teacher's feature of (a, a + k) for
               k in +-{1, 2, 3, 4, 6, 8, 12}: the 7 pairs that run on in the
               order shown ("ahead") and the 7 that run back ("behind").
  the swap     the teacher's feature of (a + k, a) for the 7 gaps ahead: the
               SAME two frames as the candidate (a, a + k), in the other
               order.
  conditions   A  frames in filmed order, true clock         (R1, 14 candidates)
               B  frames in reverse order, clock increasing  (an ordinary
                  video that happens to be the first one backward)
               C  frames in reverse order, true clock: the times decrease

Two readings say which way a feature points.

  AS SHOWN     of a token that shows the pair (a, a + pair): is its feature
               nearer the teacher's feature of those two frames in the order
               shown than in the other order?  The two candidates hold the
               same frames, so only the order can separate them.  Reported
               as a share of tokens, and as the ORDER COORDINATE: where the
               feature lies on the line through the two, +1 at the order
               shown and -1 at the other.  The coordinate moves when a part
               of the feature turns round; the share moves only when most of
               it does.
  DIRECTION    is the nearest of the 14 candidates one that runs the way the
               scene was filmed (ahead in A, behind in B and C)?  The 14
               differ in WHICH frames they hold as well as in their order: an
               encoder that is blind to order still tells them apart.  It says
               which stretch of the scene a feature describes and is not, on
               its own, evidence about direction.

What "as shown" does and does not show.  It reads the order of a token's two
frames through whatever part of the feature depends on it: the change between
the frames, but also the picture of each frame if the encoder weights its
first and second frame differently.  It is judged through the map M, fitted
on filmed order.  So a pass says student and teacher together tell the two
orders apart; a failure says the order is not readable through M, which is
not the same as an encoder blind to it.

  S1 (B)  the gate for S2.  In B the scene runs the other way than in
          anything M was fitted on, so a code that only knows the usual
          direction fails.
  V0 (B)  for any model B is just another video: R1's instrument applied to
          the video backward, moving-token rule included.  Compared with A:
          the slope among the ahead candidates, and the direction share
          mirrored.  B's clips cover the frames A's cover; what remains
          between them is what really differs between a video and its
          reverse.
  S2 (C)  the scene did move the way it was filmed and the clock says so.
          B and C show the same frames: whatever differs between them, the
          clock did.  Against B, same tokens:
            nothing differs  the sign of the clock changes nothing
            the order coordinate falls towards -1
                             the feature turns round with the clock, wholly
                             (-1, the share near 0) or in part
            the direction share rises
                             the feature moves to a pair that runs as filmed
                             from the token's first frame (what a model
                             trained on signed spacing is asked for)
            the order coordinate falls towards 0 and the distance to BOTH
            orders grows     a decreasing clock breaks the feature; nothing
                             about its sign follows

The map M is the one of realvideo.py (`fit_canonical_map`: filmed order, true
clock, pair of 0.25 s).  A token is scored when all 14 of its candidates exist,
so a clip loses its tokens within 12 frames of either end of the video.
Nothing here imports a decoder or a model: `collect` takes the encoders as
functions.
"""

import numpy as np
import torch

from evals.input_format_study import realvideo
from evals.input_format_study.realvideo import (
    CANDIDATE_FRAMES,
    CANONICAL_FRAMES,
    FPS,
    N_TOKENS,
    PAIR_FRAMES,
    TOKEN_STRIDE,
    VALID_SHARE,
)

K = len(CANDIDATE_FRAMES)
SIGNED_FRAMES = tuple(-k for k in reversed(CANDIDATE_FRAMES)) + CANDIDATE_FRAMES  # -12 .. -1, 1 .. 12
BEHIND, AHEAD = slice(0, K), slice(K, 2 * K)  # columns of SIGNED_FRAMES
# condition -> (frames shown in reverse order, what every time is multiplied by)
CONDITIONS = {"A": (False, 1.0), "B": (True, 1.0), "C": (True, -1.0)}
DIRECTION_GATE = 0.70  # "as shown" share of B at the fitted pair below which S2 says nothing
CLIP_SPAN = (N_TOKENS - 1) * TOKEN_STRIDE + max(PAIR_FRAMES)  # frames from a clip's first to its last


def conditions(timed):
    """An encoder that takes no time cannot be told a clock that runs back."""
    return [name for name in CONDITIONS if timed or name != "C"]


def scored_tokens(start, n_frames):
    """bool [N_TOKENS]: tokens with every candidate, ahead and behind."""
    first = start + TOKEN_STRIDE * np.arange(N_TOKENS)
    reach = max(CANDIDATE_FRAMES)
    return (first - reach >= 0) & (first + reach <= n_frames - 1)


def clip_starts(n_frames, reversed_order):
    """First frames, in the order shown, of the clips of a video.  Shown in
    reverse, a clip covers the frames the clip of realvideo.py covers: the one
    that starts at filmed frame s is shown from filmed frame s + CLIP_SPAN
    down, which is position n - 1 - s - CLIP_SPAN of the reversed video."""
    starts = realvideo.clip_starts(n_frames)
    return [n_frames - 1 - s - CLIP_SPAN for s in starts] if reversed_order else starts


def expected_gap(condition):
    """Signed frames, in the order shown, of the candidate that a code which
    follows the signed clock reads: 0.25 s on by the clock it is given.  For
    A and C that is the pair 0.25 s on in the scene as filmed; for B, whose
    clock runs against the scene, it is the pair 0.25 s back in it."""
    return int(round(CANONICAL_FRAMES / CONDITIONS[condition][1]))


def forward_columns(condition):
    """Columns of SIGNED_FRAMES whose pair runs the way it was filmed."""
    return BEHIND if CONDITIONS[condition][0] else AHEAD


# --------------------------------------------------------------------------- #
# running the encoders
# --------------------------------------------------------------------------- #


def _teacher_features(teacher, frames, first, second):
    """Teacher features of the pairs (first[i, j], second[i, j]):
    [t, K, P, D] -> [t * P, K, D] float32."""
    shape = first.shape
    first, second = torch.as_tensor(first.reshape(-1)), torch.as_tensor(second.reshape(-1))
    out = teacher(torch.stack([frames[first], frames[second]], dim=2))  # [t * K, P, D]
    out = out.reshape(shape[0], shape[1], out.shape[1], out.shape[2])
    return out.permute(0, 2, 1, 3).flatten(0, 1).float()


def collect(student, teacher, fit_videos, test_videos, load, timed, device="cpu", log=None):
    """Run both encoders over the videos.

    student, teacher, load, timed: as in realvideo.collect.

    Returns {"map", "used", "skipped", "orientations"}.  "orientations" has
    "filmed" (condition A) and "reversed" (B, and C for a timed student), each
    {"conditions", "pairs", "video", "videos", "motion", "choice" [tokens,
    conditions x pairs] (column of SIGNED_FRAMES: the nearest of all 14),
    "ahead" and "behind" (index into CANDIDATE_FRAMES of the nearest within
    that set), "as_shown" (bool: nearer the token's own two frames in the
    order shown than in the other order), "order" (the order coordinate),
    "margin", "distance" [conditions x pairs, 14], "distance_other_order"
    [conditions x pairs]}: one row per scored patch token.  "video" indexes
    "videos".  "motion" is the measure of realvideo.py on the video as shown.
    """
    weight, bias, chosen, fit_used, fit_skipped = realvideo.fit_canonical_map(
        student, teacher, fit_videos, load, timed, device, log
    )
    names = conditions(timed)
    layout = {
        "filmed": [c for c in names if not CONDITIONS[c][0]],
        "reversed": [c for c in names if CONDITIONS[c][0]],
    }
    kept = ("video", "motion", "choice", "ahead", "behind", "as_shown", "order", "margin")
    rows = {key: {**{name: [] for name in kept}, "videos": []} for key in layout}
    for key, group in layout.items():
        rows[key]["distance"] = torch.zeros(
            len(group) * len(PAIR_FRAMES), len(SIGNED_FRAMES), dtype=torch.float64, device=device
        )
        rows[key]["distance_other_order"] = torch.zeros(
            len(group) * len(PAIR_FRAMES), dtype=torch.float64, device=device
        )
    used, skipped = {"fit": fit_used, "test": 0}, {"fit": fit_skipped, "test": []}
    gaps, signed = np.array(CANDIDATE_FRAMES), np.array(SIGNED_FRAMES)
    for number, video in enumerate(test_videos):
        filmed = load(video)
        n_clips = 0
        for key, group in layout.items():
            if not group:
                continue
            reverse = key == "reversed"
            clips = [(s, scored_tokens(s, len(filmed))) for s in clip_starts(len(filmed), reverse)]
            clips = [(s, keep) for s, keep in clips if keep.any()]
            if not clips:
                continue
            n_clips = max(n_clips, len(clips))
            store = rows[key]
            frames = filmed.flip(0) if reverse else filmed
            store["videos"].append(video)
            # the motion measure is the one of realvideo.py on the video as
            # shown: the teacher's features of the shortest and the longest
            # pair that run on from the token's first frame
            near, far = K, 2 * K - 1
            for start, keep in clips:
                firsts = (start + TOKEN_STRIDE * np.arange(N_TOKENS))[keep][:, None]
                candidates = _teacher_features(teacher, frames, firsts + 0 * signed, firsts + signed)  # [t * P, 14, D]
                swapped = _teacher_features(teacher, frames, firsts + gaps, firsts + 0 * gaps)  # [t * P, 7, D]
                store["motion"].append((candidates[:, near] - candidates[:, far]).norm(dim=1).cpu())
                store["video"].append(
                    torch.full((len(candidates),), len(store["videos"]) - 1, dtype=torch.long)
                )
                keep_t = torch.from_numpy(keep).to(device)
                picks, on, back, shown, place, clear = [], [], [], [], [], []
                for g, condition in enumerate(group):
                    dial = CONDITIONS[condition][1]
                    for p, pair in enumerate(PAIR_FRAMES):
                        x = realvideo._student_tokens(student, frames, start, pair, dial, timed)
                        mapped = x[keep_t].flatten(0, 1).float() @ weight + bias
                        index, d = realvideo.nearest_candidate(mapped, candidates)
                        own = CANDIDATE_FRAMES.index(pair)
                        other = (mapped - swapped[:, own]).pow(2).sum(dim=1)
                        # |m - q|^2 - |m - p|^2 = 2 (m - (p + q) / 2) . (p - q)
                        apart = (candidates[:, K + own] - swapped[:, own]).pow(2).sum(dim=1)
                        place.append(((other - d[:, K + own]) / apart.clamp_min(1e-12)).cpu())
                        picks.append(index.cpu())
                        on.append(d[:, AHEAD].argmin(dim=1).cpu())
                        back.append(K - 1 - d[:, BEHIND].argmin(dim=1).cpu())
                        shown.append((d[:, K + own] < other).cpu())
                        clear.append(realvideo.margin(d).cpu())
                        store["distance"][g * len(PAIR_FRAMES) + p] += d.sum(0).double()
                        store["distance_other_order"][g * len(PAIR_FRAMES) + p] += other.sum().double()
                for name, values in (
                    ("choice", picks), ("ahead", on), ("behind", back), ("as_shown", shown), ("order", place),
                    ("margin", clear),
                ):  # fmt: skip
                    store[name].append(torch.stack(values, dim=1))
        if n_clips == 0:
            skipped["test"].append(video)
            continue
        used["test"] += 1
        if log:
            log(f"test {number + 1}/{len(test_videos)} {video}: {n_clips} clips")
    if not rows["filmed"]["choice"]:
        raise ValueError("no test video is long enough for a scored token")
    orientations = {}
    for key, group in layout.items():
        if not group:
            continue
        store = rows[key]
        choice = torch.cat(store["choice"]).numpy().astype(np.int8)
        orientations[key] = {
            "conditions": group,
            "pairs": list(PAIR_FRAMES),
            "video": torch.cat(store["video"]).numpy(),
            "videos": store["videos"],
            "motion": torch.cat(store["motion"]).numpy(),
            "choice": choice,
            "ahead": torch.cat(store["ahead"]).numpy().astype(np.int8),
            "behind": torch.cat(store["behind"]).numpy().astype(np.int8),
            "as_shown": torch.cat(store["as_shown"]).numpy().astype(bool),
            "order": torch.cat(store["order"]).numpy().astype(np.float32),
            "margin": torch.cat(store["margin"]).numpy().astype(np.float16),
            "distance": (store["distance"] / len(choice)).cpu().numpy(),
            "distance_other_order": (store["distance_other_order"] / len(choice)).cpu().numpy(),
        }
    return {"map": chosen, "used": used, "skipped": skipped, "orientations": orientations}


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #


def _bootstrap_share(hits, totals, n_boot, seed):
    """hits, totals [videos]: the pooled share with a 95% interval from
    resampling videos."""
    hits, totals = np.asarray(hits, dtype=np.float64), np.asarray(totals, dtype=np.float64)
    if totals.sum() == 0:
        return {"value": None, "low": None, "high": None, "videos": len(totals)}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(totals), size=len(totals))
        if totals[picked].sum() > 0:
            draws.append(hits[picked].sum() / totals[picked].sum())
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return {
        "value": float(hits.sum() / totals.sum()),
        "low": float(low),
        "high": float(high),
        "videos": len(totals),
    }


def _bootstrap_median(per_video, n_boot, seed):
    """per_video: one array of token values per video.  The median over all
    tokens with a 95% interval from resampling videos."""
    kept = [np.asarray(values, dtype=np.float64) for values in per_video]
    pooled = np.concatenate(kept) if kept else np.zeros(0)
    if len(pooled) == 0:
        return {"value": None, "low": None, "high": None, "videos": len(kept)}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        drawn = np.concatenate([kept[i] for i in rng.integers(0, len(kept), size=len(kept))])
        if len(drawn):
            draws.append(np.median(drawn))
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return {"value": float(np.median(pooled)), "low": float(low), "high": float(high), "videos": len(kept)}


def _histograms(index, rows_of_video, n_videos):
    """index [tokens, pairs] into CANDIDATE_FRAMES, or -1 for a token that is
    not counted -> [videos, pairs, K]."""
    out = np.zeros((n_videos, index.shape[1], K), dtype=np.int64)
    for v, rows in enumerate(rows_of_video):
        for p in range(index.shape[1]):
            picked = index[rows, p]
            out[v, p] = np.bincount(picked[picked >= 0], minlength=K)
    return out


def _bootstrap_difference(first, second, n_boot, seed):
    """first(picked), second(picked): a number computed from the videos
    `picked` (indices, with repeats).  Returns first - second on all videos
    with a 95% interval from resampling videos, the same draw for both."""
    n = first.videos
    value = first(np.arange(n)) - second(np.arange(n))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, n, size=n)
        draw = first(picked) - second(picked)
        if np.isfinite(draw):
            draws.append(draw)
    low, high = np.percentile(draws, [2.5, 97.5]) if draws else (float("nan"), float("nan"))
    return {"value": float(value), "low": float(low), "high": float(high), "videos": int(n)}


class _PerVideo:
    """A number that is recomputed from a subset of the videos."""

    def __init__(self, videos, function):
        self.videos, self.function = videos, function

    def __call__(self, picked):
        return self.function(picked)


def analyse(data, n_boot=1000, seed=0):
    """Per condition and pair: the two shares of the module docstring ("as
    shown", "direction"), and per condition the slopes of log2 (size of the
    gap read) against log2 (pair shown).

    Only tokens that move are counted, by the rule of realvideo.analyse,
    applied within an orientation (A alone; B and C share their tokens).

    Slopes, each over moving tokens with a 95% interval over videos:
      "ahead"          nearest among the 7 candidates that run on as shown
      "behind"         nearest among the 7 that run back
      "nearest"        size of the gap of the nearest of all 14
      "among_forward"  as "nearest", over the tokens whose nearest candidate
                       is forward only
    For A, "ahead" is R1 of realvideo.py on the tokens scored here.

    "valid": at the cell M was fitted on (A, 0.25 s), at least half of the
    moving tokens read 0.25 s among the ahead candidates (the gate of
    realvideo.py).  "direction_gate": in B at 0.25 s at least DIRECTION_GATE
    of the moving tokens are nearer their own frames in the order shown than
    in the other order; below it student and teacher together do not tell
    the order of two frames apart and S2 says nothing.

    "v0": A against B on the videos both have, each with a 95% interval from
    one resampling of videos for both: the difference of their "ahead" slopes,
    and at every pair A's direction share minus B's mirrored (1 - B's).
    "s2" (timed students), the same tokens under the two clocks, at every
    pair: C's "as shown" share minus B's; C's direction share minus B's; the
    median over tokens of C's order coordinate minus B's; and the mean
    distance to each order under each clock (all scored tokens), which tells
    a feature that turns round (nearer the other order) from one that breaks
    (further from both).  B and C show the same frames, so nothing but the
    clock can make them differ: zero differences, the sign of the clock
    changes nothing.
    """
    x = np.log2(np.array(PAIR_FRAMES, dtype=np.float64) / FPS)
    group = np.zeros(len(PAIR_FRAMES))
    fitted = PAIR_FRAMES.index(CANONICAL_FRAMES)
    canonical = CANDIDATE_FRAMES.index(CANONICAL_FRAMES)
    report = {"conditions": {}, "tokens": {}, "moving_tokens": {}}
    per_video = {}
    for key, part in data["orientations"].items():
        moving = part["motion"] > np.median(part["motion"])
        videos = np.unique(part["video"])
        rows_of_video = [moving & (part["video"] == video) for video in videos]
        totals = [int(rows.sum()) for rows in rows_of_video]
        report["tokens"][key] = int(len(moving))
        report["moving_tokens"][key] = int(moving.sum())
        for g, condition in enumerate(part["conditions"]):
            columns = slice(g * len(PAIR_FRAMES), (g + 1) * len(PAIR_FRAMES))
            choice = part["choice"][:, columns].astype(np.int64)
            as_shown = part["as_shown"][:, columns]
            order = part["order"][:, columns].astype(np.float64)
            ahead = choice >= K
            forward = ahead if forward_columns(condition) == AHEAD else ~ahead
            size = np.where(ahead, choice - K, K - 1 - choice)  # index into CANDIDATE_FRAMES
            histograms = {
                "nearest": _histograms(size, rows_of_video, len(videos)),
                "among_forward": _histograms(np.where(forward, size, -1), rows_of_video, len(videos)),
                "ahead": _histograms(part["ahead"][:, columns].astype(np.int64), rows_of_video, len(videos)),
                "behind": _histograms(part["behind"][:, columns].astype(np.int64), rows_of_video, len(videos)),
            }
            slopes = {
                name: realvideo._bootstrap_slope(counts, x, group, n_boot, seed)
                for name, counts in histograms.items()
            }
            expected = SIGNED_FRAMES.index(expected_gap(condition))
            forward_hits = np.array([[int(forward[rows, p].sum()) for rows in rows_of_video] for p in range(len(x))])
            shown_hits = np.array([[int(as_shown[rows, p].sum()) for rows in rows_of_video] for p in range(len(x))])
            cells = []
            for p, pair in enumerate(PAIR_FRAMES):
                picked = choice[moving, p]
                n = int(len(picked))
                histogram = np.bincount(picked, minlength=2 * K)
                cell = {
                    "pair": pair,
                    "tokens": n,
                    "as_shown_share": _bootstrap_share(shown_hits[p], totals, n_boot, seed),
                    "order_coordinate": _bootstrap_median([order[rows, p] for rows in rows_of_video], n_boot, seed),
                    "direction_share": _bootstrap_share(forward_hits[p], totals, n_boot, seed),
                    "share_clock": float(histogram[expected] / n) if n else None,
                    "share_shown": float(histogram[SIGNED_FRAMES.index(pair)] / n) if n else None,
                    "share_ahead_canonical": float((part["ahead"][moving, columns][:, p] == canonical).mean())
                    if n
                    else None,
                    "median_margin": float(np.median(part["margin"][moving, columns][:, p].astype(np.float64)))
                    if n
                    else None,
                    "histogram": histogram.tolist(),
                    "mean_distance": part["distance"][columns][p].tolist(),
                    "mean_distance_other_order": float(part["distance_other_order"][columns][p]),
                }
                cells.append(cell)
            report["conditions"][condition] = {
                "frames_reversed": CONDITIONS[condition][0],
                "clock": CONDITIONS[condition][1],
                "expected_gap_frames": expected_gap(condition),
                "slopes": slopes,
                "cells": cells,
            }
            per_video[condition] = {
                "names": [part["videos"][int(video)] for video in videos],
                "ahead": histograms["ahead"],
                "forward_hits": forward_hits,
                "shown_hits": shown_hits,
                "order": [[order[rows, p] for rows in rows_of_video] for p in range(len(x))],
                "totals": np.array(totals),
            }
    a = report["conditions"]["A"]["cells"][fitted]
    share = a["share_ahead_canonical"]
    report["share_at_fitted_cell"] = share
    report["valid"] = bool(share is not None and share >= VALID_SHARE)
    order = report["conditions"]["B"]["cells"][fitted]["as_shown_share"]["value"]
    report["direction_gate"] = bool(order is not None and order >= DIRECTION_GATE)

    # V0: A against B, on the videos both have
    first, second = per_video["A"], per_video["B"]
    common = [name for name in first["names"] if name in set(second["names"])]
    rows_a = np.array([first["names"].index(name) for name in common], dtype=np.int64)
    rows_b = np.array([second["names"].index(name) for name in common], dtype=np.int64)

    def slope_of(part, rows):
        def slope(picked):
            return realvideo._slope(part["ahead"][rows[picked]].sum(axis=0), x, group)

        return _PerVideo(len(common), slope)

    def share_of(part, rows, p, mirrored=False, hits="forward_hits"):
        def share(picked):
            total = part["totals"][rows[picked]].sum()
            value = part[hits][p][rows[picked]].sum() / total if total else float("nan")
            return 1.0 - value if mirrored else value

        return _PerVideo(len(rows), share)

    report["v0"] = {
        "videos": len(common),
        "slope_ahead_a_minus_b": _bootstrap_difference(
            slope_of(first, rows_a), slope_of(second, rows_b), n_boot, seed
        ),
        "direction_a_minus_mirrored_b": [
            {
                "pair": pair,
                **_bootstrap_difference(
                    share_of(first, rows_a, p), share_of(second, rows_b, p, mirrored=True), n_boot, seed
                ),
            }
            for p, pair in enumerate(PAIR_FRAMES)
        ],
    }
    if "C" in per_video:  # B and C are the same tokens of the same videos
        every = np.arange(len(second["names"]))
        third = per_video["C"]
        cells_b, cells_c = report["conditions"]["B"]["cells"], report["conditions"]["C"]["cells"]
        own = [K + CANDIDATE_FRAMES.index(pair) for pair in PAIR_FRAMES]
        report["s2"] = {
            "as_shown_c_minus_b": [
                {
                    "pair": pair,
                    **_bootstrap_difference(
                        share_of(third, every, p, hits="shown_hits"),
                        share_of(second, every, p, hits="shown_hits"),
                        n_boot,
                        seed,
                    ),
                }
                for p, pair in enumerate(PAIR_FRAMES)
            ],
            "direction_c_minus_b": [
                {
                    "pair": pair,
                    **_bootstrap_difference(share_of(third, every, p), share_of(second, every, p), n_boot, seed),
                }
                for p, pair in enumerate(PAIR_FRAMES)
            ],
            "order_coordinate_c_minus_b": [
                {
                    "pair": pair,
                    **_bootstrap_median(
                        [c - b for c, b in zip(third["order"][p], second["order"][p])], n_boot, seed
                    ),
                }
                for p, pair in enumerate(PAIR_FRAMES)
            ],
            "mean_distance": [
                {
                    "pair": pair,
                    "order_shown": {
                        "B": cells_b[p]["mean_distance"][own[p]],
                        "C": cells_c[p]["mean_distance"][own[p]],
                    },
                    "other_order": {
                        "B": cells_b[p]["mean_distance_other_order"],
                        "C": cells_c[p]["mean_distance_other_order"],
                    },
                }
                for p, pair in enumerate(PAIR_FRAMES)
            ],
        }
    return report


def raw_arrays(data):
    """What `analyse` was computed from: one row per scored token."""
    out = {"signed_frames": np.array(SIGNED_FRAMES, dtype=np.int16), "pairs": np.array(PAIR_FRAMES, dtype=np.int16)}
    for key, part in data["orientations"].items():
        out[f"{key}_conditions"] = np.array(part["conditions"])
        out[f"{key}_video"] = part["video"].astype(np.int16)
        out[f"{key}_videos"] = np.array(part["videos"])
        out[f"{key}_motion"] = part["motion"].astype(np.float32)
        out[f"{key}_choice"] = part["choice"]
        out[f"{key}_margin"] = part["margin"]
        out[f"{key}_choice_ahead"] = part["ahead"]
        out[f"{key}_choice_behind"] = part["behind"]
        out[f"{key}_as_shown"] = part["as_shown"]
        out[f"{key}_order"] = part["order"]
    return out


def format_table(report):
    def percent(value, pattern="{:5.1f}"):
        return "    -" if value is None else pattern.format(100.0 * value)

    def interval(entry, pattern="{:+.2f}", scale=1.0):
        if entry is None or entry["value"] is None or not np.isfinite(entry["value"]):
            return "    -"
        low, high = pattern.format(scale * entry["low"]), pattern.format(scale * entry["high"])
        return f"{pattern.format(scale * entry['value'])} [{low}, {high}]"

    lines = [
        "moving tokens: "
        + "; ".join(
            f"{report['moving_tokens'][key]} of {report['tokens'][key]} scored ({key})" for key in report["tokens"]
        ),
        f"where the map was fitted (A, 0.25 s): {percent(report['share_at_fitted_cell'], '{:.0f}')}% read 0.25 s ahead"
        + ("" if report["valid"] else "  TOO FEW: the readings mean nothing"),
        "the order of two frames is told apart (B, 0.25 s): "
        + ("yes" if report["direction_gate"] else "NO: S1 fails and S2 says nothing"),
    ]
    names = {
        "A": "A  filmed order, true clock",
        "B": "B  reverse order, clock increasing",
        "C": "C  reverse order, true clock (decreasing)",
    }
    for condition, part in report["conditions"].items():
        lines.append(names[condition])
        lines.append(
            " pair s | own frames as shown % [95%]  | order coordinate [95%]   |"
            " nearest of 14 runs as filmed % [95%] | at the clock's 0.25 s % | at the pair shown % | margin"
        )
        for cell in part["cells"]:
            margin = "   -" if cell["median_margin"] is None else f"{cell['median_margin']:.2f}"
            lines.append(
                f"  {cell['pair'] / FPS:.3f} | {interval(cell['as_shown_share'], '{:5.1f}', 100.0):>28} |"
                f" {interval(cell['order_coordinate']):>24} |"
                f" {interval(cell['direction_share'], '{:5.1f}', 100.0):>36} |"
                f"                   {percent(cell['share_clock'])} |"
                f"               {percent(cell['share_shown'])} |   {margin}"
            )
        slopes = part["slopes"]
        lines.append(
            "   slope against the pair shown: "
            + "; ".join(
                f"{name} {interval(slopes.get(name))}" for name in ("ahead", "behind", "nearest", "among_forward")
            )
        )
    v0 = report["v0"]
    lines.append(
        f"V0  A minus B on {v0['videos']} videos: slope ahead {interval(v0['slope_ahead_a_minus_b'])}; "
        "direction share against B's mirrored, points: "
        + ", ".join(interval(entry, "{:+.1f}", 100.0) for entry in v0["direction_a_minus_mirrored_b"])
    )
    if "s2" in report:
        s2 = report["s2"]
        lines.append(
            "S2  own frames as shown, C minus B, points: "
            + ", ".join(interval(entry, "{:+.1f}", 100.0) for entry in s2["as_shown_c_minus_b"])
        )
        lines.append(
            "S2  nearest of 14 runs as filmed, C minus B, points: "
            + ", ".join(interval(entry, "{:+.1f}", 100.0) for entry in s2["direction_c_minus_b"])
        )
        lines.append(
            "S2  order coordinate, C minus B (0: the sign changes nothing; below 0: towards the other order): "
            + ", ".join(interval(entry) for entry in s2["order_coordinate_c_minus_b"])
        )
        lines.append(
            "S2  mean distance to the order shown, B -> C: "
            + ", ".join(f"{e['order_shown']['B']:.3g} -> {e['order_shown']['C']:.3g}" for e in s2["mean_distance"])
            + "; to the other order: "
            + ", ".join(f"{e['other_order']['B']:.3g} -> {e['other_order']['C']:.3g}" for e in s2["mean_distance"])
        )
    return "\n".join(lines)
