# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What a model of stage A holds, read with the project's own test.

The reading is the point-track test (`evals/input_format_study/pointtrack.py`)
on rendered scenes: the label of a patch is how far its content moves in
0.25 s, the feature is the encoder's token of that patch when the two frames
are 1, 2, 4 or 6 frames apart at 24 frames per second, and a readout fitted
at one pair is used at the others.  The rows go to `pointtrack.analyse`
unchanged, so sensitivity, share, the false clock and the direction error are
that test's numbers, computed by its code.  The encoder's tokens are read,
not the output of the linear map the terms act on.

Two more readings, for the failures the design names:

  space   F3, the tokens of a frame becoming one code for the frame: the
          spread of tokens inside a frame as a share of their spread over
          all frames, and how well a token says whether its patch is the
          object or the ground (AUC of a linear readout, scenes held out).
  rank    F2, collapse: the number of directions the tokens use
          (participation ratio of their covariance).

Scenes are drawn from a seed of their own, never one a model trained on.
"""

import numpy as np
import torch

from app.rate_views import arms, world
from evals.input_format_study import pointtrack, probes

FPS = 24.0
PAIRS = pointtrack.PAIR_FRAMES  # 1, 2, 4, 6 frames
LABEL_SECONDS = pointtrack.CANONICAL_FRAMES / FPS  # 0.25 s
SCENES_SEED = 20261217
N_FOLDS = 5


def _encode(model, kind, scenes, shown_frames, told_frames, device, batch=200):
    """The encoder's tokens [n, P, D] of every scene's moment, its two frames
    `shown_frames` apart and the encoder told `told_frames`."""
    n, out = len(scenes["radius"]), []
    for start in range(0, n, batch):
        part = world.take(scenes, slice(start, start + batch))
        gap = torch.full((len(part["radius"]),), shown_frames / FPS)
        clip = world.render(part, arms.moment_times(kind, gap)).to(device)
        told = arms.moment_times(kind, torch.full_like(gap, told_frames / FPS)).to(device)
        out.append(model.features(clip, told).float().cpu())
    return torch.cat(out)


def flicker_times(kind, n, shown=PAIRS):
    """[n, K]: every time a frame is drawn at when the two frames of a moment
    are `shown` frames apart, for `world.draw_flicker`."""
    gaps = torch.tensor(shown, dtype=torch.float32) / FPS
    return arms.moment_times(kind, gaps).unique().expand(n, -1)


def picked_rows(scenes, patch, per_scene, generator, still=False):
    """(scene [rows], patch [rows], velocity [rows, 2]): up to `per_scene`
    patches of every scene that hold moving content of one kind only; with
    `still`, content that does not move."""
    velocity, kind = world.patch_labels(scenes, torch.zeros(len(scenes["radius"])), patch)
    usable = (kind >= 0) & ((velocity.norm(dim=2) > 0) != still)
    scene, place = [], []
    for s in range(len(usable)):
        candidates = usable[s].nonzero()[:, 0]
        chosen = candidates[torch.randperm(len(candidates), generator=generator)[:per_scene]]
        scene += [s] * len(chosen)
        place += chosen.tolist()
    scene, place = torch.tensor(scene), torch.tensor(place)
    return scene, place, velocity[scene, place]


def collect(model, n_scenes=600, per_scene=4, device="cpu", seed=SCENES_SEED, flicker=None):
    """The rows `pointtrack.analyse` takes, the fold of each, and the scenes'
    tokens at 4 frames apart with what each patch holds (for `space`).
    flicker: (strength, memory in seconds) of `world.draw_flicker`, over the
    same scenes and rows as without it."""
    kind, timed = model.kind, model.encoder.takes_frame_times
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    scenes = world.draw_scenes(n_scenes, generator)
    scene, place, velocity = picked_rows(scenes, model.encoder.patch_size, per_scene, generator)
    if flicker is not None:
        scenes = world.draw_flicker(scenes, flicker_times(kind, n_scenes), *flicker, generator)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        whole = {pair: _encode(model, kind, scenes, pair, pair, device) for pair in PAIRS}
        told = {}
        if timed:  # the same frames, the encoder told another number of frames lies between them
            for pair in PAIRS:
                others = [t for t in PAIRS if t != pair]
                told[pair] = {t: _encode(model, kind, scenes, pair, t, device)[scene, place].numpy() for t in others}
    model.train(was_training)
    move = (velocity * LABEL_SECONDS).numpy()
    rows = {
        "x": {pair: whole[pair][scene, place].numpy() for pair in PAIRS},
        "video": scene.numpy(),
        "dx": move[:, 0],
        "dy": move[:, 1],
        "point": place.numpy(),
        "frame": np.zeros(len(scene), dtype=np.int64),
    }
    if told:
        rows["x_told"] = told
    _, holds = world.patch_labels(scenes, torch.zeros(n_scenes), model.encoder.patch_size)
    return rows, scene.numpy() % N_FOLDS, {"tokens": whole[4].numpy(), "holds": holds.numpy()}


def space(tokens, holds, n_folds=N_FOLDS):
    """F3.  tokens [scenes, P, D]; holds [scenes, P]: 1 object, 0 ground, -1 both."""
    inside = tokens.var(axis=1).sum(axis=1).mean()
    overall = tokens.reshape(-1, tokens.shape[-1]).var(axis=0).sum()
    with_object = (holds == 1).any(axis=1)
    scene = np.repeat(np.arange(len(tokens))[:, None], tokens.shape[1], axis=1)
    pick = (holds >= 0) & with_object[:, None]
    x, y, group = tokens[pick], holds[pick].astype(np.float64), scene[pick]
    scores = np.full(len(y), np.nan)
    for k in range(n_folds):
        test = group % n_folds == k
        scaler = probes.fit_scaler(x[~test])
        model = probes.ridge_fit(probes.scale(x[~test], scaler), 2.0 * y[~test] - 1.0, 1.0)
        scores[test] = probes.ridge_predict(probes.scale(x[test], scaler), model)[:, 0]
    return {
        "spread_inside_a_frame_over_spread_overall": float(inside / overall) if overall > 0 else float("nan"),
        "object_against_ground_auc": float(probes.auc(scores, y == 1)),
        "patches": int(len(y)),
    }


def rank(features):
    """Participation ratio of the covariance of features [n, D]: D when every
    direction is used alike, 1 when one is."""
    values = np.clip(np.linalg.eigvalsh(np.cov(features, rowvar=False)), 0.0, None)
    return float(values.sum() ** 2 / (values**2).sum()) if values.sum() > 0 else 0.0


def read(model, device="cpu", n_scenes=600, n_boot=500, seed=SCENES_SEED, flicker=None):
    """The whole reading of one model, as a dict of plain numbers."""
    rows, fold, frames = collect(model, n_scenes=n_scenes, device=device, seed=seed, flicker=flicker)
    report, _ = pointtrack.analyse(rows, fold, n_folds=N_FOLDS, n_boot=n_boot)
    out = {"rows": report["rows"], "scenes": report["videos"], "pairs": list(PAIRS), "readout": {}, "clock": {}}
    for pair in PAIRS:
        fitted = report["readout"][str(pair)]
        out["readout"][str(pair)] = {key: fitted[key] for key in ("slope", "sensitivity", "share", "readable")}
        if "clock" in report and str(pair) in report["clock"]:
            out["clock"][str(pair)] = report["clock"][str(pair)]["pairs"]["share"]
    out["direction_error_deg"] = {k: v["value"] for k, v in report["direction_error_own_deg"].items()}
    out["error_of_fit_mean"] = report["error_of_fit_mean"]["value"]
    out["error_octaves"] = {str(p): report["error"][str(p)][str(p)]["value"] for p in PAIRS}
    out["space"] = space(frames["tokens"], frames["holds"])
    out["rank"] = rank(rows["x"][4])
    out["width"] = int(rows["x"][4].shape[1])
    return out


def headline(reading):
    """The few numbers the predictions are about: over the pairs a readout is
    fitted at, the range of the share, of the sensitivity and of the clock
    share."""

    def span(values):
        values = [v for v in values if np.isfinite(v)]
        return (float(min(values)), float(max(values))) if values else (float("nan"), float("nan"))

    fitted = reading["readout"].values()
    return {
        "share": span(r["share"]["value"] for r in fitted),
        "sensitivity": span(r["sensitivity"]["value"] for r in fitted),
        "clock_share": span(c["value"] for c in reading["clock"].values()),
        "readable": all(r["readable"] for r in fitted),
        "object_against_ground_auc": reading["space"]["object_against_ground_auc"],
        "spread_inside": reading["space"]["spread_inside_a_frame_over_spread_overall"],
        "rank": reading["rank"],
    }
