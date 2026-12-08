# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Part B of the input-format study: is motion linearly decodable from token
features, over which displacements, and does it come from inside the tubelet
or from attention between tokens?

`collect` renders the synthetic clips (stimuli.py), runs the encoder and keeps
a few token features per clip, at two depths: the patch-embedding output
("embed", before any block) and the encoder output ("output").  `analyse`
fits linear probes on the training scenes and reports, per displacement, with
intervals over the test scenes:

  direction   median angular error of a ridge probe onto (cos, sin);
              chance is 90 degrees;
  magnitude   mean absolute error, in octaves, of a ridge probe onto log2(d),
              next to the error of always answering the training mean;
  moving      AUC of a logistic probe, moving tokens against static ones.

The same probes are fitted separately for real pairs (R) and duplicated pairs
(U).  R minus U is what the within-tubelet difference contributes.  The R
direction probe is also applied to time-reversed clips (X), where the decoded
direction must turn by 180 degrees.
"""

import math

import numpy as np
import torch

from evals.input_format_study import probes, stimuli
from evals.video_tracking_frozen.eval import encode

DEPTHS = ("embed", "output")
TRANSFER_FIT = (1.0, 2.0, 4.0)


def make_feature_fn(encoder, autocast_dtype=None):
    """clip [B, 3, T, H, W] -> {"output": [B, N, D], "embed": [B, N, D] or None}.

    "embed" is read with a forward hook on `encoder.patch_embed`; an encoder
    without that attribute gives None there.
    """
    captured = {}
    patch_embed = getattr(encoder, "patch_embed", None)
    if patch_embed is not None:
        patch_embed.register_forward_hook(
            lambda module, args, output: captured.__setitem__("embed", output.detach())
        )

    @torch.no_grad()
    def features(clip, frame_times=None):
        """`frame_times` [B, T] seconds reaches only an encoder that takes
        frame times (V-JEPA 3 G1); such an encoder cannot be run without."""
        captured.clear()
        output = encode(encoder, clip, frame_times, autocast_dtype)
        embed = captured.get("embed")
        return {"output": output, "embed": None if embed is None else embed.float()}

    features.takes_frame_times = bool(getattr(encoder, "takes_frame_times", False))
    return features


def scene_conditions(displacements, n_directions, n_static):
    """(d, direction index, static variant) for every clip of one scene:
    each displacement in each direction, then `n_static` static clips."""
    moving = [(d, k, -1) for d in displacements for k in range(n_directions)]
    return moving + [(0.0, -1, j) for j in range(n_static)]


def velocity_conditions(velocities, intervals, n_directions, n_static):
    """(d, direction index, static variant, interval) for the velocity study:
    every velocity (px per second) at every sampling interval (seconds), so
    d = v * interval; then `n_static` static clips per interval."""
    moving = [(v * dt, k, -1, dt) for dt in intervals for v in velocities for k in range(n_directions)]
    return moving + [(0.0, -1, j, dt) for dt in intervals for j in range(n_static)]


def _render(family, fmt, sources, scene, condition, size, n_frames, tubelet_size, device):
    """One clip in [0, 1] and, for the object family, the object's opacity."""
    d, direction_index, variant = condition
    background = sources[scene["background"]]["images"][scene["image"]].to(device)
    k = max(direction_index, 0)
    if family == "pan":
        origin = scene["origin"] if variant < 0 else scene["static_origins"][variant]
        clip = stimuli.pan_clip(background, d, k, fmt, n_frames, size, tubelet_size, origin)
        return clip, None
    if family == "object":
        still = stimuli.render_pan(background, torch.zeros(1, 2, device=device), size, scene["origin"])
        rgb, alpha = sources[scene["object"]]["object"]
        centre = scene["centre"] if variant < 0 else scene["static_centres"][variant]
        return stimuli.object_clip(
            still[:, 0], rgb.to(device), alpha.to(device), d, k, fmt, n_frames, tubelet_size, centre
        )
    raise ValueError(f"family must be 'pan' or 'object', got {family!r}")


def collect(
    features,
    sources,
    scenes,
    family,
    fmt,
    size=256,
    n_frames=16,
    patch_size=16,
    tubelet_size=2,
    displacements=stimuli.DISPLACEMENTS,
    n_directions=stimuli.N_DIRECTIONS,
    n_static=8,
    n_tokens=8,
    batch_size=16,
    device="cpu",
    seed=0,
    splits=("train", "test"),
    conditions=None,
    frame_interval_s=None,
):
    """Token features for every clip of every scene.

    `conditions` replaces the default displacement grid; a condition's fourth
    entry, if present, is the interval between sampled frames in seconds.
    `frame_interval_s` is that interval for conditions without one.  The
    interval is recorded per row ("interval", and "v" = d / interval) and,
    for an encoder that takes frame times, turned into the times of the fed
    frames.  For any other encoder it is a label only: the clip depends on d.

    Returns a dict of arrays, one row per kept token:
      embed, output  [n, D] float32 (embed is absent if the encoder has none)
      scene, test    scene id; 1 for a test scene
      d, direction   displacement per sampled frame; direction index, -1 if static
      object         1 for a token on the moving content (every token of a
                     pan; object tokens of the object family), 0 for a
                     background token of the object family
      token          index of the token within its clip

    The tokens kept from a clip depend on (seed, scene, condition) only, not
    on the format, so R, U and X are probed at the same places.
    """
    if conditions is None:
        conditions = scene_conditions(displacements, n_directions, n_static)
    takes_times = getattr(features, "takes_frame_times", False)
    rows = {
        key: []
        for key in (
            "embed", "output", "scene", "test", "d", "direction", "object", "token", "interval", "v"
        )  # fmt: skip
    }
    pending = []  # (clip, token index tensor, meta rows, frame times)

    def flush():
        if not pending:
            return
        clips = stimuli.normalize(torch.stack([item[0] for item in pending]))
        times = torch.stack([item[3] for item in pending]).to(clips.device) if takes_times else None
        out = features(clips, times)
        for b, (_, token_index, meta, _) in enumerate(pending):
            for depth in DEPTHS:
                if out[depth] is not None:
                    rows[depth].append(out[depth][b, token_index].cpu().numpy())
            for key, values in meta.items():
                rows[key].append(values)
        pending.clear()

    for scene in scenes:
        if scene["split"] not in splits:
            continue
        if family == "object" and scene["object"] is None:
            continue
        for c, condition in enumerate(conditions):
            interval = condition[3] if len(condition) > 3 else frame_interval_s
            if takes_times and interval is None:
                raise ValueError(
                    "this encoder takes frame times: give the interval between sampled frames "
                    "(frame_interval_s, or use the velocity study)"
                )
            condition = condition[:3]
            clip, alpha = _render(
                family, fmt, sources, scene, condition, size, n_frames, tubelet_size, device
            )
            frame_times = stimuli.format_times(fmt, n_frames, tubelet_size) * (interval or 0.0)
            rng = np.random.default_rng([seed, scene["id"], c])
            n_all = (n_frames // tubelet_size) * (size // patch_size) ** 2
            if family == "pan":
                chosen = rng.choice(n_all, size=min(n_tokens, n_all), replace=False)
                on_object = np.ones(len(chosen), dtype=np.int8)
            else:
                covered = stimuli.object_tokens(alpha, patch_size, tubelet_size).flatten().cpu().numpy()
                inside, outside = np.flatnonzero(covered), np.flatnonzero(~covered)
                if len(inside) == 0:
                    continue
                inside = rng.choice(inside, size=min(n_tokens, len(inside)), replace=False)
                outside = rng.choice(outside, size=min(len(inside), len(outside)), replace=False)
                chosen = np.concatenate([inside, outside])
                on_object = np.concatenate(
                    [np.ones(len(inside), dtype=np.int8), np.zeros(len(outside), dtype=np.int8)]
                )
            meta = {
                "scene": np.full(len(chosen), scene["id"], dtype=np.int64),
                "test": np.full(len(chosen), scene["split"] == "test", dtype=np.int8),
                "d": np.full(len(chosen), condition[0], dtype=np.float32),
                "direction": np.full(len(chosen), condition[1], dtype=np.int64),
                "object": on_object,
                "token": chosen.astype(np.int64),
                "interval": np.full(len(chosen), np.nan if interval is None else interval, dtype=np.float32),
                "v": np.full(
                    len(chosen), np.nan if not interval else condition[0] / interval, dtype=np.float32
                ),
            }
            pending.append((clip, torch.as_tensor(chosen, device=device), meta, frame_times))
            if len(pending) == batch_size:
                flush()
    flush()
    return {key: np.concatenate(values) for key, values in rows.items() if values}


def _validation_scenes(scene_ids, share=0.2, seed=0):
    """A fifth of the training scenes, held out to choose the ridge strength."""
    unique = np.unique(scene_ids)
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(unique)[: max(1, round(share * len(unique)))].tolist())
    return np.array([s in held for s in scene_ids])


def _angles(direction_index, n_directions):
    return 2 * math.pi * direction_index / n_directions


def _per_d(displacements, d, fn):
    return {f"{value:g}": fn(np.isclose(d, value)) for value in displacements}


def analyse(data, n_directions=stimuli.N_DIRECTIONS, n_boot=1000, seed=0):
    """Probe report for one family.  `data` maps a format ("R", "U", "X") to
    the arrays `collect` returned; "R" is required, the others optional."""
    report = {}
    for depth in DEPTHS:
        if depth not in data["R"]:
            continue
        report[depth] = {}
        fitted = {}
        for fmt in ("R", "U"):
            if fmt not in data:
                continue
            fitted[fmt], report[depth][fmt] = _analyse_format(
                data[fmt], depth, n_directions, n_boot, seed
            )
        if "X" in data and "R" in fitted:
            report[depth]["X"] = _reversed_check(data["X"], depth, fitted["R"], n_directions, n_boot, seed)
    return report


def _analyse_format(rows, depth, n_directions, n_boot, seed):
    x_all = rows[depth]
    train = rows["test"] == 0
    test = ~train
    on_object = rows["object"] == 1
    moving = rows["d"] > 0
    validation = np.zeros(len(train), dtype=bool)
    validation[train] = _validation_scenes(rows["scene"][train], seed=seed)
    fit = train & ~validation
    scaler = probes.fit_scaler(x_all[fit])
    x = probes.scale(x_all, scaler)
    displacements = sorted(set(np.round(rows["d"][moving], 6).tolist()))
    angles = _angles(rows["direction"], n_directions)
    out = {"tokens": {"train": int(train.sum()), "test": int(test.sum())}}

    # -- direction
    use = moving & on_object
    targets = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    direction_model, lam = probes.ridge_select(
        x[fit & use], targets[fit & use], x[validation & use], targets[validation & use]
    )
    errors = np.full(len(x), np.nan)
    errors[use] = probes.angular_error_deg(probes.ridge_predict(x[use], direction_model), angles[use])
    out["direction_error_deg"] = _per_d(
        displacements,
        rows["d"],
        lambda at: probes.bootstrap_mean(
            probes.group_reduce(errors[at & use & test], rows["scene"][at & use & test]),
            n_boot,
            seed,
        ),
    )
    out["direction_ridge"] = lam

    # -- direction, fitted on a few displacements only
    narrow = use & np.isin(np.round(rows["d"], 6), TRANSFER_FIT)
    if (fit & narrow).any() and (validation & narrow).any():
        narrow_model, _ = probes.ridge_select(
            x[fit & narrow], targets[fit & narrow], x[validation & narrow], targets[validation & narrow]
        )
        narrow_errors = np.full(len(x), np.nan)
        narrow_errors[use] = probes.angular_error_deg(
            probes.ridge_predict(x[use], narrow_model), angles[use]
        )
        out["direction_error_deg_fit_on_1_2_4"] = _per_d(
            displacements,
            rows["d"],
            lambda at: probes.bootstrap_mean(
                probes.group_reduce(narrow_errors[at & use & test], rows["scene"][at & use & test]),
                n_boot,
                seed,
            ),
        )

    # -- magnitude
    log_d = np.log2(np.where(moving, rows["d"], 1.0))
    magnitude_model, _ = probes.ridge_select(
        x[fit & use], log_d[fit & use], x[validation & use], log_d[validation & use]
    )
    octaves = np.full(len(x), np.nan)
    octaves[use] = np.abs(probes.ridge_predict(x[use], magnitude_model)[:, 0] - log_d[use])
    baseline = np.abs(log_d - log_d[fit & use].mean())
    out["magnitude_error_octaves"] = _per_d(
        displacements,
        rows["d"],
        lambda at: probes.bootstrap_mean(
            probes.group_reduce(octaves[at & use & test], rows["scene"][at & use & test], np.mean),
            n_boot,
            seed,
        ),
    )
    out["magnitude_error_octaves_of_training_mean"] = _per_d(
        displacements, rows["d"], lambda at: float(baseline[at & use & test].mean())
    )

    # -- moving against static (tokens on the content, in static clips)
    static = ~moving & on_object
    out["moving_auc"] = None
    if (train & static).any() and (test & static).any():
        rng = np.random.default_rng(seed)
        moving_train = np.flatnonzero(train & use)
        moving_train = rng.choice(
            moving_train, size=min(len(moving_train), int((train & static).sum())), replace=False
        )
        picked = np.concatenate([moving_train, np.flatnonzero(train & static)])
        labels = (rows["d"][picked] > 0).astype(np.int64)
        moving_model, l2, _ = probes.logistic_select(x[picked], labels, rows["scene"][picked], 2, seed=seed)
        scores = probes.logistic_scores(x, moving_model)
        scores = scores[:, 1] - scores[:, 0]

        def auc_at(at, negatives):
            index = np.flatnonzero(test & ((at & use) | negatives))
            return probes.group_bootstrap(
                lambda pick: probes.auc(scores[index[pick]], rows["d"][index[pick]] > 0),
                rows["scene"][index],
                min(n_boot, 300),
                seed,
            )

        out["moving_auc"] = _per_d(displacements, rows["d"], lambda at: auc_at(at, static))
        out["moving_l2"] = l2
        background = moving & ~on_object
        if background.any():
            # within moving clips: object tokens against background tokens
            def which_tokens(at):
                index = np.flatnonzero(test & at & moving)
                if on_object[index].all() or not on_object[index].any():
                    return None  # the object fills the canvas, or has left it
                return probes.group_bootstrap(
                    lambda pick: probes.auc(scores[index[pick]], on_object[index[pick]]),
                    rows["scene"][index],
                    min(n_boot, 300),
                    seed,
                )

            out["object_against_background_auc"] = _per_d(displacements, rows["d"], which_tokens)

    return {"scaler": scaler, "direction": direction_model}, out


def _reversed_check(rows, depth, fitted, n_directions, n_boot, seed):
    """The R direction probe on time-reversed clips: its error against the
    rendered direction turned by 180 degrees (small if the probe reads motion)
    and against the unturned one (small only if it reads something else)."""
    test = rows["test"] == 1
    use = test & (rows["d"] > 0) & (rows["object"] == 1)
    x = probes.scale(rows[depth][use], fitted["scaler"])
    predicted = probes.ridge_predict(x, fitted["direction"])
    angles = _angles(rows["direction"][use], n_directions)
    scenes, d = rows["scene"][use], rows["d"][use]
    displacements = sorted(set(np.round(d, 6).tolist()))
    out = {}
    for name, target in (("turned", angles + math.pi), ("unturned", angles)):
        errors = probes.angular_error_deg(predicted, target)
        out[f"direction_error_deg_{name}"] = _per_d(
            displacements,
            d,
            lambda at: probes.bootstrap_mean(probes.group_reduce(errors[at], scenes[at]), n_boot, seed),
        )
    return out


def format_table(report, family):
    """Plain-text table of one family's report, one row per displacement."""
    lines = []
    for depth in DEPTHS:
        if depth not in report:
            continue
        section = report[depth]
        lines.append(f"\n{family}, features at: {depth}")
        header = (
            f"{'d (px)':>7} | {'dir err R':>16} | {'dir err U':>16} | {'rev. turned':>11} | "
            f"{'mag R':>6} {'(mean)':>7} | {'AUC R':>6} {'AUC U':>6}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for key in section["R"]["direction_error_deg"]:
            def cell(fmt, name, digits=1):
                table = section.get(fmt, {}).get(name)
                if not table or key not in table:
                    return None
                return table[key]

            def interval(entry):
                if entry is None or entry["value"] is None or entry["low"] is None:
                    return f"{'-':>16}"
                return f"{entry['value']:5.1f} [{entry['low']:4.1f},{entry['high']:5.1f}]"

            def value(entry, width, digits=2):
                number = entry["value"] if isinstance(entry, dict) else entry
                if number is None:
                    return f"{'-':>{width}}"
                return f"{number:{width}.{digits}f}"

            lines.append(
                f"{key:>7} | {interval(cell('R', 'direction_error_deg'))} | "
                f"{interval(cell('U', 'direction_error_deg'))} | "
                f"{value(cell('X', 'direction_error_deg_turned'), 11, 1)} | "
                f"{value(cell('R', 'magnitude_error_octaves'), 6)} "
                f"{value(cell('R', 'magnitude_error_octaves_of_training_mean'), 7)} | "
                f"{value(cell('R', 'moving_auc'), 6)} {value(cell('U', 'moving_auc'), 6)}"
            )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# the velocity study (experiment G1)
# --------------------------------------------------------------------------- #

VELOCITIES = (6.0, 12.0, 24.0, 48.0, 96.0, 192.0)  # px per second
INTERVALS = (1 / 24, 1 / 12, 1 / 6, 1 / 4)  # seconds between sampled frames
REFERENCE_INTERVAL = 1 / 4


def displacement_bound(d, log_v, fit, at):
    """Mean absolute error, in octaves, of the best readout of log2(v) that
    sees the displacement d exactly and nothing else: for every d, the median
    log2(v) among the fitting rows with that d.

    An encoder that is not told the sampling interval sees d only (the clip
    for (v, D) is the clip for (v D / D', D')), so no readout of its features
    can do better than this on average.
    """
    keys = np.round(np.log2(np.maximum(d, 1e-9)), 4)
    table = {key: float(np.median(log_v[fit & (keys == key)])) for key in np.unique(keys[fit])}
    overall = float(np.median(log_v[fit]))
    predicted = np.array([table.get(key, overall) for key in keys[at]])
    return float(np.abs(predicted - log_v[at]).mean()) if at.any() else float("nan")


def analyse_velocity(rows, n_directions=stimuli.N_DIRECTIONS, n_boot=1000, seed=0, depth="output"):
    """Speed constancy: can ONE linear readout give the physical velocity of
    a token's content whatever the sampling interval?

    Per interval, on the test scenes:
      direction_error_deg     ridge onto (cos, sin), fitted on all intervals;
      log2_v_error            ridge onto log2(v), fitted on all intervals;
      log2_v_error_from_d     the bound of `displacement_bound`;
      log2_v_error_transfer   the same readout fitted at the reference
                              interval only;
      displacement_reader     what that transfer error is for an encoder
                              that reads displacement: |log2(interval /
                              reference)|, 2.6 octaves at 1/24 s;
      log2_d_error            ridge onto log2(d): displacement, which every
                              encoder can see;
      log2_interval_error     ridge onto log2(interval): is the interval
                              itself in the features?

      transfer                {fitted interval: {tested interval: error}}:
                              the readout fitted at one interval only;
      transfer_slope          {fitted interval: slope of the signed error
                              against log2(tested / fitted interval)}: 0 for
                              speed constancy, 1 for a reader of displacement.

    HOW TO READ IT.  Only the transfer counts as evidence.  A readout fitted
    at a single interval cannot learn to subtract log2(interval), which is
    constant there; if it is right at other intervals, the encoder normalised
    by the interval itself.  Speed constancy is BOTH of: an error on the
    diagonal (fitted and tested at the same interval) well below
    overall["log2_v_error_of_training_mean"], and a slope near 0 in every
    row, in both directions.  A slope near 1 is displacement.  Slope 0 alone
    means nothing: a readout that always answers the mean has slope 0, and
    that is what an encoder without any velocity information gives.  The gap
    between slope 0 and slope 1 at the extremes is 2.6 octaves, against the
    0.4 or so a magnitude probe is off by in the best case (PROGRESS.md 3.2).

    The joint fit (log2_v_error) is NOT evidence of that: log2(v) = log2(d) -
    log2(interval) is linear, so where both are decodable (and the interval
    always is, for an encoder that is given it) a readout shown every
    interval does the subtraction itself.  It says the information is
    present, nothing more.
    """
    x_all = rows[depth]
    train = rows["test"] == 0
    test = ~train
    use = (rows["d"] > 0) & (rows["object"] == 1)
    validation = np.zeros(len(train), dtype=bool)
    validation[train] = _validation_scenes(rows["scene"][train], seed=seed)
    fit = train & ~validation
    x = probes.scale(x_all, probes.fit_scaler(x_all[fit & use]))
    intervals = sorted(set(np.round(rows["interval"][use], 6).tolist()))
    angles = _angles(rows["direction"], n_directions)
    log_v = np.log2(np.where(use, rows["v"], 1.0).astype(np.float64))
    log_d = np.log2(np.where(use, rows["d"], 1.0).astype(np.float64))
    log_dt = np.log2(np.where(use, rows["interval"], 1.0).astype(np.float64))

    def per_interval(fn):
        return {f"{dt:g}": fn(np.isclose(rows["interval"], dt)) for dt in intervals}

    def scene_error(errors):
        return per_interval(
            lambda at: probes.bootstrap_mean(
                probes.group_reduce(errors[at & use & test], rows["scene"][at & use & test], np.mean),
                n_boot,
                seed,
            )
        )

    def fitted_error(target, fit_rows):
        model, _ = probes.ridge_select(
            x[fit_rows & use], target[fit_rows & use], x[validation & use], target[validation & use]
        )
        errors = np.full(len(x), np.nan)
        errors[use] = np.abs(probes.ridge_predict(x[use], model)[:, 0] - target[use])
        return scene_error(errors)

    out = {"tokens": {"train": int((train & use).sum()), "test": int((test & use).sum())}}
    targets = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    direction_model, _ = probes.ridge_select(
        x[fit & use], targets[fit & use], x[validation & use], targets[validation & use]
    )
    direction = np.full(len(x), np.nan)
    direction[use] = probes.angular_error_deg(probes.ridge_predict(x[use], direction_model), angles[use])
    out["direction_error_deg"] = per_interval(
        lambda at: probes.bootstrap_mean(
            probes.group_reduce(direction[at & use & test], rows["scene"][at & use & test]), n_boot, seed
        )
    )
    out["log2_v_error"] = fitted_error(log_v, fit)
    out["log2_v_error_from_d"] = per_interval(
        lambda at: displacement_bound(rows["d"], log_v, fit & use, at & use & test)
    )
    # -- the evidence: a readout fitted at ONE interval, used at every other.
    #    At a single interval log2(interval) is constant, so the readout
    #    cannot learn to subtract it; if it is still right elsewhere, the
    #    encoder did the normalising.  Every interval takes a turn as the one
    #    fitted at, so both directions are covered: from large displacements
    #    (motion between tokens) to small (inside a tubelet) and back.
    out["transfer"], out["transfer_slope"] = {}, {}
    scored = np.flatnonzero(use & test)
    for dt_fit in intervals:
        at_fit = np.isclose(rows["interval"], dt_fit)
        if not ((fit & use & at_fit).any() and (validation & use & at_fit).any()):
            continue
        model, _ = probes.ridge_select(
            x[fit & use & at_fit],
            log_v[fit & use & at_fit],
            x[validation & use & at_fit],
            log_v[validation & use & at_fit],
        )
        signed = np.full(len(x), np.nan)
        signed[use] = probes.ridge_predict(x[use], model)[:, 0] - log_v[use]
        key = f"{dt_fit:g}"
        out["transfer"][key] = scene_error(np.abs(signed))
        # slope of the signed error against log2(test interval / fitted
        # interval): 0 for speed constancy, 1 for a reader of displacement,
        # whose answer is log2(d) - log2(fitted interval)
        shift = log_dt - np.log2(dt_fit)

        def slope(pick, signed=signed, shift=shift):
            rows_ = scored[pick]
            centred = shift[rows_] - shift[rows_].mean()
            denominator = float((centred**2).sum())
            return float((centred * signed[rows_]).sum() / denominator) if denominator > 0 else float("nan")

        out["transfer_slope"][key] = probes.group_bootstrap(
            slope, rows["scene"][scored], min(n_boot, 300), seed
        )
    reference_key = f"{REFERENCE_INTERVAL:g}"
    if reference_key in out["transfer"]:
        out["log2_v_error_transfer"] = out["transfer"][reference_key]
    out["displacement_reader"] = per_interval(
        lambda at: float(np.abs(log_dt[at & use] - np.log2(REFERENCE_INTERVAL)).mean())
    )
    out["log2_d_error"] = fitted_error(log_d, fit)
    out["log2_interval_error"] = fitted_error(log_dt, fit)
    out["log2_interval_error_of_training_mean"] = per_interval(
        lambda at: float(np.abs(log_dt[at & use & test] - log_dt[fit & use].mean()).mean())
    )
    pooled = test & use
    out["overall"] = {
        "log2_v_error": float(
            np.mean([row["value"] for row in out["log2_v_error"].values() if row["groups"]])
        ),
        "log2_v_error_from_d": displacement_bound(rows["d"], log_v, fit & use, pooled),
        # what a readout that always answers the training mean is off by: an
        # encoder with no velocity information sits here, with slope 0
        "log2_v_error_of_training_mean": float(np.abs(log_v[pooled] - log_v[fit & use].mean()).mean()),
    }
    return out


def format_velocity_table(report, family):
    lines = [
        f"\n{family}: one readout for every interval; errors in octaves unless marked",
        f"{'interval s':>10} | {'dir deg':>7} | {'log2 v':>17} | {'from d only':>11} | "
        f"{'transfer':>8} {'(d reader)':>10} | {'log2 d':>6} | {'log2 interval':>13} {'(mean)':>7}",
    ]
    lines.append("-" * len(lines[-1]))

    def number(table, key, digits=2):
        entry = (table or {}).get(key)
        value = entry["value"] if isinstance(entry, dict) else entry
        return "-" if value is None else f"{value:.{digits}f}"

    for key, row in report["log2_v_error"].items():
        spread = "-" if row["low"] is None else f"[{row['low']:.2f},{row['high']:.2f}]"
        lines.append(
            f"{key:>10} | {number(report['direction_error_deg'], key, 1):>7} | "
            f"{number(report['log2_v_error'], key):>5} {spread:>11} | "
            f"{number(report['log2_v_error_from_d'], key):>11} | "
            f"{number(report.get('log2_v_error_transfer'), key):>8} "
            f"{number(report['displacement_reader'], key):>10} | "
            f"{number(report['log2_d_error'], key):>6} | "
            f"{number(report['log2_interval_error'], key):>13} "
            f"{number(report['log2_interval_error_of_training_mean'], key):>7}"
        )
    overall = report["overall"]
    lines.append(
        f"all intervals: log2 v error {overall['log2_v_error']:.2f}, "
        f"from displacement alone {overall['log2_v_error_from_d']:.2f}"
    )
    keys = list(report.get("transfer", {}))
    if keys:
        lines.append("")
        lines.append(
            "readout fitted at ONE interval (rows), used at each (columns): log2 v error, octaves; "
            "slope 0 = speed constancy, 1 = displacement"
        )
        lines.append(
            f"(always answering the mean is off by {overall['log2_v_error_of_training_mean']:.2f}: "
            "slope 0 counts only where the diagonal is well below that)"
        )
        lines.append(f"{'fitted at':>10} | " + " ".join(f"{k:>9}" for k in keys) + " | slope [95%]")
        for fitted in keys:
            cells = " ".join(f"{number(report['transfer'][fitted], k):>9}" for k in keys)
            entry = report["transfer_slope"][fitted]
            spread = "-" if entry["low"] is None else f"[{entry['low']:+.2f},{entry['high']:+.2f}]"
            value = "-" if entry["value"] is None else f"{entry['value']:+.2f}"
            lines.append(f"{fitted:>10} | {cells} | {value} {spread}")
    return "\n".join(lines)
