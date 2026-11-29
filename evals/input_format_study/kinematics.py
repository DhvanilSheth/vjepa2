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
    def features(clip):
        captured.clear()
        with torch.autocast(
            device_type=clip.device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            output = encoder(clip)
        embed = captured.get("embed")
        return {"output": output.float(), "embed": None if embed is None else embed.float()}

    return features


def scene_conditions(displacements, n_directions, n_static):
    """(d, direction index, static variant) for every clip of one scene:
    each displacement in each direction, then `n_static` static clips."""
    moving = [(d, k, -1) for d in displacements for k in range(n_directions)]
    return moving + [(0.0, -1, j) for j in range(n_static)]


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
):
    """Token features for every clip of every scene.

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
    conditions = scene_conditions(displacements, n_directions, n_static)
    rows = {
        key: [] for key in ("embed", "output", "scene", "test", "d", "direction", "object", "token")
    }
    pending = []  # (clip, token index tensor, meta rows)

    def flush():
        if not pending:
            return
        clips = stimuli.normalize(torch.stack([item[0] for item in pending]))
        out = features(clips)
        for b, (_, token_index, meta) in enumerate(pending):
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
            clip, alpha = _render(
                family, fmt, sources, scene, condition, size, n_frames, tubelet_size, device
            )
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
            }
            pending.append((clip, torch.as_tensor(chosen, device=device), meta))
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
