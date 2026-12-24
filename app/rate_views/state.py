# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What the parts of a state hold, read when a run ends and again from its folder:

    python -m app.rate_views.state --runs <folder of the arms> [--runs ...]

The second writes `state_again.json` beside the report and changes nothing else.
The readings of section 5 of V3_STRING/STATE_AND_STEP_DESIGN.md, on the look `a`
and the motion `m` of the arms of `split.py` and, for comparison, on the tokens
of any arm.

The scenes, rows and flicker are drawn as `gate.measure` draws them, from a
seed no model trains on: up to four moving patches and four still ones of
every scene.  A still patch is still ground, and only a scene with a moving
object has any, so still is always read where something moves.

For each part, at 1, 2, 4 and 6 frames between the two shown (the time told is
the true one):

  present    the point-track test: sensitivity and share.  On m it reads the
             displacement left beside a velocity, on a the speed left in it.
             It cannot see a velocity held as such, so on a the gain of the
             next one, at the gap it is fitted at, is read as well.
  vector     `vector.read`: gain, share, degree, both directions.
  swapped    the part of the spread at moving patches that changes when the
             scene is drawn again with the same motion and another look.
  colour     R2 of a linear readout of the colour of what is on the patch.
  rank       how many directions are used (participation ratio).

In S10 "m" is the velocity made of its way and its pace; the way and the logarithm
of the velocity's length are read too, as `way_and_speed`, where the present test
sees the logarithm.

For m alone:

  near       the same on the patches that move by one patch at most between the
             two frames of the widest gap (32 pixels a second): which way a patch
             went that moved further is hardly in the tokens at all, and backwards
             for the fastest at 6 frames, so over all speeds not even a true speed
             along the way m gives has a degree or a share at 4 and 6 frames.
  ceiling    `vector` of just that, the true speed along the way m gives, on all
             of them and on the near ones: what m could have.
  still      its median size at still patches over that at moving ones.
  constant   how well the number 1 is read from m at moving patches by a
             linear map without an offset: 1.00 if m holds a "moving" number,
             0 for a velocity.  Described and not judged.
  gain_on    the gain at object and at ground patches apart, of the readout
             fitted at the gap it is used at.  Described and not judged.

And for the step:

  two_steps  Phi over h/2 applied twice against Phi over h: the root mean
             square of their distance over that of the step itself, from the
             state at 4 frames, for each of `HORIZONS` and the mean of them:
             of a, of m, and of both, each over its own spread and with an
             equal say, as in the loss.  In S8 it begins from the look of the
             frame alone, as its step was trained to.  The other readings of a
             are of the look in the token of the two frames in every arm.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from app.rate_views import readings, split, vector, world
from evals.input_format_study import pointtrack

HORIZONS = (0.125, 0.25, 0.5, 1.0)  # seconds, of the reading of the step
STEP_FROM = 4  # frames between the two shown, for the state the step is taken from


def _of_one_frame(model, scenes, device, batch=200):
    """The tokens [n, P, D] of every scene's anchor frame shown by itself."""
    n, out = len(scenes["radius"]), []
    for start in range(0, n, batch):
        part = world.take(scenes, slice(start, start + batch))
        zero = torch.zeros(len(part["radius"]), 1)
        out.append(model.features(world.render(part, zero).to(device), zero.to(device)).float().cpu())
    return torch.cat(out)


def collect(model, flicker, device, n_scenes, per_scene, seed):
    """Tokens of every scene, and of its twin with another look, at every
    gap, with the rows that move and those that do not."""
    patch, kind = model.encoder.patch_size, model.kind
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scenes = world.draw_scenes(n_scenes, generator)
    scene, place, velocity = readings.picked_rows(scenes, patch, per_scene, generator)
    quiet, quiet_place, _ = readings.picked_rows(scenes, patch, per_scene, generator, still=True)
    _, holds = world.patch_labels(scenes, torch.zeros(n_scenes), patch)
    colours = world.patch_colours(scenes, holds)[scene, place]
    twin = world.other_look(scenes, generator)
    if flicker is not None:
        times = readings.flicker_times(kind, n_scenes)
        scenes, twin = (world.draw_flicker(s, times, *flicker, generator) for s in (scenes, twin))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tokens, other = (
            {gap: readings._encode(model, kind, s, gap, gap, device) for gap in readings.PAIRS} for s in (scenes, twin)
        )
        alone = _of_one_frame(model, scenes, device) if getattr(model, "alone", False) else None
    model.train(was_training)
    return {
        "tokens": tokens,
        "alone": alone,
        "other": {gap: value[scene, place] for gap, value in other.items()},
        "moving": (scene, place),
        "still": (quiet, quiet_place),
        "move": (velocity * readings.LABEL_SECONDS).numpy(),
        "object": holds[scene, place].numpy() == 1,
        "colour": colours.numpy(),
    }


def read_part(x, other, found, n_boot):
    """x, other {gap: [rows, W]}: one part at the moving rows and at their twins with another look."""
    scene, move = found["moving"][0].numpy(), found["move"]
    fold, widest = scene % readings.N_FOLDS, max(readings.PAIRS)
    rows = {
        "x": x, "video": scene, "dx": move[:, 0], "dy": move[:, 1],
        "point": found["moving"][1].numpy(), "frame": np.zeros(len(scene), dtype=np.int64),
    }  # fmt: skip
    report, _ = pointtrack.analyse(rows, fold, n_folds=readings.N_FOLDS, n_boot=n_boot)
    return {
        "present": {
            str(pair): {key: report["readout"][str(pair)][key] for key in ("sensitivity", "share", "readable")}
            for pair in readings.PAIRS
        },
        "vector": vector.read(rows, fold, readings.N_FOLDS, n_boot),
        "swapped": {str(gap): vector.swapped(x[gap], other[gap], scene, n_boot) for gap in readings.PAIRS},
        "colour": vector.r2(x[widest], found["colour"], fold),
        "rank": readings.rank(x[4]),
    }


def still_over_moving(moving, still, moving_scene, still_scene, n_boot=500, seed=0):
    """The median length of `still` [rows, W] over that of `moving` [rows, W],
    with an interval from resampling scenes."""
    sizes = [np.linalg.norm(part, axis=1) for part in (moving, still)]
    names = np.unique(np.concatenate([moving_scene, still_scene]))
    of = [[size[scene == name] for name in names] for size, scene in zip(sizes, (moving_scene, still_scene))]
    draws, random = np.full(n_boot, np.nan), np.random.default_rng(seed)
    for b, picks in enumerate(random.integers(0, len(names), size=(n_boot, len(names)))):
        first, second = (np.concatenate([part[i] for i in picks]) for part in of)
        if len(first) and len(second):
            draws[b] = np.median(second) / np.median(first)
    return pointtrack._interval(float(np.median(sizes[1]) / np.median(sizes[0])), draws, len(names))


def near(found, patch):
    """Which of the moving rows move by `patch` pixels at most between the two frames of the widest gap."""
    length = np.linalg.norm(found["move"], axis=1) / readings.LABEL_SECONDS  # pixels a second
    return length * max(readings.PAIRS) / readings.FPS <= patch * (1.0 + 1e-6)


def only(found, keep):
    """`found` with those of its moving rows alone."""
    scene, place = found["moving"]
    rows = {name: found[name][keep] for name in ("move", "object", "colour")}
    return {**found, **rows, "moving": (scene[torch.from_numpy(keep)], place[torch.from_numpy(keep)])}


def ceiling(m, found, n_boot):
    """`vector.read` of the true speed along the way m [rows, 2 or more] says, for each gap; None where the way is
    not in two numbers."""
    if next(iter(m.values())).shape[1] != 2:
        return None
    move, scene = found["move"].astype(np.float64), found["moving"][0].numpy()
    length = np.linalg.norm(move, axis=1, keepdims=True)
    best = {gap: x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12) * length for gap, x in m.items()}
    rows = {"x": best, "video": scene, "dx": move[:, 0], "dy": move[:, 1]}
    return vector.read(rows, scene % readings.N_FOLDS, readings.N_FOLDS, n_boot)


def constant(x):
    """1 less the squared error of the best linear map, without an offset, of x [rows, W] to the number 1."""
    x = np.asarray(x, dtype=np.float64)
    answer = x @ np.linalg.lstsq(x, np.ones(len(x)), rcond=None)[0]
    return float(1.0 - np.square(1.0 - answer).mean())


def gain_on(x, found):
    """{gap: {"object", "ground"}}: the mean of (answer along the true way / true length) at each kind of patch."""
    scene, move = found["moving"][0].numpy(), found["move"].astype(np.float64)
    length = np.linalg.norm(move, axis=1)
    out = {}
    for gap in readings.PAIRS:
        answer = vector.out_of_fold(x[gap], move, scene % readings.N_FOLDS, readings.N_FOLDS)
        gain = (answer * move).sum(axis=1) / length**2
        out[str(gap)] = {"object": float(gain[found["object"]].mean()), "ground": float(gain[~found["object"]].mean())}
    return out


def split_at(model, tokens, frames):
    """(a, m) of tokens whose two frames were told to be `frames` apart: S12 has to know, the others cannot."""
    if not getattr(model, "formula", False):
        return model.split(tokens)
    return model.split(tokens, torch.full((len(tokens),), frames / readings.FPS, device=tokens.device))


def two_steps(model, tokens, device, batch=200, alone=None):
    """{seconds: {"a", "m", "both"}, "mean": the same}, distance over size; tokens [n, P, D] at `STEP_FROM` frames.
    `alone`: the tokens the look is taken from, if not those."""
    out = {}
    with torch.no_grad():
        parts = [split_at(model, t.to(device), STEP_FROM) for t in tokens.split(batch)]
        a, m = (torch.cat(part) for part in zip(*parts))
        if alone is not None:
            a = torch.cat([model.look(t.to(device)) for t in alone.split(batch)])
        spreads = [np.float64(split.spread(part)) for part in (a, m)]  # one of 0 then gives no number, and no error

        def step(state, seconds):
            parts = zip(state[0].split(batch), state[1].split(batch))
            moved = [model.step(x, y, torch.full((len(x),), seconds, device=x.device)) for x, y in parts]
            return tuple(torch.cat(part) for part in zip(*moved))

        def apart(one, other):
            each = [float((x - y).square().mean()) / v for x, y, v in zip(one, other, spreads)]
            return np.sqrt([*each, sum(each) / 2.0])

        for seconds in HORIZONS:
            once, twice = step((a, m), seconds), step(step((a, m), seconds / 2), seconds / 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"{seconds:g}"] = apart(twice, once) / apart(once, (a, m))
    out["mean"] = np.mean(list(out.values()), axis=0)
    return {key: dict(zip(("a", "m", "both"), map(float, found))) for key, found in out.items()}


def read(model, flicker=None, device="cpu", n_scenes=600, per_scene=4, n_boot=500, seed=readings.SCENES_SEED):
    """{"tokens": reading, and for a model with a split state "a", "m" and "two_steps"}."""
    found = collect(model, flicker, device, n_scenes, per_scene, seed)
    where, quiet = found["moving"], found["still"]
    parts = {"tokens": lambda x, gap: x}
    if hasattr(model, "split"):

        paced = getattr(model, "pace", False)

        def velocity(x, gap):
            with torch.no_grad():
                m = split_at(model, x.to(device), gap)[1]
                return (model.velocity(m) if paced else m).cpu()

        def part(which):
            def of(x, gap):
                with torch.no_grad():
                    return split_at(model, x.to(device), gap)[which].cpu()

            return of

        parts.update(a=part(0), m=velocity)
        if paced:
            parts["way_and_speed"] = lambda x, gap: model.way_and_speed(part(1)(x, gap))
    out, rows = {}, {}
    for name, of in parts.items():
        rows[name] = {gap: of(value[where], gap).numpy() for gap, value in found["tokens"].items()}
        other = {gap: of(value, gap).numpy() for gap, value in found["other"].items()}
        out[name] = read_part(rows[name], other, found, n_boot)
        if name == "m":
            others = other
    if "m" in out:
        m, scenes = rows["m"], [index[0].numpy() for index in (where, quiet)]
        resting = {gap: parts["m"](value[quiet], gap).numpy() for gap, value in found["tokens"].items()}
        out["m"]["still"] = {
            str(gap): still_over_moving(m[gap], resting[gap], *scenes, n_boot=n_boot) for gap in readings.PAIRS
        }
        out["m"]["constant"] = constant(m[4])
        out["m"]["gain_on"] = gain_on(m, found)
        keep = near(found, model.encoder.patch_size)
        slow = only(found, keep)
        slow_m = {gap: x[keep] for gap, x in m.items()}
        out["m"]["near"] = read_part(slow_m, {gap: x[keep] for gap, x in others.items()}, slow, n_boot)
        out["m"]["near"]["rows"] = [int(keep.sum()), len(keep)]
        out["m"]["ceiling"] = {"all": ceiling(m, found, n_boot), "near": ceiling(slow_m, slow, n_boot)}
        out["two_steps"] = two_steps(model, found["tokens"][STEP_FROM], device, alone=found["alone"])
    return out


def _span(values):
    """The lowest and the highest; None if one of them could not be read."""
    values = list(values)
    return None if any(v is None or not np.isfinite(v) for v in values) else (float(min(values)), float(max(values)))


def _given(value):
    return None if value is None or not np.isfinite(value) else float(value)


def headline(report):
    """What the predictions on the state are about, over the four gaps, or
    None for an arm without one.  A span is None, and its line missed, if one
    gap gives no number."""
    if "m" not in report:
        return None
    a, m = report["a"], report["m"]
    fitted = m["vector"].values()
    seen = [r for r in m["present"].values() if r["sensitivity"]["value"] >= pointtrack.MIN_SENSITIVITY]
    return {
        "vector_share": _span(r["share"]["value"] for r in fitted),
        "vector_readable": all(r["readable"] for r in fitted),
        "degree": _span(r["degree"]["value"] for r in fitted),
        "directions": _span(r["directions"]["value"] for r in fitted),
        "present_share": _span(r["share"]["value"] for r in seen) if seen else "nowhere readable",
        "rank_m": _given(m["rank"]),
        "colour_m": _given(m["colour"]),
        "colour_a": _given(a["colour"]),
        "look_swap": _span(r["value"] for r in m["swapped"].values()),
        "speed_in_a": _span(r["sensitivity"]["value"] for r in a["present"].values()),
        "velocity_in_a": _span(r["gain"][pair]["value"] for pair, r in a["vector"].items()),
        "still": _span(r["value"] for r in m["still"].values()),
        "two_steps": _given(report["two_steps"]["mean"]["both"]),
        **_near_of(m),
        **_pace_of(report),
    }


def _near_of(m):
    """The lines of a velocity on the patches that move by one patch at most, and what the way alone would allow."""
    if "near" not in m:
        return {}
    fitted, best = m["near"]["vector"].values(), m["ceiling"]["near"]
    return {
        "near_share": _span(r["share"]["value"] for r in fitted),
        "near_readable": all(r["readable"] for r in fitted),
        "near_degree": _span(r["degree"]["value"] for r in fitted),
        "near_directions": _span(r["directions"]["value"] for r in fitted),
        "near_look_swap": _span(r["value"] for r in m["near"]["swapped"].values()),
        "near_ceiling_degree": None if best is None else _span(r["degree"]["value"] for r in best.values()),
        "near_ceiling_share": None if best is None else _span(r["share"]["value"] for r in best.values()),
    }


def _pace_of(report):
    """How well S10's own logarithm of the speed is one, and the displacement left in it."""
    if "way_and_speed" not in report:
        return {}
    read = report["way_and_speed"]["present"].values()
    return {
        "speed_sensitivity": _span(r["sensitivity"]["value"] for r in read),
        "speed_share": _span(r["share"]["value"] for r in read),
    }


def _format_near(short, span):
    if "near_degree" not in short:
        return ""
    return (
        f"   moves of a patch at most: vector share {span('near_share')} "
        f"(readable: {'yes' if short['near_readable'] else 'no'})  degree {span('near_degree')}  "
        f"directions {span('near_directions')}  look swap {span('near_look_swap')}  "
        f"with the true speed: degree {span('near_ceiling_degree')}  share {span('near_ceiling_share')}"
    )


def format_headline(short):
    def span(key):
        value = short[key]
        if isinstance(value, str):
            return value
        return "not given" if value is None else f"{value[0]:+.2f} to {value[1]:+.2f}"

    def one(key):
        return "not given" if short.get(key) is None else f"{short[key]:.2f}"  # older reports have no rank_m

    return (
        f"motion part: vector share {span('vector_share')} (readable: {'yes' if short['vector_readable'] else 'no'})  "
        f"rank {one('rank_m')}  degree {span('degree')}  directions {span('directions')}  "
        f"present share {span('present_share')}  "
        f"still over moving {span('still')}  look swap {span('look_swap')}  colour R2 {one('colour_m')}   "
        f"look part: colour R2 {one('colour_a')}  speed {span('speed_in_a')}  "
        f"velocity {span('velocity_in_a')}   "
        f"two steps against one {one('two_steps')}"
        + _format_near(short, span)
        + (f"   its speed: sensitivity {span('speed_sensitivity')}  " if "speed_share" in short else "")
        + (f"share {span('speed_share')}" if "speed_share" in short else "")
    )


def main(argv=None, log=None):
    from app.rate_views import train

    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", action="append", required=True, help="a folder that holds folders of arms")
    parser.add_argument("--arm", action="append", default=None, help="read this arm alone; may be given again")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    failed = 0
    for runs in args.runs:
        for folder in sorted(path.parent for path in Path(runs).glob("*/model.pt")):
            try:
                model, report = train.saved_model(folder)
                if not hasattr(model, "split") or (args.arm and report["arm"] not in args.arm):
                    continue
                device = train.pick_device(args.device)
                found = read(model.to(device), report["arguments"].get("flicker"), device)
                short = headline(found)
                again = train.without_nan({"state": found, "state_headline": short})
                (folder / "state_again.json").write_text(json.dumps(again, indent=1))
                log(f"{folder.name}: {format_headline(short)}")
            except Exception as error:  # one run that cannot be read must not lose the others
                failed += 1
                log(f"{folder.name}: FAILED, {type(error).__name__}: {error}")
    log(f"=== READ AGAIN, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
