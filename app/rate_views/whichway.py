# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""From which part of a split state does the step learn HOW things move?

    python -m app.rate_views.whichway --runs <folder of the arms> [--runs ...]

Every scene has three twins, each the same picture at time 0, flicker and all,
and another before and after it:

  reversed  every velocity turned round: which way along its line it moves;
  turned    every velocity turned by 90 degrees: along which line;
  speed     every speed s made 8 x 96 / s, the way kept: how fast.  The fast
            are then slow, and the speeds as a whole are those drawn before.

The state (a, m) of the anchor frame is taken from the scene and from the
twin.  Then the step is given the look of one and the motion of the other, and
what it says will be seen is held against what is seen in either.  Runs from
random weights are in a folder of their own, <folder>/random: name it too.

The step's answer is a look and not a picture.  A linear readout from the look
to the pixels of its own patch, fitted at time 0 on other scenes and on both
twins alike, turns the CHANGE of the look that the step gives into a change of
pixels.  Only the change is read, so a way that the look carries along
unchanged counts for nothing.

With D(X, Y) the change given for the look of X and the motion of Y, and T the
true later pictures of the scene less those of its twin (the flicker, the same
in both, is not in it):

  could     <L(A) - L(B), T> / <T, T>, L the look the model itself has of the
            later moment, the step's target: how much of the true difference a
            step without fault would give.
  follows   <D(A, A) - D(B, B), T> / <T, T>: how much of it the step gives when
            both parts agree; 0 for a step that does not know the motion.
  reaches   follows / could: how much of what it could.
  crossed   <D(A, B) - D(B, A), T> / <T, T>: the same with the parts crossed.
            It is `follows` if the motion is taken from the look, and less
            `follows` if from m.
  from_look (1 + crossed / follows) / 2: 1 if the look says how it moves, 0 if m
            does.  Exact if the step adds up what the two say.  If it does
            not, a value between means only that both are used: a crossed
            state is one the step never saw in training.  Not given where the
            interval of `follows` holds 0 or `reaches` is under `LEAST`: a step
            that knows no motion has none to trace.

In S8 the look of the state is that of the anchor frame alone, one and the same
for a scene and its twins, so `from_look` is 0 whatever was learned: a check of
the code and no finding.  What is read of S8 is `reaches`.  It is read a second
time with both parts taken from the one token that saw two frames
(`one_token`), as a stream would have them; the step was not trained on that
look, only the look on the other.

Read at several horizons and over them together, with intervals from
resampling scenes.  A scene in which nothing moves adds nothing.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from app.rate_views import arms, readings, world
from evals.input_format_study import pointtrack

HORIZONS = (1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0)  # seconds: moves of 0.5 to 24 px
FROM = 4  # frames between the two shown, for the state the step is taken from
LEAST = 0.05  # of `reaches`
RIDGE = 1e-3  # of the readout from the look to the pixels, over the mean square of a number of the look


def _moved_by(change):
    def twin(scenes):
        return {**scenes, **{name: change(scenes[name]) for name in ("ground_velocity", "object_velocity")}}

    return twin


def _other_speed(velocity):
    speed = velocity.norm(dim=1, keepdim=True)
    return torch.where(speed > 0, velocity * world.SPEEDS[0] * world.SPEEDS[1] / speed.clamp_min(1e-6) ** 2, velocity)


# the same scenes at time 0, moving otherwise
turned_round = _moved_by(lambda velocity: -velocity)
TWINS = {
    "reversed": turned_round,
    "turned": _moved_by(lambda velocity: torch.stack([-velocity[:, 1], velocity[:, 0]], dim=1)),
    "speed": _moved_by(_other_speed),
}


def readout(look, pixels):
    """[W, K]: ridge from look [rows, W] to pixels [rows, K], both about their means."""
    look, pixels = (x.double() - x.double().mean(dim=0) for x in (look, pixels))
    square = look.T @ look / len(look)
    # the 1e-12 is for a look that is the same everywhere, which gives a readout of zeros and not an error
    ridge = (RIDGE * square.diagonal().mean() + 1e-12) * torch.eye(len(square), dtype=torch.float64)
    return torch.linalg.solve(square + ridge, look.T @ pixels / len(look))


def shares(follows, crossed):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1.0 + np.asarray(crossed) / np.asarray(follows)) / 2.0


def summary(same, cross, own, size, n_boot=500, seed=0):
    """From the four sums of each scene [n]: the three products with T, and <T, T>."""
    picks = np.random.default_rng(seed).integers(0, len(size), size=(n_boot, len(size)))
    interval = pointtrack._interval
    follows, crossed = same.sum() / size.sum(), cross.sum() / size.sum()
    many = [part[picks].sum(axis=1) / size[picks].sum(axis=1) for part in (same, cross, own)]
    could = own.sum() / size.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        reaches = interval(float(follows / could), many[0] / many[2], len(size))
    out = {
        "could": interval(float(could), many[2], len(size)),
        "reaches": reaches,
        "follows": interval(float(follows), many[0], len(size)),
        "crossed": interval(float(crossed), many[1], len(size)),
    }
    if out["follows"]["low"] > 0 and reaches["value"] >= LEAST:
        out["from_look"] = interval(float(shares(follows, crossed)), shares(many[0], many[1]), len(size))
    else:
        out["from_look"] = interval(float("nan"), np.array([]), len(size))
    return out


def read(model, flicker=None, device="cpu", n_scenes=600, n_boot=500, one_token=False):
    """{twin: {horizon in seconds, and "all": {"could", "follows", "reaches", "crossed", "from_look"}}}."""
    batch, generator = 100, torch.Generator(device="cpu").manual_seed(readings.SCENES_SEED + 1)
    scenes = world.draw_scenes(n_scenes, generator)
    gap = FROM / readings.FPS
    # the two frames shown, then for every horizon the two of the later moment
    times = [-gap, 0.0] + [at for h in HORIZONS for at in (h - arms.REFERENCE_GAP, h)]
    times = torch.tensor(times).expand(n_scenes, -1)
    if flicker is not None:
        scenes = world.draw_flicker(scenes, times, *flicker, generator)
    patch, was_training = model.encoder.patch_size, model.training
    model.eval()

    def state_of(clip, told):
        return model.split(model.features(clip, told)) if one_token else model.state(clip, told)

    def shown(which):
        """(frames [n, 3, K, H, W], look, motion, the later looks) of the scenes or of their twins."""
        frames, states = world.render(which, times), []
        with torch.no_grad():
            for k in range(0, times.shape[1], 2):
                parts = [
                    state_of(clip.to(device), told.to(device))
                    for clip, told in zip(frames[:, :, k : k + 2].split(batch), times[:, k : k + 2].split(batch))
                ]
                states.append([torch.cat(part) for part in zip(*parts)])
        return frames, *states[0], [look.cpu().double() for look, _ in states[1:]]

    def change(look, motion, seconds):
        """The change of the look that the step gives, on the CPU."""
        out = []
        with torch.no_grad():
            for a, m in zip(look.split(batch), motion.split(batch)):
                out.append((model.step(a, m, torch.full((len(a),), seconds, device=a.device))[0] - a).cpu())
        return torch.cat(out).double()

    one, a, m, later = shown(scenes)
    now, fold = world.patches(one[:, :, 1], patch), np.arange(n_scenes) % 2
    report = {}
    for name, twin in TWINS.items():
        two, twin_a, twin_m, twin_later = shown(twin(scenes))
        maps = {}
        for held in (0, 1):  # fitted on the scenes that are not read with it
            fit = torch.from_numpy(fold != held)
            look = torch.cat([a.cpu()[fit], twin_a.cpu()[fit]]).flatten(0, 1)
            maps[held] = readout(look, torch.cat([now[fit], now[fit]]).flatten(0, 1))
        sums = {}
        for k, seconds in enumerate(HORIZONS):
            at = 3 + 2 * k
            truth = (world.patches(one[:, :, at], patch) - world.patches(two[:, :, at], patch)).double()
            same = change(a, m, seconds) - change(twin_a, twin_m, seconds)
            cross = change(a, twin_m, seconds) - change(twin_a, m, seconds)
            same, cross, own = (
                torch.stack([part[i] @ maps[int(fold[i])] for i in range(n_scenes)])
                for part in (same, cross, later[k] - twin_later[k])
            )  # in pixels
            sums[seconds] = [(x * truth).sum(dim=(1, 2)).numpy() for x in (same, cross, own, truth)]
        report[name] = {f"{seconds:g}": summary(*parts, n_boot) for seconds, parts in sums.items()}
        report[name]["all"] = summary(*(np.sum(parts, axis=0) for parts in zip(*sums.values())), n_boot)
    model.train(was_training)
    return report


def format_read(report):
    def number(entry):
        value = entry["value"]
        if value is None or not np.isfinite(value):
            return "not given"
        return f"{value:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    return "\n".join(
        f"    {name:<9} could {number(r['all']['could'])}  reaches {number(r['all']['reaches'])}  "
        f"from the look {number(r['all']['from_look'])}"
        for name, r in report.items()
    )


def main(argv=None, log=None):
    from app.rate_views import train

    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", action="append", required=True, help="a folder that holds folders of arms")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    failed = 0
    for runs in args.runs:
        found = sorted(path.parent for path in Path(runs).glob("*/model.pt"))
        log(f"=== {runs}: {len(found)} runs")
        for folder in found:
            try:
                model, report = train.saved_model(folder)
                if not hasattr(model, "split"):
                    log(f"{folder.name}: a state in one part")
                    continue
                device = train.pick_device(args.device)
                for name, one_token in (("whichway", False), ("whichway_one_token", True))[: 1 + model.alone]:
                    flicker = report["arguments"].get("flicker")
                    found_here = read(model.to(device), flicker, device, one_token=one_token)
                    (folder / f"{name}.json").write_text(json.dumps(train.without_nan(found_here), indent=1))
                    how = ", both parts from one token" if one_token else ""
                    log(f"{folder.name}, horizons together{how}:\n{format_read(found_here)}")
            except Exception as error:  # one run that cannot be read must not lose the others
                failed += 1
                log(f"{folder.name}: FAILED, {type(error).__name__}: {error}")
    log(f"=== WHICH WAY DONE, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
