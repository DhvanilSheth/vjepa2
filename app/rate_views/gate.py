# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gate W of V3_STRING/STATE_AND_STEP_DESIGN.md: does the rendered world hold
the problem the split of look and motion is for?

On the released LeVJEPA, the token of a point that does not move changes with
the gap between the frames as much as the token of one that does.  In the
rendered world as it was, still ground is the same pixels in both frames and
its token does not change, so a split could only look good there.  With a
flicker, and a start whose tokens hold the other frame's flicker
(`start.py --flicker`), it should.  This reads whether it does.

    python -m app.rate_views.gate --out <folder> [--at-once 2]

makes a start on seed 100 for every setting of `GRID` and one in the world
without a flicker, each a process of its own with a log in <folder>/logs (one
whose report is there is not made again), and prints for each whether it
passes:

  gate W   for each of the six pairs of gaps, how far still patches' tokens
           change over how far moving ones' do, from `LINE[0]` to `LINE[1]`;
  line     it is a displacement code by the point-track test: share 0.7 to
           1.3 and sensitivity 0.5 or more at all four gaps (prediction 47).

The setting to use is the first that passes both, in the order fixed before
the run: the smallest `hold`, then the longest memory.  Seeds 0 and 1 are
then made with it and have to pass too.  A folder that holds a start made
another way (no gate read, or another number of updates) is refused.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from app.rate_views import readings, several, vector, world
from evals.input_format_study import pointtrack

LINE = (0.8, 1.4)
LEVJEPA = {"1-2": 1.05, "1-4": 1.03, "1-6": 1.06, "2-4": 1.21, "2-6": 1.17, "4-6": 1.27}  # protocol 11a, 2026-12-18
STRENGTH = 0.5  # of the flicker, where a texture has 0.8
STEPS = 2000  # `start.py` has 800; at 300 the move was still poorly read, and this start is asked for more
SEED = 100  # settings are chosen on it and it is never reported as a run
GRID = [(hold, memory) for hold in (2.0, 4.0, 8.0) for memory in (0.25, 0.125, 0.0625)]  # in the order of choice


def measure(model, flicker=None, device="cpu", n_scenes=600, per_scene=4, n_boot=500, seed=readings.SCENES_SEED):
    """The gate and what the tokens hold, on scenes no model trains on.

    flicker: (strength, memory) or None.  Returns {"pairs": {"1-2": {"moving",
    "still": how far the token of a patch changes between the two gaps, over
    the distance between scenes, "ratio"}}, "met", "rows", "still_rows",
    "vector" (`vector.read` on the tokens), "swapped" {pair: ...}, "colour",
    "other_flicker": R2 of linear readouts of the colour of what is on the
    patch and of the flicker on it in the other frame, 6 frames apart}."""
    kind, patch = model.kind, model.encoder.patch_size
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scenes = world.draw_scenes(n_scenes, generator)
    scene, place, velocity = readings.picked_rows(scenes, patch, per_scene, generator)
    quiet, quiet_place, _ = readings.picked_rows(scenes, patch, per_scene, generator, still=True)
    twin = world.other_look(scenes, generator)
    shown = (pointtrack.STATIC, *readings.PAIRS)
    if flicker is not None:
        times = readings.flicker_times(kind, n_scenes, shown)
        scenes, twin = (world.draw_flicker(s, times, *flicker, generator) for s in (scenes, twin))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tokens = {gap: readings._encode(model, kind, scenes, gap, gap, device) for gap in shown}
        swapped = {gap: readings._encode(model, kind, twin, gap, gap, device)[scene, place] for gap in readings.PAIRS}
    model.train(was_training)
    both, places = torch.cat([scene, quiet]), torch.cat([place, quiet_place])
    still = np.arange(len(both)) >= len(scene)
    apart = pointtrack.between_pairs(
        {"x": {gap: tokens[gap][both, places].numpy() for gap in shown}, "video": both.numpy(), "still": still},
        n_boot=n_boot,
    )
    pairs = {}
    for name in LEVJEPA:
        moving, resting = apart["moving"][name], apart["still"][name]
        pairs[name] = {"moving": moving, "still": resting, "ratio": resting["value"] / moving["value"]}
    move, fold = (velocity * readings.LABEL_SECONDS).numpy(), scene.numpy() % readings.N_FOLDS
    rows = {gap: tokens[gap][scene, place].numpy() for gap in readings.PAIRS}
    _, holds = world.patch_labels(scenes, torch.zeros(n_scenes), patch)
    widest = max(readings.PAIRS)
    out = {
        "pairs": pairs,
        "met": passes(pairs),
        "rows": int(len(scene)),
        "still_rows": int(len(quiet)),
        "vector": vector.read(
            {"x": rows, "video": scene.numpy(), "dx": move[:, 0], "dy": move[:, 1]}, fold, readings.N_FOLDS, n_boot
        ),
        "swapped": {
            str(gap): vector.swapped(rows[gap], swapped[gap].numpy(), scene.numpy(), n_boot) for gap in readings.PAIRS
        },
        "colour": vector.r2(rows[widest], world.patch_colours(scenes, holds)[scene, place].numpy(), fold),
    }
    if flicker is not None:
        other = -widest / readings.FPS if kind == "frame" else widest / readings.FPS
        seen = world.patches(world.flicker_at(scenes, torch.full((n_scenes,), other)), patch)
        out["other_flicker"] = vector.r2(rows[widest], seen[scene, place].numpy(), fold)
    return out


def passes(pairs):
    """Gate W: every ratio inside `LINE`.  One that could not be read passes nothing."""
    return all(entry["ratio"] is not None and LINE[0] <= entry["ratio"] <= LINE[1] for entry in pairs.values())


def format_measure(found):
    ratios = "  ".join(f"{name} {entry['ratio']:.2f}" for name, entry in found["pairs"].items())
    held = f"colour R2 {found['colour']:.2f}"
    if "other_flicker" in found:
        held += f"  flicker of the other frame R2 {found['other_flicker']:.2f}"
    swapped = " ".join(f"{entry['value']:.2f}" for entry in found["swapped"].values())
    return (
        f"  gate W, still over moving: {ratios}   {'passes' if found['met'] else 'does not pass'}\n"
        f"  tokens hold: {held}   changes with another look, at {', '.join(found['swapped'])} frames: {swapped}\n"
        + vector.format_read(found["vector"])
    )


def is_displacement_code(short):
    """The line of prediction 47, from the headline of a report."""
    low, high, least = *short["share"], short["sensitivity"][0]
    return None not in (low, high, least) and bool(0.7 <= low and high <= 1.3 and least >= 0.5)


def chosen(results):
    """The first setting, in the order given, that passes both: results is a
    list of (setting, report or None)."""
    for setting, report in results:
        if report is not None and passes(report["gate"]["pairs"]) and is_displacement_code(report["headline"]):
            return setting
    return None


def folder_name(kind, seed, flicker=None, hold=None):
    """The folder `start.py` writes: as it always was without a flicker."""
    if flicker is None:
        return f"{kind}-start-seed{seed}"
    return f"{kind}-start-flicker{flicker[0]:g}-memory{1000 * flicker[1]:g}ms-hold{hold:g}-seed{seed}"


def command(out, seed, setting=None):
    line = [sys.executable, "-m", "app.rate_views.start", "--kind", "frame", "--seed", str(seed), "--out", str(out)]
    line += ["--steps", str(STEPS)]
    if setting is None:
        return line + ["--gate"]
    hold, memory = setting
    return line + ["--flicker", str(STRENGTH), str(memory), "--hold", str(hold)]


def row(name, report):
    if report is None:
        return f"{name:<30} no report"
    ratios = [entry["ratio"] for entry in report["gate"]["pairs"].values()]
    ratios = " ".join("  --" if r is None else f"{r:.2f}" for r in ratios)
    short = report["headline"]

    def span(key):
        return "not read" if None in short[key] else f"{short[key][0]:+.2f} to {short[key][1]:+.2f}"

    return (
        f"{name:<30} {ratios}   gate W: {'yes' if passes(report['gate']['pairs']) else 'no':<3}   share {span('share')}"
        f"   sensitivity {span('sensitivity')}   line: {'yes' if is_displacement_code(short) else 'no'}"
    )


def main(argv=None, go=several.in_a_process, log=print):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--at-once", type=int, default=2, help="runs going at one time")
    args = parser.parse_args(argv)
    if args.at_once < 1:
        parser.error("--at-once is 1 or more")
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def folder(setting):
        flicker = None if setting is None else (STRENGTH, setting[1])
        return out / folder_name("frame", SEED, flicker, None if setting is None else setting[0])

    wanted = [None, *GRID]
    for setting in wanted:
        report = several.report_of(folder(setting))
        if report is not None and ("gate" not in report or report["arguments"]["steps"] != STEPS):
            parser.error(f"{folder(setting)} holds a start made another way: give a folder of its own as --out")

    def one(setting):
        name = folder(setting).name
        if several.report_of(folder(setting)) is not None:
            log(f"{name}: already there, not run again")
            return 0
        began = time.time()
        code = go(command(out, SEED, setting), out / "logs" / f"{name}.log")
        log(f"{name}: exit {code}, {time.time() - began:.0f} s")
        return code

    with ThreadPoolExecutor(args.at_once) as pool:
        codes = list(pool.map(one, wanted))
    results = [(setting, several.report_of(folder(setting))) for setting in wanted]
    log(f"\n=== still over moving at {', '.join(LEVJEPA)} (LeVJEPA {' '.join(f'{r:.2f}' for r in LEVJEPA.values())})")
    for setting, report in results:
        name = "no flicker" if setting is None else f"hold {setting[0]:g}, memory {1000 * setting[1]:g} ms"
        log(row(name, report))
    setting = chosen(results[1:])
    if setting is None:
        log("=== no setting passes both: by the rule nothing further is run")
    else:
        log(f"=== the setting by the rule: hold {setting[0]:g}, memory {setting[1]:g} s, strength {STRENGTH:g}")
    failed = sum(code != 0 for code in codes)
    log(f"=== GATE DONE: {len(codes)} run or found, {failed} with an exit code other than 0")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
