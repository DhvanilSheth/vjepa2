# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A named set of stage A runs, one command for all of them.

    python -m app.rate_views.several --set difference --out <folder>

The starts of the set are made first (`start.py`); an arm that begins from a
start is run only if that start is a displacement code by the line of the
protocol (share 0.8 to 1.3, sensitivity 0.5 or more).  Then the arms
(`train.py`), `--at-once` of them at a time.  Each run is a process of its
own with a log of its own in <folder>/logs; runs from random weights are
written under <folder>/random.  A run whose report is already there is not
run again.  One line a run is printed, and at the end a table of what the
predictions are about, read from the reports.

SETS
  difference  the difference term (protocol 11, 2026-12-18): on a token per
              frame, seeds 0 and 1, the design with and without it from a
              displacement code (A1, A8), and from random weights the
              design, the baseline, the design with it and the baseline
              with the published form (A1, A5, A8, A9).
  attribution the two other combinations from random weights (protocol 11,
              2026-12-19): the design with the published form (A10) and
              the baseline with the term over its own horizon (A11).
  split       a state in two parts (protocol 11, 2026-12-22, last), in the
              world that flickers with the setting gate W chose: from its
              starts A1, A8 and S1 to S5, from random weights A8 and S1.
              A start is used only if it passes gate W and the line of
              prediction 47.  `--starts` names the folder `gate.py` wrote
              them to; without it they are made.
  repair      the split repaired (protocol 11, 2026-12-23): S8 from the same
              starts, in the same world.
  pace        S10, motion as a way and the logarithm of the speed, from the
              same starts (protocol 11, 2026-12-23, night).
  questions   four on S10, one thing changed in each (protocol 11, 2026-12-24):
              S11, S12 and S13 from the same starts, S10 from random weights.
              `--arm` picks some of them.
  reference   S3 from random weights, to be read beside A8 and S1 of the split
              set (same entry).  It says whether `keeps` has anything to ask.
  keeps       which part of S3's loss keeps the motion that A8 does not: S3
              without the terms on its motion part (S6), that with a later
              view of one frame (S9), and A8 with one of two (A12), all from
              random weights.  Run only if S3 holds more than A8.

One copy at a time works on a folder: a second one stops at once and says who
holds it.  The hold is on while the command or any run it began is alive, also
when the command itself was stopped and its runs were not.

After the table, the same runs pair by pair: sensitivity and share of the
readout fitted at each pair of frames; and for the split set what the parts
of each state hold.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

SEEDS = (0, 1)
SETS = {
    "difference": {
        "starts": [("frame", seed) for seed in SEEDS],
        # (kind, arm, seed, from the start of that kind and seed)
        "runs": [("frame", arm, seed, True) for arm in ("A1", "A8") for seed in SEEDS]
        + [("frame", arm, seed, False) for arm in ("A1", "A5", "A8", "A9") for seed in SEEDS],
    },
    "attribution": {
        "starts": [],
        "runs": [("frame", arm, seed, False) for arm in ("A10", "A11") for seed in SEEDS],
    },
    "split": {
        "starts": [("frame", seed) for seed in SEEDS],
        "runs": [("frame", arm, seed, True) for arm in ("A1", "A8", "S1", "S2", "S3", "S4", "S5") for seed in SEEDS]
        + [("frame", arm, seed, False) for arm in ("A8", "S1") for seed in SEEDS],
        # chosen by gate W on seed 100 and passed by seeds 0 and 1 (protocol 11a, 2026-12-22)
        "world": {"flicker": (0.5, 0.0625), "hold": 2.0, "steps": 2000},
    },
}
SETS["repair"] = {
    "starts": SETS["split"]["starts"],
    "runs": [("frame", "S8", seed, True) for seed in SEEDS],
    "world": SETS["split"]["world"],
}
SETS["pace"] = dict(SETS["repair"], runs=[("frame", "S10", seed, True) for seed in SEEDS])
SETS["questions"] = dict(
    SETS["repair"],
    runs=[("frame", arm, seed, True) for arm in ("S11", "S12", "S13") for seed in SEEDS]
    + [("frame", "S10", seed, False) for seed in SEEDS],
)
SETS["reference"] = {
    "starts": [],
    "runs": [("frame", "S3", seed, False) for seed in SEEDS],
    "world": SETS["split"]["world"],
}
SETS["keeps"] = {
    "starts": [],
    "runs": [("frame", arm, seed, False) for arm in ("S6", "S9", "A12") for seed in SEEDS],
    "world": SETS["split"]["world"],
}
START_LINE = "share 0.8 to 1.3 and sensitivity 0.5 or more"
SPLIT_LINE = "gate W, share 0.7 to 1.3 and sensitivity 0.5 or more"


def _flicker_name(world):
    strength, memory = world["flicker"]
    return f"flicker{strength:g}-memory{1000 * memory:g}ms"


def start_folder(out, kind, seed, world=None):
    """The folder `start.py` writes (`gate.folder_name`)."""
    made_in = "" if world is None else f"{_flicker_name(world)}-hold{world['hold']:g}-"
    return Path(out) / f"{kind}-start-{made_in}seed{seed}"


def run_folder(out, kind, arm, seed, started, world=None):
    """The folder `train.py` writes (`train.folder_name`)."""
    made_in = "" if world is None else f"{_flicker_name(world)}-"
    return (Path(out) if started else Path(out) / "random") / f"{kind}-{arm}-{made_in}seed{seed}"


def name_of(kind, arm, seed, started):
    return f"{kind}-{arm}-seed{seed}" + ("" if started else "-random")


def _flicker_flag(world):
    return [] if world is None else ["--flicker", *(str(number) for number in world["flicker"])]


def start_command(out, kind, seed, world=None):
    command = [sys.executable, "-m", "app.rate_views.start", "--kind", kind, "--seed", str(seed), "--out", str(out)]
    if world is None:
        return command
    return command + ["--steps", str(world["steps"]), *_flicker_flag(world), "--hold", str(world["hold"])]


def run_command(out, kind, arm, seed, started, world=None, starts=None):
    command = [sys.executable, "-m", "app.rate_views.train", "--arm", arm, "--kind", kind, "--seed", str(seed)]
    command += _flicker_flag(world)
    if started:
        begin = start_folder(starts or out, kind, seed, world) / "encoder.pt"
        return command + ["--start", str(begin), "--out", str(out)]
    return command + ["--out", str(Path(out) / "random")]


def report_of(folder):
    path = Path(folder) / "report.json"
    return json.loads(path.read_text()) if path.exists() else None


def headline_of(folder):
    """The report's few numbers, or None if the run left no report."""
    report = report_of(folder)
    return None if report is None else report["headline"]


def by_pair(name, report):
    """Sensitivity and share of the readout fitted at each pair of frames."""
    if report is None:
        return f"{name:<24} no report"

    def number(entry):
        return "not read" if entry["value"] is None else f"{entry['value']:+.2f}"

    fitted = report["reading"]["readout"]
    cells = [
        f"{pair}: {number(fitted[pair]['sensitivity'])} / {number(fitted[pair]['share'])}"
        for pair in sorted(fitted, key=int)
    ]
    return f"{name:<24} " + "   ".join(cells)


def meets_start_line(short):
    """A number a report could not give (written as null) meets nothing."""
    low, high, least = short["share"][0], short["share"][1], short["sensitivity"][0]
    if low is None or high is None or least is None:
        return False
    return bool(0.8 <= low and high <= 1.3 and least >= 0.5)


def meets_split_line(report):
    """Gate W and the line of prediction 47, of a start read with both."""
    from app.rate_views import gate  # it imports this module

    return "gate" in report and gate.passes(report["gate"]["pairs"]) and gate.is_displacement_code(report["headline"])


def parts_of(name, report):
    """What the parts of a state hold, one line; an arm without parts says so."""
    from app.rate_views import state

    if report is None:
        return f"{name:<24} no report"
    short = report.get("state_headline")
    return f"{name:<24} " + ("a state in one part" if short is None else state.format_headline(short))


def in_a_process(command, log_path, holding=()):
    """`holding`: files the run keeps open too, so that a lock on one outlives this process."""
    with open(log_path, "w") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=holding).returncode


def hold(out):
    """The open file whose lock says a copy is at work on `out`, or None if there is one already."""
    lock = open(Path(out) / "several.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    lock.truncate(0)
    lock.write(f"process {os.getpid()}, begun {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lock.flush()
    return lock


def row(name, short):
    if short is None:
        return f"{name:<24} no report"

    def span(key):
        low, high = short[key]
        if low is None or high is None:
            return "not read"
        return f"{low:+.2f} to {high:+.2f}"

    return (
        f"{name:<24} share {span('share')}   sensitivity {span('sensitivity')}   "
        f"clock share {span('clock_share')}   readable at every pair: {'yes' if short['readable'] else 'no'}"
    )


def main(argv=None, go=None, log=print):
    parser = argparse.ArgumentParser(description="a named set of stage A runs")
    parser.add_argument("--set", required=True, choices=sorted(SETS), dest="which")
    parser.add_argument("--out", required=True)
    parser.add_argument("--at-once", type=int, default=2, help="runs going at one time")
    parser.add_argument("--starts", default=None, help="the folder of the starts, if not --out (flickering sets)")
    parser.add_argument("--arm", action="append", default=None, help="run this arm of the set; may be given again")
    args = parser.parse_args(argv)
    if args.at_once < 1:
        parser.error("--at-once is 1 or more")
    chosen, out = SETS[args.which], Path(args.out)
    if args.arm:
        unknown = set(args.arm) - {arm for _, arm, _, _ in chosen["runs"]}
        if unknown:
            parser.error(f"the {args.which} set has no {', '.join(sorted(unknown))}")
        chosen = dict(chosen, runs=[item for item in chosen["runs"] if item[1] in args.arm])
    world = chosen.get("world")
    if args.starts is not None and world is None:
        parser.error("--starts is for the sets in the world that flickers")
    starts = Path(args.starts or out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    lock = hold(out)
    if lock is None:
        who = (out / "several.lock").read_text()
        log(f"another copy, or a run it began, is at work on {out} (it was {who}); nothing was started")
        return 1
    with lock:
        return _run_all(args, chosen, out, starts, go or partial(in_a_process, holding=(lock.fileno(),)), log)


def _run_all(args, chosen, out, starts, go, log):
    world = chosen.get("world")

    def one(name, folder, command):
        if headline_of(folder) is not None:
            log(f"{name}: already there, not run again")
            return 0
        began = time.time()
        code = go(command, out / "logs" / f"{name}.log")
        log(f"{name}: exit {code}, {time.time() - began:.0f} s")
        return code

    def start(item):
        kind, seed = item
        folder = start_folder(starts, kind, seed, world)
        return one(f"{kind}-start-seed{seed}", folder, start_command(starts, kind, seed, world))

    with ThreadPoolExecutor(args.at_once) as pool:
        codes = list(pool.map(start, chosen["starts"]))
    usable = {}
    for kind, seed in chosen["starts"]:
        report = report_of(start_folder(starts, kind, seed, world))
        short = None if report is None else report["headline"]
        met = report is not None and (meets_start_line(short) if world is None else meets_split_line(report))
        usable[(kind, seed)] = met
        line = START_LINE if world is None else SPLIT_LINE
        log(row(f"{kind}-start-seed{seed}", short) + f"   meets its line ({line}): {met}")

    def arm(item):
        kind, name, seed, started = item
        if started and not usable.get((kind, seed), False):
            log(f"{name_of(*item)}: not run, its start is missing or missed its line")
            return None
        return one(name_of(*item), run_folder(out, *item, world), run_command(out, *item, world, starts))

    with ThreadPoolExecutor(args.at_once) as pool:
        codes += [code for code in pool.map(arm, chosen["runs"]) if code is not None]

    log(f"\n=== the {args.which} set, as read at the end of each run")
    for kind, seed in chosen["starts"]:
        log(row(f"{kind}-start-seed{seed}", headline_of(start_folder(starts, kind, seed, world))))
    for item in chosen["runs"]:
        log(row(name_of(*item), headline_of(run_folder(out, *item, world))))
    log("\n=== pair by pair, frames apart: sensitivity / share")
    for kind, seed in chosen["starts"]:
        log(by_pair(f"{kind}-start-seed{seed}", report_of(start_folder(starts, kind, seed, world))))
    for item in chosen["runs"]:
        log(by_pair(name_of(*item), report_of(run_folder(out, *item, world))))
    if world is not None:
        log("\n=== what the parts of each state hold")
        for item in chosen["runs"]:
            log(parts_of(name_of(*item), report_of(run_folder(out, *item, world))))
    failed = sum(code != 0 for code in codes)
    log(f"=== {args.which.upper()} SET DONE: {len(codes)} run or found, {failed} with an exit code other than 0")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
