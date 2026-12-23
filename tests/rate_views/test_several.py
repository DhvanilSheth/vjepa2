# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""app/rate_views/several.py: a named set of stage A runs by one command.
The runs themselves are stood in for; one test runs two real ones, short."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from app.rate_views import several, start, train

GOOD = {"share": [0.95, 1.2], "sensitivity": [0.6, 0.8], "clock_share": [0.0, 0.1], "readable": True}
READING = {
    "readout": {
        "6": {"sensitivity": {"value": 0.8}, "share": {"value": 0.95}},
        "1": {"sensitivity": {"value": 0.6}, "share": {"value": 1.2}},
        "2": {"sensitivity": {"value": 0.1}, "share": {"value": None}},
    }
}


def stand_in(headlines=None, codes=None, seen=None):
    """A `go` that writes the report its command would, and no more."""

    def go(command, log_path):
        Path(log_path).write_text("the run's own lines\n")
        if seen is not None:
            seen.append(list(command))
        module, given = command[2], dict(zip(command[3::2], command[4::2]))
        arm = "start" if module.endswith(".start") else given["--arm"]
        folder = Path(given["--out"]) / f"{given['--kind']}-{arm}-seed{given['--seed']}"
        name = folder.name + ("-random" if folder.parent.name == "random" else "")
        code = (codes or {}).get(name, 0)
        if code == 0:
            folder.mkdir(parents=True, exist_ok=True)
            report = {"headline": (headlines or {}).get(name, GOOD), "reading": READING}
            (folder / "report.json").write_text(json.dumps(report))
        return code

    return go


def run(folder, which="difference", **how):
    lines, seen = [], []
    failed = several.main(
        ["--set", which, "--out", str(folder), "--at-once", "1"],
        go=stand_in(seen=seen, **how),
        log=lines.append,
    )
    return failed, lines, seen


class TheSet(unittest.TestCase):
    def test_the_runs_of_the_difference_set(self):
        chosen = several.SETS["difference"]
        self.assertEqual(chosen["starts"], [("frame", 0), ("frame", 1)])
        from_start = sorted((arm, seed) for kind, arm, seed, started in chosen["runs"] if started)
        at_random = sorted((arm, seed) for kind, arm, seed, started in chosen["runs"] if not started)
        self.assertEqual(from_start, [("A1", 0), ("A1", 1), ("A8", 0), ("A8", 1)])
        self.assertEqual(at_random, [(arm, seed) for arm in ("A1", "A5", "A8", "A9") for seed in (0, 1)])
        self.assertEqual({kind for kind, *_ in chosen["runs"]}, {"frame"})

    def test_the_runs_of_the_attribution_set(self):
        chosen = several.SETS["attribution"]
        self.assertEqual(chosen["starts"], [])
        self.assertEqual(chosen["runs"], [("frame", arm, seed, False) for arm in ("A10", "A11") for seed in (0, 1)])
        with tempfile.TemporaryDirectory() as folder:
            failed, lines, seen = run(folder, "attribution")
            self.assertTrue((Path(folder) / "random" / "frame-A11-seed1" / "report.json").exists())
        self.assertEqual(failed, 0)
        self.assertEqual([dict(zip(c[3::2], c[4::2]))["--arm"] for c in seen], ["A10", "A10", "A11", "A11"])
        self.assertFalse(any("--start" in c for c in seen))
        self.assertEqual(lines[-1], "=== ATTRIBUTION SET DONE: 4 run or found, 0 with an exit code other than 0")
        self.assertEqual(several.by_pair("a run", None), f"{'a run':<24} no report")

    def test_the_commands_are_those_of_the_two_modules(self):
        out = Path("/o")
        command = several.start_command(out, "frame", 1)
        self.assertEqual(command[:3], [sys.executable, "-m", "app.rate_views.start"])
        self.assertEqual(command[3:], ["--kind", "frame", "--seed", "1", "--out", "/o"])
        begun = several.run_command(out, "frame", "A8", 1, True)
        self.assertEqual(begun[:3], [sys.executable, "-m", "app.rate_views.train"])
        self.assertEqual(begun[3:], ["--arm", "A8", "--kind", "frame", "--seed", "1",
                                     "--start", "/o/frame-start-seed1/encoder.pt", "--out", "/o"])  # fmt: skip
        fresh = several.run_command(out, "frame", "A9", 0, False)
        self.assertEqual(fresh[3:], ["--arm", "A9", "--kind", "frame", "--seed", "0", "--out", "/o/random"])
        self.assertNotIn("--start", fresh)
        self.assertEqual(several.run_folder(out, "frame", "A9", 0, False), Path("/o/random/frame-A9-seed0"))
        self.assertEqual(several.run_folder(out, "frame", "A8", 1, True), Path("/o/frame-A8-seed1"))

    def test_the_line_a_start_must_meet(self):
        self.assertTrue(several.meets_start_line(GOOD))
        self.assertTrue(several.meets_start_line({**GOOD, "share": [0.8, 1.3], "sensitivity": [0.5, 0.9]}))
        self.assertFalse(several.meets_start_line({**GOOD, "share": [0.79, 1.2]}))
        self.assertFalse(several.meets_start_line({**GOOD, "share": [0.95, 1.31]}))
        self.assertFalse(several.meets_start_line({**GOOD, "sensitivity": [0.49, 0.8]}))
        self.assertFalse(several.meets_start_line({**GOOD, "share": [None, None]}))  # a share that was not read
        self.assertFalse(several.meets_start_line({**GOOD, "sensitivity": [None, 0.8]}))
        unread = several.row("a run", {**GOOD, "clock_share": [None, None]})
        self.assertIn("clock share not read", unread)
        self.assertIn("share +0.95 to +1.20", unread)


class RunningIt(unittest.TestCase):
    def test_starts_first_then_every_arm_and_a_table(self):
        with tempfile.TemporaryDirectory() as folder:
            failed, lines, seen = run(folder)
            self.assertEqual(failed, 0)
            self.assertEqual([c[2].split(".")[-1] for c in seen], ["start"] * 2 + ["train"] * 12)
            self.assertEqual(len(list((Path(folder) / "logs").glob("*.log"))), 14)
            self.assertTrue((Path(folder) / "random" / "frame-A9-seed1" / "report.json").exists())
            self.assertTrue((Path(folder) / "frame-A8-seed0" / "report.json").exists())
        self.assertEqual(lines[-1], "=== DIFFERENCE SET DONE: 14 run or found, 0 with an exit code other than 0")
        begins = lines.index("\n=== the difference set, as read at the end of each run")
        pairs = lines.index("\n=== pair by pair, frames apart: sensitivity / share")
        table = lines[begins + 1 : pairs]
        self.assertEqual(len(table), 14)
        detail = lines[pairs + 1 : -1]
        self.assertEqual(len(detail), 14)
        cells = "1: +0.60 / +1.20   2: +0.10 / not read   6: +0.80 / +0.95"
        self.assertEqual(detail[2], f"{'frame-A1-seed0':<24} {cells}")
        self.assertTrue(detail[-1].startswith("frame-A9-seed1-random"))
        self.assertTrue(table[0].startswith("frame-start-seed0"))
        self.assertIn("frame-A9-seed1-random", table[-1])
        self.assertIn("share +0.95 to +1.20   sensitivity +0.60 to +0.80   clock share +0.00 to +0.10", table[2])
        self.assertIn("readable at every pair: yes", table[2])

    def test_an_arm_is_not_begun_from_a_start_that_missed_its_line(self):
        weak = {**GOOD, "share": [0.4, 0.9]}
        with tempfile.TemporaryDirectory() as folder:
            failed, lines, seen = run(folder, headlines={"frame-start-seed1": weak})
        ran = [dict(zip(c[3::2], c[4::2])) for c in seen if c[2].endswith(".train")]
        begun = [(r["--arm"], r["--seed"]) for r in ran if "--start" in r]
        self.assertEqual(begun, [("A1", "0"), ("A8", "0")])
        self.assertEqual(len([r for r in ran if "--start" not in r]), 8)  # those from random weights all run
        self.assertEqual(sum("not run, its start is missing or missed its line" in line for line in lines), 2)
        self.assertTrue(any("frame-start-seed1" in line and "meets its line" in line and "False" in line
                            for line in lines))  # fmt: skip
        self.assertEqual(sum(line.endswith("no report") for line in lines), 4)  # in the table and pair by pair
        self.assertEqual(failed, 0)

    def test_a_run_that_failed_is_counted_and_shown(self):
        with tempfile.TemporaryDirectory() as folder:
            failed, lines, _ = run(folder, codes={"frame-A8-seed1-random": 3, "frame-start-seed0": 1})
        self.assertEqual(failed, 2)
        self.assertIn("frame-A8-seed1-random: exit 3, 0 s", lines)
        self.assertTrue(lines[-1].endswith("2 with an exit code other than 0"))
        missing = [line for line in lines if line.startswith("frame-A8-seed1-random") and line.endswith("no report")]
        self.assertEqual(len(missing), 2)
        self.assertEqual(sum("not run, its start is missing" in line for line in lines), 2)  # the arms of seed 0

    def test_what_is_there_is_not_run_again(self):
        with tempfile.TemporaryDirectory() as folder:
            run(folder, codes={"frame-A1-seed0": 1})
            failed, lines, seen = run(folder)
        self.assertEqual(len(seen), 1)  # only the run that left no report
        self.assertEqual(dict(zip(seen[0][3::2], seen[0][4::2]))["--arm"], "A1")
        self.assertEqual(sum("already there, not run again" in line for line in lines), 13)
        self.assertEqual(failed, 0)

    def test_two_real_runs_leave_what_the_table_reads(self):
        """The report of `start.py` and of `train.py` holds the headline this
        command reads, where it looks for it."""
        with tempfile.TemporaryDirectory() as folder:
            start.main(["--kind", "frame", "--seed", "0", "--steps", "2", "--out", folder], log=lambda *a: None)
            train.main(["--arm", "A8", "--kind", "frame", "--seed", "0", "--steps", "2", "--out",
                        str(Path(folder) / "random")], log=lambda *a: None)  # fmt: skip
            for found in (
                several.headline_of(several.start_folder(folder, "frame", 0)),
                several.headline_of(several.run_folder(folder, "frame", "A8", 0, False)),
            ):
                self.assertIsNotNone(found)
                self.assertIn("share", several.row("a run", found))
                self.assertIsInstance(several.meets_start_line(found), bool)
            for folder_of_run in (
                several.start_folder(folder, "frame", 0),
                several.run_folder(folder, "frame", "A8", 0, False),
            ):
                detail = several.by_pair("a run", several.report_of(folder_of_run))
                pairs = [cell.split(":")[0].strip() for cell in detail[25:].split("   ")]
                self.assertEqual(pairs, ["1", "2", "4", "6"])
            self.assertTrue((several.start_folder(folder, "frame", 0) / "encoder.pt").exists())
            self.assertIsNone(several.headline_of(Path(folder) / "nothing"))



class OneAtATime(unittest.TestCase):
    def test_a_second_copy_starts_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            held = several.hold(folder)
            failed, lines, seen = run(folder)
            self.assertEqual((failed, seen), (1, []))
            self.assertIn("another copy, or a run it began, is at work", lines[0])
            self.assertIn(f"process {os.getpid()}", lines[0])
            held.close()
            failed, _, seen = run(folder)
            self.assertEqual(failed, 0)
            self.assertGreater(len(seen), 0)
            with several.hold(folder):  # and it is let go at the end
                pass

    def test_a_run_left_behind_still_holds_the_folder(self):
        """The command is stopped and the run it began is not: the runs were doubled that way on 2026-12-23."""
        with tempfile.TemporaryDirectory() as folder:
            lock = several.hold(folder)
            waits = [sys.executable, "-c", "import sys; print('up', flush=True); sys.stdin.read()"]
            run_of_it = subprocess.Popen(
                waits, stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(lock.fileno(),)
            )
            run_of_it.stdout.readline()
            lock.close()
            self.assertIsNone(several.hold(folder))
            run_of_it.communicate()
            again = several.hold(folder)
            self.assertIsNotNone(again)
            again.close()

    def test_the_command_hands_the_hold_to_its_runs(self):
        """Through `main` as it is used: with no `go` of the test's own."""
        given = []

        def note(command, stdout, stderr, pass_fds=()):
            given.append(tuple(pass_fds))
            for fd in pass_fds:
                os.fstat(fd)  # open while the run goes on
            return subprocess.CompletedProcess(command, 1)

        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(several.subprocess, "run", note):
            several.main(["--set", "attribution", "--out", folder], log=lambda line: None)
        self.assertEqual(len(given), 4)
        self.assertTrue(all(len(fds) == 1 for fds in given))

    def test_the_runs_are_given_the_hold(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = several.hold(folder)
            asks = [sys.executable, "-c", f"import os; os.fstat({lock.fileno()}); print('has it')"]
            log = Path(folder) / "log"
            self.assertEqual(several.in_a_process(asks, log, holding=(lock.fileno(),)), 0)
            self.assertEqual(log.read_text(), "has it\n")
            self.assertNotEqual(several.in_a_process(asks, log), 0)
            lock.close()


if __name__ == "__main__":
    unittest.main()
