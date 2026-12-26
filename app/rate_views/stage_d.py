# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage D of V3_STRING/TEACHER_FREE_DESIGN.md: the three terms on a released
encoder with one token per frame (LeVJEPA), on real video, with no teacher.

    python -m app.rate_views.stage_d --arm D1 --levjepa FOLDER --videos LIST --tapvid FOLDER --out DIR

One network is trained.  There is no second network, no moving average and
no stop-gradient: the two views of a moment, and the single later frame, all
go through the encoder being trained, with gradients.

ONE UPDATE (section 5 of the design, a causal encoder; `video.py` picks the
frames)
  drawn      two frames (s - k, s), the encoder told the seconds between;
  reference  two frames (s - r, s), r the encoder's own frame step;
  later      the single frame s + h, fed alone.
The tokens of a moment are those of frame s.  A linear map that is given no
time sits on them, and the terms of `terms.py` act on its output: the two
views agree (rate), a predictor told the horizon in seconds and not the gap
gives the later frame's tokens (prediction), SIGReg across frames and inside
a frame (regulariser).

ARMS (`ARMS`)
  D1  the design.
  D5  the baseline, as A5 of stage A: no clock, no rate term, the later
      frame a whole number of the drawn view's own gaps on, the predictor
      told that count.
  D8  the rate term and the regulariser on the summary token only, and no
      prediction term: the form of LeVJEPA's own loss (agreement of views on
      a summary, with SIGReg), the views differing by frame rate.  Failure
      F8 of the design: does a loss on the summary reach the patch tokens
      the tests read?  LeVJEPA's projector was not released; a new linear
      map is used.
  D9  D1 and a fourth term on the difference of two frames, as A8 of stage
      A (after DISReg of MotionJEPA, arXiv 2609.23881): a second small
      encoder, given only the frame s + h less the frame s, makes a token
      per patch; a second predictor, from the moment's tokens and told the
      horizon in seconds, never the gap, gives those tokens; SIGReg on
      them.  In the rendered world it is the one form with which motion
      entered from random weights; here it is the guard against failure F1
      (the rate term met by dropping the motion).  The second encoder and
      predictor are new parts, saved with the head and used by no test.
  D10 D9 shown clips of several lengths.  D9 saw two frames and never more,
      and read at the end of a clip of four its token says how far again
      and not how fast.  Here the drawn view is 2, 3, 4, 6 or 8 frames, k
      apart, that END at the frame s (one length a batch, so that a batch
      stacks); the reference view stays the two frames (s - r, s).  The
      rate term then asks that the token of frame s be the same whatever
      was seen before it.  With --lengths any arm on patch tokens is shown
      such clips, and a batch of longer views has fewer examples, so
      that it has no more frames than --batch views of two (32, 26, 22,
      17, 14 for 2, 3, 4, 6, 8 frames at --batch 32: a batch of 32 views
      of 8 frames does not fit a 48 GB GPU), the regulariser weighed as in
      a batch of --batch whatever the batch has; with --start-from a run
      begins from saved weights of an
      earlier one and not from the released model, with no wait and no
      ramp unless --freeze and --ramp say otherwise.  The folder of a run
      says both (-len2-4, -warm), and a folder that holds the weights of a
      run is not written into without --overwrite.  The first batch is the
      one of the most frames, so that a run with no room for it says so at
      once (a run that waits before it trains the released weights holds
      less until then); the rate and prediction terms and the regulariser
      are also logged by length; and
      the videos that gave way to another, too short for what was drawn or
      unreadable, are counted by length.

HOW IT IS TRAINED (as `w14`, the run with a teacher this is set against,
where that run has a setting)
  The new parts (the linear map, the predictor, the gap embedding) at the
  learning rate given; the released weights at a tenth of it, and not at all
  for the first 900 updates; the rate term brought in over the first 1,000;
  5% warm-up and a cosine to a tenth; AdamW; 16-bit autocast with a
  GradScaler on a GPU.

WHAT IS READ ON THE WAY
  Every `--save-every` updates the weights are written, and, with --tapvid,
  the point-track test is run on them by its own command (`run pointtrack
  --anchor last --layouts alone`, on the first `--read-videos` videos): the
  same code that scores a finished model.  A reading is also taken before
  the first update.  If the sensitivity (mean over the readouts fitted at 2,
  4 and 6 frames) falls `--stop-fall` or more under that first reading, the
  run stops: the design's rule against failures F1 and F9.  Tracking is read
  after the run, on the weights kept, by its own command.

A RUN THAT WAS CUT OFF
  At every `--save-every` updates, before the reading, everything the run
  needs to go on is written to `continue.pt`, over the one before: weights,
  optimiser, loss scale, random state, update, report.  The same command with --resume
  goes on from there: a reading that was cut off is taken again, one that
  was finished is not.  Any other setting than --workers must be what it
  was, or nothing is done.  With nothing to go on from, --resume begins the
  run; with a run of these settings that has ended, it says so and does
  nothing.  So a command of several runs can be given again as it is.  One
  run at a time works in a folder: a second start, while the first or a
  reading it began is still at work, is refused.  A run that goes on is shown
  the videos and the lengths of view it would have been shown.  On rendered
  frames it is the run it would have been, to the last bit.  On videos the
  moments and the crops drawn inside them are others (each worker draws as
  it goes, and where it was is not known).  Every file is written under
  another name and then given its own, so that a cut leaves the old one or
  the new one and never half of one.

Writes <out>/<name>-<arm>-seed<seed>/: report.json (settings, the terms
through training, every reading, why it ended), weights_<update>.pt, and
continue.pt until the run has ended.
"""

import argparse
import fcntl
import functools
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

from app.rate_views import arms as stage_a
from app.rate_views import preflight, terms, timed, toy, video
from app.rate_views.train import learning_rate, without_nan

# timed: the encoder is told the seconds between its frames.  rate, prediction: weights of terms 1 and 2.
# horizon: what the predictor is told, "seconds" or "steps".  on: the tokens the terms act on.
# difference (D9, D10): "horizon", the difference term over the anchor frame and the frame a horizon later.
# lengths (D10): the numbers of frames the drawn view can have; without it, two.
ARMS = {
    "D1": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", on="patches"),
    "D5": dict(timed=False, rate=0.0, prediction=1.0, horizon="steps", on="patches"),
    "D8": dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", on="summary"),
}
ARMS["D9"] = dict(ARMS["D1"], difference="horizon")
ARMS["D10"] = dict(ARMS["D9"], lengths=video.LENGTHS)
PURPOSE = {
    "D1": "the design: three terms on the patch tokens, the clock given",
    "D5": "baseline: horizon in steps of the input's gap, no clock, no rate term",
    "D8": "the rate term and the regulariser on the summary token only, no prediction term",
    "D9": "D1 and a difference term over the horizon, its predictor told the horizon in seconds",
    "D10": "D9 with a drawn view of 2 to 8 frames that ends at the anchor frame",
}
DIFFERENCE_WEIGHT = stage_a.DIFFERENCE_WEIGHT  # as stage A: the weight of the prediction term
READ_PAIRS = (2, 4, 6)  # frames: the readouts whose sensitivity the stop rule reads, as gate B1 does
# updates the released weights wait, and the rate term comes in over, in a run from the released model
FREEZE, RAMP = 900, 1000
CONTINUE = "continue.pt"  # what a run that was cut off goes on from
FREE_TO_DIFFER = ("workers", "resume", "overwrite", "folder")  # settings a run may go on with changed
PATHS = ("levjepa", "videos", "tapvid", "out", "start_from")  # settings that can be spelled in more ways than one
READ_CLIP_TOKENS = 2  # pairs of frames in the clip a run shown several lengths is also read at the end of: 4 frames


def tokens_of(encoder, clip, times=None, **how):
    """The encoder's output for `clip`.  One that takes times is given them;
    a single frame has no gap, and is told zeros."""
    if not getattr(encoder, "takes_frame_times", False):
        return encoder(clip, **how)
    if times is None:
        if clip.shape[2] != 1:
            raise ValueError("a timed encoder cannot be run on two or more frames without their times")
        times = clip.new_zeros(clip.shape[0], 1)
    return encoder(clip, times, **how)


def rate_in_two_parts(at_drawn, at_reference):
    """The rate term split, for reading only (no graph): the part every token
    of a frame shares, and the rest.  With d the difference of the two views
    at a patch and m its mean over the patches of the frame, the mean of d^2
    is the mean of m^2 plus the mean of (d - m)^2: the two numbers add up to
    the rate term.  Gate B2 found that on the released model most of what
    changes with the gap is not the motion of the patch; these say which
    part of the term falls during a run."""
    apart = (at_drawn - at_reference).detach().float()
    shared = apart.mean(dim=1, keepdim=True)
    return shared.square().mean(), (apart - shared).square().mean()


def build_head(dim, grid, width, size, patch, setting, small=False):
    """What sits on the encoder for an arm: the linear map and the predictor
    (`preflight.Head`), and for an arm with the difference term the second
    encoder (pixels of two frames, one less the other) and its predictor."""
    over = setting.get("difference")
    if over not in (None, "horizon"):
        raise ValueError(f"the difference term here is over 'horizon' or absent, got {over!r}")
    if over is not None and (setting["on"] != "patches" or setting["horizon"] != "seconds"):
        raise ValueError("the difference term is built for the patch tokens and a horizon in seconds")
    inner = (64, 4) if small else (384, 6)
    head = preflight.Head(dim, grid, width, *inner)
    if over is not None:
        head.difference_encoder = toy.DifferenceEncoder(size, patch, dim=inner[0], heads=inner[1], width=width)
        head.difference_predictor = toy.Predictor(width, grid, dim=inner[0], heads=inner[1], width_out=width)
    return head


def loss_parts(encoder, head, batch, tokens_per_frame, setting, seed, weighed_as=None):
    """{"rate", "prediction", "regulariser"} of one batch, each a tensor with
    its graph and none yet weighed but the regulariser, which is already
    times its weight (per frame of the batch, as in stage A); and, for
    reading only, "rate_frame_mean" and "rate_rest" (`rate_in_two_parts`).
    An arm with the difference term also gives "difference" (not weighed)
    and "difference_regulariser" (times its weight).

    `weighed_as`: the regulariser is weighed as in a batch of so many
    examples, whatever this batch has.  A batch of longer views has fewer
    (`video.batch_of`), and the other terms are means that do not go by the
    size of the batch: weighed by its own size, the regulariser would pull
    less in a batch of long views than of short ones."""
    drawn, drawn_times, reference, reference_times, later = video.views(batch)
    told_times = getattr(encoder, "takes_frame_times", False)
    n, weight = len(drawn), stage_a.REGULARISER_PER_FRAME * (weighed_as or len(drawn))
    if drawn.shape[2] != reference.shape[2]:
        # a drawn view of another length than the reference's two frames: a pass each, and the rest as below
        if setting["on"] != "patches":
            raise ValueError("clips of several lengths are for an arm on the patch tokens")

        def anchor(clip, its_times):
            tokens = tokens_of(encoder, clip, its_times)  # an encoder that takes no times is given none
            if tokens.ndim != 3 or tokens.shape[1] != clip.shape[2] * tokens_per_frame:
                raise ValueError(
                    f"{clip.shape[2]} frames gave shape {tuple(tokens.shape)}: expected one token per patch of "
                    f"each frame, {clip.shape[2]} x {tokens_per_frame}"
                )
            return head.map(tokens[:, -tokens_per_frame:])  # the anchor frame is the last of the view

        at_drawn, at_reference = anchor(drawn, drawn_times), anchor(reference, reference_times)
        return _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight)
    clips = torch.cat([drawn, reference])  # one pass for the two views of every moment
    times = torch.cat([drawn_times, reference_times]) if told_times else None
    if setting["on"] == "summary":
        _, summary = tokens_of(encoder, clips, times, with_summary=True)
        moments = head.map(summary)[:, None]  # [2 B, 1, W]: one token a clip
        at_drawn, at_reference = moments[:n], moments[n:]
        shown = (at_drawn, at_reference)
        regulariser = sum(
            terms.token_regulariser(view.float(), seed + 100 * i, within_frame=False) for i, view in enumerate(shown)
        )
        shared, rest = rate_in_two_parts(at_drawn, at_reference)
        return {
            "rate": terms.rate_term(at_drawn, at_reference),
            "prediction": at_drawn.sum() * 0.0,
            "regulariser": weight * regulariser / len(shown),
            "rate_frame_mean": shared,
            "rate_rest": rest,
        }
    both = tokens_of(encoder, clips, times)
    if both.ndim != 3 or both.shape[1] != 2 * tokens_per_frame:
        raise ValueError(
            f"two frames gave shape {tuple(both.shape)}: expected one token per patch of each frame, "
            f"2 x {tokens_per_frame}"
        )
    moments = head.map(both[:, tokens_per_frame:])  # the anchor frame's tokens: the later of the two fed
    at_drawn, at_reference = moments[:n], moments[n:]
    return _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight)


def _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight):
    """The terms on the anchor frame's tokens through the map, as each view gave them."""
    target = head.map(tokens_of(encoder, later))
    shown = (at_drawn, at_reference, target)
    regulariser = sum(terms.token_regulariser(view.float(), seed + 100 * i) for i, view in enumerate(shown))
    shared, rest = rate_in_two_parts(at_drawn, at_reference)
    parts = {
        "rate": terms.rate_term(at_drawn, at_reference),
        "prediction": terms.prediction_term(head.predictor(at_drawn, batch["told"]), target),
        "regulariser": weight * regulariser / len(shown),
        "rate_frame_mean": shared,
        "rate_rest": rest,
    }
    if setting.get("difference") is not None:
        # the pixels of the frame a horizon later less those of the anchor frame, and nothing else of either
        changed = head.difference_encoder(drawn[:, :, -1], later[:, :, 0])  # the anchor frame ends the view
        guessed = head.difference_predictor(at_drawn, batch["told"])
        parts["difference"] = terms.prediction_term(guessed, changed)
        parts["difference_regulariser"] = weight * terms.token_regulariser(changed.float(), seed + 300)
    return parts


def total_of(parts, setting, update, ramp_updates):
    """The loss of an update: the rate term is brought in over the first
    `ramp_updates`, nothing else is."""
    rate = terms.ramp(update, ramp_updates) * setting["rate"]
    total = rate * parts["rate"].float() + setting["prediction"] * parts["prediction"].float() + parts["regulariser"]
    if setting.get("difference") is not None:
        total = total + DIFFERENCE_WEIGHT * parts["difference"].float() + parts["difference_regulariser"]
    return total


def rates(update, args):
    """(learning rate of the new parts, of the released weights) at `update`.
    The released weights are not trained for the first `args.freeze` updates
    and then follow the same shape of schedule, begun there."""
    new = learning_rate(update, args.steps, args.lr, int(0.05 * args.steps))
    if update < args.freeze:
        return new, 0.0
    left = max(1, args.steps - args.freeze)
    return new, learning_rate(update - args.freeze, left, args.lr * args.encoder_lr_scale, int(0.05 * left))


def starts_as_released(encoder, batch, device):
    """Largest difference, on one batch, between what the encoder gives when
    told the times and what the released model gives.  0 before training."""
    drawn, drawn_times, _, _, _ = video.views(batch)
    drawn, drawn_times = drawn.to(device), drawn_times.to(device)
    was = encoder.training
    encoder.eval()
    with torch.no_grad():
        ours = tokens_of(encoder, drawn, drawn_times if getattr(encoder, "takes_frame_times", False) else None)
        released = encoder.model(pixel_values=drawn).last_hidden_state[:, encoder.n_summary_tokens :]
    encoder.train(was)
    return float((ours.float() - released.float()).abs().max())


def count_passed_over(report, length, passed_over):
    """Add to the report's count, by length of the drawn view, of the videos that gave way to another: too
    short for what was drawn, or unreadable.  A short video cannot give a long view with a wide gap, so where
    many are too short the long views are of narrower gaps than was drawn for."""
    by_length = report.setdefault("passed_over", {})
    counts = by_length.setdefault(str(length), {"examples": 0, "too_short": 0, "unreadable": 0})
    too_short, unreadable = (int(n) for n in passed_over.sum(dim=0))
    counts.update(
        examples=counts["examples"] + len(passed_over),
        too_short=counts["too_short"] + too_short,
        unreadable=counts["unreadable"] + unreadable,
    )


def folder_tag(args, setting, lengths):
    """What the folder of a run says after its arm and seed: the lengths of the drawn view where they are not
    the arm's own, and that it began from saved weights.  So no such run writes where another kind did."""
    own = tuple(setting.get("lengths", (2,)))
    tag = "" if tuple(lengths) == own else "-len" + "-".join(str(length) for length in lengths)
    return tag + ("-warm" if args.start_from else "")


def gpu_memory_gb(device):
    """(in use, held from the GPU) at the most so far, in GB; None where there is no GPU.  What is held is what
    another program on the same GPU, such as a reading on the way, cannot have."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30, torch.cuda.max_memory_reserved(device) / 2**30


def free_for_a_reading(device):
    """Give back to the GPU what is held and not in use: a reading is another program on the same GPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def memory_note(device):
    """The end of a line of the log: the GPU memory so far, or nothing where there is no GPU."""
    most = gpu_memory_gb(device)
    return "" if most is None else f"  GPU {most[0]:.1f} GB in use, {most[1]:.1f} held at most"


def start_from(path, encoder, head, device):
    """Put the weights a stage D run saved into `encoder` and `head`, which must be of the same make (the same
    released model, a head with the same parts).  Returns {"path", "arm", "update"} of what was loaded."""
    state = torch.load(path, map_location=device, weights_only=True)
    if bool(state["timed"]) != bool(encoder.takes_frame_times):
        raise SystemExit(f"{path} was saved by an arm with timed={state['timed']}: not the make of this arm")
    try:
        encoder.load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
    except RuntimeError as error:
        raise SystemExit(f"{path} does not fit this arm's encoder and head: {str(error).splitlines()[0]}")
    return {"path": os.path.abspath(path), "arm": str(state["arm"]), "update": int(state["update"])}


def write_whole(path, write):
    """`write(handle)` into a file beside `path` that is then given its name: whatever cuts the run off, `path` is
    the old file or the new one, whole."""
    part = path + ".part"
    with open(part, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())  # on the disk before it has the name
    os.replace(part, path)


def write_json(path, value):
    write_whole(path, lambda handle: handle.write(json.dumps(value, indent=1, allow_nan=False).encode()))


def save(path, encoder, head, update, arm):
    state = {
        "encoder": encoder.state_dict(),
        "head": head.state_dict(),
        "update": int(update),
        "arm": arm,
        "timed": bool(encoder.takes_frame_times),
    }
    write_whole(path, lambda handle: torch.save(state, handle))


def constants():
    """What a run goes by that is set in the code and is no argument."""
    return {
        "gaps_s": video.GAPS_S,
        "reference_s": video.REFERENCE_S,
        "horizons_s": video.HORIZONS_S,
        "step_horizons": video.STEP_HORIZONS,
        "crop_scale": video.CROP_SCALE,
        "regulariser_per_frame": stage_a.REGULARISER_PER_FRAME,
        "difference_weight": DIFFERENCE_WEIGHT,
        "read_pairs": READ_PAIRS,
    }


def one_run_at_a_time(folder):
    """An open file whose lock is this run's until the file is let go of, by this process and by those it began.
    Refused while another holds it: two runs in one folder would write over each other's files."""
    os.makedirs(os.path.dirname(os.path.abspath(folder)), exist_ok=True)
    handle = open(os.path.normpath(folder) + ".lock", "a")  # beside the folder, which holds a run's files alone
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(
            f"another run is at work in {folder}, or a reading that one began: look with `ps aux | grep -E "
            "'stage_d|input_format_study'` and wait for it to end, or stop it"
        )
    except OSError as error:
        handle.close()
        raise SystemExit(f"{handle.name} cannot be locked on this disk ({error}): give an --out on another")
    return handle


def settings_of(args, device, paths=None):
    """What must be the same for a run to go on: every argument but `FREE_TO_DIFFER`, what the arm is, what is set in
    the code, the kind of device, and the videos (the sampler draws their numbers in the list)."""
    said = {key: value for key, value in vars(args).items() if key not in FREE_TO_DIFFER}
    said.update({key: os.path.abspath(said[key]) for key in PATHS if said.get(key)})
    said.update(setting=ARMS[args.arm], constants=constants(), device=device.type)
    if paths is not None:
        said["list_of_videos"] = [len(paths), hashlib.sha256("\n".join(paths).encode()).hexdigest()]
    return json.loads(json.dumps(without_nan(said)))  # as it is when read back


def refuse_other_settings(then, settings, folder):
    other = [key for key in sorted({*then, *settings}) if then.get(key) != settings.get(key)]
    if other:
        said = "; ".join(f"{key} was {then.get(key)!r} and is {settings.get(key)!r}" for key in other)
        raise SystemExit(f"--resume: not the settings {folder} was run with: {said}")


def already_ended(folder, settings):
    """The report of the run in `folder` if it has ended, else None.  Refused if its settings were others: to say that
    a run has ended is to say that this one has."""
    try:
        with open(os.path.join(folder, "report.json")) as handle:
            report = json.load(handle)
    except FileNotFoundError:
        return None
    if os.path.isfile(os.path.join(folder, CONTINUE)) or not report.get("ended"):
        return None
    if "settings" not in report:
        raise SystemExit(f"--resume: the run in {folder} has ended, from before a run could go on: see its report")
    refuse_other_settings(report["settings"], settings, folder)
    return report


def to_go_on_from(folder, settings, log):
    """The update a run that was cut off left off at in `folder`, or None where there is nothing to go on from.  The
    weights themselves are read later (`take_up`), once the workers of the loader have been begun: a worker keeps what
    is open when it is begun, for as long as it lives."""
    path = os.path.join(folder, CONTINUE)
    if not os.path.isfile(path):
        if glob.glob(os.path.join(folder, "weights_*.pt")):
            raise SystemExit(
                f"--resume: {folder} holds weights and no {CONTINUE}: that run cannot be gone on with; give another "
                "--out, or --overwrite to write over it"
            )
        log(f"--resume: nothing in {folder} to go on from; the run begins")
        return None
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)  # its tensors stay on the disk
    refuse_other_settings(json.loads(state["settings"]), settings, folder)
    return int(state["update"])


def take_up(folder, encoder, head, optimizer, scaler):
    """Put what a run that was cut off left in `folder` into its parts, and give back the rest of it.  Nothing is
    left pointing into the file: an optimiser takes over those tensors it is given that are where they should be (the
    step counts, which stay on the CPU), and the file, long since replaced, would stay on the disk as long as they."""
    state = torch.load(os.path.join(folder, CONTINUE), map_location="cpu", weights_only=True, mmap=True)
    encoder.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    optimizer.load_state_dict(state["optimizer"])
    for its in optimizer.state.values():
        # one on the GPU was copied there, and has nothing to do with the file
        on_the_cpu = {key: v for key, v in its.items() if torch.is_tensor(v) and v.device.type == "cpu"}
        its.update({key: value.clone() for key, value in on_the_cpu.items()})
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["random"]["cpu"].clone())
    if torch.cuda.is_available() and state["random"]["cuda"]:
        torch.cuda.set_rng_state_all([one.clone() for one in state["random"]["cuda"]])
    rest = {key: json.loads(state[key]) for key in ("report", "window", "by_length")}
    rest["by_length"] = {int(length): its for length, its in rest["by_length"].items()}  # JSON's names are text
    return {**rest, "seconds": state["seconds"], "waited": state["waited"]}


def let_go_of_the_lock(like, worker=None):
    """For a worker of the loader: close the lock of the run where it was handed down (`like`: number, device and
    inode of the file).  A run that is killed is then gone with its lock, though a worker may hang on a video."""
    number, device, inode = like
    try:
        its = os.fstat(number)
    except OSError:
        return  # a worker that was not forked has none of it
    if (its.st_dev, its.st_ino) == (device, inode):
        os.close(number)


def reading_already_taken(folder, update):
    """The reading at `update` if the run took it before it was cut off, else None.  report.json is written after a
    reading and `continue.pt` before it.  One at update 0 is taken again (the file can be that of a run written
    over), and so is one with a number missing."""
    try:
        with open(os.path.join(folder, "report.json")) as handle:
            last = dict(json.load(handle)["along"][-1])
    except (OSError, ValueError, KeyError, IndexError):
        return None
    if not update or last.pop("update", None) != update:
        return None
    parts = [last, last["in_a_clip"]] if "in_a_clip" in last else [last]
    numbers = [value for part in parts for key in ("sensitivity", "share") for value in part.get(key, {}).values()]
    return None if any(value is None for value in numbers) else last


def mean_sensitivity(reading, pairs=READ_PAIRS):
    return float(np.mean([reading["sensitivity"][str(pair)] for pair in pairs]))


def fallen(first, now, by):
    """Whether the sensitivity read now is `by` or more under the first reading's.  A reading that is not a
    number counts as fallen: a run does not go on without the rule that is there to stop it."""
    fall = mean_sensitivity(first) - mean_sensitivity(now)
    return not math.isfinite(fall) or fall >= by


def read_report(path, layout="alone"):
    """{"sensitivity": {pair: value}, "share": {pair: value}} from a file the
    point-track command wrote; a value that is not a number is NaN."""
    with open(path, "r") as handle:
        report = json.load(handle)
    if report.get(layout) is None:
        raise KeyError(f"{path} has no reading of the layout {layout!r}")
    fitted = report[layout]["readout"]
    out = {"sensitivity": {}, "share": {}}
    for pair, entry in fitted.items():
        for key in out:
            value = entry[key]["value"]
            out[key][str(pair)] = float("nan") if value is None else float(value)
    return out


class PointTrackReading:
    """Runs the point-track test on saved weights by its own command, in a
    process of its own, and reads the file it writes."""

    def __init__(self, levjepa, tapvid, out, videos=40, every=12, size=256, run=subprocess.run, in_a_clip=False):
        self.levjepa, self.tapvid, self.out = levjepa, tapvid, out
        self.videos, self.every, self.size, self.run = int(videos), int(every), int(size), run
        self.in_a_clip = bool(in_a_clip)  # also the token last in a clip of four frames, for a run shown such clips

    def command(self, weights, update):
        layouts = ["alone", "past", "--past-tokens", str(READ_CLIP_TOKENS)] if self.in_a_clip else ["alone"]
        return [
            sys.executable, "-m", "evals.input_format_study.run", "pointtrack",
            "--levjepa", self.levjepa, "--levjepa-weights", weights, "--tapvid", self.tapvid,
            "--anchor", "last", "--layouts", *layouts, "--every", str(self.every), "--size", str(self.size),
            "--max-videos", str(self.videos), "--tag", f"update{update:06d}", "--out", self.out,
        ]  # fmt: skip

    def __call__(self, weights, update):
        started = time.time()
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(self.out, f"update{update:06d}.log"), "w") as log:
            done = self.run(self.command(weights, update), stdout=log, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise RuntimeError(f"the point-track reading at update {update} failed: see {log.name}")
        found = glob.glob(os.path.join(self.out, f"g0_pointtrack_*_update{update:06d}.json"))
        if len(found) != 1:
            raise RuntimeError(f"the reading at update {update} wrote {len(found)} files, expected 1: {found}")
        reading = read_report(found[0])
        if self.in_a_clip:
            reading["in_a_clip"] = read_report(found[0], "past")
        return {**reading, "seconds": time.time() - started, "file": found[0]}


def train(args, encoder, head, batches, device, dtype=None, read=None, log=print, settings=None, go_on=None):
    """Train `encoder` and `head` on `batches` (an iterator of collated
    batches) and return the report.  read(path of saved weights, update) ->
    a reading, or None for no readings.  settings: what a run that goes on
    from this one is checked against.  go_on: the update to go on from, that
    `to_go_on_from` gave; the first of `batches` is then its."""
    setting = ARMS[args.arm]
    grid = args.size // encoder.patch_size
    tokens_per_frame = grid * grid
    released = timed.released_weights(encoder)
    new = list(head.parameters()) + (list(encoder.gap.parameters()) if encoder.gap is not None else [])
    optimizer = torch.optim.AdamW(
        [{"params": new, "lr": args.lr}, {"params": released, "lr": 0.0}], weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype is torch.float16 and device.type == "cuda")
    report = {"loss": [], "along": [], "ended": None, "kept": []}
    window, by_length, started, waited, begin, taken = {}, {}, time.time(), 0.0, go_on or 0, None
    folder = args.folder
    os.makedirs(folder, exist_ok=True)
    if go_on is not None:
        left = take_up(folder, encoder, head, optimizer, scaler)
        report, window, by_length, waited = (left[key] for key in ("report", "window", "by_length", "waited"))
        report.setdefault("went_on_at", []).append(begin)
        started = time.time() - left["seconds"]
        taken = reading_already_taken(folder, begin)

    def write():
        write_json(os.path.join(folder, "report.json"), without_nan(report))

    def save_to_go_on(update):
        """Before the weights and the reading of this update: a run cut off in either goes on from here."""
        everything = {
            "update": int(update),
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "random": {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            # as text: nothing but numbers and names is read back, whatever kind of number was put in
            "report": json.dumps(report),
            "window": json.dumps(window, default=float),
            "by_length": json.dumps(by_length, default=float),
            "seconds": time.time() - started,
            "waited": waited,
            "settings": json.dumps(settings or {}),
        }
        write_whole(os.path.join(folder, CONTINUE), lambda handle: torch.save(everything, handle))

    def save_and_read(update, taken=None):
        """Save, read (or use the reading already taken), and say whether the run is to stop."""
        path = os.path.join(folder, f"weights_{update:06d}.pt")
        if go_on is None or update != begin:  # else it is what the run goes on from
            save_to_go_on(update)
        save(path, encoder, head, update, args.arm)
        stop = False
        if read is not None:
            free_for_a_reading(device)
            reading = taken or read(path, update)
            report["along"].append({"update": update, **reading})
            pairs = ", ".join(
                f"{pair}: {reading['sensitivity'][pair]:.2f} / {reading['share'][pair]:+.2f}"
                for pair in sorted(reading["sensitivity"], key=int)
            )
            log(f"  reading at update {update} (sensitivity / share by pair): {pairs}; {reading['seconds']:.0f} s")
            if "in_a_clip" in reading:
                clip = reading["in_a_clip"]
                pairs = ", ".join(
                    f"{pair}: {clip['sensitivity'][pair]:.2f} / {clip['share'][pair]:+.2f}"
                    for pair in sorted(clip["sensitivity"], key=int)
                )
                log(f"  the same at the end of a clip of {2 * READ_CLIP_TOKENS} frames: {pairs}")
            stop = fallen(report["along"][0], reading, args.stop_fall)
        keep = update == 0 or update % args.keep_every == 0 or update == args.steps or stop
        if keep:
            report["kept"].append(path)
        else:
            os.remove(path)
        write()
        return stop

    def stopped_at(done):
        report["ended"] = (
            f"stopped at update {done}: sensitivity {mean_sensitivity(report['along'][-1]):.2f} against "
            f"{mean_sensitivity(report['along'][0]):.2f} before the first update, a fall of "
            f"{args.stop_fall} or more"
        )
        if not math.isfinite(mean_sensitivity(report["along"][-1])):
            report["ended"] = f"stopped at update {done}: the sensitivity read is not a number"
        log(report["ended"])

    encoder.train()
    head.train()
    for p in released:
        p.requires_grad_(begin > args.freeze)  # at --freeze itself the loop does it
    if save_and_read(begin, taken):
        if begin == 0:
            if not math.isfinite(mean_sensitivity(report["along"][0])):
                raise RuntimeError("the first reading is not a number: the rule that stops a run could not be read")
            raise RuntimeError("the first reading cannot be under itself")
        if begin < args.steps:
            stopped_at(begin)
    several = len(getattr(args, "lengths", None) or (2,)) > 1
    if begin == 0:
        started = time.time()
    for update in range(begin, begin if report["ended"] else args.steps):
        asked = time.time()
        batch = {key: value.to(device, non_blocking=True) for key, value in next(batches).items()}
        waited += time.time() - asked
        if update == args.freeze:
            for p in released:
                p.requires_grad_(True)
        for group, rate in zip(optimizer.param_groups, rates(update, args)):
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            parts = loss_parts(
                encoder, head, batch, tokens_per_frame, setting, args.seed + update, weighed_as=args.batch
            )
        total = total_of(parts, setting, update, args.ramp)
        values = {name: float(value.detach()) for name, value in parts.items()}
        values["total"] = float(total.detach())
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"a term is not a number at update {update}: {values}")
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(new + released, 1.0)
        scaler.step(optimizer)
        scaler.update()
        for key, value in values.items():
            window[key] = window.get(key, 0.0) + value
        length = batch["frames"].shape[1] - 2
        seen = by_length.setdefault(length, {"n": 0, "rate": 0.0, "prediction": 0.0, "regulariser": 0.0})
        seen["n"] += 1
        for name in ("rate", "prediction", "regulariser"):
            seen[name] += values[name]
        if "passed_over" in batch:
            count_passed_over(report, length, batch["passed_over"])
        # what the update held is let go before anything else is done: a reading is another program on this GPU
        optimizer.zero_grad(set_to_none=True)
        del batch, parts, total
        done = update + 1
        if done % args.log_every == 0:
            mean = {key: value / args.log_every for key, value in window.items()}
            spent = time.time() - started
            report["loss"].append({"update": done, **mean, "seconds": spent, "seconds_waiting_for_frames": waited})
            log(
                f"update {done:5d}  rate {mean['rate']:.4f} (frame mean {mean['rate_frame_mean']:.4f}, rest "
                f"{mean['rate_rest']:.4f})  prediction {mean['prediction']:.4f}  "
                + (f"difference {mean['difference']:.4f}  " if "difference" in mean else "")
                + f"regulariser {mean['regulariser']:.4f}  {spent / done:.2f} s an update "
                f"({waited / done:.2f} waiting for frames)" + memory_note(device)
            )
            if several:
                # a mean over views of every length hides a length that does not come down; and the regulariser of
                # a batch of fewer examples cannot come as low (what is left of it on Gaussian tokens goes as 1 / B)
                parted = {
                    str(n): {"n": of["n"], **{name: of[name] / of["n"] for name in of if name != "n"}}
                    for n, of in sorted(by_length.items())
                }
                report["loss"][-1]["by_length"] = parted
                log(
                    "  by frames of the view, rate / prediction / regulariser (updates): "
                    + "  ".join(
                        f"{n}: {p['rate']:.4f} / {p['prediction']:.4f} / {p['regulariser']:.4f} ({p['n']})"
                        for n, p in parted.items()
                    )
                )
            window, by_length = {}, {}
        if done % args.save_every == 0 or done == args.steps:
            if save_and_read(done) and done < args.steps:
                stopped_at(done)
                break
    if report["ended"] is None:
        report["ended"] = f"ran its {args.steps} updates"
        if report["along"] and not math.isfinite(mean_sensitivity(report["along"][-1])):
            report["ended"] += "; the last sensitivity read is not a number"
    report["seconds"] = time.time() - started
    write()
    return report


def build_encoder(args, setting, device, log):
    """(encoder, token width, name) for the arm."""
    if args.toy:
        model, dim, patch, name = timed.SmallReleased(dim=64, patch=8), 64, 8, "toy"
    else:
        from evals.video_tracking_frozen.external import load_levjepa  # runs the model's own code: see that file

        wrapped, geometry = load_levjepa(args.levjepa)
        if geometry["tubelet_size"] != 1:
            raise SystemExit(f"tokens of {geometry['tubelet_size']} frames: stage D is for a token per frame")
        model, patch = wrapped.model, geometry["patch_size"]
        dim, name = int(model.config.embed_dim), os.path.basename(os.path.normpath(args.levjepa))
    if args.size % patch:
        raise SystemExit(f"--size {args.size} is not a whole number of patches of {patch} px")
    encoder = timed.TimedPatchTokens(model, dim, patch, timed=setting["timed"]).to(device)
    weights = sum(p.numel() for p in encoder.parameters())
    log(
        f"{name}: {weights / 1e6:.1f} M weights, tokens of {dim} numbers, patches of {patch} px, "
        f"timed {setting['timed']}"
    )
    return encoder, dim, name


def build_parser():
    parser = argparse.ArgumentParser(description="stage D: the three terms on a released encoder, no teacher")
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--levjepa", help="folder of a downloaded LeVJEPA model")
    source.add_argument("--toy", action="store_true", help="a small model from random weights: checks the command")
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument("--videos", help="list of training videos, one `path label` a line (V-JEPA's form)")
    frames.add_argument("--rendered", action="store_true", help="frames of stage A's rendered world: with --toy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--lengths", type=int, nargs="+",
        help="frames the drawn view can have, one length a batch (default: the arm's own; two for an arm with none)",
    )  # fmt: skip
    parser.add_argument(
        "--start-from",
        help="weights a stage D run saved: begin from them and not from the released model (the folder gets -warm)",
    )
    parser.add_argument("--overwrite", action="store_true", help="write into a folder that holds a run's weights")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=f"go on with a run that was cut off, from its {CONTINUE}: the same command with this added; with "
        "nothing to go on from the run begins, and one that has ended is left as it is",
    )
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch", type=int, default=16, help="moments per update of two-frame views; fewer of longer")
    parser.add_argument("--size", type=int, default=224, help="pixels a side: LeVJEPA was trained at 224")
    parser.add_argument("--lr", type=float, default=2e-4, help="of the new parts")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1, help="released weights: this share of --lr")
    parser.add_argument(
        "--freeze", type=int,
        help=f"updates before the released weights are trained (default {FREEZE}; 0 with --start-from)",
    )  # fmt: skip
    parser.add_argument(
        "--ramp", type=int, help=f"updates the rate term is brought in over (default {RAMP}; 0 with --start-from)"
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=256, help="width of the linear map the terms act on")
    parser.add_argument("--dtype", default="float16", choices=sorted(preflight.DTYPES), help="autocast on a GPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep-every", type=int, default=1500, help="saved weights kept; the others are removed")
    parser.add_argument("--tapvid", help="point-track videos (a folder `tapvid.py --unpack` wrote): for the readings")
    parser.add_argument("--read-videos", type=int, default=40, help="videos of a reading on the way")
    parser.add_argument("--read-every", type=int, default=12, help="a reading uses labels at every Nth frame")
    parser.add_argument("--read-size", type=int, default=256, help="pixels a side of a reading, as gate B1")
    parser.add_argument("--stop-fall", type=float, default=0.15, help="fall of sensitivity that stops the run")
    return parser


def main(argv=None, log=None, read=None):
    held = []  # the lock of the folder, let go of however the run ends
    try:
        return run(argv, log, read, held)
    finally:
        for handle in held:
            handle.close()  # not unlocked by hand: a reading that outlives the run would lose the lock with it


def run(argv, log, read, held):
    log = log or (lambda *a: print(*a, flush=True))
    args = build_parser().parse_args(argv)
    if args.rendered and not args.toy:
        raise SystemExit("--rendered frames are 64 px of a made-up world: with --toy only")
    if args.tapvid and args.toy:
        raise SystemExit("--tapvid: the readings load the released model; not with --toy")
    if min(args.batch, args.steps, args.save_every, args.keep_every, args.log_every) < 1 or args.batch < 2:
        raise SystemExit("--batch: 2 or more; --steps, --save-every, --keep-every, --log-every: 1 or more")
    if args.toy and args.rendered:
        args.size = 64
    setting = ARMS[args.arm]
    lengths = tuple(sorted(args.lengths or setting.get("lengths", (2,))))  # one run, whatever order is typed
    if min(lengths) < 2 or len(set(lengths)) != len(lengths):
        raise SystemExit(f"--lengths {list(lengths)}: each two frames or more, and none twice")
    args.lengths = list(lengths)
    # a run begun from saved weights has nothing to wait for: its head is trained and its terms are all in
    args.freeze = (0 if args.start_from else FREEZE) if args.freeze is None else args.freeze
    args.ramp = (0 if args.start_from else RAMP) if args.ramp is None else args.ramp
    if args.freeze < 0 or args.ramp < 0:
        raise SystemExit(f"--freeze {args.freeze} --ramp {args.ramp}: 0 or more")
    if lengths != (2,) and setting["on"] != "patches":
        raise SystemExit(f"--lengths: arm {args.arm} acts on the summary token; several lengths are not for it")
    if args.resume and args.overwrite:
        raise SystemExit("--resume goes on with the run in the folder and --overwrite writes over it: one of the two")
    if args.start_from and not os.path.isfile(args.start_from):
        raise SystemExit(f"--start-from {args.start_from}: no such file")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = preflight.DTYPES[args.dtype] if device.type == "cuda" else None
    paths = None if args.rendered else video.read_list(args.videos)
    torch.manual_seed(args.seed)
    log(f"arm {args.arm} ({PURPOSE[args.arm]}), seed {args.seed}; drawn views of {list(lengths)} frames")
    several = lengths != (2,)  # an arm of two frames draws exactly what it drew before there were lengths
    batch_by_length = {length: video.batch_of(length, args.batch) for length in lengths}
    if several:
        sizes = ", ".join(f"{length}: {size}" for length, size in batch_by_length.items())
        log(
            f"  examples a batch, by frames of the view: {sizes} (as many as make no more frames than {args.batch} "
            f"views of two frames, and 2 at least); the regulariser is weighed as in a batch of {args.batch}"
        )
    encoder, dim, name = build_encoder(args, setting, device, log)
    grid = args.size // encoder.patch_size
    head = build_head(dim, grid, args.width, args.size, encoder.patch_size, setting, small=args.toy).to(device)
    args.folder = os.path.join(args.out, f"{name}-{args.arm}-seed{args.seed}" + folder_tag(args, setting, lengths))
    held.append(one_run_at_a_time(args.folder))
    settings, go_on = settings_of(args, device, paths), None
    if args.resume:
        report = already_ended(args.folder, settings)
        if report is not None:
            log(f"--resume: the run in {args.folder} has ended ({report['ended']}); nothing is done")
            return report
        go_on = to_go_on_from(args.folder, settings, log)
    elif args.overwrite:
        for left in (CONTINUE, "report.json"):  # else --resume could go on with the run that is written over
            if os.path.isfile(os.path.join(args.folder, left)):
                os.remove(os.path.join(args.folder, left))
    elif glob.glob(os.path.join(args.folder, "weights_*.pt")):
        raise SystemExit(
            f"{args.folder} holds the weights of a run already: give another --out, or --overwrite to write over "
            "them, or --resume to go on with a run that was cut off"
        )
    for part in glob.glob(os.path.join(args.folder, "*.part")):
        os.remove(part)  # half a file, of a run that was cut off as it wrote it: no run is at work here now but this
    begin = go_on or 0
    gone = min(begin, args.steps - 1)  # batches not asked for again; one is always needed, for the check below

    generator = torch.Generator().manual_seed(1000 + args.seed)
    if args.rendered:

        def forever():
            step = 0
            while True:
                length = video.drawn_length(lengths, step, generator, args.batch) if several else 2
                yield video.rendered(batch_by_length[length], generator, setting["horizon"], length=length)
                step += 1

        batches, frames = forever(), "the rendered world of stage A"
        for _ in range(gone):
            next(batches)
    else:
        # a run that goes on draws other moments than those of its first updates, which a worker would else repeat
        dataset = video.VideoMoments(paths, args.size, setting["horizon"], seed=args.seed + 1_000_003 * begin)
        how = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
        if args.workers:
            its = os.fstat(held[0].fileno())
            how["worker_init_fn"] = functools.partial(let_go_of_the_lock, (held[0].fileno(), its.st_dev, its.st_ino))
        if several:
            by_length = video.BatchesOfOneLength(len(dataset), args.batch, args.steps, lengths, generator)
            by_length = video.AfterTheFirst(by_length, gone) if gone else by_length
            loader = torch.utils.data.DataLoader(dataset, batch_sampler=by_length, **how)
        else:
            sampler = torch.utils.data.RandomSampler(
                dataset, replacement=True, num_samples=args.steps * args.batch, generator=generator
            )
            sampler = video.AfterTheFirst(sampler, gone * args.batch) if gone else sampler
            how.update(batch_size=args.batch, sampler=sampler, drop_last=True)
            loader = torch.utils.data.DataLoader(dataset, **how)
        batches, frames = iter(loader), f"{len(paths)} videos of {os.path.abspath(args.videos)}"
    log(f"frames: {frames}; autocast {args.dtype if dtype is not None else 'off'}; device {device}")

    first = next(batches)
    apart = starts_as_released(encoder, first, device)
    log(f"told the times, the encoder differs from the released one by {apart:.2e} at most before training")
    if apart > 1e-4:
        raise SystemExit("the encoder does not start as the released one: nothing is trained")
    started_from = None
    if args.start_from:
        started_from = start_from(args.start_from, encoder, head, device)
        log(f"begins from {args.start_from}: arm {started_from['arm']} at update {started_from['update']}")
        log(
            f"  the released weights wait {args.freeze} updates and the rate term comes in over {args.ramp} "
            "(0 and 0 for a run begun from weights, where --freeze and --ramp do not say otherwise)"
        )

    if go_on is not None:
        log(f"goes on from update {begin} of {args.steps}, where the run in {args.folder} was cut off")

    def with_the_first():
        yield first
        yield from batches

    if read is None and args.tapvid:
        read = PointTrackReading(
            args.levjepa, args.tapvid, os.path.join(args.folder, "readings"), args.read_videos, args.read_every,
            args.read_size, in_a_clip=several,
            run=functools.partial(subprocess.run, pass_fds=[handle.fileno() for handle in held]),  # it holds the lock
        )  # fmt: skip
    report = train(args, encoder, head, with_the_first(), device, dtype, read, log, settings, go_on)
    for length, counts in sorted(report.get("passed_over", {}).items(), key=lambda item: int(item[0])):
        if several or counts["too_short"] or counts["unreadable"]:
            log(
                f"views of {length} frames: {counts['examples']} examples; videos that gave way to another: "
                f"{counts['too_short']} too short for what was drawn, {counts['unreadable']} unreadable"
            )
    most = gpu_memory_gb(device)
    if most is not None:
        log(f"most GPU memory at once: {most[0]:.1f} GB in use, {most[1]:.1f} GB held")
    report = {
        "arm": args.arm,
        "purpose": PURPOSE[args.arm],
        "setting": setting,
        "lengths": list(lengths),
        "batch_by_length": {str(length): size for length, size in batch_by_length.items()},
        "started_from": started_from,
        "arguments": {key: value for key, value in vars(args).items()},
        "constants": constants(),
        "settings": settings,
        "encoder": name,
        "frames": frames,
        "differs_from_released_before_training": apart,
        "most_gpu_memory_gb": None if most is None else {"in_use": most[0], "held": most[1]},
        **report,
    }
    write_json(os.path.join(args.folder, "report.json"), without_nan(report))
    os.remove(os.path.join(args.folder, CONTINUE))  # it has ended: nothing to go on from
    log(f"{report['ended']}; written to {args.folder}")
    return report


if __name__ == "__main__":
    main()
