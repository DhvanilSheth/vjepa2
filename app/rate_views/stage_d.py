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

Writes <out>/<name>-<arm>-seed<seed>/: report.json (settings, the terms
through training, every reading, why it ended), weights_<update>.pt.
"""

import argparse
import glob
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
# difference (D9 only): "horizon", the difference term over the anchor frame and the frame a horizon later.
ARMS = {
    "D1": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", on="patches"),
    "D5": dict(timed=False, rate=0.0, prediction=1.0, horizon="steps", on="patches"),
    "D8": dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", on="summary"),
}
ARMS["D9"] = dict(ARMS["D1"], difference="horizon")
PURPOSE = {
    "D1": "the design: three terms on the patch tokens, the clock given",
    "D5": "baseline: horizon in steps of the input's gap, no clock, no rate term",
    "D8": "the rate term and the regulariser on the summary token only, no prediction term",
    "D9": "D1 and a difference term over the horizon, its predictor told the horizon in seconds",
}
DIFFERENCE_WEIGHT = stage_a.DIFFERENCE_WEIGHT  # as stage A: the weight of the prediction term
READ_PAIRS = (2, 4, 6)  # frames: the readouts whose sensitivity the stop rule reads, as gate B1 does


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


def loss_parts(encoder, head, batch, tokens_per_frame, setting, seed):
    """{"rate", "prediction", "regulariser"} of one batch, each a tensor with
    its graph and none yet weighed but the regulariser, which is already
    times its weight (per frame of the batch, as in stage A); and, for
    reading only, "rate_frame_mean" and "rate_rest" (`rate_in_two_parts`).
    An arm with the difference term also gives "difference" (not weighed)
    and "difference_regulariser" (times its weight)."""
    drawn, drawn_times, reference, reference_times, later = video.views(batch)
    told_times = getattr(encoder, "takes_frame_times", False)
    clips = torch.cat([drawn, reference])  # one pass for the two views of every moment
    times = torch.cat([drawn_times, reference_times]) if told_times else None
    n, weight = len(drawn), stage_a.REGULARISER_PER_FRAME * len(drawn)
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
        changed = head.difference_encoder(drawn[:, :, 1], later[:, :, 0])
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


def save(path, encoder, head, update, arm):
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "update": int(update),
            "arm": arm,
            "timed": bool(encoder.takes_frame_times),
        },
        path,
    )


def mean_sensitivity(reading, pairs=READ_PAIRS):
    return float(np.mean([reading["sensitivity"][str(pair)] for pair in pairs]))


def fallen(first, now, by):
    """Whether the sensitivity read now is `by` or more under the first reading's."""
    return mean_sensitivity(first) - mean_sensitivity(now) >= by


def read_report(path, layout="alone"):
    """{"sensitivity": {pair: value}, "share": {pair: value}} from a file the
    point-track command wrote; a value that is not a number is NaN."""
    with open(path, "r") as handle:
        fitted = json.load(handle)[layout]["readout"]
    out = {"sensitivity": {}, "share": {}}
    for pair, entry in fitted.items():
        for key in out:
            value = entry[key]["value"]
            out[key][str(pair)] = float("nan") if value is None else float(value)
    return out


class PointTrackReading:
    """Runs the point-track test on saved weights by its own command, in a
    process of its own, and reads the file it writes."""

    def __init__(self, levjepa, tapvid, out, videos=40, every=12, size=256, run=subprocess.run):
        self.levjepa, self.tapvid, self.out = levjepa, tapvid, out
        self.videos, self.every, self.size, self.run = int(videos), int(every), int(size), run

    def command(self, weights, update):
        return [
            sys.executable, "-m", "evals.input_format_study.run", "pointtrack",
            "--levjepa", self.levjepa, "--levjepa-weights", weights, "--tapvid", self.tapvid,
            "--anchor", "last", "--layouts", "alone", "--every", str(self.every), "--size", str(self.size),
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
        return {**read_report(found[0]), "seconds": time.time() - started, "file": found[0]}


def train(args, encoder, head, batches, device, dtype=None, read=None, log=print):
    """Train `encoder` and `head` on `batches` (an iterator of collated
    batches) and return the report.  read(path of saved weights, update) ->
    a reading, or None for no readings."""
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
    folder = args.folder
    os.makedirs(folder, exist_ok=True)

    def write():
        with open(os.path.join(folder, "report.json"), "w") as handle:
            json.dump(without_nan(report), handle, indent=1, allow_nan=False)

    def save_and_read(update):
        """Save, read, and say whether the run is to stop."""
        path = os.path.join(folder, f"weights_{update:06d}.pt")
        save(path, encoder, head, update, args.arm)
        stop = False
        if read is not None:
            reading = read(path, update)
            report["along"].append({"update": update, **reading})
            pairs = ", ".join(
                f"{pair}: {reading['sensitivity'][pair]:.2f} / {reading['share'][pair]:+.2f}"
                for pair in sorted(reading["sensitivity"], key=int)
            )
            log(f"  reading at update {update} (sensitivity / share by pair): {pairs}; {reading['seconds']:.0f} s")
            stop = fallen(report["along"][0], reading, args.stop_fall)
        keep = update == 0 or update % args.keep_every == 0 or update == args.steps or stop
        if keep:
            report["kept"].append(path)
        else:
            os.remove(path)
        write()
        return stop

    encoder.train()
    head.train()
    for p in released:
        p.requires_grad_(False)
    if save_and_read(0):
        raise RuntimeError("the first reading cannot be under itself")
    window, started, waited = {}, time.time(), 0.0
    for update in range(args.steps):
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
            parts = loss_parts(encoder, head, batch, tokens_per_frame, setting, args.seed + update)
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
                f"({waited / done:.2f} waiting for frames)"
            )
            window = {}
        if done % args.save_every == 0 or done == args.steps:
            if save_and_read(done) and done < args.steps:
                report["ended"] = (
                    f"stopped at update {done}: sensitivity {mean_sensitivity(report['along'][-1]):.2f} against "
                    f"{mean_sensitivity(report['along'][0]):.2f} before the first update, a fall of "
                    f"{args.stop_fall} or more"
                )
                log(report["ended"])
                break
    else:
        report["ended"] = f"ran its {args.steps} updates"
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
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch", type=int, default=16, help="moments per update (5 frames each)")
    parser.add_argument("--size", type=int, default=224, help="pixels a side: LeVJEPA was trained at 224")
    parser.add_argument("--lr", type=float, default=2e-4, help="of the new parts")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.1, help="released weights: this share of --lr")
    parser.add_argument("--freeze", type=int, default=900, help="updates before the released weights are trained")
    parser.add_argument("--ramp", type=int, default=1000, help="updates the rate term is brought in over")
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = preflight.DTYPES[args.dtype] if device.type == "cuda" else None
    torch.manual_seed(args.seed)
    log(f"arm {args.arm} ({PURPOSE[args.arm]}), seed {args.seed}")
    encoder, dim, name = build_encoder(args, setting, device, log)
    grid = args.size // encoder.patch_size
    head = build_head(dim, grid, args.width, args.size, encoder.patch_size, setting, small=args.toy).to(device)
    args.folder = os.path.join(args.out, f"{name}-{args.arm}-seed{args.seed}")

    generator = torch.Generator().manual_seed(1000 + args.seed)
    if args.rendered:

        def forever():
            while True:
                yield video.rendered(args.batch, generator, setting["horizon"])

        batches, frames = forever(), "the rendered world of stage A"
    else:
        paths = video.read_list(args.videos)
        dataset = video.VideoMoments(paths, args.size, setting["horizon"], seed=args.seed)
        sampler = torch.utils.data.RandomSampler(
            dataset, replacement=True, num_samples=args.steps * args.batch, generator=generator
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch, sampler=sampler, num_workers=args.workers, drop_last=True,
            pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        )  # fmt: skip
        batches, frames = iter(loader), f"{len(paths)} videos of {os.path.abspath(args.videos)}"
    log(f"frames: {frames}; autocast {args.dtype if dtype is not None else 'off'}; device {device}")

    first = next(batches)
    apart = starts_as_released(encoder, first, device)
    log(f"told the times, the encoder differs from the released one by {apart:.2e} at most before training")
    if apart > 1e-4:
        raise SystemExit("the encoder does not start as the released one: nothing is trained")

    def with_the_first():
        yield first
        yield from batches

    if read is None and args.tapvid:
        read = PointTrackReading(
            args.levjepa, args.tapvid, os.path.join(args.folder, "readings"), args.read_videos, args.read_every,
            args.read_size,
        )  # fmt: skip
    report = train(args, encoder, head, with_the_first(), device, dtype, read, log)
    report = {
        "arm": args.arm,
        "purpose": PURPOSE[args.arm],
        "setting": setting,
        "arguments": {key: value for key, value in vars(args).items()},
        "constants": {
            "gaps_s": video.GAPS_S,
            "reference_s": video.REFERENCE_S,
            "horizons_s": video.HORIZONS_S,
            "step_horizons": video.STEP_HORIZONS,
            "crop_scale": video.CROP_SCALE,
            "regulariser_per_frame": stage_a.REGULARISER_PER_FRAME,
            "difference_weight": DIFFERENCE_WEIGHT,
            "read_pairs": READ_PAIRS,
        },
        "encoder": name,
        "frames": frames,
        "differs_from_released_before_training": apart,
        **report,
    }
    with open(os.path.join(args.folder, "report.json"), "w") as handle:
        json.dump(without_nan(report), handle, indent=1, allow_nan=False)
    log(f"{report['ended']}; written to {args.folder}")
    return report


if __name__ == "__main__":
    main()
