# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage A of V3_STRING/TEACHER_FREE_DESIGN.md: train one arm on rendered
motion and read it, from random weights or, with --start, from a small
displacement code made by `start.py`.

    python -m app.rate_views.train --arm A1 --kind frame --seed 0 --out <folder>

Writes <folder>/<kind>-<arm>-seed<seed>/report.json (settings, the loss
through training, the reading at a few points of the run and at its end) and
model.pt.  No teacher, no moving average, no labels: the only network is
the one being trained.

With --flicker the scenes flicker, in training and where the arm is read, the
folder's name says so (`folder_name`), and what the parts of the state hold
is read too (`state.py`).  The arms S1 to S13 (`split.py`) have a state in two
parts and are read the same way with a flicker or without.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from app.rate_views import arms, readings, split, state, world


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def learning_rate(step, steps, peak, warmup):
    """Linear warm-up to `peak`, then a cosine to a tenth of it."""
    if step < warmup:
        return peak * (step + 1) / warmup
    done = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * done)))


def without_nan(value):
    """The same structure with NaN and infinities as None, so it is valid JSON."""
    if isinstance(value, dict):
        return {str(key): without_nan(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nan(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def begin_from(encoder, path):
    """Load an encoder made by `start.py`.  It was trained without times: an
    encoder that takes them keeps its time path as it is built, at zero, so
    it begins as the same function."""
    found = encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
    not_time = [key for key in found.missing_keys if not key.startswith("gap.")]
    if found.unexpected_keys or not_time:
        raise ValueError(f"{path} is not this encoder: unexpected {found.unexpected_keys}, missing {not_time}")


def model_of(arm, kind, dim, depth, width):
    """The model of an arm, with the weights the random state gives."""
    if arm in split.ARMS:
        return split.Model(arm, dim=dim, depth=depth, width=width)
    setting = arms.ARMS[arm]
    return arms.Model(
        kind, setting["timed"], dim=dim, depth=depth, width=width, difference=setting.get("difference")
    )  # fmt: skip


def saved_model(folder):
    """The trained model of a run and its report, from the folder `main` wrote."""
    report = json.loads((Path(folder) / "report.json").read_text())
    had = report["arguments"]
    model = model_of(report["arm"], had["kind"], had["dim"], had["depth"], had["width"])
    model.load_state_dict(torch.load(Path(folder) / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), report


def train(args, log=print):
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    in_parts = args.arm in split.ARMS
    setting = (split if in_parts else arms).ARMS[args.arm]
    model = model_of(args.arm, args.kind, args.dim, args.depth, args.width)
    if args.start:
        begin_from(model.encoder, args.start)
    model.to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(1000 + args.seed)
    ramp_steps, warmup = int(args.ramp * args.steps), int(0.05 * args.steps)
    read_at = {int(round(share * args.steps)) for share in (0.25, 0.5, 0.75)}
    history, along, started = [], [], time.time()
    window = {}
    if args.start:
        short = readings.headline(readings.read(model, device, n_scenes=300, n_boot=50, flicker=args.flicker))
        along.append({"update": 0, **short})
        log(f"  at the start: {format_headline(short)}")
    for step in range(args.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr, warmup)
        scenes = world.draw_scenes(args.batch, generator)
        if in_parts:
            drawn = split.draw(args.batch, generator)
            if args.flicker:
                shown = split.times_shown(drawn, setting.get("back", False))
                scenes = world.draw_flicker(scenes, shown, *args.flicker, generator)
            total, parts = split.step_loss(model, scenes, drawn, step, ramp_steps, device, step)
        else:
            gap, told, later_at = arms.draw(args.arm, args.kind, args.batch, generator)
            if args.flicker:
                shown = arms.times_shown(args.kind, gap, later_at, setting.get("later") == "moment")
                scenes = world.draw_flicker(scenes, shown, *args.flicker, generator)
            total, parts = arms.step_loss(model, args.arm, scenes, gap, told, later_at, step, ramp_steps, device, step)
        if not math.isfinite(parts["total"]):
            raise FloatingPointError(f"the loss is not finite at update {step}: {parts}")
        optimiser.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        for key, value in parts.items():
            window[key] = window.get(key, 0.0) + value
        if (step + 1) % args.log_every == 0:
            mean = {key: value / args.log_every for key, value in window.items()}
            history.append({"update": step + 1, **mean})
            if in_parts:
                numbers = "".join(f"{key} {value:.4f}  " for key, value in mean.items())
            else:
                numbers = (
                    f"rate {mean['rate']:.4f}  prediction {mean['prediction']:.4f}  "
                    f"across {mean['across']:.4f}  within {mean['within']:.4f}  "
                    + (f"difference {mean['difference']:.4f}  " if "difference" in mean else "")
                )
            log(f"update {step + 1:5d}  {numbers}{time.time() - started:.0f} s")
            window = {}
        if step + 1 in read_at:
            short = readings.headline(readings.read(model, device, n_scenes=300, n_boot=50, flicker=args.flicker))
            along.append({"update": step + 1, **short})
            log(f"  at update {step + 1}: {format_headline(short)}")
    return model, history, along, time.time() - started


def format_headline(short):
    def span(pair):
        return f"{pair[0]:+.2f} to {pair[1]:+.2f}"

    return (
        f"share {span(short['share'])}  sensitivity {span(short['sensitivity'])}  "
        f"clock share {span(short['clock_share'])}  object against ground {short['object_against_ground_auc']:.2f}  "
        f"spread inside a frame {short['spread_inside']:.2f}  rank {short['rank']:.1f}"
    )


def folder_name(kind, arm, seed, flicker=None):
    """The folder of a run: as it always was without a flicker."""
    world_of = "" if flicker is None else f"-flicker{flicker[0]:g}-memory{1000 * flicker[1]:g}ms"
    return f"{kind}-{arm}{world_of}-seed{seed}"


def main(argv=None, log=None):
    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=sorted(arms.ARMS) + sorted(split.ARMS))
    parser.add_argument("--kind", default="frame", choices=("frame", "pair"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ramp", type=float, default=0.1, help="share of the run the rate term is brought in over")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--width", type=int, default=32, help="width of the linear map the terms act on")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--start", default=None, help="encoder.pt from start.py to begin from; else random weights")
    parser.add_argument(
        "--flicker", type=float, nargs=2, metavar=("STRENGTH", "MEMORY"), default=None,
        help="scenes flicker with this spread, forgotten over this many seconds",
    )  # fmt: skip
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    in_parts = args.arm in split.ARMS
    if in_parts and args.kind != "frame":
        parser.error(f"{args.arm} is built for a token per frame only")
    purpose = (split if in_parts else arms).PURPOSE[args.arm]

    log(f"arm {args.arm} ({purpose}), tokens of a {args.kind}, seed {args.seed}")
    model, history, along, seconds = train(args, log)
    folder = Path(args.out) / folder_name(args.kind, args.arm, args.seed, args.flicker)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")  # before the readings: if one fails the model is not lost
    reading = readings.read(model, pick_device(args.device), flicker=args.flicker)
    short = readings.headline(reading)
    log(f"end: {format_headline(short)}")
    report = {
        "arm": args.arm,
        "purpose": purpose,
        "setting": (split if in_parts else arms).ARMS[args.arm],
        "arguments": vars(args),
        "constants": {
            "reference_gap_s": arms.REFERENCE_GAP,
            "gaps_s": arms.GAPS,
            "horizons_s": arms.HORIZONS,
            "step_horizons": arms.STEP_HORIZONS,
            "regulariser_per_frame": arms.REGULARISER_PER_FRAME,
            "difference_weight": arms.DIFFERENCE_WEIGHT,
            "speeds_px_per_s": world.SPEEDS,
        },
        "seconds": seconds,
        "loss": history,
        "along": along,
        "headline": short,
        "reading": reading,
    }
    if in_parts or args.flicker:
        report["state"] = state.read(model, args.flicker, pick_device(args.device))
        report["state_headline"] = state.headline(report["state"])
        if in_parts:
            numbers = split.ARMS[args.arm].get("numbers", split.MOTION)
            report["constants"].update(motion=numbers, block_px=split.BLOCK, faint=split.FAINT)
            log(f"  {state.format_headline(report['state_headline'])}")
    (folder / "report.json").write_text(json.dumps(without_nan(report), indent=1))
    log(f"written to {folder}")
    return report


if __name__ == "__main__":
    main()
