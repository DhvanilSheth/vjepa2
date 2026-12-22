# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A starting point for stage A that stands in for a released encoder: a
small encoder that is a displacement code.

    python -m app.rate_views.start --kind frame --seed 0 --out <folder>

The released encoders the later stages begin from are displacement codes by
the point-track test: their tokens hold how far a patch moved between the
frames shown.  This makes the small encoder one, with labels: it is given no
times, and a linear map of the token at a patch is fitted to how far that
patch moved between the two frames shown (log2 of the pixels, and the
direction).  The labels are used here and nowhere else: an arm that begins
from these weights (`train.py --start`) sees no label and no teacher.

With --flicker the scenes flicker (`world.draw_flicker`) and the token is
fitted to two things more, by a second linear map: the picture of its own
patch in the anchor frame, and the flicker on that patch in the other frame.
A released model's tokens change with the other frame at points that do not
move as much as at points that do (V3_STRING/STATE_AND_STEP_DESIGN.md,
section 5); this start is made to do the same, and the gate that says whether
it does (`gate.py`) is read with it.

Writes <folder>/<kind>-start-seed<seed>/encoder.pt and report.json with the
reading of the encoder (share near 1 is what it is for).  With a flicker the
folder's name says which:
<kind>-start-flicker<strength>-memory<ms>ms-hold<weight>-seed<seed>.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from app.rate_views import arms, gate, readings, world
from app.rate_views.train import format_headline, learning_rate, pick_device, without_nan

FLOOR = 1e-3  # px: under this a patch is taken not to move, and is left out


def targets(scenes, gap, kind, patch):
    """What the token at each patch is fitted to, and where: ([B, P, 3], [B, P]).

    The move between the two frames shown is velocity x gap for either kind
    of encoder.  Its length goes in as log2 of the pixels less the middle of
    the range drawn; its direction as cosine and sine.  Patches that hold
    some of both object and ground, and patches that do not move, are left
    out."""
    at = arms.moment_times(kind, gap)[:, -1] if kind == "frame" else torch.zeros_like(gap)
    velocity, holds = world.patch_labels(scenes, at, patch)
    move = velocity * gap[:, None, None]
    length = move.norm(dim=2)
    used = (holds >= 0) & (length > FLOOR)
    low, high = world.SPEEDS[0] * arms.GAPS[0], world.SPEEDS[1] * arms.GAPS[1]
    middle = 0.5 * (math.log2(low) + math.log2(high))
    safe = length.clamp_min(FLOOR)
    wanted = torch.stack([torch.log2(safe) - middle, move[..., 0] / safe, move[..., 1] / safe], dim=2)
    return wanted, used


def look_targets(scenes, clip, times, kind, patch):
    """What a token of the flickering world is fitted to besides its move, [B,
    P, 2 x 3 x patch x patch]: the picture on its patch in the anchor frame,
    then the flicker on it in the other frame.  The anchor is the last frame
    shown for a token per frame and the first for tokens of two."""
    anchor, other = (1, 0) if kind == "frame" else (0, 1)
    flicker = world.flicker_at(scenes, times[:, other])
    return torch.cat([world.patches(clip[:, :, anchor], patch), world.patches(flicker, patch)], dim=2)


def train(args, log):
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    model = arms.Model(args.kind, False, dim=args.dim, depth=args.depth).to(device).train()
    readout = torch.nn.Linear(args.dim, 3).to(device)
    trained = list(model.encoder.parameters()) + list(readout.parameters())
    look = None
    if args.flicker:
        look = torch.nn.Linear(args.dim, 2 * 3 * model.encoder.patch_size**2).to(device)
        trained += list(look.parameters())
    optimiser = torch.optim.AdamW(trained, lr=args.lr)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(2000 + args.seed)
    history, started = [], time.time()
    for step in range(args.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.lr, int(0.05 * args.steps))
        scenes = world.draw_scenes(args.batch, generator)
        gap = arms.log_uniform(args.batch, *arms.GAPS, generator)
        wanted, used = targets(scenes, gap, args.kind, model.encoder.patch_size)
        times = arms.moment_times(args.kind, gap)
        if args.flicker:
            scenes = world.draw_flicker(scenes, times, *args.flicker, generator)
        clip = world.render(scenes, times)
        tokens = model.features(clip.to(device), times.to(device))
        loss = ((readout(tokens) - wanted.to(device)) ** 2)[used.to(device)].mean()
        parts = {}
        if args.flicker:
            held = look_targets(scenes, clip, times, args.kind, model.encoder.patch_size).to(device)
            error = (look(tokens) - held) ** 2
            own, other = error.chunk(2, dim=2)
            # the flicker as a share of its own spread, so that `hold` means the same at every strength
            parts = {"move": loss, "own_patch": own.mean(), "other_flicker": other.mean() / args.flicker[0] ** 2}
            loss = loss + parts["own_patch"] + args.hold * parts["other_flicker"]
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
        optimiser.step()
        if (step + 1) % args.log_every == 0:
            numbers = {key: float(value.detach()) for key, value in parts.items()}
            history.append({"update": step + 1, "loss": float(loss.detach()), **numbers})
            along = "".join(f"{key} {value:.4f}  " for key, value in numbers.items())
            log(f"update {step + 1:5d}  loss {history[-1]['loss']:.4f}  {along}{time.time() - started:.0f} s")
    return model, history, time.time() - started


def main(argv=None, log=None):
    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", default="frame", choices=("frame", "pair"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--flicker", type=float, nargs=2, metavar=("STRENGTH", "MEMORY"), default=None,
        help="scenes flicker with this spread, forgotten over this many seconds, and the token holds it",
    )  # fmt: skip
    parser.add_argument("--hold", type=float, default=4.0, help="with --flicker: weight of the other frame's flicker")
    parser.add_argument("--gate", action="store_true", help="read gate W without a flicker too")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    log(f"a displacement code to start from, tokens of a {args.kind}, seed {args.seed}")
    model, history, seconds = train(args, log)
    reading = readings.read(model, pick_device(args.device), flicker=args.flicker)
    short = readings.headline(reading)
    log(f"end: {format_headline(short)}")
    folder = Path(args.out) / gate.folder_name(args.kind, args.seed, args.flicker, args.hold)
    folder.mkdir(parents=True, exist_ok=True)
    report = {"arguments": vars(args), "seconds": seconds, "loss": history, "headline": short, "reading": reading}
    if args.flicker or args.gate:
        report["gate"] = gate.measure(model, args.flicker, pick_device(args.device))
        log(gate.format_measure(report["gate"]))
    (folder / "report.json").write_text(json.dumps(without_nan(report), indent=1))
    torch.save(model.encoder.state_dict(), folder / "encoder.pt")
    log(f"written to {folder}")
    return report


if __name__ == "__main__":
    main()
