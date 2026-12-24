# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where a motion part with a way and a pace (S10 to S13 of `split.py`) ends.

    python -m app.rate_views.limits --runs <folder of the arms> [--runs ...]

Read on saved models, nothing trained.  Scenes of a seed no model trains on.  The
way of m is turned into pixels by one matrix, two by two, and its speed by one
zero, both fitted where a patch moved by a patch, 8 pixels, at most, inside the
range trained on, and used everywhere.

  by the move   patches put together by how far they moved between the two frames
                shown, over five gaps of the range:
                  way    mean cosine between the way m gives and the true one;
                  off    median of |octaves| the speed is off by; `bias` with its
                         sign, below 0 for a speed read too low;
                  even   the part of the way that does not change sign when the
                         motion is turned round, over the part that does, median.
  axes          that matrix and its determinant.  Below 0 the way is mirrored, which
                no term on it forbids and only a step that moves content minds.
  outside       gaps and speeds never trained on, for moves within a patch: `way`,
                `off` and `bias` again; and `inside`, the same over the moves within
                a patch above.

Writes `limits.json` beside each report.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from app.rate_views import readings, split, world

GAPS = (1.0 / 24.0, 1.0 / 12.0, 1.0 / 8.0, 1.0 / 6.0, 1.0 / 4.0)  # seconds
MOVES = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 25))  # pixels between the two frames
PATCH = 8.0
OUTSIDE = {  # seconds, pixels a second
    "gap 1/3 s, 8 to 24 px/s": (1.0 / 3.0, (8.0, 24.0)),
    "gap 1/64 s, 32 to 96 px/s": (1.0 / 64.0, (32.0, 96.0)),
    "gap 1/8 s, 4 to 8 px/s": (1.0 / 8.0, (4.0, 8.0)),
    "gap 1/24 s, 96 to 140 px/s": (1.0 / 24.0, (96.0, 140.0)),
}


def shown(gap, speeds, flicker, n_scenes, generator):
    """Frames [n, 3, 3, H, W] a gap before the anchor, at it and a gap after, the
    velocity of every patch [n, P, 2] and which of them hold one thing that moves."""
    scenes = world.draw_scenes(n_scenes, generator, speeds=speeds)
    times = torch.tensor([[-gap, 0.0, gap]]).expand(n_scenes, -1)
    if flicker is not None:
        scenes = world.draw_flicker(scenes, times, *flicker, generator)
    velocity, kind = world.patch_labels(scenes, torch.zeros(n_scenes), int(PATCH))
    return world.render(scenes, times), velocity, (kind >= 0) & (velocity.norm(dim=2) > 0)


def motion(model, frames, gap, device, batch=100):
    """The way and the logarithm of the speed [n, P, 3] of clips of two frames, told `gap`."""
    out = []
    with torch.no_grad():
        for clip in frames.split(batch):
            told = torch.tensor([[-gap, 0.0]], device=device).expand(len(clip), -1)
            out.append(model.way_and_speed(model.of_one_token(clip.to(device), told)[1]).cpu())
    return torch.cat(out)


def cosine(one, other):
    return torch.nn.functional.cosine_similarity(one, other, dim=1)


def read(model, flicker=None, device="cpu", n_scenes=300, seed=readings.SCENES_SEED + 2):
    generator, was_training = torch.Generator(device="cpu").manual_seed(seed), model.training
    model.eval()
    rows = []
    for gap in GAPS:
        frames, velocity, moves = shown(gap, world.SPEEDS, flicker, n_scenes, generator)
        m, turned = (motion(model, frames[:, :, pair], gap, device)[moves] for pair in ([0, 1], [2, 1]))
        velocity = velocity[moves]
        rows.append((m, turned[:, : split.WAY], velocity, velocity.norm(dim=1) * gap))
    m, turned, velocity, pixels = (torch.cat(part) for part in zip(*rows))
    speed = velocity.norm(dim=1)
    near = pixels <= PATCH
    turn = torch.linalg.lstsq(m[near][:, : split.WAY], velocity[near] / speed[near, None]).solution
    zero = (m[near][:, split.WAY] - torch.log2(speed[near])).median()

    def about(m, velocity):
        off = m[:, split.WAY] - torch.log2(velocity.norm(dim=1)) - zero
        way = cosine(m[:, : split.WAY] @ turn, velocity)
        return {"way": float(way.mean()), "off": float(off.abs().median()), "bias": float(off.median())}

    report = {"by the move": {}, "outside": {}, "inside": about(m[near], velocity[near])}
    report["axes"] = {"matrix": turn.tolist(), "determinant": float(torch.linalg.det(turn))}
    for low, high in MOVES:
        some = (pixels >= low) & (pixels < high)
        way, back = m[some][:, : split.WAY], turned[some]
        even = (way + back).norm(dim=1) / (way - back).norm(dim=1).clamp_min(1e-6)
        about_these = {**about(m[some], velocity[some]), "even": float(even.median()), "patches": int(some.sum())}
        report["by the move"][f"{low} to {high} px"] = about_these
    for name, (gap, speeds) in OUTSIDE.items():
        frames, velocity, moves = shown(gap, speeds, flicker, n_scenes, generator)
        report["outside"][name] = about(motion(model, frames[:, :, [0, 1]], gap, device)[moves], velocity[moves])
    model.train(was_training)
    return report


def format_read(report):
    def line(name, r):
        more = f"  even over odd {r['even']:.2f}" if "even" in r else ""
        return f"    {name:<28} way {r['way']:+.2f}  speed off by {r['off']:.2f} octaves ({r['bias']:+.2f}){more}"

    inside = {"within a patch, inside": report["inside"]}
    lines = [line(name, r) for name, r in {**report["by the move"], **inside, **report["outside"]}.items()]
    hand = "mirrored" if report["axes"]["determinant"] < 0 else "as the picture's"
    return "\n".join([*lines, f"    the way's axes: {hand} (determinant {report['axes']['determinant']:+.2f})"])


def main(argv=None, log=None):
    from app.rate_views import train

    log = log or (lambda line: print(line, flush=True))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", action="append", required=True, help="a folder that holds folders of arms")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    failed = 0
    for runs in args.runs:
        for folder in sorted(path.parent for path in Path(runs).glob("*/model.pt")):
            try:
                model, report = train.saved_model(folder)
                if not getattr(model, "pace", False):
                    continue
                device = train.pick_device(args.device)
                found = read(model.to(device), report["arguments"].get("flicker"), device)
                (folder / "limits.json").write_text(json.dumps(train.without_nan(found), indent=1))
                log(f"{folder.name}\n{format_read(found)}")
            except Exception as error:  # one run that cannot be read must not lose the others
                failed += 1
                log(f"{folder.name}: FAILED, {type(error).__name__}: {error}")
    log(f"=== LIMITS DONE, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
