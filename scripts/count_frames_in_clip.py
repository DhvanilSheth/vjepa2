# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""How often does a training clip already hold the frame a token is asked to
describe?

With canonical targets (app/vjepa_3/canonical.py) the target of a token is
the frozen encoder's feature of (the token's first frame, the frame
`canonical_interval_s` after it).  When that later frame is one of the other
frames of the clip, the student can find it by its time and need not rescale
the motion its own pair shows (V3_STRING/EVAL_PROTOCOL.md section 11a,
2026-12-13).  This draws clips with the sampler of a training config
(app/vjepa_3/intervals.py: no video is read) and counts, for the tokens that
show an interval other than the canonical one:

  shown     the canonical frame is another frame of the clip
  bracketed it is not, but the clip holds a frame on either side of it, no
            further than `--near` frames away, other than the token's own
  neither   the rest

    python scripts/count_frames_in_clip.py configs/train_3/ladder/<arm>.yaml

Masking is not modelled: the count is over the frames of the clip, some of
which the student does not see in a given step.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vjepa_3 import intervals  # noqa: E402

STATES = ("shown", "bracketed", "neither")


def token_states(indices, canonical, tubelet_size, near):
    """One of STATES per token of a clip, or None for a token that needs no
    other frame: a token whose own pair is the canonical one, or whose frames
    are one frame (its target is that frame's feature).

    indices: frame numbers of the clip, `tubelet_size` per token.
    canonical: the canonical frame of every token."""
    tokens = np.asarray(indices).reshape(-1, tubelet_size)
    out = []
    for i, (frames, wanted) in enumerate(zip(tokens, canonical)):
        if frames[-1] == frames[0] or frames[-1] == wanted:
            out.append(None)
            continue
        others = np.delete(tokens, i, axis=0).reshape(-1)
        if (others == wanted).any():
            out.append("shown")
        elif ((others < wanted) & (others >= wanted - near)).any() and (
            (others > wanted) & (others <= wanted + near)
        ).any():
            out.append("bracketed")
        else:
            out.append("neither")
    return out


def count(settings, fps, n_video, fpc, tubelet_size, draws, near, seed=0):
    """{kind: {"clips", "tokens", "shown", "bracketed", "neither"}} over
    `draws` clips, and the same by the pair interval in frames for the free
    clips: (by kind, by pair)."""
    rng = np.random.default_rng(seed)
    empty = lambda: {"clips": 0, "tokens": 0, **{state: 0 for state in STATES}}  # noqa: E731
    by_kind, by_pair = {}, {}
    for _ in range(draws):
        indices, _, kind, target = intervals.draw_clip(n_video, fps, fpc, tubelet_size, settings, rng)
        canonical = intervals.canonical_indices(indices, fps, tubelet_size, settings, step=target)
        states = token_states(indices, canonical, tubelet_size, near)
        rows = [by_kind.setdefault(kind, empty())]
        if kind in ("free", "reversed"):
            rows.append(by_pair.setdefault(abs(int(indices[1] - indices[0])), empty()))
        for row in rows:
            row["clips"] += 1
            for state in states:
                if state is not None:
                    row["tokens"] += 1
                    row[state] += 1
    return by_kind, dict(sorted(by_pair.items()))


def format_rows(title, rows):
    lines = [f"{title:>16} |   clips | tokens that need another frame | shown % | bracketed % | neither %"]
    for name, row in rows.items():
        share = [100 * row[state] / row["tokens"] if row["tokens"] else float("nan") for state in STATES]
        lines.append(
            f"{str(name):>16} | {row['clips']:7d} | {row['tokens']:30d} | {share[0]:7.1f} | {share[1]:11.1f} |"
            f" {share[2]:9.1f}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="a training config with canonical targets")
    parser.add_argument("--fps", type=float, default=24.0, help="frame rate of the training videos")
    parser.add_argument("--video-frames", type=int, default=300, help="length of a training video")
    parser.add_argument("--draws", type=int, default=50000)
    parser.add_argument("--near", type=int, default=2, help="frames: how close a bracketing frame must be")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = cfg["data"]
    if not (cfg.get("loss") or {}).get("canonical_targets"):
        raise SystemExit("this config has no canonical targets: there is no later frame to look for")
    settings = intervals.resolve_interval_settings(data, canonical=True)
    if settings is None:
        raise SystemExit("this config does not sample intervals")
    if settings["canonical_anchor"] != "first":
        raise SystemExit("the canonical pair of this config ends at the token: there is no later frame to look for")
    fpc, tubelet_size = int(data["dataset_fpcs"][0]), int(data["tubelet_size"])
    by_kind, by_pair = count(
        settings, args.fps, args.video_frames, fpc, tubelet_size, args.draws, args.near, args.seed
    )
    step = intervals.canonical_step(args.fps, settings)
    print(f"{args.draws} clips of {fpc} frames from a video of {args.video_frames} frames at {args.fps:g} fps")
    print(f"canonical frame: {step} frames after a token's first; bracketed: within {args.near} frames on both sides")
    print(format_rows("kind of clip", by_kind))
    print(format_rows("pair, frames", by_pair))
    return by_kind, by_pair


if __name__ == "__main__":
    main()
