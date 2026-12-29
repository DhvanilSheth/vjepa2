#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read a few batches of real video the way a training run will, and check them.

For any config with `data.interval_sampling` on (experiments G1 and G1b):

    python scripts/check_timed_loader.py configs/train_3/local/<arm>.yaml

It builds the loader train.py builds (same dataset, transform and settings; no
masks), reads `--batches` batches and prints, per batch, the clip shape, the
mean interval inside a token, the mean spacing between tokens and the share of
static and of natively sampled clips.

With canonical targets (`loss.canonical_targets`) it also checks the canonical
frames against the clip itself.  Wherever a token's own two frames happen to
be exactly the canonical interval apart, the token's second frame and its
canonical frame are the same frame of the video, and they went through one
crop and one flip: they must be equal, pixel for pixel.  A wrong frame number,
a canonical frame attached to the wrong token, or a separate crop would all
show up as a mismatch.  With `data.canonical_anchor: last` it is the token's
first frame that must be equal.  Tokens of static clips can never match (unless the
scene is frozen) and are counted separately as a sanity figure.

A clip shown backward (`data.interval_p_reverse`) has no token at the
canonical interval, so it is checked another way: wherever the clip itself
holds a frame the canonical interval after a token's first frame (a frame of
a token shown earlier, which lies later in the video), that frame and the
token's canonical frame must be equal.  With the option on, the check fails
if no such token turned up: raise --batches.

Exit status 1 if any such comparison fails or no comparison could be made.
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vjepa_3.data import init_timed_data  # noqa: E402
from app.vjepa_3.intervals import resolve_interval_settings, timing_summary  # noqa: E402
from app.vjepa_3.transforms import make_transforms  # noqa: E402


def check_batch(clips, timing, tubelet_size, canonical_s, anchor="first"):
    """(tokens compared, tokens equal, static tokens equal to their canonical
    frame) for one batch.  anchor "last": the canonical frame lies before the
    token's last frame, and is compared with the token's first."""
    clip, extra = clips
    times = timing[0].reshape(len(clip), -1, tubelet_size)
    interval = times[:, :, -1] - times[:, :, 0]  # [B, tokens]
    other = clip[:, :, tubelet_size - 1 :: tubelet_size] if anchor == "first" else clip[:, :, ::tubelet_size]
    equal = (other == extra).flatten(3).all(dim=3).all(dim=1)  # [B, tokens]
    comparable = (interval - canonical_s).abs() < 1e-4
    static = interval == 0
    return int(comparable.sum()), int((equal & comparable).sum()), int((equal & static).sum())


def check_reversed(clips, timing, tubelet_size, canonical_s):
    """(tokens compared, tokens equal) for the clips shown backward.  The
    canonical frame of a token is the frame of the video the canonical
    interval after the token's first frame.  Whenever the clip itself holds a
    frame at that time (the times are the true ones), the two are one frame
    of the video and must be equal, pixel for pixel."""
    clip, extra = clips
    times = timing[0].float()  # [B, T]
    first = times[:, ::tubelet_size]  # [B, tokens]
    backward = (times[:, tubelet_size - 1] - times[:, 0]) < 0  # [B]
    same_time = ((times[:, None, :] - (first[:, :, None] + canonical_s)).abs() < 1e-4) & backward[:, None, None]
    compared = equal = 0
    for b, k, f in same_time.nonzero().tolist():
        compared += 1
        equal += int(torch.equal(extra[b, :, k], clip[b, :, f]))
    return compared, equal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="a training config with data.interval_sampling on")
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    data, aug = cfg["data"], cfg.get("data_aug") or {}
    canonical = bool((cfg.get("loss") or {}).get("canonical_targets", False))
    settings = resolve_interval_settings(data, canonical=canonical)
    if settings is None:
        print("data.interval_sampling is 'none': this config uses V-JEPA 2.1's loader")
        return 1
    transform = make_transforms(
        random_horizontal_flip=True,
        random_resize_aspect_ratio=aug.get("random_resize_aspect_ratio", [3 / 4, 4 / 3]),
        random_resize_scale=aug.get("random_resize_scale", [0.3, 1.0]),
        reprob=aug.get("reprob", 0.0),
        auto_augment=aug.get("auto_augment", False),
        motion_shift=aug.get("motion_shift", False),
        crop_size=data["crop_size"],
    )
    loader, _ = init_timed_data(
        batch_size=args.batch_size,
        root_path=data["datasets"],
        dataset_fpcs=data["dataset_fpcs"],
        interval_settings=settings,
        tubelet_size=data["tubelet_size"],
        transform=transform,
        datasets_weights=data.get("datasets_weights"),
        num_workers=args.workers,
        pin_mem=False,
    )
    print(f"settings: {settings}")
    compared = equal = static_equal = back_compared = back_equal = 0
    for index, (clips, _, timing) in zip(range(args.batches), loader):
        pair, spacing, static = timing_summary(timing[0], data["tubelet_size"])
        native = float(timing[1][:, 0].float().mean())
        shapes = "  ".join(str(tuple(c.shape)) for c in clips)
        line = (
            f"batch {index}: {shapes}  interval {pair:.3f} s  spacing {spacing:.3f} s  "
            f"static {static:.2f}  native {native:.2f}"
        )
        if canonical:
            if len(clips) != 2:
                print(line)
                print("FAIL  a canonical run's sample must be [clip, canonical frames]")
                return 1
            anchor = settings["canonical_anchor"]
            c, e, s = check_batch(clips, timing, data["tubelet_size"], settings["canonical_s"], anchor)
            compared, equal, static_equal = compared + c, equal + e, static_equal + s
            own = "second" if anchor == "first" else "first"
            line += f"  canonical frames equal to the token's own {own} frame: {e} of {c}"
            c, e = check_reversed(clips, timing, data["tubelet_size"], settings["canonical_s"])
            back_compared, back_equal = back_compared + c, back_equal + e
            if settings["p_reverse"] > 0:
                line += f"  of clips shown backward: {e} of {c}"
        print(line)
    if not canonical:
        print("LOADER OK")
        return 0
    print(
        f"tokens whose own pair is {settings['canonical_s']} s apart: {compared}; "
        f"canonical frame identical: {equal}; static tokens identical (expect ~0): {static_equal}"
    )
    if compared == 0:
        print("FAIL  no token to compare (no clip at the canonical interval in these batches)")
        return 1
    if equal != compared:
        print("FAIL  canonical frames do not line up with the clip")
        return 1
    if settings["p_reverse"] > 0:
        print(f"tokens of clips shown backward that can be checked: {back_compared}; identical: {back_equal}")
        if back_compared == 0:
            print("FAIL  no clip shown backward could be checked in these batches: raise --batches")
            return 1
    if back_equal != back_compared:
        print("FAIL  canonical frames of clips shown backward do not line up with the clip")
        return 1
    print("LOADER OK")
    return 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(main())
