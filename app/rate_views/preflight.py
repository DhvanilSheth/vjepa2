# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gate B3 of V3_STRING/TEACHER_FREE_DESIGN.md: what one update of the three
terms costs on an encoder with one token per frame (LeVJEPA), before any run
is planned on it.  Nothing is trained: the learning rate is 0, so the encoder
leaves as it came.

One update, as section 5 of the design has it for a causal encoder:

  drawn      two frames, (an earlier frame, the anchor frame);
  reference  two frames, (another earlier frame, the same anchor frame);
  later      the single frame a horizon after the anchor.

The tokens of a moment are the later frame's.  A linear map that sees one
token and no times, and a small predictor told the horizon, sit on top, and
the three terms of `terms.py` are taken with gradients through every part
(no second network, no stop-gradient).  Then one optimiser step.

Measured for each batch size: seconds per update, the most memory held, the
value of each term, and on the first update how large each term's gradient is
on the encoder and whether any of the encoder's weights got none.

The time path stage D adds (a vector per token for the gap) is not here: its
cost is one addition.  Frames are noise unless `--tapvid` names point-track
videos (read with the restricted loader); the cost does not depend on what
the frames show, the size of the gradients does.

    python -m app.rate_views.preflight --levjepa FOLDER --out DIR
    python -m app.rate_views.preflight --levjepa FOLDER --out DIR --tapvid FOLDER --batch 4 8 16 32
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from app.rate_views import arms, terms, toy

EARLIER_FRAMES = (1, 2, 4, 6)  # frames before the anchor the drawn view begins at: the pairs of the point-track test
REFERENCE_FRAMES = 3  # frames before the anchor the reference view begins at: 1/8 s at 24 frames a second
HORIZON_FRAMES = (2, 12)  # the later frame is this many frames after the anchor, drawn evenly
FPS = 24.0
DTYPES = {"float32": None, "float16": torch.float16, "bfloat16": torch.bfloat16}
OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError  # the name moved in 2.5


class Head(nn.Module):
    """What sits on the encoder: the linear map the terms act on, and the predictor."""

    def __init__(self, dim, grid, width=256, predictor_dim=384, heads=6):
        super().__init__()
        self.map = nn.Linear(dim, width)
        self.predictor = toy.Predictor(width, grid, dim=predictor_dim, heads=heads)


def noise_views(batch, size, generator):
    """(drawn, reference, later, horizon in seconds) of noise.  The two views
    share their last frame, as real ones do."""
    frames = torch.randn(batch, 3, 4, size, size, generator=generator)
    anchor = frames[:, :, 3]
    drawn = torch.stack([frames[:, :, 0], anchor], dim=2)
    reference = torch.stack([frames[:, :, 1], anchor], dim=2)
    horizon = torch.randint(HORIZON_FRAMES[0], HORIZON_FRAMES[1] + 1, (batch,), generator=generator) / FPS
    return drawn, reference, frames[:, :, 2:3], horizon


def video_views(videos, batch, size, generator, prepare):
    """The same from videos: `videos` is a list of uint8 arrays [n, H, W, 3]
    and `prepare(frames uint8 [k, H, W, 3], size)` gives the encoder's input
    [k, 3, size, size].  For each clip an anchor frame s, the drawn view
    (s - k, s) with k from EARLIER_FRAMES, the reference view (s -
    REFERENCE_FRAMES, s), and the frame s + h with h from HORIZON_FRAMES."""
    before, after = max(EARLIER_FRAMES), HORIZON_FRAMES[1]
    long_enough = [video for video in videos if len(video) > before + after]
    if not long_enough:
        raise ValueError(f"no video of more than {before + after} frames")
    drawn, reference, later, horizon = [], [], [], []
    for _ in range(batch):
        video = long_enough[int(torch.randint(len(long_enough), (1,), generator=generator))]
        s = int(torch.randint(before, len(video) - after, (1,), generator=generator))
        k = EARLIER_FRAMES[int(torch.randint(len(EARLIER_FRAMES), (1,), generator=generator))]
        h = int(torch.randint(HORIZON_FRAMES[0], HORIZON_FRAMES[1] + 1, (1,), generator=generator))
        shown = prepare(np.stack([video[s - k], video[s - REFERENCE_FRAMES], video[s], video[s + h]]), size)
        drawn.append(torch.stack([shown[0], shown[2]], dim=1))
        reference.append(torch.stack([shown[1], shown[2]], dim=1))
        later.append(shown[3][:, None])
        horizon.append(h / FPS)
    return torch.stack(drawn), torch.stack(reference), torch.stack(later), torch.tensor(horizon)


def single_frame_tokens(encoder, frame, tokens_per_frame):
    """The tokens of one frame that sees only itself, [B, P, D], and how they
    were got: from the frame fed alone, or, for an encoder that refuses a
    clip of one frame, from the first frame of the frame fed twice (a causal
    encoder's first frame sees no later one)."""
    try:
        out = encoder(frame)
        if out.ndim == 3 and out.shape[1] == tokens_per_frame:
            return out, "alone"
        refused = f"gave shape {tuple(out.shape)}"
    except (RuntimeError, ValueError, IndexError, AssertionError) as error:
        if isinstance(error, OUT_OF_MEMORY):
            raise
        refused = repr(error)
    out = encoder(torch.cat([frame, frame], dim=2))
    if out.ndim != 3 or out.shape[1] != 2 * tokens_per_frame:
        raise ValueError(f"one frame alone: {refused}; twice: shape {tuple(out.shape)}")
    return out[:, :tokens_per_frame], f"twice, the first frame's tokens read (alone: {refused})"


def loss_parts(encoder, head, views, tokens_per_frame, seed):
    """{"rate", "prediction", "regulariser"} of one batch, each a tensor with
    its graph, the regulariser already times its weight; and how the single
    frame was fed."""
    drawn, reference, later, horizon = views
    both = encoder(torch.cat([drawn, reference]))  # one pass for the two views of every moment
    if both.ndim != 3 or both.shape[1] != 2 * tokens_per_frame:
        raise ValueError(
            f"two frames gave shape {tuple(both.shape)}: expected one token per patch of each frame, "
            f"2 x {tokens_per_frame}"
        )
    moments = head.map(both[:, tokens_per_frame:])  # the later frame's tokens
    at_drawn, at_reference = moments[: len(drawn)], moments[len(drawn) :]
    alone, how = single_frame_tokens(encoder, later, tokens_per_frame)
    target = head.map(alone)
    shown = (at_drawn, at_reference, target)
    regulariser = sum(terms.token_regulariser(view.float(), seed + 100 * i) for i, view in enumerate(shown))
    weight = arms.REGULARISER_PER_FRAME * len(drawn)
    return {
        "rate": terms.rate_term(at_drawn, at_reference),
        "prediction": terms.prediction_term(head.predictor(at_drawn, horizon), target),
        "regulariser": weight * regulariser / 3.0,
    }, how


def _norm(gradients):
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gradients if g is not None)))


GRADIENT_SCALE = 65536.0  # what torch's GradScaler begins with


def scaled_gradients(value, weights, scale):
    """Gradients of `value` on `weights` as 32-bit floats, and the scale they
    were taken at: the backward pass is of `value x scale` and the result is
    divided again, as a GradScaler does for the update itself.  In 16-bit
    floats an unscaled backward pass rounds small gradients to zero (on the
    first run on LeVJEPA, 2026-12-18, the rate term's gradient read 0.076,
    0.019, 0.0011 at batches of 4, 8, 16 with the term itself unchanged).
    The scale is halved while a gradient is not finite."""
    while True:
        found = torch.autograd.grad(value.float() * scale, weights, retain_graph=True, allow_unused=True)
        if scale <= 1.0 or all(g is None or bool(torch.isfinite(g).all()) for g in found):
            return [None if g is None else g.float() / scale for g in found], scale
        scale /= 2.0


def gradient_sizes(encoder, head, views, tokens_per_frame, dtype, seed=0):
    """On one batch: the norm of each term's gradient on the encoder's
    weights, the scale each was taken at (`scaled_gradients`; 1 unless the
    pass is in 16-bit floats), and the weights no term reaches."""
    named = [(name, p) for name, p in encoder.named_parameters() if p.requires_grad]
    weights = [p for _, p in named]
    device = views[0].device
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        parts, _ = loss_parts(encoder, head, views, tokens_per_frame, seed)
    reached = [False] * len(weights)
    sizes, scales = {}, {}
    for name, value in parts.items():
        found, scales[name] = scaled_gradients(value, weights, GRADIENT_SCALE if dtype is torch.float16 else 1.0)
        sizes[name] = _norm(found)
        reached = [r or (g is not None and bool(g.abs().sum() > 0)) for r, g in zip(reached, found)]
        del found
    missed = [name for (name, _), r in zip(named, reached) if not r]
    return {
        "gradient_norm_on_encoder": sizes,
        "gradients_taken_at_scale": scales,
        "encoder_weight_tensors": len(weights),
        "encoder_weight_tensors_no_term_reaches": len(missed),
        "encoder_weights_no_term_reaches": missed[:20],
    }


def measure(encoder, dim, grid, batches, updates, draw, device, dtype=None, width=256, seed=0, log=print):
    """Run `updates` updates at each batch size of `batches` (ascending) and
    return one entry per size; a size that does not fit in memory is recorded
    and ends the list.

    encoder(clip [B, 3, T, H, W]) -> [B, T x P, D] with P = grid x grid.
    draw(batch, generator) -> (drawn, reference, later, horizon) on the CPU.
    The learning rate is 0: every update costs what a real one costs and
    changes no weight of the encoder."""
    tokens_per_frame = grid * grid
    out = []
    for batch in sorted(batches):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        head = Head(dim, grid, width).to(device)
        encoder.train()
        optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=0.0, weight_decay=0.0)
        scaler = torch.amp.GradScaler(device.type, enabled=dtype is torch.float16 and device.type == "cuda")
        entry = {"batch": batch, "frames_per_update": 5 * batch}
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            first = tuple(part.to(device) for part in draw(batch, generator))
            entry.update(gradient_sizes(encoder, head, first, tokens_per_frame, dtype, seed))
            seconds, values = [], {}
            for update in range(updates):
                views = first if update == 0 else tuple(part.to(device) for part in draw(batch, generator))
                started = time.time()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                    parts, how = loss_parts(encoder, head, views, tokens_per_frame, seed + update)
                total = sum(value.float() for value in parts.values())
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                seconds.append(time.time() - started)
                values = {name: float(value.detach()) for name, value in parts.items()}
                if not all(np.isfinite(v) for v in values.values()):
                    raise FloatingPointError(f"a term is not a number at update {update}: {values}")
            later = seconds[1:] or seconds  # the first update also pays for what is set up once
            entry.update(
                {
                    "seconds_per_update": float(np.median(later)),
                    "seconds_first_update": seconds[0],
                    "updates": updates,
                    "terms_at_the_last_update": values,
                    "single_frame_fed": how,
                }
            )
            if device.type == "cuda":
                entry["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
        except OUT_OF_MEMORY:
            entry["out_of_memory"] = True
            out.append(entry)
            log(f"batch {batch}: out of memory; larger batches are not tried")
            break
        finally:
            optimizer.zero_grad(set_to_none=True)
            del head, optimizer
        out.append(entry)
        memory = f", {entry['peak_memory_gb']:.1f} GB" if "peak_memory_gb" in entry else ""
        log(
            f"batch {batch}: {entry['seconds_per_update']:.2f} s an update{memory}; terms "
            + ", ".join(f"{name} {value:.4f}" for name, value in entry["terms_at_the_last_update"].items())
            + "; gradient on the encoder "
            + ", ".join(f"{name} {value:.3g}" for name, value in entry["gradient_norm_on_encoder"].items())
            + f"; weights no term reaches {entry['encoder_weight_tensors_no_term_reaches']}"
            + f" of {entry['encoder_weight_tensors']}"
            + "".join(f" ({name})" for name in entry["encoder_weights_no_term_reaches"][:3])
            + f"; one frame fed {entry['single_frame_fed']}"
        )
    return out


def hours_for(entry, updates):
    """Hours `updates` updates would take at an entry's speed."""
    return entry["seconds_per_update"] * updates / 3600.0


def main(argv=None, log=None):
    log = log or (lambda *a: print(*a, flush=True))
    parser = argparse.ArgumentParser(description="cost of one update of the three terms on an encoder (gate B3)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--levjepa", help="folder of a downloaded LeVJEPA model")
    source.add_argument("--toy", action="store_true", help="the small encoder of stage A: checks this command only")
    parser.add_argument("--out", required=True, help="folder for the report")
    parser.add_argument("--size", type=int, default=224, help="pixels a side: LeVJEPA was trained at 224")
    parser.add_argument("--batch", type=int, nargs="+", default=[4, 8, 16, 32], help="moments per update")
    parser.add_argument("--updates", type=int, default=6, help="updates timed at each batch size")
    parser.add_argument("--dtype", default="float16", choices=sorted(DTYPES), help="autocast type on a GPU")
    parser.add_argument("--width", type=int, default=256, help="width of the linear map the terms act on")
    parser.add_argument("--tapvid", help="point-track videos for real frames (a folder `tapvid.py --unpack` wrote)")
    parser.add_argument("--max-videos", type=int, default=20, help="with --tapvid: videos frames are drawn from")
    parser.add_argument("--plan", type=int, default=9000, help="updates of the run the hours are given for")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", help="added to the name of the file written")
    args = parser.parse_args(argv)
    if min(args.batch) < 2 or args.updates < 1:
        raise SystemExit("--batch: 2 or more moments (the regulariser is over frames); --updates: 1 or more")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[args.dtype] if device.type == "cuda" else None
    if args.toy:
        encoder = toy.FrameEncoder(frame=args.size, patch=8, timed=False).to(device)
        patch, name = 8, "toy"
    else:
        from evals.video_tracking_frozen.external import load_levjepa  # runs the model's own code: see that file

        encoder, geometry = load_levjepa(args.levjepa)
        if geometry["tubelet_size"] != 1:
            raise SystemExit(f"tokens of {geometry['tubelet_size']} frames: this step is for a token per frame")
        encoder, patch = encoder.to(device), geometry["patch_size"]
        name = os.path.basename(os.path.normpath(args.levjepa))
    if args.size % patch:
        raise SystemExit(f"--size {args.size} is not a whole number of patches of {patch} px")
    grid = args.size // patch
    with torch.no_grad():
        dim = int(encoder(torch.zeros(1, 3, 2, args.size, args.size, device=device)).shape[-1])
    weights = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    log(f"{name}: {weights / 1e6:.1f} M weights that take gradients, tokens of {dim} numbers, {grid} x {grid} a frame")

    if args.tapvid:
        from evals.input_format_study import pointtrack, tapvid

        data = tapvid.load(args.tapvid)
        videos = [data[key]["video"] for key in sorted(data)[: args.max_videos]]

        def draw(batch, generator):
            return video_views(videos, batch, args.size, generator, pointtrack.square_frames)

        frames = f"{len(videos)} videos of {os.path.abspath(args.tapvid)}"
    else:

        def draw(batch, generator):
            return noise_views(batch, args.size, generator)

        frames = "noise"
    log(f"frames: {frames}; autocast {args.dtype if dtype is not None else 'off'}; device {device}")
    entries = measure(
        encoder, dim, grid, args.batch, args.updates, draw, device, dtype=dtype, width=args.width, seed=args.seed,
        log=log,
    )  # fmt: skip
    for entry in entries:
        if "seconds_per_update" in entry:
            entry["hours_for_the_plan"] = hours_for(entry, args.plan)
            log(f"batch {entry['batch']}: {args.plan} updates would take {entry['hours_for_the_plan']:.1f} hours")
    report = {
        "settings": {
            "encoder": name,
            "size": args.size,
            "patch": patch,
            "token_width": dim,
            "map_width": args.width,
            "dtype": args.dtype if dtype is not None else "float32",
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "frames": frames,
            "earlier_frames": list(EARLIER_FRAMES),
            "reference_frames": REFERENCE_FRAMES,
            "horizon_frames": list(HORIZON_FRAMES),
            "regulariser_weight_per_frame": arms.REGULARISER_PER_FRAME,
            "planned_updates": args.plan,
            "encoder_weights_millions": weights / 1e6,
            "seed": args.seed,
        },
        "by_batch": entries,
    }
    os.makedirs(args.out, exist_ok=True)
    stem = f"preflight_{name}_{args.size}px" + ("_real" if args.tapvid else "") + (f"_{args.tag}" if args.tag else "")
    path = os.path.join(args.out, stem + ".json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    log(f"wrote {path}")
    return report


if __name__ == "__main__":
    main()
