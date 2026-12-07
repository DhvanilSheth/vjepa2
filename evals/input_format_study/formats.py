# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Part C2 of the input-format study: nine ways of turning the same video
frames into one feature map per frame, for the tracking probe.

Each differs from a neighbour in one respect, so a difference in tracking
score between two of them is attributable to that respect:

  F0  (x_t, x_t), one tubelet                       [the probe's frame mode]
  F1  x_t through the image tokenizer
  F2  block windows of consecutive frames, real pairs   [the probe's clip mode]
  F3  block windows of 8 consecutive frames, each fed twice
  F4  F3, temporal positions in units of the trained token spacing
  F5  for every t: 8 consecutive frames around t, each fed twice
  F6  F5, temporal positions rescaled as in F4
  F7  for every t: 4 tokens at the trained spacing, real pairs (x_u, x_u+gap)
  F8  for every t: 4 tokens at the trained spacing, each frame fed twice

"Fed twice" (dup) makes one token correspond to exactly one frame: the two
frames of its tubelet are the same instant, so the tubelet's
temporal-difference term is zero and the feature belongs to that frame alone.

F7 and F8 use 4 tokens, not 8: at the trained spacing of 0.5 s, 8 tokens span
4 s, longer than most DAVIS sequences.  Frames beyond either end of the video
are replaced by the nearest valid frame; `clamped_share` reports how often.
"""

import contextlib
from dataclasses import dataclass

import torch

from evals.video_tracking_frozen.eval import encode, frame_features

TRAINED_FRAME_INTERVAL_S = 0.25  # V-JEPA sampling: 4 fps
CONTRASTS = (
    ("F1", "F0", "image tokenizer against a duplicated tubelet"),
    ("F3", "F2", "one feature per frame against one per two frames"),
    ("F4", "F3", "temporal positions in trained units (block windows)"),
    ("F5", "F3", "a window recomputed per frame against block windows"),
    ("F6", "F5", "temporal positions in trained units (per-frame windows)"),
    ("F8", "F5", "context at the trained spacing against the native spacing"),
    ("F7", "F8", "a real within-tubelet difference at the trained interval"),
)


@dataclass(frozen=True)
class Format:
    code: str
    kind: str  # "frame", "image", "clip", "block", "sliding"
    summary: str
    n_tokens: int = 1
    target: int = 0  # sliding: which token is frame t
    trained_spacing: bool = False  # sliding: tokens at the trained spacing, else consecutive
    real_pairs: bool = False  # sliding: (x_u, x_u+gap) instead of (x_u, x_u)
    rescale_time: bool = False


FORMATS = {
    f.code: f
    for f in (
        Format("F0", "frame", "one frame, duplicated into a tubelet"),
        Format("F1", "image", "one frame through the image tokenizer"),
        Format("F2", "clip", "block windows of consecutive frames, real pairs"),
        Format("F3", "block", "block windows of 8 frames, each fed twice", n_tokens=8),
        Format("F4", "block", "F3 with temporal positions rescaled", n_tokens=8, rescale_time=True),
        Format("F5", "sliding", "8 frames around t, each fed twice", n_tokens=8, target=4),
        Format(
            "F6", "sliding", "F5 with temporal positions rescaled", n_tokens=8, target=4, rescale_time=True
        ),
        Format(
            "F7",
            "sliding",
            "4 tokens at the trained spacing, real pairs",
            n_tokens=4,
            target=1,
            trained_spacing=True,
            real_pairs=True,
        ),
        Format(
            "F8",
            "sliding",
            "4 tokens at the trained spacing, each frame fed twice",
            n_tokens=4,
            target=1,
            trained_spacing=True,
        ),
    )
}


def supported(fmt, tubelet_size, has_image_tokenizer, can_rescale_time, takes_frame_times=False):
    """Whether `fmt` makes sense for an encoder; returns (bool, reason)."""
    if fmt.kind == "image" and not has_image_tokenizer:
        return False, "the encoder has no image tokenizer"
    if fmt.rescale_time and takes_frame_times:
        # F4 and F6 emulate physical time by rescaling the integer index; an
        # encoder that is given the frames' times already has it
        return False, "the encoder is given frame times; there is no index to rescale"
    if fmt.rescale_time and not can_rescale_time:
        return False, "the encoder's temporal positions cannot be rescaled from here"
    if fmt.real_pairs and tubelet_size < 2:
        return False, "the encoder has one token per frame; there is no pair"
    return True, ""


@contextlib.contextmanager
def temporal_position_scale(encoder, scale):
    """Multiply the encoder's temporal rotary positions by `scale` inside the
    block (V-JEPA 3 attention modules read `rope_temporal_scale` per call)."""
    modules = [m for m in encoder.modules() if hasattr(m, "rope_temporal_scale")]
    before = [m.rope_temporal_scale for m in modules]
    for module in modules:
        module.rope_temporal_scale = scale
    try:
        yield len(modules)
    finally:
        for module, value in zip(modules, before):
            module.rope_temporal_scale = value


def can_rescale_time(encoder):
    return any(hasattr(m, "rope_temporal_scale") for m in encoder.modules())


def sliding_indices(n_frames, fmt, tubelet_size, fps):
    """Which frames are fed for every target frame.

    Returns (index [n_frames, n_tokens * tubelet_size] of frame numbers,
    share of entries that had to be clamped into the video).
    """
    gap = max(1, round(TRAINED_FRAME_INTERVAL_S * fps))  # frames between a trained pair
    step = tubelet_size * gap if fmt.trained_spacing else 1  # frames between tokens
    t = torch.arange(n_frames)[:, None]
    token_frames = t + (torch.arange(fmt.n_tokens)[None] - fmt.target) * step  # [N, n_tokens]
    within = torch.arange(tubelet_size) * (gap if fmt.real_pairs else 0)  # [tubelet]
    index = (token_frames[:, :, None] + within[None, None]).reshape(n_frames, -1)
    clamped = index.clamp(0, n_frames - 1)
    return clamped, float((clamped != index).float().mean())


def token_spacing_s(fmt, tubelet_size, fps):
    """Seconds between neighbouring tokens of `fmt`."""
    gap = max(1, round(TRAINED_FRAME_INTERVAL_S * fps))
    if fmt.kind == "clip":
        return tubelet_size / fps
    if fmt.kind == "sliding" and fmt.trained_spacing:
        return tubelet_size * gap / fps
    return 1.0 / fps


@torch.no_grad()
def tracking_features(
    encoder,
    frames,
    fmt,
    patch_size=16,
    tubelet_size=2,
    fps=24,
    frames_per_clip=16,
    batch_size=8,
    sliding_batch_size=2,
    autocast_dtype=None,
    stats=None,
):
    """[N, 3, H, W] -> [N, h, w, D] float32, one feature map per frame, by
    format `fmt`.  `stats`, if given, receives {"clamped_share", "time_scale"}.

    An encoder that takes frame times (V-JEPA 3 G1) is given the true time of
    every fed frame, frame number / fps: a frame fed twice is two samples of
    one instant, and a frame clamped at the end of the video keeps its time.
    """
    n_frames, _, height, width = frames.shape
    h, w = height // patch_size, width // patch_size
    device = frames.device
    info = {"clamped_share": 0.0, "time_scale": 1.0}

    def run(clip, frame_numbers=None):
        times = None if frame_numbers is None else torch.as_tensor(frame_numbers).float() / fps
        return encode(encoder, clip, times, autocast_dtype)

    if fmt.kind in ("frame", "clip"):
        feats = frame_features(
            encoder,
            frames,
            mode=fmt.kind,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            frames_per_clip=frames_per_clip,
            batch_size=batch_size,
            autocast_dtype=autocast_dtype,
            fps=fps,
        )
    elif fmt.kind == "image":
        feats = torch.cat(
            [run(chunk[:, :, None]).reshape(len(chunk), h, w, -1) for chunk in frames.split(batch_size)]
        )
    else:
        scale = 1.0
        if fmt.rescale_time:
            # trained token spacing: `tubelet_size` frames at the trained interval
            scale = token_spacing_s(fmt, tubelet_size, fps) / (tubelet_size * TRAINED_FRAME_INTERVAL_S)
        info["time_scale"] = scale
        with temporal_position_scale(encoder, scale) if fmt.rescale_time else contextlib.nullcontext():
            if fmt.kind == "block":
                out = []
                for start in range(0, n_frames, fmt.n_tokens):
                    window = frames[start : start + fmt.n_tokens]
                    n_real = len(window)
                    if n_real < fmt.n_tokens:  # last window: hold the final frame
                        pad = window[-1:].expand(fmt.n_tokens - n_real, -1, -1, -1)
                        window = torch.cat([window, pad])
                    clip = window.repeat_interleave(tubelet_size, dim=0).permute(1, 0, 2, 3)[None]
                    numbers = (start + torch.arange(fmt.n_tokens).clamp(max=n_real - 1)).repeat_interleave(
                        tubelet_size
                    )
                    out.append(run(clip, numbers).reshape(fmt.n_tokens, h, w, -1)[:n_real])
                feats = torch.cat(out)
            elif fmt.kind == "sliding":
                index, info["clamped_share"] = sliding_indices(n_frames, fmt, tubelet_size, fps)
                out = []
                for rows in index.to(device).split(sliding_batch_size):
                    clip = frames[rows].permute(0, 2, 1, 3, 4)  # [b, 3, L, H, W]
                    tokens = run(clip, rows).reshape(len(rows), fmt.n_tokens, h, w, -1)
                    out.append(tokens[:, fmt.target])
                feats = torch.cat(out)
            else:
                raise ValueError(f"unknown format kind {fmt.kind!r}")
    if stats is not None:
        stats.update(info)
    return feats
