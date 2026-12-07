# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Which frames of a video make a training clip, and when each one was
(V-JEPA 3, experiment G1; the model side is models/utils/timing.py).

A clip of `fpc` frames is `fpc / tubelet` tokens.  Two intervals describe it:

  pair stride    frames between the frames of ONE token (0: the same frame
                 fed `tubelet` times, a static token);
  token stride   frames between the first frames of neighbouring tokens.

V-JEPA 2.1 ties them (token stride = tubelet x pair stride) and fixes both.
G0 showed why they have to be separated: a per-frame readout needs static
tokens with real time between them, an input the tied scheme never produces
(PROGRESS.md 8.7).

`data.interval_sampling`:

  none       V-JEPA 2.1's loader, untouched; no frame times.
  reference  V-JEPA 2.1's choice of frames, with their times.
  varied     per clip, one of
               reference    with probability `interval_p_reference`: keeps
                            the released model's own input in the mix;
               static pair  with probability `interval_p_static_pair`: pair
                            stride 0, token stride log-uniform;
               free         otherwise: pair stride log-uniform up to
                            `interval_max_pair_s`, token stride log-uniform
                            from there up to `interval_max_spacing_s`.

Times are frame index / frame rate, in seconds, relative to the clip's first
frame.  That is exact for constant-frame-rate files (SA-V is 24 fps
throughout); a variable-frame-rate file would need its per-frame timestamps.

No decoder is imported here, so all of this is testable without one.
"""

import math

import numpy as np

SAMPLING_MODES = ("none", "reference", "varied")
KINDS = ("reference", "static", "free")


def resolve_interval_settings(cfgs_data):
    """Read and check the `data.interval_*` keys.  Returns None for "none"."""
    mode = cfgs_data.get("interval_sampling", "none") or "none"
    if mode not in SAMPLING_MODES:
        raise ValueError(f"data.interval_sampling must be one of {SAMPLING_MODES}, got {mode!r}")
    if mode == "none":
        return None
    settings = {
        "mode": mode,
        "p_reference": float(cfgs_data.get("interval_p_reference", 0.25)),
        "p_static_pair": float(cfgs_data.get("interval_p_static_pair", 0.25)),
        "max_pair_s": float(cfgs_data.get("interval_max_pair_s", 0.25)),
        "max_spacing_s": float(cfgs_data.get("interval_max_spacing_s", 0.5)),
        "reference_fps": cfgs_data.get("fps"),
    }
    if settings["reference_fps"] is None:
        raise ValueError("interval sampling needs data.fps, the frame rate of the reference clips")
    if min(settings["p_reference"], settings["p_static_pair"]) < 0 or (
        settings["p_reference"] + settings["p_static_pair"] > 1
    ):
        raise ValueError("interval_p_reference and interval_p_static_pair must be >= 0 and sum to <= 1")
    if settings["max_pair_s"] <= 0 or settings["max_spacing_s"] < settings["max_pair_s"]:
        raise ValueError("need 0 < interval_max_pair_s <= interval_max_spacing_s")
    return settings


def reference_indices(n_video, fpc, frame_step, end=None, rng=None):
    """V-JEPA 2.1's frame choice for one clip (src/datasets/video_dataset.py,
    num_clips = 1, no clip overlap), reproduced so that its frame times can be
    reported.  `end` fixes the window's end frame; otherwise it is drawn.

    Note what 2.1 does: `fpc` points spread evenly over `fpc * frame_step`
    frames and truncated to integers, so neighbouring frames are
    `frame_step * fpc / (fpc - 1)` frames apart on average (6.4 at stride 6),
    not `frame_step`, and unevenly so.
    """
    clip_len = int(fpc * frame_step)
    if n_video > clip_len:
        if end is None:
            end = int(rng.integers(clip_len, n_video))
        start = end - clip_len
        indices = np.linspace(start, end, num=fpc)
        return np.clip(indices, start, end - 1).astype(np.int64)
    # a video shorter than the window: every frame_step-th frame, then the
    # last frame held
    indices = np.linspace(0, n_video, num=n_video // frame_step)
    indices = np.concatenate((indices, np.ones(fpc - n_video // frame_step) * n_video))
    return np.clip(indices, 0, n_video - 1).astype(np.int64)


def log_uniform_int(low, high, rng):
    """An integer in [low, high], uniform in its logarithm."""
    if high <= low:
        return int(low)
    return int(min(high, math.floor(math.exp(rng.uniform(math.log(low), math.log(high + 1))))))


def strided_indices(start, n_tokens, tubelet_size, pair_stride, token_stride):
    """Frame numbers of a clip: token k starts at `start + k * token_stride`
    and holds `tubelet_size` frames `pair_stride` apart."""
    tokens = start + token_stride * np.arange(n_tokens)[:, None]
    return (tokens + pair_stride * np.arange(tubelet_size)[None, :]).reshape(-1).astype(np.int64)


def sample_clip(n_video, fps, fpc, tubelet_size, settings, rng):
    """Draw one clip.  Returns (frame numbers [fpc], times in seconds [fpc]
    relative to the first frame, kind)."""
    n_tokens = fpc // tubelet_size
    reference_step = max(1, math.ceil(fps) // int(settings["reference_fps"]))

    def reference():
        indices = reference_indices(n_video, fpc, reference_step, rng=rng)
        return indices, "reference"

    if settings["mode"] == "reference":
        indices, kind = reference()
    else:
        draw = rng.random()
        max_pair = max(1, round(settings["max_pair_s"] * fps))
        max_token = max(max_pair, round(settings["max_spacing_s"] * fps))
        if draw < settings["p_reference"]:
            pair = None
        elif draw < settings["p_reference"] + settings["p_static_pair"]:
            pair = 0
        else:
            pair = log_uniform_int(1, max_pair, rng)
        if pair is not None:
            within = (tubelet_size - 1) * pair  # frames one token spans beyond its first
            # the longest token stride this video allows
            fits = (n_video - 1 - within) // max(1, n_tokens - 1)
            lowest = max(1, within)
            if fits < lowest:
                pair = None  # too short for this draw: fall back to 2.1's choice, which pads
        if pair is None:
            indices, kind = reference()
        else:
            token = log_uniform_int(lowest, min(max_token, fits), rng)
            span = (n_tokens - 1) * token + within
            start = int(rng.integers(0, n_video - span))
            indices = strided_indices(start, n_tokens, tubelet_size, pair, token)
            kind = "static" if pair == 0 else "free"
    times = ((indices - indices[0]) / float(fps)).astype(np.float32)
    return indices, times, kind


def read_clip(reader, fpc, tubelet_size, settings, rng):
    """Decode one clip from an opened video (`len(reader)`,
    `reader.get_avg_fps()`, `reader.get_batch(indices).asnumpy()`).

    Returns (frames uint8 [fpc, H, W, 3], times float32 [fpc], kind).
    Repeated frame numbers are decoded once.
    """
    indices, times, kind = sample_clip(
        len(reader), float(reader.get_avg_fps()), fpc, tubelet_size, settings, rng
    )
    unique, inverse = np.unique(indices, return_inverse=True)
    frames = reader.get_batch(unique.tolist()).asnumpy()[inverse]
    return frames, times, kind


def timing_item(times, kind):
    """What a sample carries in place of V-JEPA 2.1's frame numbers: the
    frames' times, and a flag, 1 if the clip is 2.1's own choice of frames
    (the clips an anchor loss applies to), else 0.

    The flag is repeated once per frame: V-JEPA 2.1's mask collator, which is
    frozen, reads a clip's length off the LAST entry of this item."""
    times = np.asarray(times, dtype=np.float32)
    return [times, np.full(len(times), int(kind == "reference"), dtype=np.int64)]


def timing_summary(frame_times, tubelet_size):
    """For a batch of frame times [B, T] (a tensor): the mean interval inside
    a token, the mean spacing between neighbouring tokens, both in seconds,
    and the share of clips whose tokens are static."""
    grouped = frame_times.reshape(frame_times.shape[0], -1, tubelet_size).float()
    pair = grouped[:, :, -1] - grouped[:, :, 0]
    spacing = grouped[:, 1:, 0] - grouped[:, :-1, 0]
    static = (pair.abs().amax(dim=1) == 0).float().mean()
    return float(pair.mean()), float(spacing.mean()), float(static)
