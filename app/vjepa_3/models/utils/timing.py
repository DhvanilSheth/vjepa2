# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Time as an input of the model (V-JEPA 3, experiment G1).

THE PROBLEM
-----------
V-JEPA 2.1 receives an ordered list of frames and integer positions.  The
interval between frames is discarded before the first layer, so all the model
can observe of a motion is the displacement d = v * D (velocity times
interval), never v.  Measured on the released ViT-B (PROGRESS.md 3.2): d is
linearly decodable from one token over 0.25 to 32 px per frame, and the
sampling interval is not recoverable from content.

WHAT THIS MODULE SUPPLIES
-------------------------
A clip arrives with the time of every frame, in seconds.  A tubelet token
covers `tubelet_size` frames, so it has two numbers:

  mid       the mean of its frames' times: WHEN the token is;
  interval  last frame's time minus first frame's: HOW LONG it spans.  Zero
            when the frames of a tubelet are the same instant (an image, or a
            frame fed twice);
  spacing   the time to the neighbouring token: HOW FAR APART tokens are.

`time_positions` turns `mid` into the rotary temporal position, in units of
`time_unit_s`, replacing the integer token index.  Rotary attention depends on
differences of positions only, so positions are taken relative to the clip's
first token.

`IntervalEmbedding` turns `interval` and `spacing` into a vector added to the
token.  Its last layer starts at zero, so a model that gains it computes
exactly what it did before, whatever the timing, until training moves it.

Why `spacing` is embedded although the rotary positions already carry it: the
rotary frequencies were laid out for positions one unit apart.  At a token
spacing of 1/24 s positions differ by 0.08 units, and only two of the ten
temporal frequency pairs move noticeably (measured: 0.12, 0.06, then 0.009).
Relating the motion inside a token to the motion between tokens needs the
RATIO of the two intervals, so both are supplied where the model can read them.

WHAT THIS DOES NOT DO
---------------------
Predicting hidden tokens inside one clip is unchanged if every time is
multiplied by a constant: with evenly spaced tokens, interpolation and linear
extrapolation need index ratios, never seconds.  Supplying time gives the
model ACCESS to it; nothing here forces a code in absolute units (velocity).
See PROGRESS.md 4.1 and 5 for the objective that would.

WHY BOTH, AND WHY ONLY WITH VARIED SAMPLING
-------------------------------------------
With one fixed interval, time in seconds is an affine function of the token
index and rotary encoding absorbs an affine map into its frequencies: nothing
changes.  With varied intervals and no time supplied, the same scene yields
different displacements with nothing in the input to explain them.  The two
are needed together (data.interval_sampling in the configs).
"""

import math

import torch
import torch.nn as nn


def token_timing(frame_times, tubelet_size):
    """frame_times [B, T] seconds -> (mid [B, T / tubelet], interval [B, T / tubelet])."""
    batch, n_frames = frame_times.shape
    if n_frames % tubelet_size:
        raise ValueError(f"{n_frames} frame times do not fill tubelets of {tubelet_size}")
    grouped = frame_times.reshape(batch, n_frames // tubelet_size, tubelet_size).float()
    return grouped.mean(dim=2), grouped[:, :, -1] - grouped[:, :, 0]


def token_spacing(mid):
    """Time from each token to its neighbour, [B, T']: to the previous token,
    and for the first token to the next one.  Zero for a clip of one token,
    which has no neighbour."""
    if mid.shape[1] < 2:
        return torch.zeros_like(mid)
    steps = mid[:, 1:] - mid[:, :-1]
    return torch.cat([steps[:, :1], steps], dim=1)


def time_positions(mid, time_unit_s):
    """Rotary temporal positions [B, T']: token times relative to the clip's
    first token, in units of `time_unit_s`.  Evenly spaced tokens
    `time_unit_s` apart give 0, 1, 2, ..., the integer positions of 2.1."""
    return (mid - mid[:, :1]) / time_unit_s


def gather_positions(positions, frame_ids, num_heads):
    """Look up each token's temporal position.

    positions [B, T'];  frame_ids: the time-step index of every token, either
    [N] (no mask: the same for the whole batch) or [B, heads, N].
    Returns [B, heads, N].
    """
    frame_ids = frame_ids.long()
    if frame_ids.ndim == 1:
        return positions[:, frame_ids][:, None, :].expand(-1, num_heads, -1)
    if frame_ids.shape[0] != positions.shape[0]:
        raise ValueError(
            f"{positions.shape[0]} clips have time positions but the tokens come from "
            f"{frame_ids.shape[0]}"
        )
    return positions[:, None, :].expand(-1, num_heads, -1).gather(2, frame_ids)


def repeat_to_batch(per_clip, batch_size):
    """Tile a per-clip tensor [B, ...] to a batch that holds every clip
    `batch_size / B` times, clip-major within each repeat (the layout
    apply_masks and the predictor produce for several masks)."""
    clips = per_clip.shape[0]
    if batch_size % clips:
        raise ValueError(f"a batch of {batch_size} is not a whole number of {clips} clips")
    return per_clip.repeat(batch_size // clips, *([1] * (per_clip.ndim - 1)))


class IntervalEmbedding(nn.Module):
    """(interval, spacing) [B, T'] seconds -> [B, T', dim].

    Each of the two is turned into the same features of its ratio r to a
    reference (interval / reference_interval_s, spacing / time_unit_s): r
    itself, an indicator of r == 0 (a static tubelet, or a token without a
    neighbour, is a different kind of input, not a small number), and sines
    and cosines of r at octave-spaced frequencies.  Then Linear, SiLU, Linear.
    The last Linear starts at zero.
    """

    def __init__(self, dim, reference_interval_s, time_unit_s, n_frequencies=6, hidden=128):
        super().__init__()
        self.reference_interval_s = float(reference_interval_s)
        self.time_unit_s = float(time_unit_s)
        self.register_buffer(
            "frequencies", math.pi * 2.0 ** torch.arange(-2, n_frequencies - 2), persistent=False
        )
        self.fc1 = nn.Linear(2 * (2 + 2 * n_frequencies), hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.reset_output()

    def reset_output(self):
        """Zero the last layer.  Called again by the owner after its own
        weight initialisation, which would otherwise overwrite it."""
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def _features(self, ratio):
        angles = ratio[..., None] * self.frequencies
        return torch.cat(
            [ratio[..., None], (ratio == 0)[..., None].float(), angles.sin(), angles.cos()], dim=-1
        )

    def forward(self, interval, spacing):
        features = torch.cat(
            [
                self._features(interval.float() / self.reference_interval_s),
                self._features(spacing.float() / self.time_unit_s),
            ],
            dim=-1,
        )
        return self.fc2(torch.nn.functional.silu(self.fc1(features.to(self.fc1.weight.dtype))))
