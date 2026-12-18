# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small encoders and a predictor for stage A of
V3_STRING/TEACHER_FREE_DESIGN.md.  Trained from random weights on rendered
motion (world.py); nothing here loads a released model.

Two encoders, one for each kind the project tests, with the call every
encoder of the project has, `encoder(clip [B, 3, T, H, W], times) ->
[B, steps x P, D]` in (time, row, column) order:

  FrameEncoder  a token per patch of every FRAME; a frame attends to itself
                and to earlier frames only.  LeVJEPA's kind.  `tubelet_size`
                1.  The token of a moment is the later frame's.
  PairEncoder   a token per patch of every PAIR of frames.  The kind of
                V-JEPA 2.1, our runs and CleanJepa.  `tubelet_size` 2.

Time reaches a timed encoder as an added embedding of the gap, in seconds,
between a frame and the one before it (FrameEncoder) or between the two
frames of a pair (PairEncoder).  Its last layer starts at zero, so a timed
encoder at its first step computes what the untimed one computes.

The predictor is told a horizon and has no argument for the gap between the
frames the encoder saw: section 3, term 2 of the design rests on that.

`DifferenceEncoder` embeds one frame less another and sees nothing else.  It
is the target side of the difference term (arms A8 and A9; after DISReg of
MotionJEPA, arXiv 2609.23881): what it holds is what changed.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_2d(grid, dim):
    """[grid * grid, dim] fixed position code, row-major."""
    if dim % 4:
        raise ValueError(f"the width must be a multiple of 4, got {dim}")
    rates = torch.exp(-math.log(10000.0) * torch.arange(dim // 4) / (dim // 4))
    ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    parts = [f(axis.reshape(-1, 1) * rates) for axis in (ys, xs) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, dim=1)


class Gap(nn.Module):
    """Embedding of a length of time in seconds, [B] -> [B, dim].

    Read on a logarithmic scale.  A length of exactly 0 (the same frame
    twice: no time has passed) has a vector of its own.  With `start_at_zero`
    the output is zero until trained.
    """

    RATES = (0.5, 1.0, 2.0, 4.0)

    def __init__(self, dim, start_at_zero=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * len(self.RATES) + 1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.none = nn.Parameter(torch.zeros(dim))
        if start_at_zero:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            nn.init.normal_(self.none, std=0.02)

    def forward(self, seconds):
        if (seconds < 0).any():
            raise ValueError("a length of time cannot be negative")
        some = seconds > 0
        scale = torch.log2(seconds.clamp_min(1e-6))
        rates = torch.tensor(self.RATES, device=seconds.device, dtype=scale.dtype)
        angles = scale[:, None] * rates
        features = torch.cat([angles.sin(), angles.cos(), scale[:, None] / 4.0], dim=1)
        return torch.where(some[:, None], self.net(features), self.none.expand(len(seconds), -1))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, allowed=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.proj(attended.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


def _check_times(encoder, clip, times):
    if encoder.takes_frame_times and times is None:
        raise ValueError("a timed encoder cannot be run without the times of its frames")
    if not encoder.takes_frame_times and times is not None:
        raise ValueError("an untimed encoder is given no times")
    if times is not None and times.shape != (clip.shape[0], clip.shape[2]):
        raise ValueError(f"times must be [B, T] = {(clip.shape[0], clip.shape[2])}, got {tuple(times.shape)}")


class FrameEncoder(nn.Module):
    """A token per patch of every frame, causal over frames (see the module's text)."""

    tubelet_size = 1

    def __init__(self, frame=64, patch=8, dim=128, depth=4, heads=4, timed=True, max_frames=8):
        super().__init__()
        self.patch_size, self.embed_dim, self.takes_frame_times = patch, dim, bool(timed)
        self.grid = frame // patch
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.register_buffer("place", sincos_2d(self.grid, dim), persistent=False)
        self.order = nn.Parameter(torch.zeros(max_frames, dim))
        nn.init.normal_(self.order, std=0.02)
        self.gap = Gap(dim) if timed else None
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        # attention starts near: a token looks first at patches close to its own, in its frame and in earlier
        # ones.  `near` scales that preference and is trained, so it can be undone.
        ys, xs = torch.meshgrid(torch.arange(self.grid), torch.arange(self.grid), indexing="ij")
        at = torch.stack([ys.reshape(-1), xs.reshape(-1)], dim=1).float()
        self.register_buffer("apart", torch.cdist(at, at).square(), persistent=False)
        self.near = nn.Parameter(torch.full((depth,), 3.0))

    def forward(self, clip, times=None):
        _check_times(self, clip, times)
        b, _, t, _, _ = clip.shape
        p = self.grid * self.grid
        x = self.embed(clip.transpose(1, 2).flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, t, p, -1)
        x = x + self.place + self.order[:t, None]
        if self.gap is not None and t > 1:
            since = (times[:, 1:] - times[:, :-1]).reshape(-1)
            told = self.gap(since).reshape(b, t - 1, 1, -1)
            x = torch.cat([x[:, :1], x[:, 1:] + told], dim=1)
        x = x.reshape(b, t * p, -1)
        frame_of = torch.arange(t, device=x.device).repeat_interleave(p)
        allowed = frame_of[None, :] <= frame_of[:, None]  # a token sees its own frame and earlier ones
        apart = self.apart.repeat(t, t)
        for block, near in zip(self.blocks, self.near):
            x = block(x, (-near * apart).masked_fill(~allowed, float("-inf")))
        return self.norm(x)


class PairEncoder(nn.Module):
    """A token per patch of every pair of frames (see the module's text)."""

    tubelet_size = 2

    def __init__(self, frame=64, patch=8, dim=128, depth=4, heads=4, timed=True, max_frames=8):
        super().__init__()
        self.patch_size, self.embed_dim, self.takes_frame_times = patch, dim, bool(timed)
        self.grid = frame // patch
        self.embed = nn.Conv3d(3, dim, (2, patch, patch), (2, patch, patch))
        self.register_buffer("place", sincos_2d(self.grid, dim), persistent=False)
        self.order = nn.Parameter(torch.zeros(max_frames // 2, dim))
        nn.init.normal_(self.order, std=0.02)
        self.gap = Gap(dim) if timed else None
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, clip, times=None):
        _check_times(self, clip, times)
        b, _, t, _, _ = clip.shape
        if t % 2:
            raise ValueError(f"tokens are of 2 frames: the clip must have an even number of frames, got {t}")
        steps, p = t // 2, self.grid * self.grid
        x = self.embed(clip).flatten(3).permute(0, 2, 3, 1)  # [b, steps, p, dim]
        x = x + self.place + self.order[:steps, None]
        if self.gap is not None:
            inside = (times[:, 1::2] - times[:, 0::2]).reshape(-1)
            x = x + self.gap(inside).reshape(b, steps, 1, -1)
        x = x.reshape(b, steps * p, -1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


ENCODERS = {"frame": FrameEncoder, "pair": PairEncoder}


def moment_tokens(features, tokens_per_step):
    """The tokens of the moment a short clip shows: those of its last time
    step, [B, P, D].  For a token per frame that is the later frame's (as
    `pointtrack.later_frame_tokens` reads a pair); for tokens of two frames
    it is the pair's."""
    if features.ndim != 3 or features.shape[1] % tokens_per_step:
        raise ValueError(f"expected [B, steps x {tokens_per_step}, D], got {tuple(features.shape)}")
    return features[:, -tokens_per_step:]


class Predictor(nn.Module):
    """Tokens of one moment [B, P, width_in] and a horizon [B] -> the tokens of
    the single frame that horizon later, [B, P, width_out].

    The horizon is whatever number the caller gives: seconds in the design,
    a count of steps of the input's own gap in the baseline arm.  There is
    no argument for the gap between the frames the encoder was shown.

    `width_out` is `width_in` unless given.  With `told=False` the predictor
    is told nothing: it has no time path, and a horizon handed to it is
    refused.
    """

    def __init__(self, width_in, grid, dim=128, depth=2, heads=4, width_out=None, told=True):
        super().__init__()
        self.enter, self.leave = nn.Linear(width_in, dim), nn.Linear(dim, width_out or width_in)
        self.register_buffer("place", sincos_2d(grid, dim), persistent=False)
        self.horizon = Gap(dim, start_at_zero=False) if told else None
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, horizon=None):
        if (self.horizon is None) != (horizon is None):
            raise ValueError("a predictor that is told a horizon needs one, and one that is not is given none")
        x = self.enter(tokens) + self.place
        if horizon is not None:
            x = x + self.horizon(horizon)[:, None]
        for block in self.blocks:
            x = block(x)
        return self.leave(self.norm(x))


class DifferenceEncoder(nn.Module):
    """Two frames [B, 3, H, W] -> tokens [B, P, width] of `second - first`, a
    token per patch in row-major order.

    The subtraction is the first thing done and the two frames are used
    nowhere else, so what is common to both (a still ground, the colour a
    texture has all over) cannot reach the output.  No time is given.
    """

    def __init__(self, frame=64, patch=8, dim=128, depth=2, heads=4, width=32):
        super().__init__()
        self.grid = frame // patch
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.register_buffer("place", sincos_2d(self.grid, dim), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.leave = nn.Linear(dim, width)

    def forward(self, first, second):
        if first.shape != second.shape or first.ndim != 4:
            raise ValueError(f"expected two [B, 3, H, W] frames, got {tuple(first.shape)}, {tuple(second.shape)}")
        x = self.embed(second - first).flatten(2).transpose(1, 2) + self.place
        for block in self.blocks:
            x = block(x)
        return self.leave(self.norm(x))
