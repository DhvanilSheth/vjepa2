# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A released encoder with one token per frame (LeVJEPA), told the time
between its frames.  Stage D of V3_STRING/TEACHER_FREE_DESIGN.md.

HOW THE TIME ENTERS
-------------------
As in the small encoder of stage A (`toy.FrameEncoder`): to the patch
embeddings of every frame after the first, a vector is added for the seconds
since the frame before it (`toy.Gap`: read on a logarithmic scale, a vector
of its own for a frame shown twice).  The last layer of that embedding starts
at zero, so before any training the encoder computes exactly what the
released one computes, whatever times it is told.  The summary token is told
nothing.

The model's rotary position along time is left as it is, the index of the
frame, unless `rotary` is asked for (arm D14).  LeVJEPA's code (read at
revision 7479a97, 2026-12-18) takes that position from the integer index of
each token inside every attention layer and hands it to the layer's
`_apply_rope(q, k, (time, row, column))`.  With `rotary` each such layer is
given, in the place of the frame's number, the seconds from the frame to the
last one of its clip, over `FRAME_S`, with the last where the model counts it.
Frames that are FRAME_S apart are so given what the released model gives them,
to the last bit.  The weights saved then hold `frame_s`, and code that knows
nothing of it refuses them.

With `in_layers` (arm D15) the released weights are not trained at all.  What
is trained is beside them: at every linear layer of every block a product of
two narrow matrices (`TimeInLayers`), and the embedding above, and both go by
how far the gap before a frame is from FRAME_S.  At FRAME_S they are nothing,
as for one frame alone and for a frame shown twice at one time: there the
encoder IS the released model, to the last bit, however long it was trained.

HOW IT IS DONE
--------------
The model is called as released (`model(pixel_values=clip)`).  A forward hook
on its patch embedding, `model.encoder.patch_embed`, adds the vectors to that
module's output, [B, T x P, D] in (frame, row, column) order, before the
summary token is put in front.  The hook refuses any other shape.  Nothing of
the released model's code is copied or changed.

The call is the one the evaluations use for an encoder that takes times:
`encoder(clip [B, 3, T, H, W], frame_times=[B, T] seconds) -> [B, T x P, D]`
(`evals/video_tracking_frozen/eval.py`, `encode`).
"""

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.rate_views import toy

FRAME_S = 1.0 / 8.0  # seconds that count as one frame in the rotary position: LeVJEPA's step, whole at 24 a second


def _by_seconds(kind):
    """`kind`, the class of an attention layer with rotary positions, whose position along time can be told: `seconds`
    [B, T x P], in frames of FRAME_S, or None for the model's own count."""

    def _apply_rope(self, q, k, pos):
        if self.seconds is not None:
            count, *rest = pos
            if self.seconds.shape != (len(q), *count.shape):
                raise ValueError(f"times for tokens {tuple(self.seconds.shape)}, the layer has {tuple(count.shape)}")
            pos = (self.seconds.to(q.dtype), *rest)
        return kind._apply_rope(self, q, k, pos)

    return type(f"{kind.__name__}BySeconds", (kind,), {"seconds": None, "_apply_rope": _apply_rope})


def from_own_step(seconds):
    """seconds [...] before a frame -> (octaves from FRAME_S, whether that is another step): FRAME_S itself, and a gap
    of nothing, are no other step."""
    octaves = torch.log2(seconds.float().clamp_min(1e-6) / FRAME_S)
    other = (seconds > 0) & (octaves.abs() > 1e-3)  # times are differences of 32-bit numbers
    return torch.where(other, octaves, torch.zeros_like(octaves)), other


class TimeInLayers(nn.Module):
    """What is added to every linear layer of the blocks of a model, whose own weights are trained beside it or not.

    At a layer that turns x into W x, a token of a frame whose gap is g octaves from the model's own step gets
    W x + B (c(g) * A x), with A [r, in], B [out, r] and c(g) = f(g) C, r numbers.  Every one of the functions f is 0
    at g = 0, so nothing is added there whatever A, B and C are, and no gradient comes from there.  B starts at zero:
    before training nothing is added at any gap.  Not for blocks that are run again in the backward pass (activation
    checkpointing): the times are let go of after the forward one, and nothing would be added the second time."""

    RATES = (0.5, 1.0, 2.0)

    def __init__(self, sizes, rank=32):
        super().__init__()
        self.rank, n = int(rank), 2 * len(self.RATES) + 1
        self.down = nn.ParameterList([nn.Parameter(torch.randn(rank, a) / a**0.5) for a, _ in sizes])
        self.up = nn.ParameterList([nn.Parameter(torch.zeros(b, rank)) for _, b in sizes])
        self.by_gap = nn.ParameterList([nn.Parameter(torch.randn(n, rank) / n**0.5) for _ in sizes])

    def functions(self, octaves):
        """[B, T] -> [B, T, 7], all 0 at 0."""
        turns = octaves[..., None] * torch.tensor(self.RATES, device=octaves.device)
        return torch.cat([octaves[..., None] / 2.0, turns.sin(), 1.0 - turns.cos()], dim=-1)

    def forward(self, i, x, functions, n_first):
        """What layer i adds for tokens x [B, n_first + T x P, in]; nothing for the first `n_first`."""
        b, t = functions.shape[:2]
        if x.ndim != 3 or len(x) != b or (x.shape[1] - n_first) % t:
            raise ValueError(f"layer {i} got {tuple(x.shape)}: expected [{b}, {n_first} + {t} x patches, numbers]")
        # the narrow layer first and the cut after it: cut before, a second copy of x is held for the backward pass
        inside = F.linear(x, self.down[i])[:, n_first:].reshape(b, t, -1, self.rank)
        inside = inside * (functions @ self.by_gap[i])[:, :, None].to(inside.dtype)
        return F.pad(F.linear(inside.flatten(1, 2), self.up[i]), (0, 0, n_first, 0))


class TimedPatchTokens(nn.Module):
    """model(pixel_values=clip).last_hidden_state -> the patch tokens, with
    the gap between frames added to the patch embeddings when `timed`.

    forward(clip, frame_times=None, with_summary=False): [B, T x P, D], and
    with `with_summary` also the summary token [B, D].  A timed encoder needs
    the times of a clip of two or more frames; one frame alone has no gap and
    needs none.  An untimed one refuses times.  rotary: the times go into the
    rotary position of every attention layer too.  in_layers: the width of
    `TimeInLayers`, 0 for none.
    """

    def __init__(self, model, dim, patch_size, timed=True, n_summary_tokens=1, rotary=False, in_layers=0):
        super().__init__()
        embed = getattr(getattr(model, "encoder", None), "patch_embed", None)
        if not isinstance(embed, nn.Module):
            raise ValueError("this model has no `encoder.patch_embed` module to tell the time through")
        self.model = model
        self.dim, self.patch_size, self.n_summary_tokens = int(dim), int(patch_size), int(n_summary_tokens)
        self.takes_frame_times = bool(timed)
        self.gap = toy.Gap(self.dim) if timed else None
        self._to_add = None
        embed.register_forward_hook(self._told)
        self.rotary = bool(rotary)
        if self.rotary:
            layers = [one for one in model.encoder.modules() if hasattr(one, "_apply_rope")]
            if not timed or not layers or len(layers) != len(model.encoder.blocks):
                raise ValueError(f"{len(layers)} rotary layers: seconds need a timed encoder with one in every block")
            told = {kind: _by_seconds(kind) for kind in {type(one) for one in layers}}
            for one in layers:
                one.__class__ = told[type(one)]
            self.register_buffer("frame_s", torch.tensor(FRAME_S))
        self.in_layers, self._functions, self._ran = None, None, 0
        if in_layers:
            if not timed or rotary:
                raise ValueError("a part in the layers goes by the time, and is not built beside `rotary`")
            layers = [one for one in model.encoder.blocks.modules() if isinstance(one, nn.Linear)]
            self.in_layers = TimeInLayers([(one.in_features, one.out_features) for one in layers], in_layers)
            for i, one in enumerate(layers):
                one.register_forward_hook(functools.partial(self._in_layer, i))

    def _in_layer(self, i, module, given, output):
        if self._functions is None:
            return None
        self._ran += 1
        return output + self.in_layers(i, given[0], self._functions, self.n_summary_tokens).to(output.dtype)

    def _tell_layers(self, seconds):
        for one in self.model.encoder.modules():
            if hasattr(one, "_apply_rope"):
                one.seconds = seconds

    def _told(self, module, given, output):
        if self._to_add is None:
            return None
        if output.shape != self._to_add.shape:
            raise ValueError(
                f"the patch embedding gave shape {tuple(output.shape)}: expected one token per patch of each frame, "
                f"{tuple(self._to_add.shape)}"
            )
        return output + self._to_add.to(output.dtype)

    def forward(self, clip, frame_times=None, with_summary=False):
        if clip.ndim != 5:
            raise ValueError(f"expected a clip [B, 3, T, H, W], got shape {tuple(clip.shape)}")
        b, _, t, h, w = clip.shape
        if not self.takes_frame_times and frame_times is not None:
            raise ValueError("an untimed encoder is given no times")
        if self.takes_frame_times and t > 1:
            if frame_times is None:
                raise ValueError("a timed encoder cannot be run on two or more frames without their times")
            if frame_times.shape != (b, t):
                raise ValueError(f"times must be [B, T] = {(b, t)}, got {tuple(frame_times.shape)}")
            since = (frame_times[:, 1:] - frame_times[:, :-1]).reshape(-1).to(clip.device, torch.float32)
            told = self.gap(since)
            if self.in_layers is not None:
                octaves, other = from_own_step(since)
                told = (told - self.gap(since.new_full((1,), FRAME_S))) * other[:, None]
                if bool(other.any()):  # else nothing at all is done, and it is the released model
                    octaves = F.pad(octaves.reshape(b, t - 1), (1, 0))  # no gap before the first frame
                    self._functions, self._ran = self.in_layers.functions(octaves), 0
            told = told.reshape(b, t - 1, 1, self.dim)
            per_frame = (h // self.patch_size) * (w // self.patch_size)
            first = told.new_zeros(b, 1, 1, self.dim)
            added = torch.cat([first, told], dim=1).expand(b, t, per_frame, self.dim).reshape(b, -1, self.dim)
            if self.rotary:
                at = (frame_times - frame_times[:, -1:]).to(clip.device, torch.float32) / self.frame_s + (t - 1)
                self._tell_layers(at.repeat_interleave(per_frame, dim=1))  # the last frame where the model counts it
            self._to_add = added
        try:
            hidden = self.model(pixel_values=clip).last_hidden_state
            if self._functions is not None and self._ran != len(self.in_layers.up):
                raise ValueError(f"{self._ran} of the {len(self.in_layers.up)} layers with a part of their own ran")
        finally:
            self._to_add = self._functions = None
            if self.rotary:
                self._tell_layers(None)
        tokens = hidden[:, self.n_summary_tokens :]
        return (tokens, hidden[:, 0]) if with_summary else tokens


def released_weights(encoder):
    """The weights a `TimedPatchTokens` brought with it: all but its own time path."""
    return [p for name, p in encoder.named_parameters() if not name.startswith(("gap.", "in_layers."))]


def time_path(encoder):
    """The weights that are not the released model's."""
    return [p for name, p in encoder.named_parameters() if name.startswith(("gap.", "in_layers."))]


class _PatchEmbed(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.proj = nn.Conv3d(3, dim, (1, patch, patch), (1, patch, patch))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # [B, T x P, D] in (frame, row, column) order


class _Hidden:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


def _turned(x, position):
    """x [B, heads, N, D] turned by angles that go by position [N] or [B, N], pairs of numbers at a time."""
    speeds = 100.0 ** -(torch.arange(x.shape[-1] // 2, device=x.device, dtype=torch.float32) / (x.shape[-1] // 2))
    angle = position.to(torch.float32)[..., None] * speeds
    angle = angle[None, None] if position.ndim == 1 else angle[:, None]
    a, b = x[..., ::2], x[..., 1::2]
    turned = torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)
    return turned.flatten(-2).to(x.dtype)


class _RotaryAttention(nn.Module):
    """Attention with rotary positions along time, rows and columns, behind the calls of LeVJEPA's own layer."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.third = heads, 2 * (dim // heads // 6)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def _apply_rope(self, q, k, pos):
        def all_three(x):
            parts = [x[..., i * self.third : (i + 1) * self.third] for i in range(3)]
            turned = [_turned(part, its) for part, its in zip(parts, pos)]
            return torch.cat([*turned, x[..., 3 * self.third :]], dim=-1)

        return all_three(q), all_three(k)

    def forward(self, x, mask, pos):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        turned = self._apply_rope(q[:, :, 1:], k[:, :, 1:], pos)
        q, k = (torch.cat([old[:, :, :1], new], dim=2) for old, new in zip((q, k), turned))
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class _RotaryBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = _RotaryAttention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask, pos):
        x = x + self.attn(self.norm1(x), mask, pos)
        return x + self.mlp(self.norm2(x))


class _Encoder(nn.Module):
    def __init__(self, dim, patch, depth, heads, rotary=False):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.patch_embed = _PatchEmbed(dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.rotary = rotary
        if not rotary:
            self.order = nn.Parameter(torch.zeros(16, dim))
            nn.init.normal_(self.order, std=0.02)
        self.blocks = nn.ModuleList([(_RotaryBlock if rotary else toy.Block)(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        b, _, t, h, w = x.shape
        grid = h // self.patch
        per_frame = grid * (w // self.patch)
        place = toy.sincos_2d(grid, self.dim).to(x.device) if h == w else 0.0
        x = self.patch_embed(x).reshape(b, t, per_frame, self.dim) + place
        x = x if self.rotary else x + self.order[:t, None]
        x = torch.cat([self.cls_token.expand(b, -1, -1), x.reshape(b, t * per_frame, self.dim)], dim=1)
        frame_of = torch.arange(t, device=x.device).repeat_interleave(per_frame)
        allowed = torch.ones(1 + t * per_frame, 1 + t * per_frame, dtype=torch.bool, device=x.device)
        allowed[1:, 1:] = frame_of[None, :] <= frame_of[:, None]  # a patch sees its own frame and earlier ones
        allowed[1:, 0] = False  # and never the summary token, which sees everything
        mask = torch.zeros_like(allowed, dtype=x.dtype).masked_fill(~allowed, float("-inf"))
        at = torch.arange(per_frame, device=x.device).repeat(t)
        pos = ((frame_of, at // (w // self.patch), at % (w // self.patch)),) if self.rotary else ()
        for block in self.blocks:
            x = block(x, mask, *pos)
        return self.norm(x)


class SmallReleased(nn.Module):
    """A small model laid out as LeVJEPA's is, from random weights: called as
    `model(pixel_values=clip)`, with `encoder.patch_embed` giving [B, T x P,
    D], a summary token in front, patches that see their own frame and
    earlier ones and never the summary token.  It stands in for the released
    model in tests and when the command is checked without one (`--toy`).
    rotary: with rotary positions in its attention, as the released one."""

    def __init__(self, dim=64, patch=8, depth=2, heads=4, rotary=False):
        super().__init__()
        self.encoder = _Encoder(dim, patch, depth, heads, rotary)

    def forward(self, pixel_values):
        return _Hidden(self.encoder(pixel_values))
