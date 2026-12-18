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
frame.  LeVJEPA's code (read at revision 7479a97, 2026-12-18) takes that
position from the integer index of each token inside every attention layer;
giving it seconds would mean replacing that function in each of them.  The
design named both ways in; this is the one stage A tried.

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

import torch
import torch.nn as nn

from app.rate_views import toy


class TimedPatchTokens(nn.Module):
    """model(pixel_values=clip).last_hidden_state -> the patch tokens, with
    the gap between frames added to the patch embeddings when `timed`.

    forward(clip, frame_times=None, with_summary=False): [B, T x P, D], and
    with `with_summary` also the summary token [B, D].  A timed encoder needs
    the times of a clip of two or more frames; one frame alone has no gap and
    needs none.  An untimed one refuses times.
    """

    def __init__(self, model, dim, patch_size, timed=True, n_summary_tokens=1):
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
            told = self.gap(since).reshape(b, t - 1, 1, self.dim)
            per_frame = (h // self.patch_size) * (w // self.patch_size)
            first = told.new_zeros(b, 1, 1, self.dim)
            self._to_add = torch.cat([first, told], dim=1).expand(b, t, per_frame, self.dim).reshape(b, -1, self.dim)
        try:
            hidden = self.model(pixel_values=clip).last_hidden_state
        finally:
            self._to_add = None
        tokens = hidden[:, self.n_summary_tokens :]
        return (tokens, hidden[:, 0]) if with_summary else tokens


def released_weights(encoder):
    """The weights a `TimedPatchTokens` brought with it: all but its own time path."""
    return [p for name, p in encoder.named_parameters() if not name.startswith("gap.")]


class _PatchEmbed(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.proj = nn.Conv3d(3, dim, (1, patch, patch), (1, patch, patch))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # [B, T x P, D] in (frame, row, column) order


class _Hidden:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state


class _Encoder(nn.Module):
    def __init__(self, dim, patch, depth, heads):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.patch_embed = _PatchEmbed(dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.order = nn.Parameter(torch.zeros(16, dim))
        nn.init.normal_(self.order, std=0.02)
        self.blocks = nn.ModuleList([toy.Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        b, _, t, h, w = x.shape
        grid = h // self.patch
        per_frame = grid * (w // self.patch)
        place = toy.sincos_2d(grid, self.dim).to(x.device) if h == w else 0.0
        x = self.patch_embed(x).reshape(b, t, per_frame, self.dim) + place + self.order[:t, None]
        x = torch.cat([self.cls_token.expand(b, -1, -1), x.reshape(b, t * per_frame, self.dim)], dim=1)
        frame_of = torch.arange(t, device=x.device).repeat_interleave(per_frame)
        allowed = torch.ones(1 + t * per_frame, 1 + t * per_frame, dtype=torch.bool, device=x.device)
        allowed[1:, 1:] = frame_of[None, :] <= frame_of[:, None]  # a patch sees its own frame and earlier ones
        allowed[1:, 0] = False  # and never the summary token, which sees everything
        mask = torch.zeros_like(allowed, dtype=x.dtype).masked_fill(~allowed, float("-inf"))
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class SmallReleased(nn.Module):
    """A small model laid out as LeVJEPA's is, from random weights: called as
    `model(pixel_values=clip)`, with `encoder.patch_embed` giving [B, T x P,
    D], a summary token in front, patches that see their own frame and
    earlier ones and never the summary token.  It stands in for the released
    model in tests and when the command is checked without one (`--toy`)."""

    def __init__(self, dim=64, patch=8, depth=2, heads=4):
        super().__init__()
        self.encoder = _Encoder(dim, patch, depth, heads)

    def forward(self, pixel_values):
        return _Hidden(self.encoder(pixel_values))
