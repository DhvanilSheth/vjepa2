# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Targets at a fixed interval in seconds (V-JEPA 3, experiment G1b;
V3_STRING/CANONICAL_TARGETS_DESIGN.md).

G1 gives the model the time of every frame.  The loss of a JEPA is
nevertheless unchanged when every time is multiplied by a constant: hidden
tokens are predicted from visible tokens of the same clip, which needs ratios
of intervals and never seconds.  Here the target of a token is no longer the
feature of the student's own frames.  It is a frozen encoder's feature of the
token's **canonical pair**

    ( x(t_k),  x(t_k + canonical interval) ),

whatever intervals the student's clip was drawn with.  A pair that shows a
displacement d over an interval D has a canonical displacement
d x canonical interval / D, so the target can only be met by using D in
seconds.

The frozen encoder is the encoder the run started from (the released model),
fed each pair alone, as a clip of two frames: one time-step, no temporal
context.  That the released ViT-B's feature of a lone pair carries the pair's
displacement from 0.5 to 32 px was measured first (design doc, gate 0).

Two losses use these features (train.py):

  predictor term  V-JEPA 2.1's loss with these targets in place of the EMA
                  teacher's.
  encoder term    a linear map of the encoder's own output at every visible
                  token, held to the target of that token.  The predictor is
                  given the intervals and could do the conversion by itself;
                  this term has no access to them, so the conversion has to
                  be in the encoder's feature.  `loss.canonical_encoder_weight`.

Instant tokens (`loss.canonical_instant`).  A token whose own two frames are
the same frame (interval 0: a frame fed twice) shows one instant.  It is the
input per-frame evaluation feeds (the tracking formats F0, F3, F5).  Given the
canonical pair as its target, as in the first run (w11), it is trained toward
a feature that describes a quarter of a second, and tracking falls (68.9 to
62.5 with one frame, to 50.0 with neighbouring frames; V3_STRING/PROGRESS.md
5.1).  With
`canonical_instant` such a token's target is the frozen encoder's feature of
its one frame fed twice, the feature that scores 68.9.  Tokens with a real
interval keep the canonical pair.  Interval 0 then means "this instant" and a
real interval "this motion, in fixed units".

Which side the pair lies on (`data.canonical_anchor`).  The pair above begins
at the token's first frame.  For a token whose own two frames are closer than
the canonical interval its second frame comes after everything the token
shows, so the student is also taught to say what comes.  With "last" the pair is

    ( x(t_k' - canonical interval),  x(t_k') ),   t_k' the token's last frame,

and that target holds nothing from after it (arm w17).  The anchor on
reference clips (anchor.py) is another matter: there the frozen copy is given
all the tokens the student is given, later ones too, as for every arm.

Off by default (`loss.canonical_targets: false`): nothing here is built.
"""

import torch
import torch.nn as nn

from app.vjepa_3.models.utils.timing import token_timing
from src.masks.utils import apply_masks

CANONICAL_HEAD_TAG = "canonical_head."


def instant_tokens(frame_times, tubelet_size):
    """Which tokens show one instant: bool [B, T / tubelet], true where the
    token's last frame has the time of its first (a frame fed twice).
    frame_times: [B, T] seconds, as the loader sends them."""
    return token_timing(frame_times, tubelet_size)[1] == 0


def canonical_pairs(clip, extra, tubelet_size, instant=None, anchor="first"):
    """Every token's canonical pair as a clip of two frames.

    clip: [B, C, T, H, W], the student's frames.  extra: [B, C, T / tubelet,
    H, W], the canonical frame of every token.  instant: bool [B, T /
    tubelet] from `instant_tokens`; a token marked there gets its first frame
    twice in place of the canonical pair.  anchor: "first", the pair is (the
    token's first frame, canonical frame); "last", (canonical frame, the
    token's last frame), which shows nothing after what the token shows.
    Returns [B * T / tubelet, C, 2, H, W]: clip b's tokens in order, then clip
    b + 1's.
    """
    if anchor not in ("first", "last"):
        raise ValueError(f"anchor must be 'first' or 'last', got {anchor!r}")
    # the frame of every token that its pair shares
    first = clip[:, :, ::tubelet_size] if anchor == "first" else clip[:, :, tubelet_size - 1 :: tubelet_size]
    if first.shape != extra.shape:
        raise ValueError(
            f"expected one canonical frame per token: clip {tuple(clip.shape)}, "
            f"canonical frames {tuple(extra.shape)}, tubelet {tubelet_size}"
        )
    if instant is not None:
        if instant.shape != (first.shape[0], first.shape[2]):
            raise ValueError(
                f"expected one instant flag per token: clip {tuple(clip.shape)}, "
                f"flags {tuple(instant.shape)}, tubelet {tubelet_size}"
            )
        extra = torch.where(instant[:, None, :, None, None], first, extra)
    pairs = [first, extra] if anchor == "first" else [extra, first]
    pairs = torch.stack(pairs, dim=3)  # [B, C, n, 2, H, W]
    b, c, n, _, h, w = pairs.shape
    return pairs.permute(0, 2, 1, 3, 4, 5).reshape(b * n, c, 2, h, w)


def canonical_features(encoder, clips, extras, tubelet_size, interval_s=None, instant=None, anchor="first"):
    """The frozen encoder's features of every token's canonical pair, in the
    student's token order.

    encoder: called as train.py calls its encoders, on a list of clip groups.
    clips, extras: [clip group] tensors as in `canonical_pairs`.
    interval_s: the canonical interval; given when the encoder takes frame
        times.  A pair is one time-step, so its rotary time position is the
        same for all its tokens and has no effect, and the interval embedding
        of a frozen copy still has its zero output layer: such an encoder
        computes what the released model computes.
    instant: [clip group] bool tensors as in `canonical_pairs`, or None.  An
        instant token's pair is one frame twice, with interval 0.
    anchor: as in `canonical_pairs`.

    Returns [clip group] tensors [B, T / tubelet * h * w, D'], D' whatever the
    encoder returns in training mode (all four output levels).  No gradient.
    """
    if instant is None:
        instant = [None] * len(clips)
    pairs = [canonical_pairs(c, e, tubelet_size, i, anchor) for c, e, i in zip(clips, extras, instant)]
    times = None
    if interval_s is not None:
        times = []
        for p, i in zip(pairs, instant):
            second = torch.full((len(p),), float(interval_s), device=p.device)
            if i is not None:
                second = second.masked_fill(i.reshape(-1), 0.0)
            times.append(torch.stack([torch.zeros_like(second), second], dim=1))
    with torch.no_grad():
        outputs = encoder(pairs, gram_mode=False, training_mode=True, frame_times=times)
    return [
        out.reshape(len(clip), -1, out.shape[-1])  # [B * n, h * w, D'] -> [B, n * h * w, D']
        for out, clip in zip(outputs, clips)
    ]


class CanonicalHead(nn.Linear):
    """The encoder term's linear map, starting as the identity."""

    def __init__(self, dim):
        super().__init__(dim, dim)
        self.reset_identity()

    def reset_identity(self):
        with torch.no_grad():
            self.weight.copy_(torch.eye(self.out_features))
            self.bias.zero_()


N_KINDS = 4


def clip_kinds(frame_times, native, tubelet_size):
    """0 reference, 1 static pair, 2 free, 3 reversed (a free clip shown
    backward: the interval inside its tokens is negative), per clip, from
    what the loader sends: frame times [B, T] and the native flag [B]."""
    first = frame_times.reshape(len(frame_times), -1, tubelet_size)[:, 0]
    interval = first[:, -1] - first[:, 0]
    kinds = torch.full((len(frame_times),), 2, dtype=torch.long, device=frame_times.device)
    kinds[interval < 0] = 3
    kinds[interval == 0] = 1
    kinds[native] = 0
    return kinds


def canonical_encoder_loss(mapped, targets, masks, embed_dim, kinds=None):
    """The encoder term.

    mapped: [clip group][mask] tensors [B, K, D], the head's output at the
        visible tokens.
    targets: [clip group] tensors [B, N, D'] from `canonical_features`; the
        last `embed_dim` features are the encoder's final output level, the
        one evaluation reads.
    masks: [clip group][mask] index tensors [B, K] of the visible tokens.
    kinds: [clip group] long [B] from `clip_kinds`, to report the loss per
        kind of clip (reference, static, free, reversed).

    Returns (loss, per kind): the mean squared difference over clips, tokens
    and features, averaged over masks; and its mean over the clips of each
    kind (None for a kind with no clip, or when `kinds` is not given).
    """
    total, terms = 0.0, 0
    sums, counts = [0.0] * N_KINDS, [0] * N_KINDS
    for g, (group, target, group_masks) in enumerate(zip(mapped, targets, masks)):
        target = target[:, :, -embed_dim:].float()
        for out, mask in zip(group, group_masks):
            per_clip = (out.float() - apply_masks(target, [mask])).pow(2).mean(dim=(1, 2))
            total = total + per_clip.mean()
            terms += 1
            if kinds is not None:
                for kind in range(N_KINDS):
                    chosen = kinds[g] == kind
                    sums[kind] += float(per_clip.detach()[chosen].sum())
                    counts[kind] += int(chosen.sum())
    per_kind = None
    if kinds is not None:
        per_kind = [s / n if n else None for s, n in zip(sums, counts)]
    return total / max(terms, 1), per_kind
