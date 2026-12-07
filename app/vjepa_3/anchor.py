# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Anchor loss: hold a warm-started encoder to the encoder it started from,
on the kind of input that encoder was trained on (V-JEPA 3, experiment G1).

A released V-JEPA 2.1 ViT-B was distilled from a ViT-G teacher.  Training it
further with its own EMA as the teacher gives it nothing that holds it to the
teacher's features, and on 7,376 videos it slides: 68.9 to 66.0 DAVIS J&F in
9,000 iterations, with the loss and the sampling it was trained with.  The
anchor is a frozen copy of the initial weights; the loss is the mean squared
difference between the two encoders' outputs on the same visible tokens, over
the clips flagged as natively sampled.  Other clips are left free: on them the
encoder is supposed to change.

`loss.anchor_weight` in the configs; 0 (the default) builds no copy and adds
no term.
"""

import torch


def anchor_distance(outputs, anchored, native):
    """(loss, share of clips it was taken over).

    outputs, anchored: [clip group][mask] tensors [B, K, D] from the encoder
    and from the frozen copy.  native: [clip group] bool [B].  The loss is the
    mean over native clips, tokens and features, averaged over masks; zero
    (with gradient) when no clip is native.
    """
    total, terms, clips, natives = 0.0, 0, 0, 0
    for group, anchor_group, flags in zip(outputs, anchored, native):
        clips += flags.numel()
        natives += int(flags.sum())
        for out, ref in zip(group, anchor_group):
            per_clip = (out.float() - ref.float()).pow(2).mean(dim=(1, 2))
            weight = flags.to(per_clip.dtype)
            total = total + (per_clip * weight).sum() / weight.sum().clamp_min(1.0)
            terms += 1
    return total / max(terms, 1), natives / max(clips, 1)
