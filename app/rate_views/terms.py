# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The three terms of V3_STRING/TEACHER_FREE_DESIGN.md, section 3.

They take token tensors and nothing else: no encoder, no clip, no time.  That
is what lets one file serve every encoder the project tests (V-JEPA 2.1 and
our runs, LeVJEPA, CleanJepa): each has only to hand over the tokens of a
moment, [B, P, D], in row-major order of its patches.

  rate_term         the same moment at two frame gaps must give the same
                    token.  Section 3, term 1.
  prediction_term   the token of the single frame some seconds later,
                    predicted from the tokens of one moment.  Term 2.
  token_regulariser SIGReg against collapse.  Term 3.

No stop-gradient and no second network: both sides of the first two terms
carry gradients.  `stop_gradient=True` detaches the target side, for the
control arm that asks whether that matters; it is not the design.
"""

import torch

from app.vjepa_3.regularizers import sigreg_loss


def _same_shape(a, b, what):
    if a.shape != b.shape or a.ndim != 3:
        shapes = f"{tuple(a.shape)}, {tuple(b.shape)}"
        raise ValueError(f"{what}: expected two [B, P, D] tensors of one shape, got {shapes}")


def rate_term(at_drawn_gap, at_reference_gap, stop_gradient=False):
    """Mean squared distance between the tokens of one moment shown at a drawn
    gap and at the reference gap."""
    _same_shape(at_drawn_gap, at_reference_gap, "rate_term")
    target = at_reference_gap.detach() if stop_gradient else at_reference_gap
    return (at_drawn_gap - target).square().mean()


def prediction_term(predicted, later_frame, stop_gradient=False):
    """Mean squared distance between the predicted tokens of the frame a
    horizon later and that frame's own tokens."""
    _same_shape(predicted, later_frame, "prediction_term")
    target = later_frame.detach() if stop_gradient else later_frame
    return (predicted - target).square().mean()


def picked_positions(n_positions, how_many, seed):
    """`how_many` patch positions, drawn without repeats by `seed`."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randperm(n_positions, generator=generator)[: min(how_many, n_positions)]


def token_regulariser(tokens, seed, within_frame=True, positions=8, num_slices=256, parts=False):
    """SIGReg on the tokens [B, P, D] of B frames, in two parts.

      across   on each frame's mean token, over the B frames.  It forbids
               every frame from getting the same tokens.  Taken over frames
               and never over the pooled B x P tokens: pooled, the patches
               of one picture can fill the Gaussian while all pictures are
               alike (CleanJepa's SIGReg makes the same choice, its
               "framemean" mode).
      within   on each token with its frame's mean taken off, at a few
               patch positions, each over the B frames.  It forbids the
               tokens of a frame from all becoming one code for the frame:
               the first two terms are zero there and `across` is content
               (failure F3 of the design).  Over frames at one position,
               not over positions, so a fixed pattern of positions that is
               the same in every frame does not pass either.

    `within_frame=False` leaves the second part out: the control arm.
    Positions are drawn anew from `seed`, like the directions.
    """
    if tokens.ndim != 3:
        raise ValueError(f"expected [B, P, D] tokens, got shape {tuple(tokens.shape)}")
    mean = tokens.mean(dim=1)
    across = sigreg_loss(mean, num_slices=num_slices, seed=seed)
    within = tokens.new_zeros(())
    if within_frame:
        rest = tokens - mean[:, None]
        chosen = picked_positions(tokens.shape[1], positions, seed)
        within = torch.stack(
            [sigreg_loss(rest[:, p], num_slices=num_slices, seed=seed + 1 + i) for i, p in enumerate(chosen.tolist())]
        ).mean()
    total = across + within
    return (total, {"across": across.detach(), "within": within.detach()}) if parts else total


def ramp(step, steps):
    """Weight of a term brought in over its first `steps` updates: 0 at update
    0, 1 from update `steps` on.  `steps` of 0 is no ramp."""
    return 1.0 if steps <= 0 else min(1.0, step / steps)
