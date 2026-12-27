# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""What arm D11 of stage D asks beside what D10 asks (V3_STRING/D11_DESIGN.md).  Each is a change that can be left
out by itself, and with all of them left out D11 is D10.

  tokens   the two views of a moment agree in the encoder's own tokens too, and not only after the linear map, which
           is thrown away when the run ends.
  gaps     every gap of the drawn view is drawn by itself, up to 1/2 s for the last and 1 s for the older ones
           (`video.pick`).
  covers   in half of the clips a block of patches is grey in the last frame, or the last two.  The raw token of
           every covered patch has to be the one the other view gives there: what it says can only have come from older
           frames.  No network stands between: one would let the token say it in a way of its own, and be thrown
           away with the key to it.  Views of two frames have it too: the test holds clips of eight against clips
           of two, and a model that is covered only in longer clips would do better in them for that alone.
  looks    single and still pictures have to look as they did to the model the run began from.  "released": a frozen
           copy of it says how they did.  "own": there is no copy; what is still is held to the run's own answer.
  moving   in the terms of agreement a patch counts by how much it changes.

THE TOKENS' OWN SCALE.  Raw tokens are compared with every number divided by its spread over the patches of the first
batch, before any training (`spread_of`); a number that hardly varies is not blown up: no spread is taken to be under
half of the middle one.

STILL CLIPS.  One batch in `STILL_EVERY` or so is of pictures that stand still: the anchor frame over and over, told
the times of the views it would have had.  Its tokens must be the same at every gap, and look as that frame shown twice
did.  Not as the frame alone: that nothing moved and that nothing is known of it are not the same.
"""

import math

import torch
import torch.nn.functional as F

from app.rate_views import video

CHANGES = ("tokens", "gaps", "covers", "looks", "moving")
TOKENS_WEIGHT = 0.25  # of the agreement of raw tokens, beside 1 for the agreement after the map
# these two were 0.5 and 1 until the cost check: no new term is to pull over three times as hard as D10's together
FILL_WEIGHT = 0.3  # of what the tokens of covered patches say
LOOKS_WEIGHT = 0.6  # of single and still pictures looking as they did
STILL_EVERY = 6  # one batch in so many is of still clips, drawn; the second batch of a run always is
COVERED_CLIPS = 0.5  # share of the clips that have a block covered
BLOCK_AREA = (0.25, 0.40)  # of the picture, that a block covers
BLOCK_SHAPE = (0.75, 1.0 / 0.75)  # height over width
HIDDEN_S = 0.75  # seconds at most from the last clear frame to the end of the view
WEIGHT_LIMITS = (0.25, 4.0)  # of a patch, by how much it changes, before they are made to average 1
CHANGE_FLOOR = 0.05  # added to every patch's change, in units of the encoder's input: noise is not motion


def constants():
    """What a run with changes goes by that is set in the code."""
    return {
        "tokens_weight": TOKENS_WEIGHT,
        "fill_weight": FILL_WEIGHT,
        "looks_weight": LOOKS_WEIGHT,
        "still_every": STILL_EVERY,
        "covered_clips": COVERED_CLIPS,
        "block_area": BLOCK_AREA,
        "block_shape": BLOCK_SHAPE,
        "hidden_s": HIDDEN_S,
        "weight_limits": WEIGHT_LIMITS,
        "change_floor": CHANGE_FLOOR,
        "last_gaps_s": video.LAST_GAPS_S,
        "older_gaps_s": video.OLDER_GAPS_S,
    }


def spread_of(tokens):
    """tokens [..., D] -> [D]: the spread of every number, none under half of the middle one."""
    spread = tokens.float().reshape(-1, tokens.shape[-1]).std(dim=0)
    return spread.clamp_min(0.5 * float(spread.median()))


def is_still(update, seed):
    """Whether the batch of this update is one of still clips.  The first never is (it is the largest a run has), and
    the second always, so that a short run shows what both kinds cost."""
    if update < 2:
        return update == 1
    generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + 17)
    return bool(torch.rand((), generator=generator) < 1.0 / STILL_EVERY)


def stood_still(drawn, reference, later):
    """The three views with every frame replaced by the anchor frame, which ends the first two."""
    anchor = reference[:, :, -1:]
    return anchor.expand_as(drawn), anchor.expand_as(reference), anchor.expand_as(later)


def covers(times, grid, seed):
    """Blocks of patches to cover: (covered [B, grid, grid], from [B]): in clip i the patches covered[i] are covered
    from frame number from[i] of the view on (its length where none is).

    times [B, L] seconds.  Two covered frames leave two clear ones at least, and the last clear one lies `HIDDEN_S` at
    most before the end: else one is covered, which in a view of two leaves the look of the thing and no motion."""
    n, length = times.shape
    covered = torch.zeros(n, grid, grid, dtype=torch.bool)
    begins = torch.full((n,), length)
    generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + 29)
    draw = torch.rand((n, 6), generator=generator).tolist()
    ends = times.cpu()
    for i, (whether, area, shape, top, left, two) in enumerate(draw):
        if whether >= COVERED_CLIPS:
            continue
        area = (BLOCK_AREA[0] + area * (BLOCK_AREA[1] - BLOCK_AREA[0])) * grid * grid
        shape = math.exp(math.log(BLOCK_SHAPE[0]) + shape * (math.log(BLOCK_SHAPE[1]) - math.log(BLOCK_SHAPE[0])))
        height = min(grid, max(1, round(math.sqrt(area * shape))))
        width = min(grid, max(1, round(math.sqrt(area / shape))))
        top, left = int(top * (grid - height + 1)), int(left * (grid - width + 1))
        covered[i, top : top + height, left : left + width] = True
        both = two < 0.5 and length >= 4 and float(ends[i, -1] - ends[i, -3]) <= HIDDEN_S
        begins[i] = length - (2 if both else 1)
    return covered, begins


def cover(clip, covered, begins, patch):
    """The clip [B, 3, L, H, W] with the blocks grey (0: the middle of the encoder's input) in the frames from
    `begins` on."""
    area = covered.to(clip.device).repeat_interleave(patch, dim=1).repeat_interleave(patch, dim=2)
    when = torch.arange(clip.shape[2], device=clip.device)[None] >= begins.to(clip.device)[:, None]
    return clip.masked_fill((when[:, :, None, None] & area[:, None])[:, None], 0.0)


def beside(covered):
    """[B, grid, grid]: the covered patches and those that touch them."""
    return F.max_pool2d(covered.float()[:, None], 3, stride=1, padding=1)[:, 0] > 0


def by_change(reference, patch):
    """[B, P]: how much a patch counts, by how much its pixels change between the two frames of the reference view,
    whose gap is the same whatever was drawn.  1 on average over a picture."""
    change = (reference[:, :, -1] - reference[:, :, 0]).abs().mean(dim=1, keepdim=True)
    change = F.avg_pool2d(change.float(), patch).flatten(1) + CHANGE_FLOOR
    weight = (change / change.mean(dim=1, keepdim=True)).clamp(*WEIGHT_LIMITS)
    return weight / weight.mean(dim=1, keepdim=True)


def apart(a, b, weight=None):
    """The mean squared distance between tokens [B, P, D], each patch counted `weight` [B, P] times."""
    square = (a.float() - b.float()).square()
    if weight is None:
        return square.mean()
    weight = weight.to(square.dtype)
    return (square.mean(dim=2) * weight).sum() / weight.sum().clamp_min(1e-6)


def motion_size(encoder, tokens_of, batch_views, spread, tokens_per_frame, share=0.25):
    """How large motion is in the raw tokens: the mean squared distance, in units of `spread`, between the anchor
    frame's tokens after the frame before it and after itself, over the `share` of patches whose pixels change most;
    and the same over how much the tokens of those patches differ from each other.  (size, size over spread now)."""
    _, _, reference, times, _ = batch_views
    still = reference[:, :, -1:].expand_as(reference)
    was = encoder.training
    encoder.eval()
    with torch.no_grad():
        moved, stood = (
            tokens_of(encoder, clip, times)[:, -tokens_per_frame:].float() / spread for clip in (reference, still)
        )
        change = by_change(reference, encoder.patch_size)
        most = change >= change.quantile(1.0 - share, dim=1, keepdim=True)
        size = (moved - stood).square().mean(dim=2)[most].mean()
        around = moved[most].var(dim=0).mean()
    encoder.train(was)
    return float(size), float(size / around)
