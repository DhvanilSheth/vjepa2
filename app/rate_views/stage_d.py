# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage D of V3_STRING/TEACHER_FREE_DESIGN.md: the three terms on a released
encoder with one token per frame (LeVJEPA), on real video, with no teacher.

    python -m app.rate_views.stage_d --arm D1 --levjepa FOLDER --videos LIST --tapvid FOLDER --out DIR

One network is trained.  There is no second network, no moving average and
no stop-gradient: the two views of a moment, and the single later frame, all
go through the encoder being trained, with gradients.

ONE UPDATE (section 5 of the design, a causal encoder; `video.py` picks the
frames)
  drawn      two frames (s - k, s), the encoder told the seconds between;
  reference  two frames (s - r, s), r the encoder's own frame step;
  later      the single frame s + h, fed alone.
The tokens of a moment are those of frame s.  A linear map that is given no
time sits on them, and the terms of `terms.py` act on its output: the two
views agree (rate), a predictor told the horizon in seconds and not the gap
gives the later frame's tokens (prediction), SIGReg across frames and inside
a frame (regulariser).

ARMS (`ARMS`)
  D1  the design.
  D5  the baseline, as A5 of stage A: no clock, no rate term, the later
      frame a whole number of the drawn view's own gaps on, the predictor
      told that count.
  D8  the rate term and the regulariser on the summary token only, and no
      prediction term: the form of LeVJEPA's own loss (agreement of views on
      a summary, with SIGReg), the views differing by frame rate.  Failure
      F8 of the design: does a loss on the summary reach the patch tokens
      the tests read?  LeVJEPA's projector was not released; a new linear
      map is used.
  D9  D1 and a fourth term on the difference of two frames, as A8 of stage
      A (after DISReg of MotionJEPA, arXiv 2609.23881): a second small
      encoder, given only the frame s + h less the frame s, makes a token
      per patch; a second predictor, from the moment's tokens and told the
      horizon in seconds, never the gap, gives those tokens; SIGReg on
      them.  In the rendered world it is the one form with which motion
      entered from random weights; here it is the guard against failure F1
      (the rate term met by dropping the motion).  The second encoder and
      predictor are new parts, saved with the head and used by no test.
  D10 D9 shown clips of several lengths.  D9 saw two frames and never more,
      and read at the end of a clip of four its token says how far again
      and not how fast.  Here the drawn view is 2, 3, 4, 6 or 8 frames, k
      apart, that END at the frame s (one length a batch, so that a batch
      stacks); the reference view stays the two frames (s - r, s).  The
      rate term then asks that the token of frame s be the same whatever
      was seen before it.  With --lengths any arm on patch tokens is shown
      such clips, and a batch of longer views has fewer examples, so
      that it has no more frames than --batch views of two (32, 26, 22,
      17, 14 for 2, 3, 4, 6, 8 frames at --batch 32: a batch of 32 views
      of 8 frames does not fit a 48 GB GPU), the regulariser weighed as in
      a batch of --batch whatever the batch has; with --start-from a run
      begins from saved weights of an
      earlier one and not from the released model, with no wait and no
      ramp unless --freeze and --ramp say otherwise.  The folder of a run
      says both (-len2-4, -warm), and a folder that holds the weights of a
      run is not written into without --overwrite.  The first batch is the
      one of the most frames, so that a run with no room for it says so at
      once (a run that waits before it trains the released weights holds
      less until then); the rate and prediction terms and the regulariser
      are also logged by length; and
      the videos that gave way to another, too short for what was drawn or
      unreadable, are counted by length.

  D11 D10 and five changes, each of which can be left out by --without
      (`kept.py`, V3_STRING/D11_DESIGN.md): the two views agree in the
      encoder's own tokens too; uneven and longer gaps; blocks covered in the
      last frames, to be filled in from older ones; single and still pictures
      look as they did to the released model; patches that change count more.
      With all five left out it is D10, to the last bit.
  D12 D11 with nothing that asks the two views to agree: no rate term, and
      of the changes "gaps" and "looks" alone.  The encoder is still told
      the times, and what is foretold is still a horizon in seconds with the
      predictor told nothing of the gap: is that enough by itself?  A4 of
      stage A in the rendered world.  To be set beside D11 without covers.
  D13 a frozen teacher that sees nothing of what comes.  The encoder is shown
      D11's drawn views (2 to 8 frames, uneven gaps, times told) and its raw
      tokens of the anchor frame are to be those the released model, frozen,
      gives that frame at the end of the two frames (s - r, s), r its own
      frame step.  A distance over a time that is always the same is a speed,
      as in `w14`; but there the teacher's second frame could lie after the
      student's last, and here both end at s.  "looks" and "moving" as in
      D11; no agreement, prediction, difference or regulariser, and the map
      and the predictor of the head are not used.  So there is nothing new to
      wait for, and the released weights are trained from the first update:
      --freeze and --ramp are 0 where they are not given.
  D14 D13, and the seconds in the rotary position along time of every
      attention layer as well (`timed.py`): D13 is told them at the input
      alone, while its attention goes on counting frames.  Nothing else.
  D16 the time between frames as one more way a view of a moment can differ,
      by LeVJEPA's own means alone: one live model, a gradient through every
      view, and the regulariser against collapse.  No teacher, no copy, no
      fixed weights, no stopped gradient.  A drawn view that ends at s, at
      uneven gaps, and the clear one of two frames at the model's own step
      (`more_views`: several drawn ones, `video.MORE_VIEWS`; tried in a
      made-up world, where one did as well and leaves room for twice as many
      videos).  Every drawn view agrees with the clear one, after the map and in the raw tokens, and
      every view, the clear one too, foretells the later frame and the change
      to it, by the same predictors told the same seconds: in D10 the drawn
      view alone did, and in D11 raw tokens agreed that nothing held.  One
      batch in six is of still clips, which have to be the same at every gap.
      Moving patches first, as in D11.  The parts of D15 in every layer, and
      the released weights are trained beside them from the first update, at
      a quarter of the rate of the other arms.
  D15 one model held to itself: no second network, but its own released
      weights are its reference, as D13's copy of them is.  They are never
      trained.  Beside every linear layer of its blocks is a small part that
      goes by the gap before a frame (`timed.TimeInLayers`), and these parts,
      with the embedding of the gap at the input, are nothing where that gap
      is the model's own step.  The encoder is shown two views that end at
      s, D11's drawn one and two frames at its own step, and is to give s the
      same raw tokens in both.  The second cannot be pulled towards the
      first: nothing that is trained acts in it.  "gaps" and "moving" as in
      D11, one batch in six of still clips, and no other term.  At its own
      step, and for one frame alone, it is the released model to the last
      bit, so nothing has to hold how single pictures look.

HOW IT IS TRAINED (as `w14`, the run with a teacher this is set against,
where that run has a setting)
  The new parts (the linear map, the predictor, the gap embedding) at the
  learning rate given; the released weights at a tenth of it, and not at all
  for the first 900 updates; the rate term brought in over the first 1,000;
  5% warm-up and a cosine to a tenth; AdamW; 16-bit autocast with a
  GradScaler on a GPU.

WHAT IS READ ON THE WAY
  Every `--save-every` updates the weights are written, and, with --tapvid,
  the point-track test is run on them by its own command (`run pointtrack
  --anchor last --layouts alone`, on the first `--read-videos` videos): the
  same code that scores a finished model.  A reading is also taken before
  the first update.  If the sensitivity (mean over the readouts fitted at 2,
  4 and 6 frames) falls `--stop-fall` or more under that first reading, the
  run stops: the design's rule against failures F1 and F9.  Tracking is read
  after the run, on the weights kept, by its own command.

A RUN THAT WAS CUT OFF
  At every `--save-every` updates, before the reading, everything the run
  needs to go on is written to `continue.pt`, over the one before: weights,
  optimiser, loss scale, random state, update, report.  The same command with --resume
  goes on from there: a reading that was cut off is taken again, one that
  was finished is not.  Any other setting than --workers must be what it
  was, or nothing is done.  With nothing to go on from, --resume begins the
  run; with a run of these settings that has ended, it says so and does
  nothing.  So a command of several runs can be given again as it is.  One
  run at a time works in a folder: a second start, while the first or a
  reading it began is still at work, is refused.  A run that goes on is shown
  the videos and the lengths of view it would have been shown.  On rendered
  frames it is the run it would have been, to the last bit.  On videos the
  moments and the crops drawn inside them are others (each worker draws as
  it goes, and where it was is not known).  Every file is written under
  another name and then given its own, so that a cut leaves the old one or
  the new one and never half of one.

Writes <out>/<name>-<arm>-seed<seed>/: report.json (settings, the terms
through training, every reading, why it ended), weights_<update>.pt, and
continue.pt until the run has ended.
"""

import argparse
import copy
import fcntl
import functools
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

from app.rate_views import arms as stage_a
from app.rate_views import kept, preflight, terms, timed, toy, video
from app.rate_views.train import learning_rate, without_nan

# timed: the encoder is told the seconds between its frames.  rate, prediction: weights of terms 1 and 2.
# horizon: what the predictor is told, "seconds" or "steps".  on: the tokens the terms act on.
# difference (D9, D10): "horizon", the difference term over the anchor frame and the frame a horizon later.
# lengths (D10): the numbers of frames the drawn view can have; without it, two.
ARMS = {
    "D1": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", on="patches"),
    "D5": dict(timed=False, rate=0.0, prediction=1.0, horizon="steps", on="patches"),
    "D8": dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", on="summary"),
}
ARMS["D9"] = dict(ARMS["D1"], difference="horizon")
ARMS["D10"] = dict(ARMS["D9"], lengths=video.LENGTHS)
ARMS["D11"] = dict(ARMS["D10"], changes=kept.CHANGES)
ARMS["D12"] = dict(ARMS["D11"], rate=0.0, changes=("gaps", "looks"))  # "moving" weighs agreement, and none is asked
ARMS["D13"] = dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", on="patches", lengths=video.LENGTHS,
                   changes=("gaps", "looks", "moving"), follow=True)  # fmt: skip
ARMS["D14"] = dict(ARMS["D13"], rotary=True)
# D15 has no second model: what the drawn view is held to is given by the encoder itself, at its own step, where the
# trained parts are nothing.  The values are those D13's copy would give: it is not called free of a teacher.  Its
# released weights are never trained, so single pictures need nothing to hold them.
ARMS["D15"] = dict(ARMS["D13"], follow="itself", in_layers=32, changes=("gaps", "moving"))
# D16 is D10 and what D11 and D13 taught, by LeVJEPA's own means alone: one live model, a gradient through every view,
# and the regulariser against collapse.  No teacher, no copy, no fixed weights, no stopped gradient.  Nor a wait before
# the released weights are trained: until then the clear view, where the time parts are nothing, is a fixed answer.
ARMS["D16"] = dict(ARMS["D10"], changes=("tokens", "gaps", "moving"), more_views=False, all_foretell=True,
                   still_clips=True, in_layers=32, encoder_lr_scale=0.025, freeze=0,
                   tokens_at_once=True)  # fmt: skip
PURPOSE = {
    "D1": "the design: three terms on the patch tokens, the clock given",
    "D5": "baseline: horizon in steps of the input's gap, no clock, no rate term",
    "D8": "the rate term and the regulariser on the summary token only, no prediction term",
    "D9": "D1 and a difference term over the horizon, its predictor told the horizon in seconds",
    "D10": "D9 with a drawn view of 2 to 8 frames that ends at the anchor frame",
    "D11": "D10 with agreement in the raw tokens, uneven gaps, covered blocks, looks held, and moving patches first",
    "D12": "D11 without covers and without any agreement of the two views",
    "D13": "the released model, frozen, as a teacher whose two frames end where the drawn view does",
    "D14": "D13 with the seconds in the rotary position of every attention layer as well",
    "D15": "one model held to itself: small parts in every layer that go by the time and are nothing at its own "
    "step, trained so that any gaps give what that step gives; the released weights are not trained",
    "D16": "the time between frames as one more way a view can differ: a drawn view of a moment and a clear one, both "
    "of one live model, agree and foretell, time in every layer; no teacher and no stopped gradient",
}
DIFFERENCE_WEIGHT = stage_a.DIFFERENCE_WEIGHT  # as stage A: the weight of the prediction term
READ_PAIRS = (2, 4, 6)  # frames: the readouts whose sensitivity the stop rule reads, as gate B1 does
# updates the released weights wait, and the rate term comes in over, in a run from the released model
FREEZE, RAMP = 900, 1000
ENCODER_LR_SCALE = 0.1  # rate of the released weights as a share of the new parts', where an arm says none
CONTINUE = "continue.pt"  # what a run that was cut off goes on from
# settings a run may go on with changed
FREE_TO_DIFFER = ("workers", "resume", "overwrite", "folder", "pause_at", "davis", "track_every")
PATHS = ("levjepa", "videos", "tapvid", "out", "start_from")  # settings that can be spelled in more ways than one
OF_CHANGES = ("without", "looks")  # settings an arm without changes does not know
READ_CLIP_TOKENS = 2  # pairs of frames in the clip a run shown several lengths is also read at the end of: 4 frames


def tokens_of(encoder, clip, times=None, **how):
    """The encoder's output for `clip`.  One that takes times is given them;
    a single frame has no gap, and is told zeros."""
    if not getattr(encoder, "takes_frame_times", False):
        return encoder(clip, **how)
    if times is None:
        if clip.shape[2] != 1:
            raise ValueError("a timed encoder cannot be run on two or more frames without their times")
        times = clip.new_zeros(clip.shape[0], 1)
    return encoder(clip, times, **how)


def rate_in_two_parts(at_drawn, at_reference):
    """The rate term split, for reading only (no graph): the part every token
    of a frame shares, and the rest.  With d the difference of the two views
    at a patch and m its mean over the patches of the frame, the mean of d^2
    is the mean of m^2 plus the mean of (d - m)^2: the two numbers add up to
    the rate term.  Gate B2 found that on the released model most of what
    changes with the gap is not the motion of the patch; these say which
    part of the term falls during a run."""
    apart = (at_drawn - at_reference).detach().float()
    shared = apart.mean(dim=1, keepdim=True)
    return shared.square().mean(), (apart - shared).square().mean()


def mean_of(terms_of_views):
    """The mean over views; of one view, its own value to the last bit."""
    its = list(terms_of_views)
    return its[0] if len(its) == 1 else sum(its) / len(its)


def build_head(dim, grid, width, size, patch, setting, small=False):
    """What sits on the encoder for an arm: the linear map and the predictor
    (`preflight.Head`), and for an arm with the difference term the second
    encoder (pixels of two frames, one less the other) and its predictor."""
    over = setting.get("difference")
    if over not in (None, "horizon"):
        raise ValueError(f"the difference term here is over 'horizon' or absent, got {over!r}")
    if over is not None and (setting["on"] != "patches" or setting["horizon"] != "seconds"):
        raise ValueError("the difference term is built for the patch tokens and a horizon in seconds")
    inner = (64, 4) if small else (384, 6)
    head = preflight.Head(dim, grid, width, *inner)
    if over is not None:
        head.difference_encoder = toy.DifferenceEncoder(size, patch, dim=inner[0], heads=inner[1], width=width)
        head.difference_predictor = toy.Predictor(width, grid, dim=inner[0], heads=inner[1], width_out=width)
    changes = setting.get("changes") or ()
    if setting.get("follow") or set(changes) & {"tokens", "covers", "looks"}:
        head.register_buffer("spread", torch.ones(dim))  # of every number of a raw token, set before any training
    return head


def setting_of(args):
    """What the arm is, less the changes left out (--without)."""
    setting = ARMS[args.arm]
    if "changes" in setting:
        setting = dict(setting, changes=tuple(one for one in setting["changes"] if one not in (args.without or ())))
    return setting


def loss_parts(encoder, head, batch, tokens_per_frame, setting, seed, weighed_as=None, still=False, original=None):
    """{"rate", "prediction", "regulariser"} of one batch, each a tensor with
    its graph and none yet weighed but the regulariser, which is already
    times its weight (per frame of the batch, as in stage A); and, for
    reading only, "rate_frame_mean" and "rate_rest" (`rate_in_two_parts`).
    An arm with the difference term also gives "difference" (not weighed)
    and "difference_regulariser" (times its weight).

    `weighed_as`: the regulariser is weighed as in a batch of so many
    examples, whatever this batch has.  A batch of longer views has fewer
    (`video.batch_of`), and the other terms are means that do not go by the
    size of the batch: weighed by its own size, the regulariser would pull
    less in a batch of long views than of short ones.

    still, original: for an arm with changes (`_parts_with_changes`)."""
    if setting.get("changes"):
        return _parts_with_changes(
            encoder, head, batch, tokens_per_frame, setting, seed, weighed_as, still, original
        )  # fmt: skip
    drawn, drawn_times, reference, reference_times, later = video.views(batch)
    told_times = getattr(encoder, "takes_frame_times", False)
    n, weight = len(drawn), stage_a.REGULARISER_PER_FRAME * (weighed_as or len(drawn))
    if drawn.shape[2] != reference.shape[2]:
        # a drawn view of another length than the reference's two frames: a pass each, and the rest as below
        if setting["on"] != "patches":
            raise ValueError("clips of several lengths are for an arm on the patch tokens")

        def anchor(clip, its_times):
            tokens = tokens_of(encoder, clip, its_times)  # an encoder that takes no times is given none
            if tokens.ndim != 3 or tokens.shape[1] != clip.shape[2] * tokens_per_frame:
                raise ValueError(
                    f"{clip.shape[2]} frames gave shape {tuple(tokens.shape)}: expected one token per patch of "
                    f"each frame, {clip.shape[2]} x {tokens_per_frame}"
                )
            return head.map(tokens[:, -tokens_per_frame:])  # the anchor frame is the last of the view

        at_drawn, at_reference = anchor(drawn, drawn_times), anchor(reference, reference_times)
        return _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight)
    clips = torch.cat([drawn, reference])  # one pass for the two views of every moment
    times = torch.cat([drawn_times, reference_times]) if told_times else None
    if setting["on"] == "summary":
        _, summary = tokens_of(encoder, clips, times, with_summary=True)
        moments = head.map(summary)[:, None]  # [2 B, 1, W]: one token a clip
        at_drawn, at_reference = moments[:n], moments[n:]
        shown = (at_drawn, at_reference)
        regulariser = sum(
            terms.token_regulariser(view.float(), seed + 100 * i, within_frame=False) for i, view in enumerate(shown)
        )
        shared, rest = rate_in_two_parts(at_drawn, at_reference)
        return {
            "rate": terms.rate_term(at_drawn, at_reference),
            "prediction": at_drawn.sum() * 0.0,
            "regulariser": weight * regulariser / len(shown),
            "rate_frame_mean": shared,
            "rate_rest": rest,
        }
    both = tokens_of(encoder, clips, times)
    if both.ndim != 3 or both.shape[1] != 2 * tokens_per_frame:
        raise ValueError(
            f"two frames gave shape {tuple(both.shape)}: expected one token per patch of each frame, "
            f"2 x {tokens_per_frame}"
        )
    moments = head.map(both[:, tokens_per_frame:])  # the anchor frame's tokens: the later of the two fed
    at_drawn, at_reference = moments[:n], moments[n:]
    return _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight)


def _parts_on_patches(encoder, head, batch, setting, seed, drawn, later, at_drawn, at_reference, weight):
    """The terms on the anchor frame's tokens through the map, as each view gave them."""
    target = head.map(tokens_of(encoder, later))
    shown = (at_drawn, at_reference, target)
    regulariser = sum(terms.token_regulariser(view.float(), seed + 100 * i) for i, view in enumerate(shown))
    shared, rest = rate_in_two_parts(at_drawn, at_reference)
    parts = {
        "rate": terms.rate_term(at_drawn, at_reference),
        "prediction": terms.prediction_term(head.predictor(at_drawn, batch["told"]), target),
        "regulariser": weight * regulariser / len(shown),
        "rate_frame_mean": shared,
        "rate_rest": rest,
    }
    if setting.get("difference") is not None:
        # the pixels of the frame a horizon later less those of the anchor frame, and nothing else of either
        changed = head.difference_encoder(drawn[:, :, -1], later[:, :, 0])  # the anchor frame ends the view
        guessed = head.difference_predictor(at_drawn, batch["told"])
        parts["difference"] = terms.prediction_term(guessed, changed)
        parts["difference_regulariser"] = weight * terms.token_regulariser(changed.float(), seed + 300)
    return parts


def _parts_with_changes(encoder, head, batch, tokens_per_frame, setting, seed, weighed_as, still, original):
    """As `loss_parts`, for an arm with changes (`kept.py`).  Beside D10's terms, where they are asked: "tokens", the
    agreement of the two views in raw tokens; "fill", what the tokens of covered patches say; "looks", single and still
    pictures against `original` (the model the run began from, frozen) or, without it, still ones against its own.

    still: the batch is of still clips.  There is nothing to foretell in them: "prediction" and "difference" are not
    asked, and are not among the parts."""
    if setting.get("follow"):
        return _parts_followed(encoder, head, batch, tokens_per_frame, setting, still, original)
    changes, grid = setting["changes"], round(tokens_per_frame**0.5)
    drawn, drawn_times, reference, reference_times, later = video.views(batch)
    weight = stage_a.REGULARISER_PER_FRAME * (weighed_as or len(drawn))
    beside = video.more_views(batch)  # D16: further drawn views of the same moment, each at gaps of its own
    if still:
        drawn, reference, later = kept.stood_still(drawn, reference, later)
        beside = [(drawn, times) for _, times in beside]
    shown, covered = drawn, None
    if "covers" in changes and not still:
        covered, begins = kept.covers(drawn_times, grid, seed)
        shown = kept.cover(drawn, covered, begins, encoder.patch_size)
        covered = covered.to(drawn.device)

    def raw(clip, its_times=None):
        tokens = tokens_of(encoder, clip, its_times)
        if tokens.ndim != 3 or tokens.shape[1] != clip.shape[2] * tokens_per_frame:
            raise ValueError(
                f"{clip.shape[2]} frames gave shape {tuple(tokens.shape)}: expected one token per patch of each "
                f"frame, {clip.shape[2]} x {tokens_per_frame}"
            )
        return tokens[:, -tokens_per_frame:]  # those of the anchor frame, the last of both views

    raw_drawn, raw_reference, raw_later = raw(shown, drawn_times), raw(reference, reference_times), raw(later)
    raw_beside = []
    if beside:
        clips, its_times = (torch.cat(both) for both in zip(*beside))
        raw_beside = list(raw(clips, its_times).chunk(len(beside)))
    at_drawn, at_reference, target = (head.map(tokens) for tokens in (raw_drawn, raw_reference, raw_later))
    at_beside = [head.map(tokens) for tokens in raw_beside]
    counts = kept.by_change(reference, encoder.patch_size) if "moving" in changes and not still else None
    agrees = at_drawn
    if covered is not None:
        away = kept.beside(covered).flatten(1)  # what is covered, and what touches it, is asked to agree with nothing
        counts = (torch.ones_like(away, dtype=torch.float32) if counts is None else counts) * ~away
        agrees = torch.where(away[:, :, None], at_reference, at_drawn)
    shared, rest = rate_in_two_parts(agrees, at_reference)
    every = (at_drawn, at_reference, target, *at_beside)
    # directions of their own for each: from the fourth on beyond the 300 that the difference term's are drawn with
    seeds = [seed + 100 * i + (1000 if i > 2 else 0) for i in range(len(every))]
    regulariser = sum(terms.token_regulariser(view.float(), its) for view, its in zip(every, seeds))
    parts = {
        "rate": mean_of(kept.apart(one.float(), at_reference.float(), counts) for one in (at_drawn, *at_beside)),
        "regulariser": weight * regulariser / len(every),
        "rate_frame_mean": shared,
        "rate_rest": rest,
    }
    if counts is not None:  # for reading only: every patch that is asked counting the same, as D10's rate term does
        alike = torch.ones_like(counts) if covered is None else (~away).to(counts.dtype)
        parts["rate_plain"] = kept.apart(at_drawn.detach().float(), at_reference.detach().float(), alike)
    if not still:
        # nothing is foretold for a covered patch: these predictors see all patches, and would do the carrying of what
        # is behind the block themselves, to be thrown away with it
        clear = None if covered is None else (~covered).flatten(1).float()
        # all_foretell (D16): the clear view foretells too, and every other, by the same predictors, so that what each
        # holds of the motion is of use to it and not only to be agreed with
        views = (at_drawn, at_reference, *at_beside) if setting.get("all_foretell") else (at_drawn,)
        parts["prediction"] = mean_of(kept.apart(head.predictor(one, batch["told"]), target, clear) for one in views)
        # the pixels of the anchor frame as it was, whatever of it was covered
        changed = head.difference_encoder(reference[:, :, -1], later[:, :, 0])
        parts["difference"] = mean_of(
            kept.apart(head.difference_predictor(one, batch["told"]), changed, clear) for one in views
        )
        parts["difference_regulariser"] = weight * terms.token_regulariser(changed.float(), seed + 300)
    if "tokens" in changes or "covers" in changes or "looks" in changes:
        own_drawn, own_reference, own_later = (
            tokens.float() / head.spread for tokens in (raw_drawn, raw_reference, raw_later)
        )
    if "tokens" in changes:
        own = (own_drawn, *(tokens.float() / head.spread for tokens in raw_beside))
        parts["tokens"] = mean_of(kept.apart(one, own_reference, counts) for one in own)
    if covered is not None and bool(covered.any()):
        where = covered.flatten(1)
        behind = own_reference[where].detach()  # what the clear view shows there is not to come nearer to a guess
        parts["fill"] = (own_drawn[where] - behind).square().mean()
    if "looks" in changes and original is not None:
        with torch.no_grad():
            once = original.model(pixel_values=later).last_hidden_state[:, original.n_summary_tokens :]
            parts_of_it = [(own_later, once.float() / head.spread)]
            if still:  # the frame shown twice, and not once: see `kept.py`
                twice = original.model(pixel_values=reference).last_hidden_state[:, -tokens_per_frame:]
                parts_of_it += [(own, twice.float() / head.spread) for own in (own_drawn, own_reference)]
        parts["looks"] = sum(kept.apart(own, then) for own, then in parts_of_it) / len(parts_of_it)
    elif "looks" in changes and still:
        parts["looks"] = kept.apart(own_drawn, own_reference.detach())
    return parts


def _parts_followed(encoder, head, batch, tokens_per_frame, setting, still, original):
    """The terms of an arm that follows one fixed answer (D13), under the names the loop and `total_of` know: "rate",
    the raw tokens of the anchor frame at the end of the drawn view against those `original` gives it at the end of the
    reference view; "looks", a single later frame against `original`'s.  "prediction" and "regulariser" are nothing.
    still: every frame is the anchor frame, for both.

    An arm that follows "itself" (D15) has no `original`: the reference view is given to the encoder that is trained,
    told its frames are at the model's own step.  No graph is kept there, and none is lost: what is trained is nothing
    at that step, and its gradient from there is zero."""
    itself = setting["follow"] == "itself"
    if itself != (original is None):
        raise ValueError("an arm that follows a teacher needs the released model, one that follows itself has none")
    drawn, drawn_times, reference, _, later = video.views(batch)
    if still:
        drawn, reference, later = kept.stood_still(drawn, reference, later)

    def last(tokens, n_frames):
        if tokens.ndim != 3 or tokens.shape[1] != n_frames * tokens_per_frame:
            raise ValueError(f"{n_frames} frames gave {tuple(tokens.shape)}: expected {tokens_per_frame} a frame")
        return tokens[:, -tokens_per_frame:].float() / head.spread

    def theirs_of(clip):
        with torch.no_grad():
            if itself:
                own_step = torch.arange(clip.shape[2], device=clip.device)[None].expand(len(clip), -1) * timed.FRAME_S
                return last(encoder(clip, own_step), clip.shape[2])
            tokens = original.model(pixel_values=clip).last_hidden_state[:, original.n_summary_tokens :]
        return last(tokens, clip.shape[2])

    own, theirs = last(tokens_of(encoder, drawn, drawn_times), drawn.shape[2]), theirs_of(reference)
    counts = kept.by_change(reference, encoder.patch_size) if "moving" in setting["changes"] and not still else None
    shared, rest = rate_in_two_parts(own, theirs)
    parts = {
        "rate": kept.apart(own, theirs, counts), "regulariser": own.sum() * 0.0,
        "rate_frame_mean": shared, "rate_rest": rest,
    }  # fmt: skip
    if counts is not None:
        parts["rate_plain"] = kept.apart(own.detach(), theirs)
    if not still:
        parts["prediction"] = own.sum() * 0.0
    if "looks" in setting["changes"]:
        parts["looks"] = kept.apart(last(tokens_of(encoder, later), 1), theirs_of(later))
    return parts


def pulls(parts, setting, update, args, encoder, scaler):
    """For reading only: how hard each term, times its weight, pulls at the released weights: {term: the norm of its
    gradient}, each at its full weight whatever has come in of it so far.  Terms are of different sizes and kinds, and
    their values do not say which of them leads."""
    weights = [p for p in timed.released_weights(encoder) if p.requires_grad]
    nothing = {key: torch.zeros_like(value) for key, value in parts.items()}
    out = {}
    for name in ("rate", "prediction", "regulariser", "difference", "tokens", "fill", "looks"):
        if name not in parts or not weights:
            continue
        alone = total_of({**nothing, name: parts[name]}, setting, update, 0, args.freeze)
        grads = torch.autograd.grad(scaler.scale(alone), weights, retain_graph=True, allow_unused=True)
        norms = torch.stack([g.float().norm() for g in grads if g is not None] or [torch.zeros(())])
        out[name] = float(norms.norm()) / scaler.get_scale()
    return out


def total_of(parts, setting, update, ramp_updates, freeze=0):
    """The loss of an update: the rate term is brought in over the first
    `ramp_updates`; what is asked of raw tokens ("tokens", "fill") over as
    many from the update `freeze` on, at which the encoder begins to be
    trained (before it only the clock could answer, with one shift for all
    patches); nothing else is."""
    rate = terms.ramp(update, ramp_updates) * setting["rate"]
    still = bool(setting.get("changes")) and "prediction" not in parts  # a batch of still clips foretells nothing
    if still:
        total = rate * parts["rate"].float() + parts["regulariser"]
    else:
        total = rate * parts["rate"].float() + setting["prediction"] * parts["prediction"].float()
        total = total + parts["regulariser"]
    if setting.get("difference") is not None and not still:
        total = total + DIFFERENCE_WEIGHT * parts["difference"].float() + parts["difference_regulariser"]
    for name, its in (("tokens", kept.TOKENS_WEIGHT), ("fill", kept.FILL_WEIGHT)):
        if name in parts and update >= freeze:
            # tokens_at_once (D16): raw tokens are the released model's from the start, and in the directions that the
            # map does not see nothing else holds the gaps together
            at_once = name == "tokens" and setting.get("tokens_at_once")
            total = total + its * (1.0 if at_once else terms.ramp(update - freeze, ramp_updates)) * parts[name]
    if "looks" in parts:
        total = total + kept.LOOKS_WEIGHT * parts["looks"]
    return total


def rates(update, args):
    """(learning rate of the new parts, of the released weights) at `update`.
    The released weights are not trained for the first `args.freeze` updates
    and then follow the same shape of schedule, begun there."""
    new = learning_rate(update, args.steps, args.lr, int(0.05 * args.steps))
    if update < args.freeze:
        return new, 0.0
    scale = ENCODER_LR_SCALE if args.encoder_lr_scale is None else args.encoder_lr_scale
    left = max(1, args.steps - args.freeze)
    return new, learning_rate(update - args.freeze, left, args.lr * scale, int(0.05 * left))


def starts_as_released(encoder, batch, device, own_step=True):
    """Largest difference, on one batch, between what the encoder gives when
    told the times and what the released model gives.  0 before training (of one with seconds in its attention: told
    the times of frames at the released model's own step, unless `own_step` is False)."""
    drawn, drawn_times, _, _, _ = video.views(batch)
    drawn, drawn_times = drawn.to(device), drawn_times.to(device)
    if own_step and getattr(encoder, "rotary", False):  # it goes by seconds from the start
        drawn_times = torch.arange(drawn.shape[2], device=device)[None].expand(len(drawn), -1) * timed.FRAME_S
    was = encoder.training
    encoder.eval()
    with torch.no_grad():
        ours = tokens_of(encoder, drawn, drawn_times if getattr(encoder, "takes_frame_times", False) else None)
        released = encoder.model(pixel_values=drawn).last_hidden_state[:, encoder.n_summary_tokens :]
    encoder.train(was)
    return float((ours.float() - released.float()).abs().max())


def spread_at_first(encoder, batch, device, dtype):
    """The spread of every number of the raw tokens of the reference view, before any training."""
    _, _, reference, times, _ = video.views(batch)
    was = encoder.training
    encoder.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        tokens = tokens_of(encoder, reference.to(device), times.to(device))
    encoder.train(was)
    return kept.spread_of(tokens[:, tokens.shape[1] // 2 :])


def noise_of_training(encoder, batch, device):
    """Largest difference between what the encoder gives in training mode and in evaluation, on the reference view: 0
    where it drops nothing at random.  A frozen copy is in evaluation: what is held to it would carry that noise."""
    _, _, reference, times, _ = video.views(batch)
    was, out = encoder.training, []
    with torch.no_grad():
        for mode in (True, False):
            encoder.train(mode)
            out.append(tokens_of(encoder, reference.to(device), times.to(device)).float())
    encoder.train(was)
    return float((out[0] - out[1]).abs().max())


def count_passed_over(report, length, passed_over):
    """Add to the report's count, by length of the drawn view, of the videos that gave way to another: too
    short for what was drawn, or unreadable.  A short video cannot give a long view with a wide gap, so where
    many are too short the long views are of narrower gaps than was drawn for."""
    by_length = report.setdefault("passed_over", {})
    counts = by_length.setdefault(str(length), {"examples": 0, "too_short": 0, "unreadable": 0})
    too_short, unreadable = (int(n) for n in passed_over.sum(dim=0))
    counts.update(
        examples=counts["examples"] + len(passed_over),
        too_short=counts["too_short"] + too_short,
        unreadable=counts["unreadable"] + unreadable,
    )


def folder_tag(args, setting, lengths):
    """What the folder of a run says after its arm and seed: the lengths of the drawn view where they are not
    the arm's own, and that it began from saved weights.  So no such run writes where another kind did."""
    own = tuple(setting.get("lengths", (2,)))
    tag = "" if tuple(lengths) == own else "-len" + "-".join(str(length) for length in lengths)
    if "changes" in setting:
        left_out = [one for one in ARMS[args.arm]["changes"] if one not in setting["changes"]]
        tag += "-without-" + "-".join(left_out) if left_out else ""
        tag += "-ownlooks" if "looks" in setting["changes"] and args.looks == "own" else ""
    return tag + ("-warm" if args.start_from else "")


def gpu_memory_gb(device):
    """(in use, held from the GPU) at the most so far, in GB; None where there is no GPU.  What is held is what
    another program on the same GPU, such as a reading on the way, cannot have."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30, torch.cuda.max_memory_reserved(device) / 2**30


def free_for_a_reading(device):
    """Give back to the GPU what is held and not in use: a reading is another program on the same GPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def memory_note(device):
    """The end of a line of the log: the GPU memory so far, or nothing where there is no GPU."""
    most = gpu_memory_gb(device)
    return "" if most is None else f"  GPU {most[0]:.1f} GB in use, {most[1]:.1f} held at most"


def start_from(path, encoder, head, device):
    """Put the weights a stage D run saved into `encoder` and `head`, which must be of the same make (the same
    released model, a head with the same parts).  Returns {"path", "arm", "update"} of what was loaded."""
    state = torch.load(path, map_location=device, weights_only=True)
    if bool(state["timed"]) != bool(encoder.takes_frame_times):
        raise SystemExit(f"{path} was saved by an arm with timed={state['timed']}: not the make of this arm")
    try:
        encoder.load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
    except RuntimeError as error:
        raise SystemExit(f"{path} does not fit this arm's encoder and head: {str(error).splitlines()[0]}")
    return {"path": os.path.abspath(path), "arm": str(state["arm"]), "update": int(state["update"])}


def write_whole(path, write):
    """`write(handle)` into a file beside `path` that is then given its name: whatever cuts the run off, `path` is
    the old file or the new one, whole."""
    part = path + ".part"
    with open(part, "wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())  # on the disk before it has the name
    os.replace(part, path)


def write_json(path, value):
    write_whole(path, lambda handle: handle.write(json.dumps(value, indent=1, allow_nan=False).encode()))


def save(path, encoder, head, update, arm):
    state = {
        "encoder": encoder.state_dict(),
        "head": head.state_dict(),
        "update": int(update),
        "arm": arm,
        "timed": bool(encoder.takes_frame_times),
    }
    write_whole(path, lambda handle: torch.save(state, handle))


def constants():
    """What a run goes by that is set in the code and is no argument."""
    return {
        "gaps_s": video.GAPS_S,
        "reference_s": video.REFERENCE_S,
        "horizons_s": video.HORIZONS_S,
        "step_horizons": video.STEP_HORIZONS,
        "crop_scale": video.CROP_SCALE,
        "regulariser_per_frame": stage_a.REGULARISER_PER_FRAME,
        "difference_weight": DIFFERENCE_WEIGHT,
        "read_pairs": READ_PAIRS,
    }


def one_run_at_a_time(folder):
    """An open file whose lock is this run's until the file is let go of, by this process and by those it began.
    Refused while another holds it: two runs in one folder would write over each other's files."""
    os.makedirs(os.path.dirname(os.path.abspath(folder)), exist_ok=True)
    handle = open(os.path.normpath(folder) + ".lock", "a")  # beside the folder, which holds a run's files alone
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(
            f"another run is at work in {folder}, or a reading that one began: look with `ps aux | grep -E "
            "'stage_d|input_format_study'` and wait for it to end, or stop it"
        )
    except OSError as error:
        handle.close()
        raise SystemExit(f"{handle.name} cannot be locked on this disk ({error}): give an --out on another")
    return handle


def settings_of(args, device, paths=None):
    """What must be the same for a run to go on: every argument but `FREE_TO_DIFFER`, what the arm is, what is set in
    the code, the kind of device, and the videos (the sampler draws their numbers in the list)."""
    setting = setting_of(args)
    others = () if "changes" in setting else OF_CHANGES  # so that what D1 to D10 were run with reads as it did
    said = {key: value for key, value in vars(args).items() if key not in (*FREE_TO_DIFFER, *others)}
    said.update({key: os.path.abspath(said[key]) for key in PATHS if said.get(key)})
    said.update(setting=setting, constants=constants(), device=device.type)
    if "changes" in setting:
        said["constants_of_changes"] = kept.constants()
    if setting.get("more_views"):
        said["more_views"] = video.MORE_VIEWS
    if paths is not None:
        said["list_of_videos"] = [len(paths), hashlib.sha256("\n".join(paths).encode()).hexdigest()]
    return json.loads(json.dumps(without_nan(said)))  # as it is when read back


def refuse_other_settings(then, settings, folder):
    other = [key for key in sorted({*then, *settings}) if then.get(key) != settings.get(key)]
    if other:
        said = "; ".join(f"{key} was {then.get(key)!r} and is {settings.get(key)!r}" for key in other)
        raise SystemExit(f"--resume: not the settings {folder} was run with: {said}")


def already_ended(folder, settings):
    """The report of the run in `folder` if it has ended, else None.  Refused if its settings were others: to say that
    a run has ended is to say that this one has."""
    try:
        with open(os.path.join(folder, "report.json")) as handle:
            report = json.load(handle)
    except FileNotFoundError:
        return None
    if os.path.isfile(os.path.join(folder, CONTINUE)) or not report.get("ended"):
        return None
    if "settings" not in report:
        raise SystemExit(f"--resume: the run in {folder} has ended, from before a run could go on: see its report")
    refuse_other_settings(report["settings"], settings, folder)
    return report


def to_go_on_from(folder, settings, log):
    """The update a run that was cut off left off at in `folder`, or None where there is nothing to go on from.  The
    weights themselves are read later (`take_up`), once the workers of the loader have been begun: a worker keeps what
    is open when it is begun, for as long as it lives."""
    path = os.path.join(folder, CONTINUE)
    if not os.path.isfile(path):
        if glob.glob(os.path.join(folder, "weights_*.pt")):
            raise SystemExit(
                f"--resume: {folder} holds weights and no {CONTINUE}: that run cannot be gone on with; give another "
                "--out, or --overwrite to write over it"
            )
        log(f"--resume: nothing in {folder} to go on from; the run begins")
        return None
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)  # its tensors stay on the disk
    refuse_other_settings(json.loads(state["settings"]), settings, folder)
    return int(state["update"])


def take_up(folder, encoder, head, optimizer, scaler):
    """Put what a run that was cut off left in `folder` into its parts, and give back the rest of it.  Nothing is
    left pointing into the file: an optimiser takes over those tensors it is given that are where they should be (the
    step counts, which stay on the CPU), and the file, long since replaced, would stay on the disk as long as they."""
    state = torch.load(os.path.join(folder, CONTINUE), map_location="cpu", weights_only=True, mmap=True)
    encoder.load_state_dict(state["encoder"])
    head.load_state_dict(state["head"])
    optimizer.load_state_dict(state["optimizer"])
    for its in optimizer.state.values():
        # one on the GPU was copied there, and has nothing to do with the file
        on_the_cpu = {key: v for key, v in its.items() if torch.is_tensor(v) and v.device.type == "cpu"}
        its.update({key: value.clone() for key, value in on_the_cpu.items()})
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["random"]["cpu"].clone())
    if torch.cuda.is_available() and state["random"]["cuda"]:
        torch.cuda.set_rng_state_all([one.clone() for one in state["random"]["cuda"]])
    rest = {key: json.loads(state[key]) for key in ("report", "window", "by_length")}
    rest["by_length"] = {int(length): its for length, its in rest["by_length"].items()}  # JSON's names are text
    return {**rest, "seconds": state["seconds"], "waited": state["waited"]}


def let_go_of_the_lock(like, worker=None):
    """For a worker of the loader: close the lock of the run where it was handed down (`like`: number, device and
    inode of the file).  A run that is killed is then gone with its lock, though a worker may hang on a video."""
    number, device, inode = like
    try:
        its = os.fstat(number)
    except OSError:
        return  # a worker that was not forked has none of it
    if (its.st_dev, its.st_ino) == (device, inode):
        os.close(number)


def reading_already_taken(folder, update):
    """The reading at `update` if the run took it before it was cut off, else None.  report.json is written after a
    reading and `continue.pt` before it.  One at update 0 is taken again (the file can be that of a run written
    over), and so is one with a number missing."""
    try:
        with open(os.path.join(folder, "report.json")) as handle:
            last = dict(json.load(handle)["along"][-1])
    except (OSError, ValueError, KeyError, IndexError):
        return None
    if not update or last.pop("update", None) != update:
        return None
    parts = [last, last["in_a_clip"]] if "in_a_clip" in last else [last]
    numbers = [value for part in parts for key in ("sensitivity", "share") for value in part.get(key, {}).values()]
    return None if any(value is None for value in numbers) else last


def tracking_already_taken(folder, update):
    """The trackings up to `update` that a run wrote before it was cut off or paused: as `reading_already_taken`."""
    try:
        with open(os.path.join(folder, "report.json")) as handle:
            its = json.load(handle).get("tracking", [])
        return [one for one in its if one["update"] <= update and one["J&F"] is not None]
    except (OSError, ValueError, KeyError, AttributeError):
        return []


def mean_sensitivity(reading, pairs=READ_PAIRS):
    return float(np.mean([reading["sensitivity"][str(pair)] for pair in pairs]))


def fallen(first, now, by):
    """Whether the sensitivity read now is `by` or more under the first reading's.  A reading that is not a
    number counts as fallen: a run does not go on without the rule that is there to stop it."""
    fall = mean_sensitivity(first) - mean_sensitivity(now)
    return not math.isfinite(fall) or fall >= by


def read_report(path, layout="alone"):
    """{"sensitivity": {pair: value}, "share": {pair: value}} from a file the
    point-track command wrote; a value that is not a number is NaN."""
    with open(path, "r") as handle:
        report = json.load(handle)
    if report.get(layout) is None:
        raise KeyError(f"{path} has no reading of the layout {layout!r}")
    fitted = report[layout]["readout"]
    out = {"sensitivity": {}, "share": {}}
    for pair, entry in fitted.items():
        for key in out:
            value = entry[key]["value"]
            out[key][str(pair)] = float("nan") if value is None else float(value)
    return out


class PointTrackReading:
    """Runs the point-track test on saved weights by its own command, in a
    process of its own, and reads the file it writes."""

    def __init__(self, levjepa, tapvid, out, videos=40, every=12, size=256, run=subprocess.run, in_a_clip=False):
        self.levjepa, self.tapvid, self.out = levjepa, tapvid, out
        self.videos, self.every, self.size, self.run = int(videos), int(every), int(size), run
        self.in_a_clip = bool(in_a_clip)  # also the token last in a clip of four frames, for a run shown such clips

    def command(self, weights, update):
        layouts = ["alone", "past", "--past-tokens", str(READ_CLIP_TOKENS)] if self.in_a_clip else ["alone"]
        return [
            sys.executable, "-m", "evals.input_format_study.run", "pointtrack",
            "--levjepa", self.levjepa, "--levjepa-weights", weights, "--tapvid", self.tapvid,
            "--anchor", "last", "--layouts", *layouts, "--every", str(self.every), "--size", str(self.size),
            "--max-videos", str(self.videos), "--tag", f"update{update:06d}", "--out", self.out,
        ]  # fmt: skip

    def __call__(self, weights, update):
        started = time.time()
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(self.out, f"update{update:06d}.log"), "w") as log:
            done = self.run(self.command(weights, update), stdout=log, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise RuntimeError(f"the point-track reading at update {update} failed: see {log.name}")
        found = glob.glob(os.path.join(self.out, f"g0_pointtrack_*_update{update:06d}.json"))
        if len(found) != 1:
            raise RuntimeError(f"the reading at update {update} wrote {len(found)} files, expected 1: {found}")
        reading = read_report(found[0])
        if self.in_a_clip:
            reading["in_a_clip"] = read_report(found[0], "past")
        return {**reading, "seconds": time.time() - started, "file": found[0]}


class TrackingReading:
    """Object tracking on DAVIS with saved weights, by its own command: J&F in hundredths.  Whether things still look
    as they did shows here and not in the point-track test."""

    def __init__(self, levjepa, davis, out, run=subprocess.run):
        self.levjepa, self.davis, self.out, self.run = levjepa, davis, out, run

    def __call__(self, weights, update):
        out = os.path.join(self.out, f"tracking{update:06d}")
        os.makedirs(out, exist_ok=True)
        command = [
            sys.executable, "-m", "evals.video_tracking_frozen.eval", "--davis", self.davis, "--out", out,
            "--levjepa", self.levjepa, "--levjepa-weights", weights,
        ]  # fmt: skip
        with open(out + ".log", "w") as log:
            done = self.run(command, stdout=log, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise RuntimeError(f"the tracking at update {update} failed: see {log.name}")
        found = glob.glob(os.path.join(out, "**", "davis_*.json"), recursive=True)
        if len(found) != 1:
            raise RuntimeError(f"the tracking at update {update} wrote {len(found)} files, expected 1: {found}")
        with open(found[0]) as handle:
            return 100 * float(json.load(handle)["summary"]["all"]["J&F"])


def motion_batch(folder, batch, spread, begin):
    """The examples and the scale the size of motion is read with, the same through a run: kept in its folder."""
    path = os.path.join(folder, "motion_batch.pt")
    if begin and os.path.isfile(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    few = {key: value[:16].cpu().clone() for key, value in batch.items() if key != "passed_over"}
    its = {"batch": few, "spread": spread.cpu().clone()}
    write_whole(path, lambda handle: torch.save(its, handle))
    return its


def train(
    args, encoder, head, batches, device, dtype=None, read=None, log=print, settings=None, go_on=None, original=None,
    track=None, motion=None,
):  # fmt: skip
    """Train `encoder` and `head` on `batches` (an iterator of collated
    batches) and return the report.  read(path of saved weights, update) ->
    a reading, or None for no readings.  settings: what a run that goes on
    from this one is checked against.  go_on: the update to go on from, that
    `to_go_on_from` gave; the first of `batches` is then its.  For an arm
    with changes: original, the frozen model it began from; track(path,
    update) -> J&F, every `args.track_every` updates; motion, what
    `motion_batch` gave."""
    setting = setting_of(args)
    grid = args.size // encoder.patch_size
    tokens_per_frame = grid * grid
    released = timed.released_weights(encoder)
    new = list(head.parameters()) + timed.time_path(encoder)
    left_alone = setting.get("follow") == "itself"  # the released weights are never trained
    optimizer = torch.optim.AdamW(
        [{"params": new, "lr": args.lr}, {"params": released, "lr": 0.0}], weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype is torch.float16 and device.type == "cuda")
    report = {"loss": [], "along": [], "ended": None, "kept": []}
    window, by_length, started, waited, begin, taken = {}, {}, time.time(), 0.0, go_on or 0, None
    folder = args.folder
    os.makedirs(folder, exist_ok=True)
    if go_on is not None:
        left = take_up(folder, encoder, head, optimizer, scaler)
        report, window, by_length, waited = (left[key] for key in ("report", "window", "by_length", "waited"))
        report.setdefault("went_on_at", []).append(begin)
        started = time.time() - left["seconds"]
        taken = reading_already_taken(folder, begin)
        tracked = tracking_already_taken(folder, begin)
        if tracked:
            report["tracking"] = tracked

    def write():
        write_json(os.path.join(folder, "report.json"), without_nan(report))

    def save_to_go_on(update):
        """Before the weights and the reading of this update: a run cut off in either goes on from here."""
        everything = {
            "update": int(update),
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "random": {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            # as text: nothing but numbers and names is read back, whatever kind of number was put in
            "report": json.dumps(report),
            "window": json.dumps(window, default=float),
            "by_length": json.dumps(by_length, default=float),
            "seconds": time.time() - started,
            "waited": waited,
            "settings": json.dumps(settings or {}),
        }
        write_whole(os.path.join(folder, CONTINUE), lambda handle: torch.save(everything, handle))

    def save_and_read(update, taken=None):
        """Save, read (or use the reading already taken), and say whether the run is to stop."""
        path = os.path.join(folder, f"weights_{update:06d}.pt")
        if go_on is None or update != begin:  # else it is what the run goes on from
            save_to_go_on(update)
        save(path, encoder, head, update, args.arm)
        stop = False
        if read is not None:
            free_for_a_reading(device)
            reading = taken or read(path, update)
            report["along"].append({"update": update, **reading})
            pairs = ", ".join(
                f"{pair}: {reading['sensitivity'][pair]:.2f} / {reading['share'][pair]:+.2f}"
                for pair in sorted(reading["sensitivity"], key=int)
            )
            log(f"  reading at update {update} (sensitivity / share by pair): {pairs}; {reading['seconds']:.0f} s")
            if "in_a_clip" in reading:
                clip = reading["in_a_clip"]
                pairs = ", ".join(
                    f"{pair}: {clip['sensitivity'][pair]:.2f} / {clip['share'][pair]:+.2f}"
                    for pair in sorted(clip["sensitivity"], key=int)
                )
                log(f"  the same at the end of a clip of {2 * READ_CLIP_TOKENS} frames: {pairs}")
            stop = fallen(report["along"][0], reading, args.stop_fall)
        if motion is not None and update not in [one["update"] for one in report.get("motion", [])]:
            its = {key: value.to(device) for key, value in motion["batch"].items()}
            shown = video.views(its)
            if setting.get("follow") == "itself":  # the reference view cannot change: the end of the drawn one is read
                shown = (None, None, shown[0][:, :, -2:], shown[1][:, -2:], None)
            size, over = kept.motion_size(encoder, tokens_of, shown, motion["spread"].to(device), tokens_per_frame)
            report.setdefault("motion", []).append({"update": update, "size": size, "over_spread": over})
            first = report["motion"][0]
            log(
                f"  size of motion in the raw tokens at update {update}: {size:.4f} "
                f"({size / first['size']:.2f} of the first), over their spread {over:.4f} "
                f"({over / first['over_spread']:.2f} of the first)"
            )
        every = getattr(args, "track_every", 0)
        if track is not None and update and (update % every == 0 or update == args.steps):
            if update not in [one["update"] for one in report.get("tracking", [])]:
                write()  # the reading just taken is not to be lost to what comes next
                free_for_a_reading(device)
                try:
                    report.setdefault("tracking", []).append({"update": update, "J&F": track(path, update)})
                    log(f"  tracking on DAVIS at update {update}: J&F {report['tracking'][-1]['J&F']:.1f}")
                except Exception as error:  # nothing goes by it, and it can be had later from the weights
                    log(f"  no tracking at update {update}: {error}")
        keep = update == 0 or update % args.keep_every == 0 or update == args.steps or stop
        if keep:
            report["kept"].append(path)
        else:
            os.remove(path)
        write()
        return stop

    def stopped_at(done):
        report["ended"] = (
            f"stopped at update {done}: sensitivity {mean_sensitivity(report['along'][-1]):.2f} against "
            f"{mean_sensitivity(report['along'][0]):.2f} before the first update, a fall of "
            f"{args.stop_fall} or more"
        )
        if not math.isfinite(mean_sensitivity(report["along"][-1])):
            report["ended"] = f"stopped at update {done}: the sensitivity read is not a number"
        log(report["ended"])

    encoder.train()
    head.train()
    for p in released:
        p.requires_grad_(begin > args.freeze and not left_alone)  # at --freeze itself the loop does it
    if save_and_read(begin, taken):
        if begin == 0:
            if not math.isfinite(mean_sensitivity(report["along"][0])):
                raise RuntimeError("the first reading is not a number: the rule that stops a run could not be read")
            raise RuntimeError("the first reading cannot be under itself")
        if begin < args.steps:
            stopped_at(begin)
    several = len(getattr(args, "lengths", None) or (2,)) > 1
    if begin == 0:
        started = time.time()
    for update in range(begin, begin if report["ended"] else args.steps):
        asked = time.time()
        batch = {key: value.to(device, non_blocking=True) for key, value in next(batches).items()}
        waited += time.time() - asked
        if update == args.freeze and not left_alone:
            for p in released:
                p.requires_grad_(True)
        for group, rate in zip(optimizer.param_groups, rates(update, args)):
            group["lr"] = rate
        if left_alone:  # they have no gradient and would not move; nor is there a rate for them to move at
            optimizer.param_groups[1]["lr"] = 0.0
        optimizer.zero_grad(set_to_none=True)
        with_still = "looks" in setting.get("changes", ()) or left_alone or setting.get("still_clips", False)
        still = with_still and kept.is_still(update, args.seed + update)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            parts = loss_parts(
                encoder, head, batch, tokens_per_frame, setting, args.seed + update, weighed_as=args.batch,
                still=still, original=original,
            )  # fmt: skip
        total = total_of(parts, setting, update, args.ramp, args.freeze)
        values = {name: float(value.detach()) for name, value in parts.items()}
        values["total"] = float(total.detach())
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"a term is not a number at update {update}: {values}")
        if setting.get("changes") and update >= args.freeze and not left_alone:
            before = [one for one in report.get("pulls", []) if one["still"] == still]
            # at the first update of its kind that trains the released weights, and once for every save after it
            if update - args.freeze >= args.save_every * len(before):
                its = pulls(parts, setting, update, args, encoder, scaler)
                report.setdefault("pulls", []).append({"update": update, "still": still, **its})
                log(f"  pull of each term at the released weights, update {update}{' (still clips)' * still}: "
                    + ", ".join(f"{name} {value:.3g}" for name, value in its.items()))  # fmt: skip
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(new + released, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if still:  # beside the others and not among them: nothing moves in it, and less is asked
            values = {"still_" + key: value for key, value in values.items()}
        for key, value in values.items():
            window[key] = window.get(key, 0.0) + value
            window["#" + key] = window.get("#" + key, 0) + 1  # not every update has every term
        length = batch["frames"].shape[1] - 2
        if not still:
            seen = by_length.setdefault(length, {"n": 0, "rate": 0.0, "prediction": 0.0, "regulariser": 0.0})
            seen["n"] += 1
            for name in ("rate", "prediction", "regulariser"):
                seen[name] += values[name]
        if "passed_over" in batch:
            count_passed_over(report, length, batch["passed_over"])
        # what the update held is let go before anything else is done: a reading is another program on this GPU
        optimizer.zero_grad(set_to_none=True)
        del batch, parts, total
        done = update + 1
        if done % args.log_every == 0:
            mean = {key: value / window["#" + key] for key, value in window.items() if key[0] != "#"}
            spent = time.time() - started
            report["loss"].append({"update": done, **mean, "seconds": spent, "seconds_waiting_for_frames": waited})
            if encoder.in_layers is not None:  # it falls where 16 bits held no gradient and the update was passed over
                report["loss"][-1]["loss_scale"] = scaler.get_scale()
                log(f"  loss scale {scaler.get_scale():g}")
            no = float("nan")  # a term that none of these updates had
            mean = {**dict.fromkeys(("rate", "rate_frame_mean", "rate_rest", "prediction", "regulariser"), no), **mean}
            log(
                f"update {done:5d}  rate {mean['rate']:.4f} (frame mean {mean['rate_frame_mean']:.4f}, rest "
                f"{mean['rate_rest']:.4f})  prediction {mean['prediction']:.4f}  "
                + (f"difference {mean['difference']:.4f}  " if "difference" in mean else "")
                + f"regulariser {mean['regulariser']:.4f}  {spent / done:.2f} s an update "
                f"({waited / done:.2f} waiting for frames)" + memory_note(device)
            )
            if setting.get("changes"):
                its = [name for name in ("rate_plain", "tokens", "fill", "looks") if name in mean]
                log(
                    "  "
                    + "  ".join(f"{name} {mean[name]:.4f}" for name in its)
                    + "  still clips: "
                    + ", ".join(
                        f"{name} {mean['still_' + name]:.4f}"
                        for name in ("rate", "tokens", "looks", "regulariser")
                        if "still_" + name in mean
                    )
                )
            if several:
                # a mean over views of every length hides a length that does not come down; and the regulariser of
                # a batch of fewer examples cannot come as low (what is left of it on Gaussian tokens goes as 1 / B)
                parted = {
                    str(n): {"n": of["n"], **{name: of[name] / of["n"] for name in of if name != "n"}}
                    for n, of in sorted(by_length.items())
                }
                report["loss"][-1]["by_length"] = parted
                log(
                    "  by frames of the view, rate / prediction / regulariser (updates): "
                    + "  ".join(
                        f"{n}: {p['rate']:.4f} / {p['prediction']:.4f} / {p['regulariser']:.4f} ({p['n']})"
                        for n, p in parted.items()
                    )
                )
            window, by_length = {}, {}
        if done % args.save_every == 0 or done == args.steps:
            if save_and_read(done) and done < args.steps:
                stopped_at(done)
                break
            if done == getattr(args, "pause_at", None) and done < args.steps:
                return report  # not ended: --resume goes on from here
    if report["ended"] is None:
        report["ended"] = f"ran its {args.steps} updates"
        if report["along"] and not math.isfinite(mean_sensitivity(report["along"][-1])):
            report["ended"] += "; the last sensitivity read is not a number"
    report["seconds"] = time.time() - started
    write()
    return report


def build_encoder(args, setting, device, log):
    """(encoder, token width, name) for the arm."""
    if args.toy:
        model = timed.SmallReleased(dim=64, patch=8, rotary=setting.get("rotary", False))
        dim, patch, name = 64, 8, "toy"
    else:
        from evals.video_tracking_frozen.external import load_levjepa  # runs the model's own code: see that file

        wrapped, geometry = load_levjepa(args.levjepa)
        if geometry["tubelet_size"] != 1:
            raise SystemExit(f"tokens of {geometry['tubelet_size']} frames: stage D is for a token per frame")
        model, patch = wrapped.model, geometry["patch_size"]
        dim, name = int(model.config.embed_dim), os.path.basename(os.path.normpath(args.levjepa))
    if args.size % patch:
        raise SystemExit(f"--size {args.size} is not a whole number of patches of {patch} px")
    how = dict(timed=setting["timed"], rotary=setting.get("rotary", False), in_layers=setting.get("in_layers", 0))
    encoder = timed.TimedPatchTokens(model, dim, patch, **how).to(device)
    weights = sum(p.numel() for p in encoder.parameters())
    log(
        f"{name}: {weights / 1e6:.1f} M weights, tokens of {dim} numbers, patches of {patch} px, "
        f"timed {setting['timed']}"
    )
    if encoder.in_layers is not None:
        own = sum(p.numel() for p in timed.time_path(encoder))
        others = "the others are not" if setting.get("follow") == "itself" else "and so are the others, slowly"
        log(f"  {own / 1e6:.1f} M of them are trained, beside {len(encoder.in_layers.up)} layers; {others}")
    return encoder, dim, name


def build_parser():
    parser = argparse.ArgumentParser(description="stage D: the three terms on a released encoder, no teacher")
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--levjepa", help="folder of a downloaded LeVJEPA model")
    source.add_argument("--toy", action="store_true", help="a small model from random weights: checks the command")
    frames = parser.add_mutually_exclusive_group(required=True)
    frames.add_argument("--videos", help="list of training videos, one `path label` a line (V-JEPA's form)")
    frames.add_argument("--rendered", action="store_true", help="frames of stage A's rendered world: with --toy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--lengths", type=int, nargs="+",
        help="frames the drawn view can have, one length a batch (default: the arm's own; two for an arm with none)",
    )  # fmt: skip
    parser.add_argument(
        "--start-from",
        help="weights a stage D run saved: begin from them and not from the released model (the folder gets -warm)",
    )
    parser.add_argument(
        "--without", nargs="+", choices=kept.CHANGES, help="arm D11: leave these of its changes out (see kept.py)"
    )
    parser.add_argument(
        "--looks", choices=("released", "own"), default="released",
        help="arm D11: single and still pictures are held to a frozen copy of the released model, or, with no copy, "
        "still ones to the run's own answer",
    )  # fmt: skip
    parser.add_argument("--davis", help="arm D11: the DAVIS folder, for tracking on the way")
    parser.add_argument("--track-every", type=int, default=3000, help="arm D11, --davis: updates between trackings")
    parser.add_argument("--overwrite", action="store_true", help="write into a folder that holds a run's weights")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=f"go on with a run that was cut off, from its {CONTINUE}: the same command with this added; with "
        "nothing to go on from the run begins, and one that has ended is left as it is",
    )
    parser.add_argument(
        "--pause-at", type=int,
        help="stop after this update, saved and read; the same command with --resume and without this goes on",
    )  # fmt: skip
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch", type=int, default=16, help="moments per update of two-frame views; fewer of longer")
    parser.add_argument("--size", type=int, default=224, help="pixels a side: LeVJEPA was trained at 224")
    parser.add_argument("--lr", type=float, default=2e-4, help="of the new parts")
    parser.add_argument(
        "--encoder-lr-scale", type=float,
        help=f"released weights: this share of --lr (default: the arm's own, or {ENCODER_LR_SCALE})",
    )  # fmt: skip
    parser.add_argument(
        "--freeze", type=int,
        help=f"updates before the released weights are trained (default {FREEZE}; 0 with --start-from)",
    )  # fmt: skip
    parser.add_argument(
        "--ramp", type=int, help=f"updates the rate term is brought in over (default {RAMP}; 0 with --start-from)"
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=256, help="width of the linear map the terms act on")
    parser.add_argument("--dtype", default="float16", choices=sorted(preflight.DTYPES), help="autocast on a GPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--keep-every", type=int, default=1500, help="saved weights kept; the others are removed")
    parser.add_argument("--tapvid", help="point-track videos (a folder `tapvid.py --unpack` wrote): for the readings")
    parser.add_argument("--read-videos", type=int, default=40, help="videos of a reading on the way")
    parser.add_argument("--read-every", type=int, default=12, help="a reading uses labels at every Nth frame")
    parser.add_argument("--read-size", type=int, default=256, help="pixels a side of a reading, as gate B1")
    parser.add_argument("--stop-fall", type=float, default=0.15, help="fall of sensitivity that stops the run")
    return parser


def main(argv=None, log=None, read=None):
    held = []  # the lock of the folder, let go of however the run ends
    try:
        return run(argv, log, read, held)
    finally:
        for handle in held:
            handle.close()  # not unlocked by hand: a reading that outlives the run would lose the lock with it


def run(argv, log, read, held):
    log = log or (lambda *a: print(*a, flush=True))
    args = build_parser().parse_args(argv)
    if args.rendered and not args.toy:
        raise SystemExit("--rendered frames are 64 px of a made-up world: with --toy only")
    if args.tapvid and args.toy:
        raise SystemExit("--tapvid: the readings load the released model; not with --toy")
    if min(args.batch, args.steps, args.save_every, args.keep_every, args.log_every) < 1 or args.batch < 2:
        raise SystemExit("--batch: 2 or more; --steps, --save-every, --keep-every, --log-every: 1 or more")
    if args.pause_at is not None and (args.pause_at < 1 or args.pause_at % args.save_every):
        raise SystemExit("--pause-at: a whole number of --save-every, at which a run is saved")
    if args.toy and args.rendered:
        args.size = 64
    if "changes" not in ARMS[args.arm] and (args.without or args.davis or args.looks != "released"):
        raise SystemExit(f"--without, --looks and --davis are for an arm with changes, and {args.arm} has none")
    if args.davis and (args.toy or args.track_every < 1 or args.track_every % args.save_every):
        raise SystemExit("--davis: not with --toy, and --track-every a whole number of --save-every")
    args.without = [one for one in kept.CHANGES if one in args.without] if args.without else None
    setting = setting_of(args)
    changes = setting.get("changes", ())
    lengths = tuple(sorted(args.lengths or setting.get("lengths", (2,))))  # one run, whatever order is typed
    if min(lengths) < 2 or len(set(lengths)) != len(lengths):
        raise SystemExit(f"--lengths {list(lengths)}: each two frames or more, and none twice")
    args.lengths = list(lengths)
    # a run begun from saved weights has nothing to wait for: its head is trained and its terms are all in
    # and an arm that follows a teacher has no head to train first and begins at its teacher
    at_once = args.start_from or setting.get("follow")
    if args.encoder_lr_scale is None:
        args.encoder_lr_scale = setting.get("encoder_lr_scale", ENCODER_LR_SCALE)
    args.freeze = (0 if at_once else setting.get("freeze", FREEZE)) if args.freeze is None else args.freeze
    if setting.get("all_foretell") and args.freeze:
        raise SystemExit(f"--freeze {args.freeze}: every view of {args.arm} learns from the first update")
    if setting.get("all_foretell") and not args.encoder_lr_scale > 0:
        raise SystemExit(f"--encoder-lr-scale {args.encoder_lr_scale}: the clear view of {args.arm} would not learn")
    args.ramp = (0 if at_once else RAMP) if args.ramp is None else args.ramp
    if setting.get("follow") and args.looks != "released":
        its = "itself" if setting["follow"] == "itself" else "the released model"
        raise SystemExit(f"--looks {args.looks}: arm {args.arm} follows {its}")
    if args.freeze < 0 or args.ramp < 0:
        raise SystemExit(f"--freeze {args.freeze} --ramp {args.ramp}: 0 or more")
    if lengths != (2,) and setting["on"] != "patches":
        raise SystemExit(f"--lengths: arm {args.arm} acts on the summary token; several lengths are not for it")
    if args.resume and args.overwrite:
        raise SystemExit("--resume goes on with the run in the folder and --overwrite writes over it: one of the two")
    if args.start_from and not os.path.isfile(args.start_from):
        raise SystemExit(f"--start-from {args.start_from}: no such file")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = preflight.DTYPES[args.dtype] if device.type == "cuda" else None
    paths = None if args.rendered else video.read_list(args.videos)
    torch.manual_seed(args.seed)
    log(f"arm {args.arm} ({PURPOSE[args.arm]}), seed {args.seed}; drawn views of {list(lengths)} frames")
    several = lengths != (2,)  # an arm of two frames draws exactly what it drew before there were lengths
    more = video.MORE_VIEWS if setting.get("more_views") else None
    batch_by_length = {length: video.batch_of(length, args.batch, more) for length in lengths}
    if several:
        sizes = ", ".join(f"{length}: {size}" for length, size in batch_by_length.items())
        log(
            f"  examples a batch, by frames of the view: {sizes} (as many as make no more frames than {args.batch} "
            f"views of two frames, and 2 at least); the regulariser is weighed as in a batch of {args.batch}"
        )
    if more:
        log("  drawn views of a moment, by their frames: " + ", ".join(f"{n}: {1 + more.get(n, 0)}" for n in lengths))
    if "changes" in setting:
        held_to = f"; looks {args.looks}" if "looks" in changes else ""
        log(f"  changes: {', '.join(changes) or 'none: this is D10'}{held_to}")
    encoder, dim, name = build_encoder(args, setting, device, log)
    original = None
    if setting.get("follow") is True or "looks" in changes and args.looks == "released":  # before anything is read in
        original = copy.deepcopy(encoder).eval().requires_grad_(False)
    grid = args.size // encoder.patch_size
    head = build_head(dim, grid, args.width, args.size, encoder.patch_size, setting, small=args.toy).to(device)
    args.folder = os.path.join(args.out, f"{name}-{args.arm}-seed{args.seed}" + folder_tag(args, setting, lengths))
    held.append(one_run_at_a_time(args.folder))
    settings, go_on = settings_of(args, device, paths), None
    if args.resume:
        report = already_ended(args.folder, settings)
        if report is not None:
            log(f"--resume: the run in {args.folder} has ended ({report['ended']}); nothing is done")
            return report
        go_on = to_go_on_from(args.folder, settings, log)
    elif args.overwrite:
        for left in (CONTINUE, "report.json"):  # else --resume could go on with the run that is written over
            if os.path.isfile(os.path.join(args.folder, left)):
                os.remove(os.path.join(args.folder, left))
    elif glob.glob(os.path.join(args.folder, "weights_*.pt")):
        raise SystemExit(
            f"{args.folder} holds the weights of a run already: give another --out, or --overwrite to write over "
            "them, or --resume to go on with a run that was cut off"
        )
    for part in glob.glob(os.path.join(args.folder, "*.part")):
        os.remove(part)  # half a file, of a run that was cut off as it wrote it: no run is at work here now but this
    begin = go_on or 0
    gone = min(begin, args.steps - 1)  # batches not asked for again; one is always needed, for the check below

    generator = torch.Generator().manual_seed(1000 + args.seed)
    if args.rendered:

        def forever():
            step = 0
            while True:
                length = video.drawn_length(lengths, step, generator, args.batch, more) if several else 2
                yield video.rendered(
                    batch_by_length[length], generator, setting["horizon"], length=length, uneven="gaps" in changes,
                    more=(more or {}).get(length, 0),
                )  # fmt: skip
                step += 1

        batches, frames = forever(), "the rendered world of stage A"
        for _ in range(gone):
            next(batches)
    else:
        # a run that goes on draws other moments than those of its first updates, which a worker would else repeat
        dataset = video.VideoMoments(
            paths, args.size, setting["horizon"], seed=args.seed + 1_000_003 * begin, uneven="gaps" in changes,
            more=more,
        )  # fmt: skip
        how = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
        if args.workers:
            its = os.fstat(held[0].fileno())
            how["worker_init_fn"] = functools.partial(let_go_of_the_lock, (held[0].fileno(), its.st_dev, its.st_ino))
        if several:
            by_length = video.BatchesOfOneLength(len(dataset), args.batch, args.steps, lengths, generator, more)
            by_length = video.AfterTheFirst(by_length, gone) if gone else by_length
            loader = torch.utils.data.DataLoader(dataset, batch_sampler=by_length, **how)
        else:
            sampler = torch.utils.data.RandomSampler(
                dataset, replacement=True, num_samples=args.steps * args.batch, generator=generator
            )
            sampler = video.AfterTheFirst(sampler, gone * args.batch) if gone else sampler
            how.update(batch_size=args.batch, sampler=sampler, drop_last=True)
            loader = torch.utils.data.DataLoader(dataset, **how)
        batches, frames = iter(loader), f"{len(paths)} videos of {os.path.abspath(args.videos)}"
    log(f"frames: {frames}; autocast {args.dtype if dtype is not None else 'off'}; device {device}")

    first = next(batches)
    apart = starts_as_released(encoder, first, device)
    log(f"told the times, the encoder differs from the released one by {apart:.2e} at most before training")
    if apart > 1e-4:
        raise SystemExit("the encoder does not start as the released one: nothing is trained")
    if getattr(encoder, "rotary", False):
        moved = starts_as_released(encoder, first, device, own_step=False)
        log(f"  at its own step of {timed.FRAME_S:g} s, that is; at those drawn {moved:.2e}: attention goes by them")
        if not moved > 1e-4:
            raise SystemExit("the times drawn change nothing in the attention of the encoder: nothing is trained")
    if setting.get("follow") == "itself":
        off = float((first["reference_s"].float() / timed.FRAME_S).log2().abs().max())
        if off > 0.03:  # it is told that these are at its own step: videos of 24 frames a second, 3 frames apart
            raise SystemExit(f"the reference views are {off:.2f} octaves from the model's own step of 1/8 s")
    started_from = None
    if args.start_from:
        started_from = start_from(args.start_from, encoder, head, device)
        log(f"begins from {args.start_from}: arm {started_from['arm']} at update {started_from['update']}")
        log(
            f"  the released weights wait {args.freeze} updates and the rate term comes in over {args.ramp} "
            "(0 and 0 for a run begun from weights, where --freeze and --ramp do not say otherwise)"
        )

    if go_on is not None:
        log(f"goes on from update {begin} of {args.steps}, where the run in {args.folder} was cut off")
    motion = None
    if "changes" in setting:
        noise = noise_of_training(encoder, first, device)
        log(f"in training mode the encoder differs from itself in evaluation by {noise:.2e} at most (0: none dropped)")
        if noise > 1e-4 and setting.get("follow") == "itself":
            raise SystemExit("the encoder drops something at random, and would be held to an answer with noise in it")
        spread = spread_at_first(encoder, first, device, dtype)
        if go_on is None and hasattr(head, "spread"):  # one that goes on has its own, saved with the head
            head.spread.copy_(spread)
        os.makedirs(args.folder, exist_ok=True)
        motion = motion_batch(args.folder, first, spread, begin)

    def with_the_first():
        yield first
        yield from batches

    if read is None and args.tapvid:
        read = PointTrackReading(
            args.levjepa, args.tapvid, os.path.join(args.folder, "readings"), args.read_videos, args.read_every,
            args.read_size, in_a_clip=several,
            run=functools.partial(subprocess.run, pass_fds=[handle.fileno() for handle in held]),  # it holds the lock
        )  # fmt: skip
    track = None
    if args.davis:
        track = TrackingReading(
            args.levjepa, args.davis, os.path.join(args.folder, "readings"),
            run=functools.partial(subprocess.run, pass_fds=[handle.fileno() for handle in held]),
        )  # fmt: skip
    report = train(
        args, encoder, head, with_the_first(), device, dtype, read, log, settings, go_on, original, track, motion
    )
    if report["ended"] is None:
        log(f"paused at update {args.pause_at} of {args.steps}, in {args.folder}: --resume goes on from there")
        return report
    for length, counts in sorted(report.get("passed_over", {}).items(), key=lambda item: int(item[0])):
        if several or counts["too_short"] or counts["unreadable"]:
            log(
                f"views of {length} frames: {counts['examples']} examples; videos that gave way to another: "
                f"{counts['too_short']} too short for what was drawn, {counts['unreadable']} unreadable"
            )
    most = gpu_memory_gb(device)
    if most is not None:
        log(f"most GPU memory at once: {most[0]:.1f} GB in use, {most[1]:.1f} GB held")
    report = {
        "arm": args.arm,
        "purpose": PURPOSE[args.arm],
        "setting": setting,
        "lengths": list(lengths),
        "batch_by_length": {str(length): size for length, size in batch_by_length.items()},
        "started_from": started_from,
        "arguments": {key: value for key, value in vars(args).items()},
        "constants": constants(),
        "settings": settings,
        "encoder": name,
        "frames": frames,
        "differs_from_released_before_training": apart,
        "most_gpu_memory_gb": None if most is None else {"in_use": most[0], "held": most[1]},
        **report,
    }
    write_json(os.path.join(args.folder, "report.json"), without_nan(report))
    os.remove(os.path.join(args.folder, CONTINUE))  # it has ended: nothing to go on from
    log(f"{report['ended']}; written to {args.folder}")
    return report


if __name__ == "__main__":
    main()
