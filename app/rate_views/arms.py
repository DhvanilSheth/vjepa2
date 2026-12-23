# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The arms of stage A (V3_STRING/TEACHER_FREE_DESIGN.md, section 8) and the
loss of one training step.

One step draws scenes, a gap for each, and a horizon for each, and shows the
encoder three views of every scene:

  drawn      the moment at the drawn gap;
  reference  the same moment at the reference gap;
  later      the single frame a horizon after the moment.

Where the moment sits in time depends on the kind of encoder (section 5 of
the design).  A token per frame is causal, so the two views END on the same
frame, at time 0: (-gap, 0).  A token of two frames is anchored on its first
frame: (0, gap).  The later frame is at time `horizon` either way.

What differs between the arms is in `ARMS` and nowhere else.

Arms A8 and A9 add a difference term, after DISReg of MotionJEPA (arXiv
2609.23881): a second small encoder embeds one frame less another, and a
second predictor gives that embedding from the encoder's tokens.  A frame
less another holds only what changed, so the term rewards motion in the
tokens and nothing else.  Which two frames, and what its predictor is told,
is the whole difference between the two arms:

  "horizon"  the frame a horizon after the moment, less the moment's anchor
             frame; from the tokens of the moment; the predictor is told the
             horizon in seconds and not the gap.  The move to be found is
             speed x horizon, so the token has to hold the speed (A8).
  "shown"    the second frame the encoder was shown less the first; from
             the tokens of both frames; the predictor is told nothing.  The
             move to be found is the displacement shown.  The published
             form (A9).

A10 and A11 are the two other combinations, so that the form of the term
and what it is added to can be told apart: A10 is A1 with "shown", A11 the
baseline with "horizon" (its later frame is a whole number of the input's
gaps on and its predictor is told that count, as the baseline's own).

A12 is A8 with one thing of the arms of `split.py`, which hold more motion than
A8 from random weights (protocol 11, 2026-12-23): its later view is a moment
too, two frames at the reference gap, the second a horizon after the moment,
so that the token aimed at can hold motion.
"""

import math

import torch
import torch.nn as nn

from app.rate_views import terms, toy, world

REFERENCE_GAP = 1.0 / 8.0  # seconds
GAPS = (1.0 / 48.0, 1.0 / 4.0)  # seconds, log-uniform
HORIZONS = (1.0 / 16.0, 1.0)  # seconds, log-uniform, drawn independently of the gap: a move of 0.5 to 96 px
STEP_HORIZONS = (1, 2, 3, 4)  # the baseline arm: the later frame is this many of the input's own gaps on
REGULARISER_PER_FRAME = 0.1  # weight of SIGReg per frame of the batch: LeWorldModel's 0.1, in LeJEPA's units
DIFFERENCE_WEIGHT = 1.0  # weight of the difference term, as the prediction term; its regulariser as the tokens'

# timed: the encoder is told the times of its frames.  rate, prediction: weights of terms 1 and 2.
# horizon: what the predictor is told, "seconds" or "steps" (a count of the input's own gaps).
# stop_gradient: targets detached.  within_frame: the second part of the regulariser.
# difference (A8 to A12 only): which two frames the difference term is over, "horizon" or "shown".
# later (A12): "moment", the later view has the frame a reference gap before it too.
ARMS = {
    "A1": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A2": dict(timed=False, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A3": dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A4": dict(timed=True, rate=0.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A5": dict(timed=False, rate=0.0, prediction=1.0, horizon="steps", stop_gradient=False, within_frame=True),
    "A6": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=True, within_frame=True),
    "A7": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=False),
}
ARMS["A8"] = dict(ARMS["A1"], difference="horizon")
ARMS["A9"] = dict(ARMS["A5"], difference="shown")
ARMS["A10"] = dict(ARMS["A1"], difference="shown")
ARMS["A11"] = dict(ARMS["A5"], difference="horizon")
ARMS["A12"] = dict(ARMS["A8"], later="moment")
PURPOSE = {
    "A1": "all three terms, the clock given",
    "A2": "all three terms, no clock",
    "A3": "no prediction term: is motion dropped?",
    "A4": "no rate term: does the predictor divide?",
    "A5": "baseline: horizon in steps of the input's gap, no clock, no rate term",
    "A6": "A1 with targets detached",
    "A7": "A1 with the regulariser on frame means only",
    "A8": "A1 and a difference term over the horizon, its predictor told the horizon in seconds",
    "A9": "the baseline and a difference term over the frames shown, its predictor told nothing",
    "A10": "A1 and a difference term over the frames shown, its predictor told nothing",
    "A11": "the baseline and a difference term over its own horizon, its predictor told the count of gaps",
    "A12": "A8 with a later view of two frames",
}


class Model(nn.Module):
    """An encoder, the linear map `head` that sees one token and no times, and
    the predictor.  The terms act on `head`'s output; the readings on the
    encoder's."""

    def __init__(
        self, kind, timed, frame=world.FRAME, patch=8, dim=128, depth=4, heads=4, width=32, difference=None
    ):
        super().__init__()
        if difference not in (None, "horizon", "shown"):
            raise ValueError(f"the difference term is over 'horizon' or 'shown', got {difference!r}")
        self.kind = kind
        self.encoder = toy.ENCODERS[kind](frame=frame, patch=patch, dim=dim, depth=depth, heads=heads, timed=timed)
        self.tokens_per_step = self.encoder.grid**2
        self.head = nn.Linear(dim, width)
        self.predictor = toy.Predictor(width, self.encoder.grid, dim=dim, heads=heads)
        self.difference_encoder = self.difference_predictor = None
        if difference is not None:
            # over the frames shown the predictor has the tokens of every step: two for a token per frame
            given = width * (2 // self.encoder.tubelet_size if difference == "shown" else 1)
            self.difference_encoder = toy.DifferenceEncoder(frame, patch, dim=dim, heads=heads, width=width)
            self.difference_predictor = toy.Predictor(
                given, self.encoder.grid, dim=dim, heads=heads, width_out=width, told=difference == "horizon"
            )

    def features(self, clip, times):
        """The encoder's tokens of the moment `clip` shows, [B, P, D]."""
        times = times if self.encoder.takes_frame_times else None
        return toy.moment_tokens(self.encoder(clip, times), self.tokens_per_step)

    def tokens(self, clip, times, every_step=False):
        """The linear map of the tokens of the moment, [B, P, W]; with
        `every_step`, of the tokens of every time step, [B, steps x P, W]."""
        if not every_step:
            return self.head(self.features(clip, times))
        return self.head(self.encoder(clip, times if self.encoder.takes_frame_times else None))


def log_uniform(n, low, high, generator):
    return torch.exp(math.log(low) + (math.log(high) - math.log(low)) * torch.rand(n, generator=generator))


def moment_times(kind, gap):
    """[n, 2] times of the two frames that show a moment at `gap` [n]."""
    zero = torch.zeros_like(gap)
    return torch.stack([-gap, zero], dim=1) if kind == "frame" else torch.stack([zero, gap], dim=1)


def later_times(kind, at, moment=False):
    """Times of the clip that shows the single frame at time `at` [n]: one
    frame for a token per frame, the frame twice for tokens of two frames.
    With `moment` (A12) the frame a reference gap before it comes first."""
    if moment:
        if kind != "frame":
            raise ValueError("a later view of two frames is built for a token per frame only")
        return torch.stack([at - REFERENCE_GAP, at], dim=1)
    return at[:, None] if kind == "frame" else torch.stack([at, at], dim=1)


def times_shown(kind, gap, later_at, moment=False):
    """[n, K] every time a frame of one update is drawn at, for `world.draw_flicker`."""
    reference = torch.full_like(gap, REFERENCE_GAP)
    shown = [moment_times(kind, gap), moment_times(kind, reference), later_times(kind, later_at, moment)]
    return torch.cat(shown, dim=1)


def draw(arm, kind, n, generator):
    """For `n` scenes: the gap drawn, the number the predictor is told, and
    the time of the later frame."""
    gap = log_uniform(n, *GAPS, generator)
    if ARMS[arm]["horizon"] == "seconds":
        told = log_uniform(n, *HORIZONS, generator)
        return gap, told, told
    count = torch.tensor(STEP_HORIZONS)[torch.randint(len(STEP_HORIZONS), (n,), generator=generator)].float()
    last_shown = torch.zeros(n) if kind == "frame" else gap
    return gap, count, last_shown + count * gap


def side_by_side(tokens, tokens_per_step):
    """[B, steps x P, W] in (step, row, column) order -> [B, P, steps x W]:
    for every patch, its token at each step, one after the other."""
    b, n, w = tokens.shape
    steps = n // tokens_per_step
    return tokens.reshape(b, steps, tokens_per_step, w).transpose(1, 2).reshape(b, tokens_per_step, steps * w)


def difference_frames(kind, over, drawn_clip, later_clip):
    """(first, second): the two frames [B, 3, H, W] the difference term is
    over; the difference is second less first.

    "horizon": from the moment's anchor frame, at time 0 (the last frame
    shown for a token per frame, the first for tokens of two frames), to the
    frame a horizon later.  "shown": from the first frame shown to the
    second."""
    if over == "shown":
        return drawn_clip[:, :, 0], drawn_clip[:, :, 1]
    return drawn_clip[:, :, 1 if kind == "frame" else 0], later_clip[:, :, -1]


def step_loss(model, arm, scenes, gap, told, later_at, step, ramp_steps, device, seed):
    """The loss of one step and its parts (floats)."""
    setting, kind = ARMS[arm], model.kind
    over = setting.get("difference")

    def shown(times, **how):
        clip = world.render(scenes, times).to(device)
        return clip, model.tokens(clip, times.to(device), **how)

    drawn_clip, drawn = shown(moment_times(kind, gap), **({"every_step": True} if over == "shown" else {}))
    every_step, drawn = drawn, drawn[:, -model.tokens_per_step :]
    _, reference = shown(moment_times(kind, torch.full_like(gap, REFERENCE_GAP)))
    later_clip, later = shown(later_times(kind, later_at, setting.get("later") == "moment"))
    stop = setting["stop_gradient"]
    rate = terms.rate_term(drawn, reference, stop)
    prediction = terms.prediction_term(model.predictor(drawn, told.to(device)), later, stop)
    regulariser, parts = 0.0, {"across": 0.0, "within": 0.0}
    for i, view in enumerate((drawn, reference, later)):
        value, both = terms.token_regulariser(view, seed + 100 * i, setting["within_frame"], parts=True)
        regulariser = regulariser + value / 3.0
        parts = {key: parts[key] + float(both[key]) / 3.0 for key in parts}
    weight = REGULARISER_PER_FRAME * len(gap)
    rate_weight = terms.ramp(step, ramp_steps) * setting["rate"]
    total = rate_weight * rate + setting["prediction"] * prediction + weight * regulariser
    numbers = {"rate": rate, "prediction": prediction}
    if over is not None:
        changed = model.difference_encoder(*difference_frames(kind, over, drawn_clip, later_clip))
        if over == "horizon":
            guessed = model.difference_predictor(drawn, told.to(device))
        else:
            guessed = model.difference_predictor(side_by_side(every_step, model.tokens_per_step))
        numbers["difference"] = terms.prediction_term(guessed, changed, stop)
        value, both = terms.token_regulariser(changed, seed + 300, setting["within_frame"], parts=True)
        total = total + DIFFERENCE_WEIGHT * numbers["difference"] + weight * value
        parts.update({f"difference_{key}": float(both[key]) for key in both})
    numbers["total"] = total
    return total, {**{key: float(value.detach()) for key, value in numbers.items()}, **parts}
