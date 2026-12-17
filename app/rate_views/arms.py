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

# timed: the encoder is told the times of its frames.  rate, prediction: weights of terms 1 and 2.
# horizon: what the predictor is told, "seconds" or "steps" (a count of the input's own gaps).
# stop_gradient: targets detached.  within_frame: the second part of the regulariser.
ARMS = {
    "A1": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A2": dict(timed=False, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A3": dict(timed=True, rate=1.0, prediction=0.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A4": dict(timed=True, rate=0.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=True),
    "A5": dict(timed=False, rate=0.0, prediction=1.0, horizon="steps", stop_gradient=False, within_frame=True),
    "A6": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=True, within_frame=True),
    "A7": dict(timed=True, rate=1.0, prediction=1.0, horizon="seconds", stop_gradient=False, within_frame=False),
}
PURPOSE = {
    "A1": "all three terms, the clock given",
    "A2": "all three terms, no clock",
    "A3": "no prediction term: is motion dropped?",
    "A4": "no rate term: does the predictor divide?",
    "A5": "baseline: horizon in steps of the input's gap, no clock, no rate term",
    "A6": "A1 with targets detached",
    "A7": "A1 with the regulariser on frame means only",
}


class Model(nn.Module):
    """An encoder, the linear map `head` that sees one token and no times, and
    the predictor.  The terms act on `head`'s output; the readings on the
    encoder's."""

    def __init__(self, kind, timed, frame=world.FRAME, patch=8, dim=128, depth=4, heads=4, width=32):
        super().__init__()
        self.kind = kind
        self.encoder = toy.ENCODERS[kind](frame=frame, patch=patch, dim=dim, depth=depth, heads=heads, timed=timed)
        self.tokens_per_step = self.encoder.grid**2
        self.head = nn.Linear(dim, width)
        self.predictor = toy.Predictor(width, self.encoder.grid, dim=dim, heads=heads)

    def features(self, clip, times):
        """The encoder's tokens of the moment `clip` shows, [B, P, D]."""
        times = times if self.encoder.takes_frame_times else None
        return toy.moment_tokens(self.encoder(clip, times), self.tokens_per_step)

    def tokens(self, clip, times):
        return self.head(self.features(clip, times))


def log_uniform(n, low, high, generator):
    return torch.exp(math.log(low) + (math.log(high) - math.log(low)) * torch.rand(n, generator=generator))


def moment_times(kind, gap):
    """[n, 2] times of the two frames that show a moment at `gap` [n]."""
    zero = torch.zeros_like(gap)
    return torch.stack([-gap, zero], dim=1) if kind == "frame" else torch.stack([zero, gap], dim=1)


def later_times(kind, at):
    """Times of the clip that shows the single frame at time `at` [n]: one
    frame for a token per frame, the frame twice for tokens of two frames."""
    return at[:, None] if kind == "frame" else torch.stack([at, at], dim=1)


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


def step_loss(model, arm, scenes, gap, told, later_at, step, ramp_steps, device, seed):
    """The loss of one step and its parts (floats)."""
    setting, kind = ARMS[arm], model.kind

    def shown(times):
        return model.tokens(world.render(scenes, times).to(device), times.to(device))

    drawn = shown(moment_times(kind, gap))
    reference = shown(moment_times(kind, torch.full_like(gap, REFERENCE_GAP)))
    later = shown(later_times(kind, later_at))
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
    numbers = {"rate": rate, "prediction": prediction, "total": total}
    return total, {**{key: float(value.detach()) for key, value in numbers.items()}, **parts}
