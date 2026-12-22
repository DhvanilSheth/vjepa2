# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A state split into look and motion, and a step in seconds: arms S1 to S5 of
V3_STRING/STATE_AND_STEP_DESIGN.md, sections 3 and 5.

Two linear maps of a token, neither told any time: the look `a` (32 numbers)
and the motion `m` (8 numbers).  One update shows the encoder four views of
every scene, all of a token per frame, the anchor frame s at time 0:

  drawn      (-gap, 0), told the gap drawn;
  reference  (-reference gap, 0);
  later      (horizon - reference gap, horizon);
  still      (-gap, 0) again, told the gap drawn, its first frame edited: a
             part of it is replaced by the same part of s, and a faint frame
             of another scene is mixed in.  In that part nothing has moved;
             in the rest the scene moves as it did.  The part is a block in
             half of the scenes and all but the block in the others.

THE LOSS (`V`: the variance of m about its mean over the scenes and patches of
the batch, averaged over its numbers and over the drawn and the reference
view; it carries gradients, or shrinking m would pay)

  agree      m(drawn) = m(reference), over V                       ramped
  rest       m(still) = 0 in the still part, over V                ramped
  elsewhere  m(still) = m(drawn) in the rest, over V               ramped
  look       a(drawn) = a(reference)                               ramped
  look_still a(drawn) = a(still) in the still part                 ramped
  step_a, step_m   the step from the drawn view's state gives the later
             view's; the part of m over V
  two_steps  S4 only: the same target, the horizon cut in two at random and
             the step applied twice; there it and the step weigh a half each
  difference as arm A8: the later frame less s, embedded, predicted from the
             state and the horizon
  held       (sqrt(V) - 1)^2
  SIGReg     on a of three views and on the embedded difference, as A8

Every other weight is 1 but SIGReg's, which is that of the other arms.

`elsewhere` was added while building.  With the terms in the still part alone,
an encoder that knows an edited frame when it sees one (the rim of the block,
the faint second picture) can give m = 0 all over it and pay nothing, and
would have learned nothing about rest.  It needs both kinds of part at every
place: with the block always the still one, the rim of the picture was never
still and its middle hardly ever moving, so "an edited frame: 0 in the middle"
met both terms.  Hence the turning round.

THE STEP
  Phi_h(a, m) = (a, m) + [F(a, m h) - F(a, 0)] + [G(a, h) - G(a, 0)]

F is told the product m h and nothing else of time; G never sees m, changes
only a, and is linear in it, a patch at a time (`Fade`): what a look does with
time where nothing moves.  As a network it could put a velocity hidden in a to
use, told h outright and past the product, and so could its twin in the
difference term.  At h = 0 the step changes nothing.  G is told h on a scale
that is 0 at h = 0 and close to a logarithm above (`clock`), so it is
continuous there: S4 takes steps of any length down to 0.

What differs between the arms is in `ARMS` and nowhere else.
"""

import torch
import torch.nn as nn

from app.rate_views import arms, terms, toy, world

MOTION = 8  # numbers of m
# pixels: the sides of the block that is held still.  From 31 on it holds a patch that is a patch from its rim
BLOCK = (32, 48)
FAINT = 0.3  # the other scene's frame is mixed in at a share drawn from 0 to this

# told: what F and the difference's predictor get, "product" (m h) or "apart" (m and h).
# still: the fourth view, "partly" (above), "plain" (s twice, nothing mixed in, the same patches read) or None.
# two_steps: the term of S4.
ARMS = {
    "S1": dict(told="product", still="partly", two_steps=False),
    "S2": dict(told="apart", still="partly", two_steps=False),
    "S3": dict(told="product", still=None, two_steps=False),
    "S4": dict(told="product", still="partly", two_steps=True),
    "S5": dict(told="product", still="plain", two_steps=False),
}
PURPOSE = {
    "S1": "look and motion apart, a step told motion x horizon",
    "S2": "S1 with the horizon told apart from the motion",
    "S3": "S1 without the still view",
    "S4": "S1 and a term over two steps",
    "S5": "S1 with a plain repeated frame as the still view",
}


FLOOR = 1e-6  # added to V: m the same everywhere has a V of 0, whose square root has no gradient


def clock(horizon):
    """Seconds as the networks are told them: 0 at 0, 1 at the shortest horizon drawn, 4.1 at a second."""
    return torch.log2(1.0 + horizon / arms.HORIZONS[0])


class Fade(nn.Module):
    """What a look does with time where nothing moves: the numbers of a patch
    [B, P, given] times a matrix, and an offset, that the horizon [B] alone
    sets, [B, P, out].  Linear in the look on purpose: a speed hidden in it can
    then not say what becomes of the rest of it.  It begins at 0, nothing
    fading: from random weights the matrix is large, and the step with it."""

    def __init__(self, given, out, dim=128):
        super().__init__()
        self.shape = (out, given + 1)
        self.matrix = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, out * (given + 1)))
        nn.init.zeros_(self.matrix[-1].weight)
        nn.init.zeros_(self.matrix[-1].bias)

    def forward(self, a, horizon):
        matrix = self.matrix(clock(horizon)[:, None]).view(-1, *self.shape)
        return nn.functional.pad(a, (0, 1), value=1.0) @ matrix.transpose(1, 2)


class Model(nn.Module):
    """An encoder of a token per frame that is told the times of its frames,
    the two maps of the state, the step, and the difference term's networks."""

    def __init__(self, arm, frame=world.FRAME, patch=8, dim=128, depth=4, heads=4, width=32):
        super().__init__()
        self.kind, self.arm, self.width = "frame", arm, width
        self.apart = ARMS[arm]["told"] == "apart"
        self.encoder = toy.ENCODERS["frame"](frame=frame, patch=patch, dim=dim, depth=depth, heads=heads, timed=True)
        self.tokens_per_step = self.encoder.grid**2
        self.look, self.motion = nn.Linear(dim, width), nn.Linear(dim, MOTION)
        with_motion = width + MOTION + int(self.apart)

        def moves(out):
            return toy.Predictor(with_motion, self.encoder.grid, dim=dim, heads=heads, width_out=out, told=False)

        self.moves, self.fades = moves(width + MOTION), Fade(width, width, dim)  # F and G
        self.difference_encoder = toy.DifferenceEncoder(frame, patch, dim=dim, heads=heads, width=width)
        self.difference_moves, self.difference_fades = moves(width), Fade(width, width, dim)

    def features(self, clip, times):
        """The encoder's tokens of the moment `clip` shows, [B, P, D]."""
        return toy.moment_tokens(self.encoder(clip, times), self.tokens_per_step)

    def split(self, tokens):
        """(a, m) of tokens [B, P, D]: no time is given and none can be."""
        return self.look(tokens), self.motion(tokens)

    def _with_motion(self, a, m, horizon):
        horizon = horizon[:, None, None]
        if self.apart:
            return torch.cat([a, m, clock(horizon).expand(-1, a.shape[1], 1)], dim=2)
        return torch.cat([a, m * horizon], dim=2)

    def step(self, a, m, horizon):
        """The state `horizon` [B] seconds later."""
        now = torch.zeros_like(horizon)
        moved = self.moves(self._with_motion(a, m, horizon)) - self.moves(self._with_motion(a, m, now))
        faded = self.fades(a, horizon) - self.fades(a, now)
        return a + moved[..., : self.width] + faded, m + moved[..., self.width :]

    def difference(self, a, m, horizon):
        """The embedded difference between the frame `horizon` later and the anchor, guessed from the state."""
        return self.difference_moves(self._with_motion(a, m, horizon)) + self.difference_fades(a, horizon)


def draw(n, generator, frame=world.FRAME):
    """Everything an update draws besides its scenes.  Every arm draws all of
    it, used or not, so that arms of one seed see the same scenes."""
    side = torch.randint(BLOCK[0], BLOCK[1] + 1, (n, 2), generator=generator)
    return {
        "gap": arms.log_uniform(n, *arms.GAPS, generator),
        "horizon": arms.log_uniform(n, *arms.HORIZONS, generator),
        "side": side,  # (down, across), pixels
        "corner": (torch.rand((n, 2), generator=generator) * (frame - side + 1)).long(),
        "faint": FAINT * torch.rand(n, generator=generator),
        "cut": torch.rand(n, generator=generator),
        "turned": torch.rand(n, generator=generator) < 0.5,  # all but the block is held still
    }


def times_shown(drawn):
    """[n, 5] times of the frames of an update: the first frames of the drawn
    and the reference view, the anchor, and the two of the later view."""
    gap, horizon, zero = drawn["gap"], drawn["horizon"], torch.zeros_like(drawn["gap"])
    return torch.stack([-gap, zero - arms.REFERENCE_GAP, zero, horizon - arms.REFERENCE_GAP, horizon], dim=1)


def still_part(corner, side, turned, frame, patch):
    """What is held still: its pixels [n, frame, frame], the patches in it
    [n, P] and those in the rest [n, P], both a whole patch or more from the
    rim of the block, in the order of the tokens.  It is the block, and where
    `turned` [n] all but the block."""
    at = torch.arange(frame)
    first, last = corner[:, :, None], (corner + side)[:, :, None]  # [n, 2, 1], `last` not in it
    held = (at >= first) & (at < last)
    begins = torch.arange(0, frame, patch)
    within = (begins - patch >= first) & (begins + 2 * patch <= last)
    beyond = (begins + 2 * patch <= first) | (begins - patch >= last)
    held = held[:, 0, :, None] & held[:, 1, None, :]
    within = (within[:, 0, :, None] & within[:, 1, None, :]).flatten(1)
    beyond = (beyond[:, 0, :, None] | beyond[:, 1, None, :]).flatten(1)
    each = turned[:, None]
    return held ^ each[:, None], torch.where(each, beyond, within), torch.where(each, within, beyond)


def partly_still(earlier, anchor, held, faint):
    """The first frame of the still view: `earlier` [n, 3, H, W] with the
    pixels `held` [n, H, W] taken from the anchor frame, and the earlier frame
    of the scene before it in the batch mixed in at the share `faint` [n]."""
    edited = torch.where(held[:, None], anchor, earlier)
    faint = faint[:, None, None, None]
    return (1.0 - faint) * edited + faint * earlier.roll(1, dims=0)


def spread(*views):
    """V: the variance of each number of m [n, P, 8] over scenes and patches
    together, averaged over the numbers and the views."""
    return torch.stack([view.flatten(0, 1).var(dim=0, unbiased=False).mean() for view in views]).mean()


def mean_over(squares, used):
    """Mean of squares [n, P, W] over the patches `used` [n, P] and the numbers; 0 if there is none."""
    used = used.to(squares.dtype)
    return (squares.mean(dim=2) * used).sum() / used.sum().clamp_min(1.0)


def step_loss(model, scenes, drawn, step, ramp_steps, device, seed):
    """The loss of one update and its parts (floats)."""
    setting, n = ARMS[model.arm], len(drawn["gap"])
    gap, horizon = drawn["gap"].to(device), drawn["horizon"].to(device)
    times = times_shown(drawn)
    frames, times = world.render(scenes, times).to(device), times.to(device)
    pairs = [[0, 2], [1, 2], [3, 4]]
    clips, told = [frames[:, :, pair] for pair in pairs], [times[:, pair] for pair in pairs]
    if setting["still"] is not None:
        anchor = frames[:, :, 2]
        held, resting, moving = (
            mask.to(device)
            for mask in still_part(
                drawn["corner"], drawn["side"], drawn["turned"], scenes["frame"], model.encoder.patch_size
            )
        )
        first = anchor
        if setting["still"] == "partly":
            first = partly_still(frames[:, :, 0], anchor, held, drawn["faint"].to(device))
        clips.append(torch.stack([first, anchor], dim=2))
        told.append(times[:, pairs[0]])
    a, m = model.split(model.features(torch.cat(clips), torch.cat(told)))
    a, m = a.split(n), m.split(n)
    size = spread(m[0], m[1]) + FLOOR

    ramped = {"agree": terms.rate_term(m[0], m[1]) / size, "look": terms.rate_term(a[0], a[1])}
    if setting["still"] is not None:
        ramped["rest"] = mean_over(m[3].square(), resting) / size
        ramped["look_still"] = mean_over((a[0] - a[3]).square(), resting)
    if setting["still"] == "partly":
        ramped["elsewhere"] = mean_over((m[3] - m[0]).square(), moving) / size

    def missed(state):
        return terms.prediction_term(state[0], a[2]), terms.prediction_term(state[1], m[2]) / size

    steps, whole = {}, {}
    steps["step_a"], steps["step_m"] = missed(model.step(a[0], m[0], horizon))
    if setting["two_steps"]:
        part = drawn["cut"].to(device) * horizon
        steps["two_steps"] = sum(missed(model.step(*model.step(a[0], m[0], part), horizon - part)))
    changed = model.difference_encoder(frames[:, :, 2], frames[:, :, 4])
    guessed = model.difference(a[0], m[0], horizon)
    whole["difference"] = arms.DIFFERENCE_WEIGHT * terms.prediction_term(guessed, changed)
    whole["held"] = (size.sqrt() - 1.0).square()

    weight, parts = arms.REGULARISER_PER_FRAME * n, {"across": 0.0, "within": 0.0}
    regulariser = 0.0
    for i, view in enumerate(a[:3]):
        value, both = terms.token_regulariser(view, seed + 100 * i, parts=True)
        regulariser = regulariser + value / 3.0
        parts = {key: parts[key] + float(both[key]) / 3.0 for key in parts}
    value, both = terms.token_regulariser(changed, seed + 300, parts=True)
    parts.update({f"difference_{key}": float(both[key]) for key in both})

    stepping = 0.5 if setting["two_steps"] else 1.0  # so that S4 differs from S1 in how it steps and not in how much
    total = terms.ramp(step, ramp_steps) * sum(ramped.values()) + stepping * sum(steps.values()) + sum(whole.values())
    total = total + weight * (regulariser + value)
    numbers = {**ramped, **steps, **whole, "spread": size, "total": total}
    return total, {**{key: float(value.detach()) for key, value in numbers.items()}, **parts}
