# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A state split into look and motion, and a step in seconds: arms S1 to S5 of
V3_STRING/STATE_AND_STEP_DESIGN.md, sections 3 and 5, S6 to S9 of its
section 14, and S10 of its section 16.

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

THE REPAIR (S7, S8).  In S1 to S5 m came to be one number, how fast and not
which way, and the look kept the way (protocol 11a, 2026-12-23).  What is
asked in place of the still view; the terms on views are ramped:

  back       a view of the same anchor frame with the frame a gap AFTER it in
             the place of the one a gap before, told as the drawn one is.  All
             that moves then moves the other way at the same picture, so
             m(back) = -m(drawn), and a(back) = a(drawn).  No "moving" flag and
             no speed can change sign, and a look that does not notice cannot
             say which way.  Where nothing moves the two views differ by their
             flicker alone, which has no sign to change, so m = 0 there
             follows from it.
  clock      the two frames of the drawn view told another gap, c times theirs
             (that of the scene before it in the batch).  They are the frames of
             a scene c times slower at that gap, so m(clock) = m(drawn) / c,
             and a(clock) = a(drawn).  Without it nothing asks m to hold how
             fast: a bare direction meets every other term on m.  The miss is
             weighed by the smaller of 1 and c, or a large m / c would rule.
  each       m has two numbers and not eight, and what stands for V is
             C = mean of o o', o = (m(drawn) - m(back)) / 2 the part that does
             change sign: a square of m is weighed as x' C^-1 x / 2, and
             `held` is (trace C - 2 - log det C) / 2: 0 where C is one, a spread
             of 1 in each number of o and no correlation, and without bound as a
             direction dies, or letting it die could pay for all it misses.
             With one V for all, one direction that varies pays for the rest;
             with a plain covariance a "moving" flag varies too, and training
             can stay at one flag and one number of velocity.
  alone      S8 only: the look of the state is that of the anchor frame shown
             by itself, which holds no motion because none is there to see, and
             the step aims at the look of the later frame by itself.  The look
             of the views of two frames, whose tokens did see motion, is held to
             the look of the frame alone, so that one token still gives both
             parts.  SIGReg is on the looks of the two frames alone.  Two more
             frames an update.

`back` takes motion to be steady over a gap on either side of the anchor,
which is exact in the rendered world and near enough in video at short gaps.

THE WAY AND THE PACE (S10).  S8's m held which way and hardly how fast, S1's a
logarithm of the speed and hardly which way (protocol 11a, 2026-12-23).  S10 is
S8 with both asked for, each in the form the encoder was seen to learn: m is
three numbers, the way (two) and the pace (one), in octaves.  The velocity is no
number of m but made from it,

  velocity(m) = way 2^pace

and that times h is what F and the difference's network are told.

  way        as m in S8 (agree, back, each, step_m), but that another told gap
             leaves it as it is: way(clock) = way(drawn).
  speed      the logarithm of the length of the velocity, pace + log2 |way|:
             agree_pace  the same at the drawn and the reference gap;
             back_pace   the same with the motion the other way;
             clock_pace  speed(clock) = speed(drawn) - log2 c.  It sets the size
                         of an octave, so there is no spread to hold it to;
             step_pace   what the step says of it is that of the later view.
             Each is a square over the patches where something moves, as the way
             says (`moving_much`): where nothing does there is no speed to read,
             and way = 0 makes the velocity 0.  They train the pace and not the
             way (but `step_pace` the drawn way through what the step is told),
             and weigh little (PACE_WEIGHT): the encoder is one, and with
             more it learned the speed at the cost of the rest.

They are on the speed and not on the pace because a way is short where it is not
sure, and it is least sure of what moves fast: with the pace alone held to them the
velocity fell behind by what the way had lost.

S6 AND S9 are not repairs.  They ask what in the loss of S3 keeps motion in the
token: S6 is S3 without the terms on m itself, and S9 is S6 with a later view
of one frame, as A8 has it.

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
# two_steps: the term of S4.  on_motion (S6, S9): False leaves out every term on m itself, agree, step_m and held; m is
# then only what the step is told times the horizon.  back, clock, each (S7, S8), alone (S8): the
# repair above; numbers: of m.  later (S9): "frame", the later view has one frame, and there is no m to aim at.
# pace (S10): the last of the numbers is a logarithm, and the velocity made of the way and it.
ARMS = {
    "S1": dict(told="product", still="partly", two_steps=False),
    "S2": dict(told="apart", still="partly", two_steps=False),
    "S3": dict(told="product", still=None, two_steps=False),
    "S4": dict(told="product", still="partly", two_steps=True),
    "S5": dict(told="product", still="plain", two_steps=False),
    "S6": dict(told="product", still=None, two_steps=False, on_motion=False),
    "S7": dict(told="product", still=None, two_steps=False, back=True, clock=True, each=True, numbers=2),
    "S8": dict(told="product", still=None, two_steps=False, back=True, clock=True, each=True, numbers=2, alone=True),
    "S9": dict(told="product", still=None, two_steps=False, on_motion=False, later="frame"),
    "S10": dict(
        told="product", still=None, two_steps=False, back=True, clock=True, each=True, numbers=3, alone=True, pace=True
    ),
}
PURPOSE = {
    "S1": "look and motion apart, a step told motion x horizon",
    "S2": "S1 with the horizon told apart from the motion",
    "S3": "S1 without the still view",
    "S4": "S1 and a term over two steps",
    "S5": "S1 with a plain repeated frame as the still view",
    "S6": "S3 without the terms on the motion part",
    "S7": "S3 with two numbers of motion that change sign with the way and scale with the clock",
    "S8": "S7 with the look taken from the anchor frame alone",
    "S9": "S6 with a later view of one frame",
    "S10": "S8 with motion as a way and the logarithm of the speed",
}


# added to the diagonal of C, aimed at 1, so that it has an inverse.  Not to be raised lightly: a number of m that
# shrinks then pays less in every term.  At 0.01 m fell to one number on tokens made by hand, with a `held` that had
# a bound; with this one it does not
EACH_FLOOR = 1e-4
WAY = 2  # numbers of m that say which way, where it has a pace
# octaves either way of 1 that a pace counts to in the velocity, against a runaway.  The speeds drawn span 3.6, but
# nothing sets the pace's zero: it was seen at 3 to 4, and at 6 it cut the fastest
MOST_PACE = 10.0
# of each of the four terms on the speed.  Chosen on the first 400 updates with pictures, not to be raised lightly: at
# 1 still patches, which flicker, kept a way 0.8 to 1.0 as long as moving ones, at 0.2 0.5 to 0.7, at this 0.4 to 0.6
PACE_WEIGHT = 0.07
LOG_FLOOR = 1e-6  # the same inside the logarithm of `held`: small beside the other, and 1 + it is not 1 in 32 bits
ON_MOTION = ("agree", "rest", "elsewhere", "step_m", "held")  # the terms S6 leaves out; it has no rest and elsewhere
FLOOR = 1e-6  # added to V: m the same everywhere has a V of 0, whose square root has no gradient


def clock(horizon):
    """Seconds as the networks are told them: 0 at 0, 1 at the shortest horizon drawn, 4.1 at a second."""
    return torch.log2(1.0 + horizon / arms.HORIZONS[0])


def octaves(way):
    """log2 of the length of a way [..., 2], [..., 1]; a way of 0 has -6.6 and not minus infinity."""
    return torch.log2(way.square().sum(dim=-1, keepdim=True) + 1e-4) / 2.0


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
        self.alone, self.pace = ARMS[arm].get("alone", False), ARMS[arm].get("pace", False)
        self.apart, numbers = ARMS[arm]["told"] == "apart", ARMS[arm].get("numbers", MOTION)
        self.encoder = toy.ENCODERS["frame"](frame=frame, patch=patch, dim=dim, depth=depth, heads=heads, timed=True)
        self.tokens_per_step = self.encoder.grid**2
        self.look, self.motion = nn.Linear(dim, width), nn.Linear(dim, numbers)
        with_motion = width + (WAY if self.pace else numbers) + int(self.apart)

        def moves(out):
            return toy.Predictor(with_motion, self.encoder.grid, dim=dim, heads=heads, width_out=out, told=False)

        self.moves, self.fades = moves(width + numbers), Fade(width, width, dim)  # F and G
        self.difference_encoder = toy.DifferenceEncoder(frame, patch, dim=dim, heads=heads, width=width)
        self.difference_moves, self.difference_fades = moves(width), Fade(width, width, dim)

    def features(self, clip, times):
        """The encoder's tokens of the moment `clip` shows, [B, P, D]."""
        return toy.moment_tokens(self.encoder(clip, times), self.tokens_per_step)

    def split(self, tokens):
        """(a, m) of tokens [B, P, D]: no time is given and none can be."""
        return self.look(tokens), self.motion(tokens)

    def state(self, clip, times):
        """(a, m) of the moment `clip` shows, as the step is trained on them: in S8 a is of its last frame alone."""
        a, m = self.split(self.features(clip, times))
        if self.alone:
            a = self.look(self.features(clip[:, :, -1:], times[:, -1:]))
        return a, m

    def velocity(self, m):
        """The velocity m stands for: m itself, or in S10 its way times 2 to its pace."""
        if not self.pace:
            return m
        return m[..., :WAY] * 2.0 ** m[..., WAY:].clamp(-MOST_PACE, MOST_PACE)

    def way_and_speed(self, m):
        """The way and the logarithm of the speed S10's m stands for, [..., 3]."""
        way, pace = m[..., :WAY], m[..., WAY:]
        return torch.cat([way, pace + octaves(way)], dim=-1)

    def _with_motion(self, a, m, horizon):
        horizon = horizon[:, None, None]
        if self.apart:
            return torch.cat([a, m, clock(horizon).expand(-1, a.shape[1], 1)], dim=2)
        return torch.cat([a, self.velocity(m) * horizon], dim=2)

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


def times_shown(drawn, back=False):
    """[n, 5] times of the frames of an update: the first frames of the drawn
    and the reference view, the anchor, and the two of the later view.  With
    `back` a sixth, the frame a gap after the anchor."""
    gap, horizon, zero = drawn["gap"], drawn["horizon"], torch.zeros_like(drawn["gap"])
    times = [-gap, zero - arms.REFERENCE_GAP, zero, horizon - arms.REFERENCE_GAP, horizon]
    return torch.stack(times + [gap] * back, dim=1)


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


def odd_spread(drawn, back):
    """C: mean of o o' over scenes and patches, o the part of m [n, P, k] that
    changes sign from one view to the other."""
    odd = ((drawn - back) / 2.0).flatten(0, 1)
    return odd.T @ odd / len(odd)


def mean_over(squares, used):
    """Mean of squares [n, P, W] over the patches `used` [n, P] and the numbers; 0 if there is none."""
    used = used.to(squares.dtype)
    return (squares.mean(dim=2) * used).sum() / used.sum().clamp_min(1.0)


def step_loss(model, scenes, drawn, step, ramp_steps, device, seed):
    """The loss of one update and its parts (floats)."""
    setting, n = ARMS[model.arm], len(drawn["gap"])
    gap, horizon = drawn["gap"].to(device), drawn["horizon"].to(device)
    back, one_later = setting.get("back", False), setting.get("later") == "frame"
    times = times_shown(drawn, back)
    frames, times = world.render(scenes, times).to(device), times.to(device)
    pairs = [[0, 2], [1, 2]] + ([] if one_later else [[3, 4]])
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
    at_back = len(clips)
    if back:  # the frame a gap after the anchor in the place of the one before it
        clips.append(frames[:, :, [5, 2]])
        told.append(times[:, pairs[0]])
    at_clock = len(clips)
    if setting.get("clock", False):
        other = gap.roll(1)  # a gap drawn as the scene's own is, and no draw more
        slower = (other / gap)[:, None, None]  # c
        clips.append(frames[:, :, pairs[0]])
        told.append(torch.stack([-other, torch.zeros_like(other)], dim=1))
    a, m = model.split(model.features(torch.cat(clips), torch.cat(told)))
    a, m = a.split(n), m.split(n)
    whole_m = m[0]  # what the step is given; below, m is the way alone where there is a pace
    if setting.get("pace", False):
        m, pace = zip(*(view.split([WAY, 1], dim=2) for view in m))
        speed = [one + octaves(way.detach()) for way, one in zip(m, pace)]
    size = spread(m[0], m[1]) + FLOOR
    # the state's look, the one the step aims at, and those the regulariser is on
    if setting.get("alone", False):
        single = model.features(torch.cat([frames[:, :, 2:3], frames[:, :, 4:5]]), times[:, [2, 4]].T.reshape(-1, 1))
        looks = now, then = model.look(single).split(n)
    elif one_later:
        now, then = a[0], model.look(model.features(frames[:, :, 4:5], times[:, 4:5]))
        looks = a[0], a[1], then
    else:
        now, then, looks = a[0], a[2], a[:3]
    if setting.get("each", False):
        odd = odd_spread(m[0], m[at_back])
        one = torch.eye(len(odd), device=odd.device)
        shared = odd + EACH_FLOOR * one
        inverse = torch.linalg.inv(shared)

        def squares(x):
            """Of x [n, P, k], numbers whose mean over k is x' C^-1 x / k."""
            return (x @ inverse) * x

        over = 1.0
    else:
        squares, over = torch.square, size

    ramped = {"agree": squares(m[0] - m[1]).mean() / over, "look": terms.rate_term(a[0], a[1])}
    if setting.get("alone", False):
        ramped["look"] = (terms.rate_term(a[0], now) + terms.rate_term(a[1], now)) / 2.0
    if setting["still"] is not None:
        ramped["rest"] = mean_over(squares(m[3]), resting) / over
        ramped["look_still"] = mean_over((a[0] - a[3]).square(), resting)
    if setting["still"] == "partly":
        ramped["elsewhere"] = mean_over(squares(m[3] - m[0]), moving) / over
    if back:
        ramped["back"] = squares((m[0] + m[at_back]) / 2.0).mean() / over  # of the part that does not change sign
        ramped["look_back"] = terms.rate_term(now, a[at_back])
    if setting.get("clock", False):
        if setting.get("pace", False):
            ramped["clock"] = squares(m[at_clock] - m[0]).mean() / over
        else:
            ramped["clock"] = squares((m[at_clock] - m[0] / slower) * slower.clamp(max=1.0)).mean() / over
        ramped["look_clock"] = terms.rate_term(now, a[at_clock])
    if setting.get("pace", False):

        def moving_much(way):
            """[n, P, 1]: 1 where the way is as long as it is on the whole, 0 where there is none; not trained."""
            return squares(way).mean(dim=2, keepdim=True).detach().clamp(max=1.0)

        def paced(missed, much):
            return PACE_WEIGHT * (much * missed.square()).sum() / much.sum().clamp_min(1.0)

        here = moving_much((m[0] - m[at_back]) / 2.0)
        ramped["agree_pace"] = paced(speed[0] - speed[1], here)
        ramped["back_pace"] = paced(speed[0] - speed[at_back], here)
        ramped["clock_pace"] = paced(speed[at_clock] - speed[0] + torch.log2(slower), here)

    def missed(state):
        of_look = terms.prediction_term(state[0], then)
        if one_later:
            return (of_look,)
        if setting.get("pace", False):
            way, its_pace = state[1].split([WAY, 1], dim=2)
            of_pace = paced(its_pace + octaves(way.detach()) - speed[2], moving_much(m[2]))
            return of_look, squares(way - m[2]).mean() / over, of_pace
        return of_look, squares(state[1] - m[2]).mean() / over

    steps, whole = {}, {}
    steps.update(zip(("step_a", "step_m", "step_pace"), missed(model.step(now, whole_m, horizon))))
    if setting["two_steps"]:
        part = drawn["cut"].to(device) * horizon
        steps["two_steps"] = sum(missed(model.step(*model.step(now, whole_m, part), horizon - part)))
    changed = model.difference_encoder(frames[:, :, 2], frames[:, :, 4])
    guessed = model.difference(now, whole_m, horizon)
    whole["difference"] = arms.DIFFERENCE_WEIGHT * terms.prediction_term(guessed, changed)
    if setting.get("each", False):
        whole["held"] = (odd.trace() - len(odd) - torch.logdet(odd + LOG_FLOOR * one)) / 2.0
    else:
        whole["held"] = (size.sqrt() - 1.0).square()

    weight, parts = arms.REGULARISER_PER_FRAME * n, {"across": 0.0, "within": 0.0}
    regulariser = 0.0
    for i, view in enumerate(looks):
        value, both = terms.token_regulariser(view, seed + 100 * i, parts=True)
        regulariser = regulariser + value / len(looks)
        parts = {key: parts[key] + float(both[key]) / len(looks) for key in parts}
    value, both = terms.token_regulariser(changed, seed + 300, parts=True)
    parts.update({f"difference_{key}": float(both[key]) for key in both})

    counted = [ramped, steps, whole]
    if not setting.get("on_motion", True):  # still reported
        counted = [{key: value for key, value in part.items() if key not in ON_MOTION} for part in counted]
    stepping = 0.5 if setting["two_steps"] else 1.0  # so that S4 differs from S1 in how it steps and not in how much
    ramped_in, stepped, always = (sum(part.values()) for part in counted)
    total = terms.ramp(step, ramp_steps) * ramped_in + stepping * stepped + always
    total = total + weight * (regulariser + value)
    numbers = {**ramped, **steps, **whole, "spread": size, "total": total}
    if setting.get("each", False):  # deviations of the part of m that changes sign, in its two directions
        least, most = torch.linalg.eigvalsh(odd.detach().cpu()).clamp_min(0.0).sqrt()
        numbers.update(odd_least=least, odd_most=most)
    return total, {**{key: float(value.detach()) for key, value in numbers.items()}, **parts}
