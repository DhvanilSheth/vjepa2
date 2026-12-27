# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Following things through real video by what they look like, on the point tracks of
the R3 test (`pointtrack.py`).  Nothing is trained and no readout is fitted: a frozen
encoder shows one frame at a time, and the tracks people marked say what is right.

Why.  V3_STRING/STATE_AND_STEP_DESIGN.md, sections 19 to 22: in a rendered world the look
of a thing hardly changes along its own path and doubles back on itself at a fixed
place; a velocity found by matching two frames serves a step better than one an encoder
was taught to hold; and a thing that turns is lost by a memory that is not kept up to
date.  All of it was found where matching is easy.  Three readings say whether it holds
where it is not.

1. THE PATH (`path`).  A point is at p at one frame and at q some frames later.
     followed   how alike the token at q later is to the token at p now;
     watched    the same for the token later at p, the place it has left;
     other      the same for the token later at another marked point: what two places
                of the picture have in common anyway;
     over       followed less watched;
     closer     share of the times that followed is above watched: this has one scale for
                every encoder, and `over` has not;
     raw        `over` again with the mean token of the place left in.
   Read by how far the point has moved and by how long after.  A look between two tokens is
   a blend of them and a little unlike either, which counts against `followed` alone.

2. THE MATCH (`match_tokens`, `match_pixels`).  Of a point at frame s, where was it 1, 2, 4
   and 6 frames before?  Searched for up to `REACH` patches away, by its token among
   the tokens of the earlier frame, or by the pixels about it.  The rows are those of
   `reach.py`, so its readouts, fitted with labels, can be held against this:
     way        mean cosine between the way found and the true one;
     off        median of |octaves| the distance is off by;
     error      median distance from the true place, in pixels;
     knows      whether it can tell its own mistakes, for wrong ones off by more than
                `WRONG` pixels (4 by pixels; by tokens, which are 16 wide, 16): the
                chance that a wrong match looks worse than a right one, by going back
                (what is found is searched for in the first frame again, and how far
                from the point that ends) and by its likeness.
   A window without a pattern, or outside the picture, has no match: it is said not to
   have moved, with a likeness of 0, and such rows are counted.

3. THE MEMORY (`follow`).  A point is given once, where it is first seen, and followed to
   the end by its token.  In every frame the best likeness to a memory of it is looked
   for near where it is foreseen to be.  Memories:
     first      its first look, never changed;
     fixed      the same, and it answers where it is not sure too, as a plain match does;
     latest     the look last found;
     blended    one look, a fifth of the new mixed in each time;
     views      every look that is unlike all it knows, kept as one more view of the same
                thing; a place is judged by its likeness to the first look and to the
                likest view, by halves.  The first half holds it to what it was given:
                without it every view, taken a little off the thing, leads the next one
                further off.
   With its velocity (foreseen where its last steps take it) and without.  `still` says it
   never moved.  A match is sure where it is more alike than the look it was matched to is
   to the likest wrong place of the frame that look was taken from; every look in a
   memory has a floor of its own.  Where it is not, nothing is written, and all but
   `fixed` say the place foreseen.  No threshold is set by hand and none by a label.
     followed   share of the frames in which the point is seen where the place found is
                within 16 pixels of a 256-pixel square: is it still on the thing?
     within     the mean of the shares within 1, 2, 4, 8 and 16 pixels (the point-track
                benchmark's own number).  A token of 16 pixels cannot do well at the
                first of them, whatever it remembers.
   The gains of one memory over another are in `followed`, row by row.
   Read over all frames; over those in which the point is a patch or more from where it
   was given (`moved`); over the third of these in which it looks least like it did at
   first (`changed`: it has moved and is seen from another side, or in another light);
   over the third in which it looks most like it did (`unchanged`); and after it was
   hidden.  A gain that is as large on `unchanged` is not one of knowing the thing
   from another side: a memory that is replaced drifts off a thing that never turns.
   And how often each memory is sure where it is on the thing, and where it is not.

Tokens are compared after the mean token of their place in the grid, over one frame of
every other video, is taken off: an encoder writes the place into the token, and that
is no likeness.  Intervals are from resampling videos.
"""

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import pointtrack

LAGS = (1, 2, 4, 6, 12, 24, 48)  # frames between the two looks of the path
EDGES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)  # patches, as `reach.py`
REACH = 6  # patches: how far a match is looked for
WINDOW = 16  # pixels: side of what is matched by pixels
WRONG = {"pixels": 4.0, "tokens": 16.0}  # pixels: a match further off than this is a wrong one
FLAT = 1e-4  # a window whose own spread is under this has no pattern to match
NEAR = 2.5  # patches: how far from where it is foreseen a point is looked for
WIDEN = 0.5  # patches more for each frame it has been lost
KEEP = 16  # views at most; the first is never given up
MIX = 0.2  # of the new look in `blended`
STEADY = 0.7  # of the old velocity kept at each step
PAST = 4  # places last found that a path is foreseen from
SLOWS = 0.9  # of its velocity a thing out of sight is taken to keep from one frame to the next
WITHIN = (1, 2, 4, 8, 16)  # pixels of a 256-pixel square
HIDDEN = 6  # frames out of sight that count as hidden
SCORED = 4  # every so many frames after its start a followed point is held against its track
MEMORIES = ("first", "fixed", "latest", "blended", "views")
KINDS = tuple((memory, foresee) for memory in MEMORIES for foresee in (False, True))


# --------------------------------------------------------------------------- #
# tokens
# --------------------------------------------------------------------------- #


def places(one_frame_each):
    """[videos, P, D] -> [videos, P, D]: for each video the mean token of every place of the grid over the
    frames of the OTHER videos."""
    n = len(one_frame_each)
    if n < 2:
        raise ValueError("the mean token of a place needs two videos or more")
    return (one_frame_each.sum(dim=0, keepdim=True) - one_frame_each) / (n - 1)


def as_looks(tokens, place):
    """tokens [T, P, D] of a video -> [T, G, G, D], the mean of the place taken off and of length 1."""
    grid = int(round(tokens.shape[1] ** 0.5))
    if grid * grid != tokens.shape[1]:
        raise ValueError(f"{tokens.shape[1]} tokens a frame are not a square grid")
    return F.normalize(tokens - place, dim=2).reshape(len(tokens), grid, grid, -1)


def look_at(looks, frame, point, patch):
    """The look at `point` [n, 2] (x, y in pixels) of `frame` [n]: the four tokens about it, by how near their
    middles are, brought to length 1.  At the edge of the picture the nearest tokens."""
    grid = looks.shape[1]
    at = (point / patch - 0.5).clamp(0, grid - 1)
    low = at.floor().clamp(max=grid - 2).long()
    part = at - low
    out = 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            weight = (part[:, 0] if dx else 1 - part[:, 0]) * (part[:, 1] if dy else 1 - part[:, 1])
            out = out + weight[:, None] * looks[frame, low[:, 1] + dy, low[:, 0] + dx]
    return F.normalize(out, dim=1)


def _bottom(low, middle, high):
    """Where between -1/2 and 1/2 the parabola through three values has its bottom; 0 if it has none."""
    bend = low + high - 2 * middle
    has = (bend > 1e-9) & torch.isfinite(low) & torch.isfinite(high)
    shift = 0.5 * (low - high) / torch.where(has, bend, torch.ones_like(bend))
    return torch.where(has, shift, torch.zeros_like(shift)).clamp(-0.5, 0.5)


def _best(cost):
    """cost [n, H, W] -> (value [n], x [n], y [n]) of the least, to a part of a cell."""
    n, height, width = cost.shape
    value, index = cost.flatten(1).min(dim=1)
    y, x = index // width, index % width
    wide = F.pad(cost, (1, 1, 1, 1), value=float("inf"))
    row = torch.arange(n, device=cost.device)

    def beside(dy, dx):
        return wide[row, y + 1 + dy, x + 1 + dx]

    return (
        value,
        x + _bottom(beside(0, -1), value, beside(0, 1)),
        y + _bottom(beside(-1, 0), value, beside(1, 0)),
    )


# --------------------------------------------------------------------------- #
# 1. the path
# --------------------------------------------------------------------------- #


def path(looks, tracks, seen, patch, every, generator, raw=None):
    """looks [T, G, G, D]; tracks [points, T, 2] pixels; seen [points, T].  Every `every`th frame is a start.  raw:
    the looks with the mean of the place left in.  Returns {"followed", "watched", "other", "raw_over", "patches",
    "lag"}: one number a start, point and lag."""
    raw = looks if raw is None else raw
    out = {key: [] for key in ("followed", "watched", "other", "raw_over", "patches", "lag")}
    n_frames = tracks.shape[1]
    for lag in LAGS:
        point, start = np.nonzero(seen[:, : max(0, n_frames - lag)] & seen[:, lag:])
        keep = start % every == 0
        point, start = point[keep], start[keep]
        if len(point) == 0:
            continue
        p, q = tracks[point, start], tracks[point, start + lag]
        # another marked point that is seen at the later frame; a start without one is read against nothing
        strangers = np.full(len(point), -1)
        for later in np.unique(start + lag):
            rows = np.flatnonzero(start + lag == later)
            there = np.flatnonzero(seen[:, later])
            if len(there) > 1:
                pick = generator.integers(0, len(there) - 1, len(rows))
                mine = np.searchsorted(there, point[rows])
                strangers[rows] = there[pick + (pick >= mine)]
        r = tracks[np.maximum(strangers, 0), start + lag]
        first, then = (torch.as_tensor(x, device=looks.device) for x in (start, start + lag))

        def look(frame, where, of=looks):
            return look_at(of, frame, torch.as_tensor(where, device=looks.device, dtype=torch.float32), patch)

        now, plain = look(first, p), look(first, p, raw)
        over = (plain * (look(then, q, raw) - look(then, p, raw))).sum(dim=1)
        out["raw_over"].append(over.float().cpu().numpy().astype(np.float64))
        for key, where in (("followed", q), ("watched", p), ("other", r)):
            alike = (now * look(then, where)).sum(dim=1).float().cpu().numpy().astype(np.float64)
            out[key].append(np.where(strangers >= 0, alike, np.nan) if key == "other" else alike)
        out["patches"].append(np.linalg.norm(q - p, axis=1) / patch)
        out["lag"].append(np.full(len(point), lag))
    return {key: np.concatenate(value) if value else np.zeros(0) for key, value in out.items()}


# --------------------------------------------------------------------------- #
# 2. the match
# --------------------------------------------------------------------------- #


def match_tokens(looks, frame, point, other, patch, batch=2048):
    """Where in frame `other` [n] is what is at `point` [n, 2] of `frame` [n]?  The likest token at most `REACH`
    patches away.  Returns (place [n, 2] pixels, likeness [n])."""
    grid = looks.shape[1]
    middle = (torch.arange(grid, device=looks.device) + 0.5) * patch
    places_, alike = [], []
    for i in range(0, len(frame), batch):
        at, where = point[i : i + batch], other[i : i + batch]
        look = look_at(looks, frame[i : i + batch], at, patch)
        like = torch.einsum("nd,nhwd->nhw", look, looks[where])
        far = (middle[None, None, :] - at[:, 0, None, None]) ** 2 + (middle[None, :, None] - at[:, 1, None, None]) ** 2
        value, x, y = _best((-like).masked_fill(far > (REACH * patch) ** 2, float("inf")))
        places_.append(torch.stack([(x + 0.5) * patch, (y + 0.5) * patch], dim=1))
        alike.append(-value)
    return torch.cat(places_), torch.cat(alike)


def match_pixels(frames, frame, point, other, patch, batch=64):
    """The same by the `WINDOW` x `WINDOW` pixels about the point: of every whole move up to `REACH` patches either
    way, the one after which the two windows differ least, their means taken off, over the spread of the point's
    own; then to a part of a pixel.  What lies outside the picture is not compared, and a move that leaves less
    than half of the window is not among them.  Returns (place, likeness: 1 less that number); a window without a
    pattern or without a move left is said to be where it was, with a likeness of 0."""
    reach, half, size = REACH * patch, WINDOW // 2, frames.shape[-1]
    side = WINDOW + 2 * reach
    pad = reach + half
    inside = F.pad(torch.ones(1, size, size, device=frames.device), (pad,) * 4)
    steps = torch.arange(side, device=frames.device)
    found, alike = [], []
    for i in range(0, len(frame), batch):
        at = point[i : i + batch]
        n = len(at)
        corner = at.floor().long() - half + pad  # of the window, in the padded picture: x, y
        now, then = (F.pad(frames[index[i : i + batch]], (pad,) * 4) for index in (frame, other))
        row = torch.arange(n, device=frames.device)[:, None, None]

        def cut(picture, start, length):
            """[n, c, length, length] of `picture` [n or 1, c, H, W], from `start` [n, 2]."""
            y = (start[:, 1, None] + steps[:length])[:, :, None]
            x = (start[:, 0, None] + steps[:length])[:, None, :]
            which = row if len(picture) > 1 or n == 1 else torch.zeros_like(row)
            return picture.permute(0, 2, 3, 1)[which, y, x].permute(0, 3, 1, 2)

        mine, own = cut(now, corner, WINDOW), cut(inside[None], corner, WINDOW)
        field, there = cut(then, corner - reach, side), cut(inside[None], corner - reach, side)
        mine = mine * own

        def slide(x, kernel):
            """[n, c, 2 reach + 1, 2 reach + 1]: the sum of products at every start of the window in the field."""
            c = x.shape[1]
            return F.conv2d(x.reshape(1, n * c, side, side), kernel.reshape(n * c, 1, WINDOW, WINDOW), groups=n * c)[
                0
            ].reshape(n, c, 2 * reach + 1, 2 * reach + 1)

        channels = mine.shape[1]
        own3, there3 = own.expand(-1, channels, -1, -1), there.expand(-1, channels, -1, -1)
        count = slide(there, own)
        difference = slide(there3, mine) - slide(field, own3)
        squares = slide(there3, mine.square()) + slide(field.square(), own3) - 2 * slide(field, mine)
        enough = count.clamp_min(1.0)
        apart = ((squares - difference.square() / enough) / enough).mean(dim=1)
        whole = own.sum(dim=(2, 3)).clamp_min(1.0)
        spread = (mine.square().sum(dim=(2, 3)) / whole - (mine.sum(dim=(2, 3)) / whole).square()).mean(dim=1)
        cost = apart / spread.clamp_min(FLAT)[:, None, None]
        cost = cost.masked_fill(count[:, 0] < 0.5 * WINDOW * WINDOW, float("inf"))
        value, x, y = _best(cost)
        answer = (spread >= FLAT) & torch.isfinite(value)
        place = (at + torch.stack([x - reach, y - reach], dim=1)).clamp(0.0, size - 1e-3)
        found.append(torch.where(answer[:, None], place, at))
        alike.append(torch.where(answer, 1.0 - value, torch.zeros_like(value)))
    return torch.cat(found), torch.cat(alike)


def match(search, frame, point, other):
    """Both ways: (place found in `other`, likeness, how far from the point its own match back ends)."""
    place, alike = search(frame, point, other)
    again, _ = search(other, place, frame)
    return place, alike, (again - point).norm(dim=1)


def knows(score, wrong, video, n_boot=1000, seed=0):
    """The chance that a wrong match has a higher `score` than a right one, ties as halves; an interval over
    videos.  None if there are not both."""

    def chance(score, wrong):
        order = np.argsort(score, kind="stable")
        _, first, count = np.unique(score[order], return_index=True, return_counts=True)
        rank = np.empty(len(score))
        rank[order] = np.repeat(first + (count - 1) / 2.0, count)
        n_wrong, n_right = int(wrong.sum()), int((~wrong).sum())
        return (rank[wrong].sum() - n_wrong * (n_wrong - 1) / 2.0) / (n_wrong * n_right)

    if not wrong.any() or wrong.all():
        return None
    generator = np.random.default_rng(seed)
    names = np.unique(video)
    rows = [np.flatnonzero(video == name) for name in names]
    drawn = []
    for _ in range(n_boot):
        index = np.concatenate([rows[k] for k in generator.integers(0, len(names), len(names))])
        if wrong[index].any() and not wrong[index].all():
            drawn.append(chance(score[index], wrong[index]))
    low, high = np.percentile(drawn, [2.5, 97.5]) if drawn else (float("nan"), float("nan"))
    return {"value": float(chance(score, wrong)), "low": float(low), "high": float(high)}


# --------------------------------------------------------------------------- #
# 3. the memory
# --------------------------------------------------------------------------- #


def _likest_wrong(look, picture, at, middle, patch):
    """look [n, D], picture [n, G, G, D] or [G, G, D], at [n, 2] pixels -> [n]: how alike the look is to the likest
    place of that picture that is two patches or more from where it was taken."""
    like = torch.einsum("nd,nhwd->nhw" if picture.dim() == 4 else "nd,hwd->nhw", look, picture)
    far = (middle[None, None, :] - at[:, 0, None, None]) ** 2 + (middle[None, :, None] - at[:, 1, None, None]) ** 2
    return like.masked_fill(far < (2 * patch) ** 2, -1.0).flatten(1).max(dim=1).values


def follow(looks, start, point, patch, kinds=KINDS, foretells=None):
    """Follow points given once.  start [n]: the frame each is given in; point [n, 2]: where it is there, pixels.
    Returns [kinds, n, T, 2] places (before its start a point is where it is given) and [kinds, n, T] whether the
    match was sure (for `fixed` too, which answers all the same).

    A kind is (memory, how it is foreseen).  False: it is looked for about where it was; True: about where the
    velocity it is given here takes it.  "path": about where it was last found AND about the place foreseen by
    foretells(places [rows, `PAST`, 2], frames [rows, `PAST`], t) -> [rows, 2], from the places last found, the
    latest first, and the frames they were found in (-1: none).  "mirror": the same with the place foreseen turned
    about where it was last found, so that it looks at as much and the other way.  "wide": about where it was, in a
    window of twice the area, which is what the two windows of "path" have together when they are apart.  A thing
    found only once has no path yet, and the first two look for it as "wide" does."""
    device, n_frames, grid = looks.device, looks.shape[0], looks.shape[1]
    n, k = len(start), len(kinds)
    size = float(grid * patch)
    middle = (torch.arange(grid, device=device) + 0.5) * patch
    memory = torch.tensor([MEMORIES.index(name) for name, _ in kinds], device=device).repeat_interleave(n)
    foresee = torch.tensor([way is True for _, way in kinds], device=device).repeat_interleave(n)
    by_path = torch.tensor([way in ("path", "mirror") for _, way in kinds], device=device).repeat_interleave(n)
    mirror = torch.tensor([way == "mirror" for _, way in kinds], device=device).repeat_interleave(n)
    wide = torch.tensor([way == "wide" for _, way in kinds], device=device).repeat_interleave(n)
    given, start = point.repeat(k, 1), start.repeat(k)

    def is_(name):
        return memory == MEMORIES.index(name)

    first = look_at(looks, start, given, patch)
    bank = first.new_zeros(n * k, KEEP, first.shape[1])
    bank[:, 0] = first
    floor = first.new_zeros(n * k, KEEP)  # of every view, in the frame it was taken from
    floor[:, 0] = _likest_wrong(first, looks[start], given, middle, patch)
    held = torch.ones(n * k, dtype=torch.long, device=device)
    where, speed = given.clone(), torch.zeros_like(given)
    lost = torch.zeros(n * k, device=device)
    row = torch.arange(n * k, device=device)
    slot = torch.arange(KEEP, device=device)
    places_ = given[:, None].repeat(1, n_frames, 1)
    sure_ = torch.zeros(n * k, n_frames, dtype=torch.bool, device=device)
    last = given[:, None].repeat(1, PAST, 1)
    when = torch.full((n * k, PAST), -1, device=device)
    when[:, 0] = start
    for t in range(int(start.min()) + 1, n_frames):
        on = start < t
        go = torch.where(foresee[:, None], speed, torch.zeros_like(speed))
        ahead = where + go
        some = by_path & on
        if some.any():
            ahead[some] = foretells(last[some], when[some], t).to(ahead)
            ahead = torch.where((some & mirror)[:, None], 2 * last[:, 0] - ahead, ahead)
        ahead = ahead.clamp(0.0, size - 1e-3)
        like = torch.einsum("nvd,hwd->nvhw", bank, looks[t])
        like = like.masked_fill((slot[None] >= held[:, None])[:, :, None, None], -1.0)
        likest, view = like.max(dim=1)
        halves = is_("views")
        # a look less like the first than chance says no more against a place than one that is not like it at all
        like = torch.where(halves[:, None, None], (like[:, 0].clamp_min(0.0) + likest) / 2, likest)
        twice = wide | (by_path & (when[:, 1] < 0))
        within = (torch.where(twice, 2.0, 1.0) * ((NEAR + WIDEN * lost) * patch) ** 2)[:, None, None]

        def near(place):
            far = (middle[None, None, :] - place[:, 0, None, None]) ** 2
            return far + (middle[None, :, None] - place[:, 1, None, None]) ** 2 <= within

        allowed = near(ahead)
        if by_path.any():
            allowed = allowed | (by_path[:, None, None] & near(last[:, 0]))
        cost = (-like).masked_fill(~allowed, float("inf"))
        _, x, y = _best(cost)
        found = torch.stack([(x + 0.5) * patch, (y + 0.5) * patch], dim=1)
        cell = cost.flatten(1).argmin(dim=1)
        best, its = likest.flatten(1)[row, cell], floor[row, view.flatten(1)[row, cell]]  # the likest view there
        sure = on & (best > its)
        taken = on & (sure | is_("fixed"))

        # its velocity is put right by how far it was from where it was foreseen, over the frames since it was seen
        put_right = speed + (1 - STEADY) * (found - ahead) / (lost + 1)[:, None]
        speed = torch.where(taken[:, None], put_right, torch.where(on[:, None], SLOWS * speed, speed))
        where = torch.where(taken[:, None], found, torch.where(on[:, None], ahead, where))
        lost = torch.where(taken, torch.zeros_like(lost), torch.where(on, lost + 1, lost))
        last = torch.where(taken[:, None, None], torch.cat([where[:, None], last[:, :-1]], dim=1), last)
        when = torch.where(taken[:, None], torch.cat([torch.full_like(when[:, :1], t), when[:, :-1]], dim=1), when)
        places_[:, t] = torch.where(on[:, None], where, places_[:, t])
        sure_[:, t] = sure

        look = look_at(looks, torch.full_like(start, t), where, patch)
        mixed = F.normalize((1 - MIX) * bank[:, 0] + MIX * look, dim=1)
        latest, blended = sure & is_("latest"), sure & is_("blended")
        written = torch.where(blended[:, None], mixed, look)
        its_floor = _likest_wrong(written, looks[t], where, middle, patch)
        instead = latest | blended
        bank[:, 0] = torch.where(instead[:, None], written, bank[:, 0])
        floor[:, 0] = torch.where(instead, its_floor, floor[:, 0])
        # a new view: sure, and yet further from all it knows than half way from a perfect likeness to a wrong one
        new = sure & halves & (best < (1.0 + its) / 2.0)
        spot = torch.where(held < KEEP, held, 1 + (held - KEEP) % (KEEP - 1))  # full: the oldest but the first goes
        bank[row[new], spot[new]] = look[new]
        floor[row[new], spot[new]] = its_floor[new]
        held = held + new.long()
    return places_.view(k, n, n_frames, 2), sure_.view(k, n, n_frames)


def of_video(looks, frames, tracks, seen, labels, patch, every, generator, raw=None, pixels=True):
    """The rows one video gives to each of the three readings.

    looks [T, G, G, D] and frames [T, 3, S, S] on the encoder's device; tracks [points, T, 2] pixels of the square;
    seen [points, T]: visible and inside it; labels: `pointtrack.labels_of` with anchor "last", its "moving" ones
    used, as `reach.py` does.  raw: as `path`.  pixels: whether to match by pixels too, which is the same for every
    encoder.  Lengths are given in pixels of a 256-pixel square."""
    scale = 256.0 / frames.shape[-1]
    out = {"path": path(looks, tracks, seen, patch, every, generator, raw)}
    ways = {"tokens": lambda f, p, o: match_tokens(looks, f, p, o, patch)}
    if pixels:
        ways["pixels"] = lambda f, p, o: match_pixels(frames, f, p, o, patch)

    keep = np.flatnonzero(labels["moving"])
    rows = {name: {key: [] for key in ("found", "alike", "back")} for name in ways}
    shared = {key: [] for key in ("move", "patches", "pair")}
    for pair in pointtrack.PAIR_FRAMES:
        frame, point = labels["frame"][keep].astype(np.int64), labels["point"][keep]
        move = tracks[point, frame] - tracks[point, frame - pair]
        far = np.linalg.norm(move, axis=1)
        some = far >= 1.0  # as `reach.MIN_PIXELS`: under it a label is mostly the annotator's hand
        if not some.any():
            continue
        frame, point, move, far = frame[some], point[some], move[some], far[some]
        now, then = (torch.as_tensor(x, device=looks.device) for x in (frame, frame - pair))
        at = torch.as_tensor(tracks[point, frame], device=looks.device, dtype=torch.float32)
        for name, search in ways.items():
            place, alike, back = match(search, now, at, then)
            rows[name]["found"].append((at - place).float().cpu().numpy().astype(np.float64) * scale)
            rows[name]["alike"].append(alike.float().cpu().numpy().astype(np.float64))
            rows[name]["back"].append(back.float().cpu().numpy().astype(np.float64) * scale)
        shared["move"].append(move * scale)
        shared["patches"].append(far / patch)
        shared["pair"].append(np.full(len(far), pair))

    def together(parts):
        return {key: np.concatenate(value) for key, value in parts.items()} if parts["patches"] else None

    out["match"] = {name: together({**shared, **found}) for name, found in rows.items()}

    given = np.flatnonzero(seen.any(axis=1))
    start = seen[given].argmax(axis=1)
    given, start = given[start < seen.shape[1] - 1], start[start < seen.shape[1] - 1]
    out["memory"] = None
    if len(given):
        true, visible = tracks[given], seen[given]
        first = torch.as_tensor(start, device=looks.device)
        point = torch.as_tensor(true[np.arange(len(given)), start], device=looks.device, dtype=torch.float32)
        places_, sure = follow(looks, first, point, patch)
        still = point[None, :, None].expand(1, -1, true.shape[1], -1)
        found = torch.cat([places_, still]).float().cpu().numpy().astype(np.float64)
        ahead = np.arange(true.shape[1])[None] - start[:, None]
        n, t = np.nonzero(visible & (ahead > 0) & (ahead % SCORED == 0))
        if len(n):
            frame = torch.as_tensor(t, device=looks.device)
            there = torch.as_tensor(true[n, t], device=looks.device, dtype=torch.float32)
            alike = (look_at(looks, frame, there, patch) * look_at(looks, first, point, patch)[n]).sum(dim=1)
            out["memory"] = {
                "error": np.linalg.norm(found[:, n, t] - true[n, t], axis=2) * scale,
                "sure": sure.cpu().numpy()[:, n, t],
                "alike": alike.float().cpu().numpy().astype(np.float64),
                "hidden": was_hidden(visible, start)[n, t],
                "away": np.linalg.norm(true[n, t] - true[n, start[n]], axis=1) / patch,
                "ahead": ahead[n, t],
            }
    return out


def was_hidden(seen, start):
    """seen [points, T], start [points] -> [points, T]: since its start the point has been out of sight for `HIDDEN`
    frames in a row or more, and is seen again."""
    out = np.zeros_like(seen, dtype=bool)
    for i, begin in enumerate(start):
        run, ever = 0, False
        for t in range(int(begin), seen.shape[1]):
            run = 0 if seen[i, t] else run + 1
            ever = ever or run >= HIDDEN
            out[i, t] = ever and seen[i, t]
    return out


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #


def _mean(values, video, some, n_boot, seed):
    """The mean over the rows picked, with an interval from resampling videos: `pointtrack._ratio` with ones below
    the line, made for millions of rows."""
    names, code = np.unique(video[some], return_inverse=True)
    if len(names) == 0:
        return pointtrack._interval(float("nan"), np.array([]), 0)
    total = np.bincount(code, weights=values[some].astype(np.float64), minlength=len(names))
    count = np.bincount(code, minlength=len(names)).astype(np.float64)
    picks = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    return pointtrack._interval(
        total.sum() / count.sum(), total[picks].sum(axis=1) / count[picks].sum(axis=1), len(names)
    )


def _bins(patches):
    for low, high in zip(EDGES, EDGES[1:]):
        yield {"from": low, "to": high if np.isfinite(high) else None}, (patches >= low) & (patches < high)


def read_path(rows, n_boot=1000, seed=0):
    """rows: `path`'s of every video together, and "video"."""
    values = {key: rows[key] for key in ("followed", "watched", "other")}
    values["over"] = rows["followed"] - rows["watched"]
    values["closer"] = (values["over"] > 0) + 0.5 * (values["over"] == 0)
    values["raw"] = rows["raw_over"]
    against = np.isfinite(rows["other"])

    def entry(some):
        out = {"rows": int(some.sum()), "videos": len(np.unique(rows["video"][some]))}
        for key, value in values.items():
            use = some & against if key == "other" else some
            out[key] = _mean(np.where(np.isfinite(value), value, 0.0), rows["video"], use, n_boot, seed)
        return out

    return {
        "by_move": [{**name, **entry(some)} for name, some in _bins(rows["patches"])],
        "by_lag": [{"frames": lag, **entry((rows["lag"] == lag) & (rows["patches"] >= 1.0))} for lag in LAGS],
    }


def read_match(rows, limit, n_boot=1000, seed=0):
    """rows {"move" [n, 2] true, "found" [n, 2], "alike", "back", "patches", "pair", "video"}; limit: pixels off from
    which a match is a wrong one."""
    length, said = np.linalg.norm(rows["move"], axis=1), np.linalg.norm(rows["found"], axis=1)
    way = (rows["move"] * rows["found"]).sum(axis=1) / np.where(said > 0, said, 1.0) / length
    off = np.abs(np.log2(np.maximum(said, 0.25)) - np.log2(length))  # one that says nothing moved said a quarter pixel
    error = np.linalg.norm(rows["found"] - rows["move"], axis=1)
    wrong = error > limit
    unanswered = int(((rows["alike"] == 0) & (said == 0)).sum())
    report = {"rows": len(length), "wrong_is_over_px": limit, "without_a_match": unanswered, "by_move": []}
    for name, some in _bins(rows["patches"]):
        some = some & np.isfinite(error)
        entry = {**name, "rows": int(some.sum()), "videos": len(np.unique(rows["video"][some]))}
        entry["way"] = _mean(way, rows["video"], some, n_boot, seed)
        entry["wrong"] = _mean(wrong.astype(float), rows["video"], some, n_boot, seed)
        for key, value in (("off", off), ("error", error)):
            entry[key] = float(np.median(value[some])) if some.any() else float("nan")
        report["by_move"].append(entry)
    for key, score in (("knows_by_going_back", rows["back"]), ("knows_by_likeness", -rows["alike"])):
        report[key] = knows(score, wrong, rows["video"], n_boot=min(n_boot, 200), seed=seed)
    # what is left if the half it trusts least is thrown away
    trusted = rows["back"] <= np.median(rows["back"])
    report["wrong_of_the_trusted_half"] = _mean(wrong.astype(float), rows["video"], trusted, n_boot, seed)
    return report, {"way": way, "off": off, "error": error}


def read_memory(rows, n_boot=1000, seed=0):
    """rows {"error" [kinds + 1, n] pixels of a 256-pixel square, the last kind `still`; "sure" [kinds, n]; "alike"
    [n]: how alike the point's look at its true place is to its first; "away" [n]: patches from where it was given;
    "hidden" [n]; "video" [n]}."""
    names = [f"{memory}{', foreseen' if foresee else ''}" for memory, foresee in KINDS] + ["still"]
    if len(rows["error"]) != len(names):
        raise ValueError(f"{len(rows['error'])} ways of following, not {len(names)}")
    moved = rows["away"] >= 1.0
    low, high = np.quantile(rows["alike"][moved], [1.0 / 3.0, 2.0 / 3.0]) if moved.any() else (0.0, 0.0)
    of = {
        "all": np.ones(len(moved), dtype=bool), "moved": moved, "changed": moved & (rows["alike"] <= low),
        "unchanged": moved & (rows["alike"] >= high), "hidden": rows["hidden"],
    }  # fmt: skip
    share = np.stack([np.mean([error <= limit for limit in WITHIN], axis=0) for error in rows["error"]])
    on = rows["error"] <= WITHIN[-1]
    report = {"rows": {key: int(some.sum()) for key, some in of.items()}, "ways": {}, "sure": {}, "gains": {}}
    for name, within, still_on in zip(names, share, on):
        report["ways"][name] = {
            key: {
                "within": _mean(within, rows["video"], some, n_boot, seed),
                "followed": _mean(still_on.astype(float), rows["video"], some, n_boot, seed),
            }
            for key, some in of.items()
        }
    for name, sure, still_on in zip(names, rows["sure"], on):
        report["sure"][name] = {
            "on": _mean(sure.astype(float), rows["video"], moved & still_on, n_boot, seed),
            "off": _mean(sure.astype(float), rows["video"], moved & ~still_on, n_boot, seed),
        }
    best = names.index("views, foreseen")
    for other in ("first, foreseen", "fixed, foreseen", "latest, foreseen", "blended, foreseen", "views", "still"):
        # row by row, so that the interval is of the difference
        gain = on[best].astype(float) - on[names.index(other)].astype(float)
        report["gains"][f"over {other}"] = {
            key: _mean(gain, rows["video"], some, n_boot, seed) for key, some in of.items()
        }
    return report


def format_report(report):
    def span(entry):
        if entry is None or not np.isfinite(entry["value"]):
            return "not read"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    def filled(rows):
        return [r for r in rows if r["rows"]]

    def bin_name(r):
        return f"{r['from']:g} to {r['to']:g}" if r["to"] is not None else f"{r['from']:g} or more"

    lines = ["1. THE PATH: how alike a point's look is later, by patches moved"]
    for r in filled(report["path"]["by_move"]):
        lines.append(
            f"  {bin_name(r):<12} {r['rows']:>8} rows   followed {span(r['followed'])}   "
            f"watched {span(r['watched'])}   another point {span(r['other'])}   over {span(r['over'])}   "
            f"closer {span(r['closer'])}   over, place left in {span(r['raw'])}"
        )
    lines.append("   the same by frames between, where it moved a patch or more")
    for r in filled(report["path"]["by_lag"]):
        lines.append(
            f"  {r['frames']:>3} frames {r['rows']:>8} rows   followed {span(r['followed'])}   "
            f"watched {span(r['watched'])}   followed over watched {span(r['over'])}"
        )
    for name, title in (("tokens", "by its token"), ("pixels", f"by the {WINDOW} x {WINDOW} pixels about it")):
        if name not in report["match"]:
            continue
        found = report["match"][name]
        lines.append(
            f"2. THE MATCH, {title}: where was it 1, 2, 4, 6 frames before?  Wrong is over "
            f"{found['wrong_is_over_px']:g} px; {found['without_a_match']} of {found['rows']} had no match"
        )
        for r in filled(found["by_move"]):
            lines.append(
                f"  {bin_name(r):<12} {r['rows']:>8} rows   way {span(r['way'])}   "
                f"distance off by {r['off']:.2f} octaves   {r['error']:.1f} px from the true place   "
                f"wrong {span(r['wrong'])}"
            )
        lines.append(
            f"  knows its mistakes: by going back {span(found['knows_by_going_back'])}   "
            f"by likeness {span(found['knows_by_likeness'])}   wrong in the half it trusts most "
            f"{span(found['wrong_of_the_trusted_half'])}"
        )
    memory = report["memory"]
    lines.append(
        f"3. THE MEMORY: given once and followed; share of frames still within 16 px.  All {memory['rows']['all']} "
        f"frames; those a patch or more from where it was given ({memory['rows']['moved']}); the third of these in "
        f"which it looks least as at first ({memory['rows']['changed']}), and most; after it was hidden "
        f"({memory['rows']['hidden']})"
    )
    for name, found in memory["ways"].items():
        lines.append(
            f"  {name:<18} all {span(found['all']['followed'])}   moved {span(found['moved']['followed'])}   "
            f"changed {span(found['changed']['followed'])}   unchanged {span(found['unchanged']['followed'])}   "
            f"after hidden {span(found['hidden']['followed'])}   1 to 16 px {span(found['moved']['within'])}"
        )
    for name, found in memory["sure"].items():
        lines.append(f"  {name:<18} sure where it is on it {span(found['on'])}   where it is not {span(found['off'])}")
    for name, found in memory["gains"].items():
        lines.append(
            f"  views, foreseen, {name:<23} all {span(found['all'])}   moved {span(found['moved'])}   "
            f"changed {span(found['changed'])}   unchanged {span(found['unchanged'])}   "
            f"after hidden {span(found['hidden'])}"
        )
    return "\n".join(lines)
