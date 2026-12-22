# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test R3 of V3_STRING/EVAL_PROTOCOL.md: on real video, against point tracks
that people annotated (TAP-Vid-DAVIS), does a readout of how far a point moves
in 0.25 s keep its answer when the two frames of the token come closer?

No teacher takes part.  The label of a point at frame s is its displacement
between frame s and frame s + 6 (0.25 s at 24 frames per second), in pixels of
the square picture the encoder is shown.  The feature is the encoder's token
that contains the point at frame s, when the token's two frames are
(s, s + pair) for pair = 1, 2, 4 or 6 frames.  A ridge readout of log2 of the
label's length is fitted at ONE pair and used at every pair:

  codes speed          the readout's answer does not change with the pair:
                       slope 0 of its signed error against log2(pair / fitted
                       pair).
  codes displacement   the answer shrinks or grows with the pair: slope 1 for a
                       readout that reads the displacement exactly.

The same analysis as the rendered test (kinematics.py), on real motion.

That slope alone cannot be read on real video.  A readout that explains
little of the label answers close to the mean whatever it is shown, so its
slope is near 0 for ANY encoder: a displacement code read with noise gives a
slope well under 1, and a feature of pure noise gives exactly 0.  So the
slope is reported together with the readout's SENSITIVITY, the slope of its
answer against the label itself at the fitted pair on held-out videos (1 for
a perfect readout, 0 for one that knows nothing), and with their ratio, the
SHARE: of what the readout's answer follows when the label changes, the part
it also follows when only the pair changes.  For a displacement code the two
are the same number, noise or not, and the share is 1; for a speed code the
share is 0.  A share is read only when the sensitivity is at least
`MIN_SENSITIVITY` with an interval above 0.

Two ways of showing the token (as in realvideo.py):

  clip    8 tokens whose first frames are 6 frames apart: token i is frames
          (s0 + 6 i, s0 + 6 i + pair).  The frame 0.25 s after a token's first
          frame is then the next token's first frame.  Every frame of a video
          that leaves room for the clip starts one, so a label is scored at
          each of the places in a clip it can take.
  alone   the token's two frames by themselves, a clip of T = 2.
  past    the token LAST in a short clip sampled at an even rate: with
          `PAST_TOKENS` = 4 and `PAST_STRIDE` = 2 the clip is the 8 frames
          s - 6 pair, s - 5 pair, ..., s, s + pair, a video at 24 / pair frames
          per second that ends with the token's own two frames.  Nothing in
          it is later than the token's second frame, so the frame 0.25 s
          after s is not there to be looked up (it is, in "clip"), and the
          tokens before it are spaced in proportion to the pair, so nothing
          in it spans 0.25 s at every pair (it does, in "clip", from one
          token to the next).  Run only when asked for (`collect`).

Which frame the pairs share (`ANCHORS`).  As above, "first": the pairs of a
label all START at its frame s, (s, s + pair), the label is the move from s to
s + 6, and the token read is at the patch that holds the point at s.  "last":
the pairs all END at s, (s - pair, s), the label is the move from s - 6 to s,
and the token is still read at the patch that holds the point at s.  The
second is for an encoder whose token describes its own frame from that frame
and earlier ones (a token per frame, causal: LeVJEPA).  Its later frame's
token is the one read, and with "first" that token is of another frame at
every pair and is read at a patch the point may have left; with "last" it is
the token of ONE frame at the point's own patch, and the pairs differ only
in which earlier frame came before.  "clip" is not built for "last".

One more input, for the readout and not for the encoder (`STATIC`): the token's
first frame shown twice.  A readout fitted on those features can only use what
the picture looks like (which objects are usually fast, motion blur).  If the
readout on a real pair is no better than that, the test measures appearance.
What a readout takes from appearance does not change with the pair, so it
lowers the share of a displacement code below 1.  A third analysis
(`MOTION`) therefore subtracts, from the feature of a token fed alone, the
feature of its first frame shown twice, and fits the readouts on the
difference.

A false clock (`told_cells`, lone tokens of an encoder that takes times).
That the readout's answer does not move with the pair says the feature is in
units of time; it does not say the encoder got there by its clock.  So the
same two frames are fed again and the encoder is told another number of
frames lies between them: every whole number from 1 to 6, the range training
drew.  Only the times change, never the frames.  An encoder that converts by
its clock, told t frames where p are shown, describes a video t / p times
slower, whose point moves p / t as far in 0.25 s: the answer of the readout
fitted at p under the true clock should fall by log2(t / p) times its
sensitivity.  For the readout of each pair:

  clock share   slope of the answer against -log2(frames told), over the
                sensitivity: 1 if the clock is followed, 0 if it is ignored.
                Given over three sets of times: those of the first run
                (`first_cells`), 1, 2, 4, 6 frames, and all six.
  move          the mean answer told t frames minus the mean answer under
                the true clock, in octaves.
  response      the clock share between two neighbouring times told (1 to 2,
                2 to 3, ...): the clock need not be followed alike
                everywhere.  Also over the wider steps 1 to 2, 2 to 4 and 4
                to 6, which are not divided by a fraction of an octave.
  frame share   the clock held, the frames changed: the answer to the pair p
                under its true clock minus the answer to the readout's own
                pair told p frames, against log2(p / fitted pair), over the
                sensitivity.  1 if, at a given time told, the frames are
                read as a displacement code.  Given a second way, with every
                input told the readout's own time: the answer to the pair p
                told q frames minus the answer to the pair q under its true
                clock.  The first holds the clock at a different time for
                each pair, the second at one time for all; they differ only
                if what the clock does depends on the frames shown.  Their
                mean, and their difference (the interaction), are given too.
  5 between     where the answer told 5 frames lies between those told 4 and
  4 and 6       6: 0 at the first, 1 at the second.  A response that is even
                in the logarithm of the time gives log(5/4) / log(6/4) =
                0.55; a jump at 6 frames gives less.  A ratio of two moves,
                so it does not divide by the quarter octave from 5 to 6.
                Read only if the answer does move from 4 to 6 frames told
                (the interval of that move leaves out 0); if it does not,
                the ratio is of two noises.

The slope of the pair test is exactly the first frame slope minus the clock
slope over 1, 2, 4, 6 frames: the pair test changes frames and clock together.

Dealing the videos into folds another way (`fold_draw`, `headline`).  The
intervals resample videos and do not fit the readouts again, so they leave
out how much a number owes to which videos a readout was fitted on.  The
command can repeat the whole analysis for other partitions of the videos and
report the range of each headline number.

The response to the clock by how far the point moves (`by_motion`, from the
rows a false-clock run saved, no encoder).  The response differs between
pairs.  What differs between the inputs of two pairs told the same time is
the picture alone, mostly how far things move between the two frames.  The
rows of one pair are split into thirds by the label (the length of the move
in 0.25 s), and the clock slope is given for each third.  Inside a pair the
readout is the same for every row, so a response that changes from the
slowest third to the fastest is the motion's doing, and one that changes
only between pairs is the readouts'.

Videos are split into 5 folds by sorted name.  A readout is fitted on four
folds (one of them chooses the ridge strength, then all four are refitted)
and scored on the fifth, so no readout is scored on a video it was fitted on.
Intervals are from resampling videos.  Nothing here imports a model: `collect`
takes the encoder as a function.
"""

import numpy as np
import torch
from PIL import Image

from evals.input_format_study import probes, realvideo

FPS = realvideo.FPS
PAIR_FRAMES = realvideo.PAIR_FRAMES  # frames between the two frames of a token: 1, 2, 4, 6
CANONICAL_FRAMES = realvideo.CANONICAL_FRAMES  # 6 frames, 0.25 s: the span of the label
N_TOKENS = realvideo.N_TOKENS
TOKEN_STRIDE = realvideo.TOKEN_STRIDE
STATIC = 0  # "pair" of the appearance control: the first frame twice
SHOWN = (0,) + tuple(PAIR_FRAMES)  # offsets from s at which the point must be visible and in the square
MIN_MOVE = 2.0  # pixels of the square over 0.25 s: below this a label is mostly annotation error
N_FOLDS = 5
MIN_LABELS = 5000  # fewer moving labels than this and no model is run
FAST_MOVE = 12.0  # pixels over 0.25 s, 2 px per frame: labels whose motion is not under a pixel at the shortest pair
MIN_SENSITIVITY = 0.25  # below this the readout follows the label too little for its slope to be read
LAYOUTS = ("clip", "alone")  # what `collect` runs unless told otherwise
PAST = "past"  # the token last in a clip sampled at an even rate (see the module's text)
ANCHORS = ("first", "last")  # the frame the pairs of a label share: they start at it, or end at it
EVERY_LAYOUT = LAYOUTS + (PAST,)
PAST_TOKENS = 4  # tokens of that clip: 8 frames
PAST_STRIDE = 2  # frames between its tokens, in pairs: 2 makes every frame one pair after the last
MOTION_BINS = 3  # `by_motion`: the rows of a pair are split into this many parts by the label
MOTION_STEPS = ((1, 2), (2, 4), (4, 6))  # frames told between which `by_motion` gives the response
MOTION = "alone_motion"  # analysed from "alone": the feature minus the feature of the first frame twice
REFERENCES = ("displacement", "rescaled")  # encoders that do not exist: their feature is read off the annotations
REFERENCE_FLOOR = 0.25  # pixels: a shorter move between two frames is taken as this long
CONVERSIONS = ("steady", "moving points", "all points")  # how a move shown and a time told become 0.25 s (`convert`)
CONVERSION_BAND = 0.25  # octaves: spread of the weights of the local mean in `conversion_curve`
CONVERSION_ROWS = 50  # a move is supported at a time told if this many rows show it, within the band,
CONVERSION_VIDEOS = 5  # from this many videos
CONVERSION_STEP = 0.125  # octaves between the moves at which the curve is held
CONVERSION_TOP = 8.0  # log2 px: the longest of them, the side of the square
PLACES = (("first token", (0,)), ("middle tokens", tuple(range(1, N_TOKENS - 1))), ("last token", (N_TOKENS - 1,)))
ORDER_GAP = 6  # frames between the two pictures of the check of which number is x
ORDER_MOVE = 8.0  # pixels of the original frame: labels the check uses
ORDER_HALF = 4  # the check compares squares of 9 x 9 pixels
ORDER_MOST = 4000  # labels the check reads, spread evenly over the file


def told_cells():
    """{pair: the frames a lone token of that pair is told lie between its two
    frames}: every whole number in the range training drew, but the pair
    itself, which is the true clock."""
    low, high = (int(round(value)) for value in realvideo.TRAINED_PAIR_FRAMES)
    return {pair: tuple(told for told in range(low, high + 1) if told != pair) for pair in PAIR_FRAMES}


def first_cells():
    """The false clocks of the first run (2026-12-15), a part of `told_cells`:
    the dials of R2 for which dial x pair is a whole number of frames in the
    range training drew.  Kept so that its clock share can be had again."""
    low, high = realvideo.TRAINED_PAIR_FRAMES
    cells = {}
    for pair in PAIR_FRAMES:
        cells[pair] = tuple(
            int(round(dial * pair))
            for dial in realvideo.DIALS
            if dial != 1.0
            and low - 1e-9 <= dial * pair <= high + 1e-9
            and abs(dial * pair - round(dial * pair)) < 1e-9
        )
    return cells


# --------------------------------------------------------------------------- #
# geometry: from the file's coordinates to the square the encoder is shown
# --------------------------------------------------------------------------- #


def square_geometry(width, height, size):
    """How `realvideo.square_image` turns a width x height frame into a
    size x size picture: {"width", "height"} of the resized frame and
    {"left", "top"} of the square cut from it."""
    scale = size / min(width, height)
    new_width, new_height = max(size, round(width * scale)), max(size, round(height * scale))
    return {
        "width": new_width,
        "height": new_height,
        "left": (new_width - size) // 2,
        "top": (new_height - size) // 2,
    }


def to_square(points, width, height, size, order="xy"):
    """Points of the file, [..., 2] as shares of the frame's width and height,
    in pixels of the square: [..., 2] as (x, y), where (0, 0) is the top-left
    corner of the square's top-left pixel.  `order` names which of the file's
    two numbers comes first."""
    if order not in ("xy", "yx"):
        raise ValueError(f"order {order!r}: xy or yx")
    points = np.asarray(points, dtype=np.float64)
    x, y = (points[..., 0], points[..., 1]) if order == "xy" else (points[..., 1], points[..., 0])
    g = square_geometry(width, height, size)
    return np.stack([x * g["width"] - g["left"], y * g["height"] - g["top"]], axis=-1)


def square_frames(video, size):
    """uint8 [n, H, W, 3] -> [n, 3, size, size] float32, the encoder's input:
    exactly what `realvideo.load_square` makes of the same frames."""
    return torch.stack([realvideo.square_image(Image.fromarray(frame), size) for frame in np.asarray(video)])


def _square_of_pixels(video, index, centre):
    """Grey 9 x 9 square of frame `index` around `centre` (x, y)."""
    px, py = centre
    cut = video[index, py - ORDER_HALF : py + ORDER_HALF + 1, px - ORDER_HALF : px + ORDER_HALF + 1]
    return cut.astype(np.float32).mean(axis=2)


def _followed_share(data, order, most):
    """Of the moving labels of the file, read with `order`, the share in
    which the pixels around the point in frame s look more like those around
    the point's new place in frame s + 6 than like those at its old place in
    frame s + 6.  Returns (share, labels compared)."""
    candidates = []
    pixels = {}
    for name in sorted(data):
        record = data[name]
        height, width = record["video"].shape[1:3]
        points = np.asarray(record["points"], dtype=np.float64)
        x, y = (points[..., 0], points[..., 1]) if order == "xy" else (points[..., 1], points[..., 0])
        pixels[name] = np.rint(np.stack([x * width, y * height], axis=-1)).astype(np.int64)
        visible = ~np.asarray(record["occluded"], dtype=bool)
        if visible.shape[1] <= ORDER_GAP:
            continue
        both = visible[:, :-ORDER_GAP] & visible[:, ORDER_GAP:]
        moved = np.linalg.norm((pixels[name][:, ORDER_GAP:] - pixels[name][:, :-ORDER_GAP]).astype(np.float64), axis=-1)
        candidates += [(name, int(i), int(f)) for i, f in zip(*np.nonzero(both & (moved >= ORDER_MOVE)))]
    wins = total = 0
    for name, point, frame in candidates[:: max(1, len(candidates) // most)]:
        video = data[name]["video"]
        height, width = video.shape[1:3]
        old, new = tuple(pixels[name][point, frame]), tuple(pixels[name][point, frame + ORDER_GAP])
        if not all(
            ORDER_HALF <= px < width - ORDER_HALF and ORDER_HALF <= py < height - ORDER_HALF for px, py in (old, new)
        ):
            continue
        before = _square_of_pixels(video, frame, old)
        followed = np.abs(_square_of_pixels(video, frame + ORDER_GAP, new) - before).mean()
        stayed = np.abs(_square_of_pixels(video, frame + ORDER_GAP, old) - before).mean()
        wins += int(followed < stayed)
        total += 1
    return (wins / total if total else 0.0), total


def point_order(data, most=ORDER_MOST):
    """Which of a point's two numbers is x, decided on the pixels.

    A tracked point shows the same surface in both frames.  So the square of
    pixels around the point in frame s should look more like the square around
    WHERE THE POINT WENT in frame s + 6 than like the square at the old place
    in frame s + 6.  Under the right reading of the two numbers that holds for
    most moving points; under the wrong one the places are arbitrary and it
    does not.  Returns ("xy" or "yx", {"xy": share, "yx": share, "labels":
    {"xy": n, "yx": n}}); raises ValueError when neither reading stands out
    (a share of at least 0.6 over at least 50 labels, 0.15 above the other)."""
    share, counted = {}, {}
    for order in ("xy", "yx"):
        share[order], counted[order] = _followed_share(data, order, most)
    report = {"xy": share["xy"], "yx": share["yx"], "labels": counted}
    for order, other in (("xy", "yx"), ("yx", "xy")):
        if counted[order] >= 50 and share[order] >= 0.6 and share[order] >= share[other] + 0.15:
            return order, report
    raise ValueError(
        f"cannot tell which of a point's two numbers is x: following the point beats staying in "
        f"{share['xy']:.2f} of {counted['xy']} labels read as (x, y) and {share['yx']:.2f} of "
        f"{counted['yx']} read as (y, x)"
    )


# --------------------------------------------------------------------------- #
# labels
# --------------------------------------------------------------------------- #


def _anchor_sign(anchor):
    """+1 if the pairs of a label start at its frame, -1 if they end at it."""
    if anchor not in ANCHORS:
        raise ValueError(f"the frame the pairs share is one of {ANCHORS}: got {anchor!r}")
    return 1 if anchor == "first" else -1


def labels_of(points, occluded, width, height, size, patch, order="xy", anchor="first"):
    """The labels one video gives.

    points [points, frames, 2] and occluded [points, frames] as in the file.
    A label is a (point, frame s) at which the point is visible and inside
    the square in each of the frames s, s + 1, s + 2, s + 4 and s + 6: every
    frame an encoder is shown for that token at any pair, and the far end of
    the label.  Returns {"point", "frame", "dx", "dy" (pixels of the square
    from s to s + 6), "token" (index of the patch that holds the point at s,
    rows first), "moving" (length at least MIN_MOVE)}, one entry per label,
    ordered by frame and then by point.

    anchor="last": the frames are s, s - 1, s - 2, s - 4 and s - 6, and "dx",
    "dy" are the move from s - 6 to s.  "frame" is s and "token" the patch at
    s, as before."""
    sign = _anchor_sign(anchor)
    square = to_square(points, width, height, size, order)  # [points, frames, 2]
    visible = ~np.asarray(occluded, dtype=bool)
    inside = (square >= 0).all(axis=-1) & (square < size).all(axis=-1)
    ok = visible & inside
    n_frames = ok.shape[1]
    span = max(SHOWN)
    lowest = 0 if sign > 0 else span  # the first frame a label can be at
    if n_frames <= span:
        usable = np.zeros((len(ok), 0), dtype=bool)
    else:
        usable = np.ones((len(ok), n_frames - span), dtype=bool)
        for offset in SHOWN:
            usable &= ok[:, lowest + sign * offset : lowest + sign * offset + n_frames - span]
    frame, point = np.nonzero(usable.T)  # by frame, then by point
    frame = frame + lowest
    here, other = square[point, frame], square[point, frame + sign * CANONICAL_FRAMES]
    start, end = (here, other) if sign > 0 else (other, here)
    grid = size // patch
    column = np.floor(here[:, 0] / patch).astype(np.int64)
    row = np.floor(here[:, 1] / patch).astype(np.int64)
    moved = end - start
    return {
        "point": point.astype(np.int32),
        "frame": frame.astype(np.int32),
        "dx": moved[:, 0],
        "dy": moved[:, 1],
        "token": row * grid + column,
        "moving": np.linalg.norm(moved, axis=1) >= MIN_MOVE,
    }


def fold_draw(names, n_folds=N_FOLDS, seed=0):
    """{name: fold}: the videos dealt into folds of equal size in an order
    drawn with `seed`, in place of the order of their names (`fold_of`)."""
    ordered = sorted(names)
    order = np.random.default_rng(seed).permutation(len(ordered))
    return {ordered[int(i)]: k % n_folds for k, i in enumerate(order)}


def headline(report):
    """{name: value}: the numbers of a report that are read, flat, for
    comparing one way of dealing the videos into folds with another."""
    out = {}
    for fitted, entry in report["readout"].items():
        out[f"pair share, fitted at {fitted}"] = entry["share"]["value"]
        out[f"sensitivity, fitted at {fitted}"] = entry["sensitivity"]["value"]
    for fitted, entry in report.get("clock", {}).items():
        out[f"clock share over all times, pair {fitted}"] = entry["all"]["share"]["value"]
        for key, name in (("pairs", "over 1, 2, 4, 6 frames"), ("first", "over the times of the first run")):
            if key in entry:
                out[f"clock share {name}, pair {fitted}"] = entry[key]["share"]["value"]
        for kind in ("steps", "wide_steps"):
            for step, found in entry.get(kind, {}).items():
                out[f"response {step.replace('-', ' to ')}, pair {fitted}"] = found["share"]["value"]
        for key, name in (
            ("frames", "frame share"),
            ("frames_own_time", "frame share at the readout's time"),
            ("frames_mean", "frame share, mean of the two"),
            ("frames_difference", "frame share, first less second"),
        ):
            if key in entry:
                out[f"{name}, pair {fitted}"] = entry[key]["share"]["value"]
        if "five_between_four_and_six" in entry:
            found = entry["five_between_four_and_six"]
            out[f"5 frames between 4 and 6, pair {fitted}"] = found["value"] if found["read"] else float("nan")
    return out


def past_reach(n_tokens=PAST_TOKENS, stride=PAST_STRIDE):
    """Frames a "past" clip needs before the labelled token's first frame, at
    the widest pair.  Refuses a clip training could not have drawn: tokens
    closer than a pair, or further apart than the longest spacing drawn."""
    if n_tokens < 2:
        raise ValueError("a clip that ends at the token needs at least one token before it")
    if stride < 1 or stride * max(PAIR_FRAMES) > realvideo.TRAINED_SPACING_FRAMES:
        raise ValueError(
            f"tokens {stride} pairs apart: training drew spacings from one pair up to "
            f"{realvideo.TRAINED_SPACING_FRAMES:g} frames, and the widest pair is {max(PAIR_FRAMES)}"
        )
    return (n_tokens - 1) * stride * max(PAIR_FRAMES)


def past_frames(first, pair, n_tokens=PAST_TOKENS, stride=PAST_STRIDE):
    """[2 * n_tokens] frame numbers of the "past" clip whose last token is
    (first, first + pair): the tokens before it start `stride` pairs apart."""
    starts = first - (n_tokens - 1 - np.arange(n_tokens)) * stride * pair
    return np.stack([starts, starts + pair], axis=1).reshape(-1)


def clip_starts(n_frames):
    """First frames of the clips a video gives: every frame from which the 8
    tokens and the widest pair of the last one still exist."""
    last = (N_TOKENS - 1) * TOKEN_STRIDE + max(PAIR_FRAMES)
    return list(range(0, n_frames - last))


def fold_of(names, n_folds=N_FOLDS):
    """{video: fold}: the videos in sorted order, dealt out in turn."""
    return {name: i % n_folds for i, name in enumerate(sorted(names))}


# --------------------------------------------------------------------------- #
# running the encoder
# --------------------------------------------------------------------------- #


def later_frame_tokens(features, n_frames, tokens_per_step):
    """The test's tokens from an encoder that gives one token per patch of
    every FRAME, in (frame, row, column) order: [b, n_frames x P, D] ->
    [b, n_frames / 2 x P, D], the tokens of the second frame of every pair of
    frames fed.  The test reads one token per patch of a PAIR of frames, and
    an encoder with tubelets of two frames gives exactly that.  Of the two
    tokens such an encoder gives at a patch, the later frame's is the one
    that can hold what moved: where a frame attends only to itself and to
    earlier frames (LeVJEPA), the first frame's token has not seen the second
    (`change_with_the_later_frame` measures it)."""
    if n_frames < 2 or n_frames % 2:
        raise ValueError(f"the test feeds pairs of frames: {n_frames} frames are not a number of pairs")
    if features.ndim != 3 or features.shape[1] != n_frames * tokens_per_step:
        raise ValueError(
            f"features of shape {tuple(features.shape)} are not one token per patch of each of {n_frames} "
            f"frames of {tokens_per_step} patches"
        )
    per_frame = features.reshape(len(features), n_frames, tokens_per_step, features.shape[2])
    return per_frame[:, 1::2].reshape(len(features), (n_frames // 2) * tokens_per_step, features.shape[2])


def change_with_the_later_frame(encode, first, second, other, tokens_per_step):
    """For an encoder with one token per patch of every frame: how far the
    tokens of (first, second) fed alone move when `second` is replaced by
    `other`, as a share of the tokens' own mean size.  Returns (the first
    frame's tokens, the second frame's).  The first is 0 for an encoder whose
    frames attend only to earlier ones; the second must not be.

    encode(clip [1, 3, 2, H, W]) -> [1, 2 x P, D]; the frames are [3, H, W]."""
    shown = encode(torch.stack([first, second], dim=1)[None]).float()
    swapped = encode(torch.stack([first, other], dim=1)[None]).float()
    for out in (shown, swapped):
        if out.ndim != 3 or out.shape[:2] != (1, 2 * tokens_per_step):
            raise ValueError(f"features of shape {tuple(out.shape)} for two frames of {tokens_per_step} patches")
    moved = []
    for frame in (0, 1):
        part = slice(frame * tokens_per_step, (frame + 1) * tokens_per_step)
        size = float(shown[:, part].abs().mean())
        moved.append(float((shown[:, part] - swapped[:, part]).abs().mean()) / size if size > 0 else float("nan"))
    return moved[0], moved[1]


def _checked(features, clips, steps, tokens_per_step):
    """The encoder's output, refused unless it is [clips, steps x tokens per
    time-step, D]: a token is picked by its number, so one token too many
    would shift every pick without any error."""
    if features.ndim != 3 or len(features) != clips or features.shape[1] != steps * tokens_per_step:
        raise ValueError(
            f"features of shape {tuple(features.shape)} for {clips} clips of {steps} time-steps "
            f"of {tokens_per_step} tokens"
        )
    return features


def _alone(student, frames, firsts, pair, timed, batch_size, tokens_per_step, told_frames=None):
    """Features of the tokens (first, first + pair), each fed as a clip of two
    frames: [len(firsts), P, D] on the CPU.  pair = STATIC feeds the first
    frame twice; an encoder that takes times is told they are 0.25 s apart,
    which is how it is told that nothing moved.  `told_frames`, for a real
    pair: the frames the encoder is told lie between the two, a false clock."""
    firsts = torch.as_tensor(np.asarray(firsts), dtype=torch.long)
    told = CANONICAL_FRAMES / FPS if pair == STATIC else (pair if told_frames is None else told_frames) / FPS
    out = []
    for i in range(0, len(firsts), batch_size):
        first = firsts[i : i + batch_size]
        clip = torch.stack([frames[first], frames[first + pair]], dim=2)  # [b, 3, 2, H, W]
        times = torch.tensor([[0.0, told]], dtype=torch.float32).expand(len(first), -1) if timed else None
        out.append(_checked(student(clip, times), len(first), 1, tokens_per_step).float().cpu())
    return torch.cat(out)


def _clips(student, frames, starts, pair, timed, batch_size, tokens_per_step):
    """Features of the clips that start at `starts`: [len(starts), N_TOKENS,
    P, D] on the CPU."""
    out = []
    for i in range(0, len(starts), batch_size):
        index = np.stack([realvideo.student_frames(start, pair) for start in starts[i : i + batch_size]])
        clip = frames[torch.as_tensor(index)].permute(0, 2, 1, 3, 4)  # [b, 3, 16, H, W]
        times = torch.from_numpy(np.stack([realvideo.claimed_times(row, 1.0) for row in index])) if timed else None
        features = _checked(student(clip, times), len(index), N_TOKENS, tokens_per_step).float().cpu()
        out.append(features.reshape(len(index), N_TOKENS, tokens_per_step, features.shape[2]))
    return torch.cat(out)


def _past(student, frames, firsts, pair, timed, batch_size, tokens_per_step, n_tokens, stride):
    """Features of the tokens (first, first + pair), each the last token of
    its "past" clip (`past_frames`): [len(firsts), P, D] on the CPU.  An
    encoder that takes times is told the true ones."""
    out = []
    for i in range(0, len(firsts), batch_size):
        index = np.stack([past_frames(first, pair, n_tokens, stride) for first in firsts[i : i + batch_size]])
        if index.min() < 0 or index.max() >= len(frames):
            raise ValueError("a clip that ends at the token reaches outside its video")
        clip = frames[torch.as_tensor(index)].permute(0, 2, 1, 3, 4)  # [b, 3, 2 n_tokens, H, W]
        times = torch.from_numpy(np.stack([realvideo.claimed_times(row, 1.0) for row in index])) if timed else None
        features = _checked(student(clip, times), len(index), n_tokens, tokens_per_step).float().cpu()
        out.append(features.reshape(len(index), n_tokens, tokens_per_step, features.shape[2])[:, -1])
    return torch.cat(out)


def collect(
    student,
    videos,
    load,
    timed,
    tokens_per_step,
    batch_size=16,
    log=None,
    layouts=LAYOUTS,
    told=None,
    past=(PAST_TOKENS, PAST_STRIDE),
    anchor="first",
    frame_means=False,
):
    """Run the encoder over the labelled tokens.

    student(clip [b, 3, T, H, W], times [b, T] seconds or None) -> [b, tokens, D]
        with T = 16 (8 time-steps of tokens) or T = 2 (one).
    videos: [(name, labels)] with `labels` from `labels_of`; only the moving
        labels are used.
    load(name) -> frames [n, 3, H, W] on the encoder's device.
    tokens_per_step: tokens the encoder gives for two frames, (H / patch) x
        (W / patch); its output is refused if it has any other number.

    Returns {"videos": names that gave a row, layout: rows}, where rows is
    {"video" (index into "videos"), "point", "frame", "dx", "dy", "position"
    (place of the token in its clip; 0 when alone), "x": {pair: float32 [rows,
    D]}}.  The rows of a layout are the same at every pair, in the same
    order.  "alone" also holds pair STATIC.  Only the layouts named are run;
    the others are None.  "past" (`past` = (tokens, stride in pairs), see
    `past_frames`) holds the labels with room for the clip before them, each
    at the last place of its clip.  With `told` ({pair: frames told}, see `told_cells`;
    the encoder must take times) "alone" also holds "x_told": {pair: {frames
    told: float32 [rows, D]}}, the same tokens told a false clock.

    anchor="last" (labels from `labels_of` with the same anchor): the pair of
    a label at frame s is (s - pair, s) and its "past" clip ends at s.  The
    first frame twice is then frame s twice.  "clip" is refused.

    frame_means=True: "alone" also holds "mean": {pair: float32 [rows, D]},
    for each row and input the mean of the tokens of every patch of the
    time-step the row's token is read from (`frame_mean_parts`)."""
    unknown = [layout for layout in layouts if layout not in EVERY_LAYOUT]
    if unknown or not layouts:
        raise ValueError(f"layouts are among {EVERY_LAYOUT}, and at least one: got {tuple(layouts)}")
    back = _anchor_sign(anchor) < 0
    if back and "clip" in layouts:
        raise ValueError('the layout "clip" is not built for pairs that end at the frame of the label')
    past_tokens, past_stride = past
    reach = past_reach(past_tokens, past_stride) if PAST in layouts else 0
    if back:
        reach += max(PAIR_FRAMES)  # the labelled token's own first frame is a pair before s
    if told and not timed:
        raise ValueError("an encoder that takes no times cannot be told a false clock")
    if told and "alone" not in layouts:
        raise ValueError("a false clock is told to tokens fed alone")
    if told and any(pair not in PAIR_FRAMES or pair in several for pair, several in told.items()):
        raise ValueError("a false clock is told to a pair of the test, and is not that pair's own time")
    if told and any(t not in told_cells()[pair] for pair, several in told.items() for t in several):
        raise ValueError("a time told is a whole number of frames in the range training drew")
    falsified = {(pair, frames_told): [] for pair, several in (told or {}).items() for frames_told in several}
    parts = {
        layout: {key: [] for key in ("video", "point", "frame", "dx", "dy", "position")} for layout in EVERY_LAYOUT
    }
    features = {
        "clip": {pair: [] for pair in PAIR_FRAMES},
        "alone": {pair: [] for pair in (STATIC,) + PAIR_FRAMES},
        PAST: {pair: [] for pair in PAIR_FRAMES},
    }
    means = {pair: [] for pair in features["alone"]}
    names = []
    for number, (name, labels) in enumerate(videos):
        keep = np.flatnonzero(labels["moving"])
        if len(keep) == 0:
            continue
        frames = load(name)
        names.append(name)
        frame, token = labels["frame"][keep], labels["token"][keep]

        def add(layout, rows, position):
            part = parts[layout]
            part["video"].append(np.full(len(rows), len(names) - 1, dtype=np.int32))
            part["position"].append(np.full(len(rows), position, dtype=np.int8))
            for key in ("point", "frame", "dx", "dy"):
                part[key].append(labels[key][keep[rows]])

        firsts, where = np.unique(frame, return_inverse=True)

        def begins(at, pair):  # first frames of the pairs whose shared frame is `at`
            return at - pair if back else at

        if "alone" in layouts:
            add("alone", np.arange(len(keep)), 0)
            for pair in features["alone"]:
                starts = begins(firsts, pair)
                out = _alone(student, frames, starts, pair, timed, batch_size * N_TOKENS, tokens_per_step)
                features["alone"][pair].append(out[torch.as_tensor(where), torch.as_tensor(token)].numpy())
                if frame_means:
                    means[pair].append(out.mean(dim=1)[torch.as_tensor(where)].numpy())
            for pair, frames_told in falsified:
                out = _alone(
                    student, frames, begins(firsts, pair), pair, timed, batch_size * N_TOKENS, tokens_per_step,
                    frames_told,
                )  # fmt: skip
                falsified[(pair, frames_told)].append(out[torch.as_tensor(where), torch.as_tensor(token)].numpy())

        behind = np.flatnonzero(frame >= reach) if PAST in layouts else np.array([], dtype=np.int64)
        if len(behind):
            add(PAST, behind, past_tokens - 1)
            ends, which = np.unique(frame[behind], return_inverse=True)
            for pair in PAIR_FRAMES:
                out = _past(
                    student, frames, begins(ends, pair), pair, timed, batch_size, tokens_per_step, past_tokens,
                    past_stride,
                )  # fmt: skip
                features[PAST][pair].append(out[torch.as_tensor(which), torch.as_tensor(token[behind])].numpy())

        starts = clip_starts(len(frames)) if "clip" in layouts else []
        picks = []  # (row of `keep`, clip, place in the clip), in the order the rows are written
        for place in range(N_TOKENS):
            clip_of = {start + place * TOKEN_STRIDE: c for c, start in enumerate(starts)}
            rows = np.flatnonzero(np.isin(frame, list(clip_of)))
            if len(rows):
                add("clip", rows, place)
                picks.append((rows, np.array([clip_of[f] for f in frame[rows]]), place))
        if picks:
            for pair in PAIR_FRAMES:
                out = _clips(student, frames, starts, pair, timed, batch_size, tokens_per_step)
                for rows, clip, place in picks:
                    features["clip"][pair].append(
                        out[torch.as_tensor(clip), place, torch.as_tensor(token[rows])].numpy()
                    )
        if log:
            log(
                f"{number + 1}/{len(videos)} {name}: {len(keep)} labels, {len(starts)} clips, "
                f"{sum(len(rows) for rows, _, _ in picks)} rows in clips"
                + (f", {len(behind)} at the end of a clip of their past" if PAST in layouts else "")
            )
    out = {"videos": names}
    for layout in EVERY_LAYOUT:
        part = parts[layout]
        if not part["video"]:
            out[layout] = None
            continue
        rows = {key: np.concatenate(values) for key, values in part.items()}
        rows["x"] = {pair: np.concatenate(values).astype(np.float32) for pair, values in features[layout].items()}
        if layout == "alone" and frame_means:
            rows["mean"] = {pair: np.concatenate(values).astype(np.float32) for pair, values in means.items()}
        if layout == "alone" and falsified:
            rows["x_told"] = {pair: {} for pair in told}
            for (pair, frames_told), values in falsified.items():
                rows["x_told"][pair][frames_told] = np.concatenate(values).astype(np.float32)
        out[layout] = rows
    return out


# --------------------------------------------------------------------------- #
# references: what a perfect code would score on these labels
# --------------------------------------------------------------------------- #


def reference_rows(videos, squares, kind, floor=REFERENCE_FLOOR):
    """Rows of the layout "alone" for an encoder that does not exist: its
    feature is read off the annotations, so that the analysis says what a
    perfect code scores on these labels.  Real motion is not steady and the
    annotations are not exact, so the move between two frames 1 apart is not
    a sixth of the move between two frames 6 apart, and neither reference
    need land on 1 or 0.

      displacement   [log2 of how far the point moves between the two frames
                     shown, cos and sin of the direction of that move]: a
                     code of displacement with no error of its own.
      rescaled       the same, with the length multiplied by 6 / pair: the
                     move the pair shows, scaled to 0.25 s by its two times.
                     The best code of speed that uses nothing but the token's
                     own two frames and their clock.

    videos: [(name, labels)] as for `collect`.  squares: {name: [points,
    frames, 2]}, the points in pixels of the square (`to_square`).  A move
    shorter than `floor` px counts as `floor` px.  Returns (rows, names of
    the videos that gave a row, {pair: share of rows at the floor})."""
    if kind not in REFERENCES:
        raise ValueError(f"reference {kind!r}: one of {REFERENCES}")
    parts = {key: [] for key in ("video", "point", "frame", "dx", "dy")}
    features = {pair: [] for pair in PAIR_FRAMES}
    floored = {pair: 0 for pair in PAIR_FRAMES}
    names = []
    for name, labels in videos:
        keep = np.flatnonzero(labels["moving"])
        if len(keep) == 0:
            continue
        names.append(name)
        point, frame = labels["point"][keep], labels["frame"][keep]
        parts["video"].append(np.full(len(keep), len(names) - 1, dtype=np.int32))
        for key in ("point", "frame", "dx", "dy"):
            parts[key].append(labels[key][keep])
        square = np.asarray(squares[name], dtype=np.float64)
        for pair in PAIR_FRAMES:
            moved = square[point, frame + pair] - square[point, frame]
            length = np.linalg.norm(moved, axis=1)
            floored[pair] += int((length < floor).sum())
            angle = np.arctan2(moved[:, 1], moved[:, 0])
            code = np.log2(np.maximum(length, floor))
            if kind == "rescaled":
                code = code + np.log2(CANONICAL_FRAMES / pair)
            features[pair].append(np.stack([code, np.cos(angle), np.sin(angle)], axis=1))
    if not names:
        raise ValueError("no moving label")
    rows = {key: np.concatenate(values) for key, values in parts.items()}
    rows["position"] = np.zeros(len(rows["video"]), dtype=np.int8)
    rows["x"] = {pair: np.concatenate(values).astype(np.float32) for pair, values in features.items()}
    return rows, names, {pair: count / len(rows["video"]) for pair, count in floored.items()}


def conversion_table(videos, squares, fold, floor=REFERENCE_FLOOR):
    """What the tracks show of how a move over j frames goes on to 6.

    videos, squares: as for `reference_rows`, but a point that is not visible
    in a frame is NaN there (a label is seen at 0, 1, 2, 4 and 6 frames; at 3
    and 5 it may not be).  fold: {name: fold}.  Every label is a row, moving
    or not.  Returns {"video", "fold", "moving" [rows], "label" [rows]: log2
    of the move over 6 frames, "shown" {j: [rows]}: log2 of the move over j
    frames, for every whole j from 1 to 6}; a move under `floor` px counts as
    `floor` px and one that was not seen is NaN."""
    times = list(range(1, CANONICAL_FRAMES + 1))
    parts = {"video": [], "fold": [], "moving": [], "label": []}
    shown = {j: [] for j in times}
    for v, (name, labels) in enumerate(videos):
        n = len(labels["frame"])
        square = np.asarray(squares[name], dtype=np.float64)
        point, frame = labels["point"], labels["frame"]
        parts["video"].append(np.full(n, v, dtype=np.int64))
        parts["fold"].append(np.full(n, fold[name], dtype=np.int64))
        parts["moving"].append(np.asarray(labels["moving"], dtype=bool))
        length = np.hypot(np.asarray(labels["dx"], dtype=np.float64), np.asarray(labels["dy"], dtype=np.float64))
        parts["label"].append(np.log2(np.maximum(length, floor)))
        for j in times:
            moved = np.linalg.norm(square[point, frame + j] - square[point, frame], axis=1)
            shown[j].append(np.log2(np.maximum(moved, floor)))  # the maximum with a NaN is NaN
    table = {key: np.concatenate(values) for key, values in parts.items()}
    table["shown"] = {j: np.concatenate(values) for j, values in shown.items()}
    return table


def conversion_curve(shown, label, video, told, floor=REFERENCE_FLOOR):
    """How far the label lies from steady motion, by the move shown.

    shown, label: [rows] log2 px, the move over `told` frames and over 6.
    Steady motion makes the label shown + log2(6 / told).  Returns (grid,
    correction, supported): at each move of the grid, the mean over the rows
    near it of the label less that, weighted by a normal curve
    `CONVERSION_BAND` wide.  A move is supported if `CONVERSION_ROWS` rows
    from `CONVERSION_VIDEOS` videos lie within the band of it; elsewhere the
    correction is that of the nearest supported moves (between two of them,
    on the line that joins them), so beyond the last one the motion is taken
    to go on as there."""
    seen = np.isfinite(shown)
    shown, label, video = shown[seen], label[seen], video[seen]
    residual = label - shown - np.log2(CANONICAL_FRAMES / told)
    grid = np.arange(np.log2(floor), CONVERSION_TOP + 1e-9, CONVERSION_STEP)
    correction, supported = np.zeros(len(grid)), np.zeros(len(grid), dtype=bool)
    for g, at in enumerate(grid):
        off = shown - at
        near = np.abs(off) <= CONVERSION_BAND
        supported[g] = near.sum() >= CONVERSION_ROWS and len(np.unique(video[near])) >= CONVERSION_VIDEOS
        if supported[g]:
            weight = np.exp(-0.5 * (off / CONVERSION_BAND) ** 2)
            correction[g] = (weight * residual).sum() / weight.sum()
    if not supported.any():
        raise ValueError(
            f"told {told} frames: no move is shown by {CONVERSION_ROWS} rows of {CONVERSION_VIDEOS} videos, so there "
            "is nothing to learn the conversion from"
        )
    return grid, np.interp(grid, grid[supported], correction[supported]), supported


def convert(rows, fold, table, kind, n_folds=N_FOLDS, floor=REFERENCE_FLOOR):
    """Rows of an encoder that does not exist and that takes a clock: its
    feature is the move the annotations show between the token's two frames,
    converted to 0.25 s by the frames it is TOLD lie between them.

    rows: `reference_rows` of kind "displacement".  fold: [rows].  table:
    `conversion_table` of the same videos.  kind, one of `CONVERSIONS`:

      steady          the move times 6 / told: the "rescaled" reference, with
                      a clock.  Its answer moves alike on every row.
      moving points   the mean label of the rows that show such a move over
                      that many frames, learned from the moving labels (what
                      the readouts are fitted on): what real motion, which is
                      not steady, makes of the move and the time.
      all points      the same learned from every label, still ones too: a
                      training video shows an encoder both.

    A row is converted by what was learned from the videos of the OTHER
    folds.  Returns (rows with "x" under the true clock and "x_told" under
    every other time of `told_cells`, unsupported [rows, pairs, times told 1
    to 6]: the answers taken at a move that no row shows at that time, {fold:
    {time: the curve}})."""
    if kind not in CONVERSIONS:
        raise ValueError(f"conversion {kind!r}: one of {CONVERSIONS}")
    times = list(range(1, CANONICAL_FRAMES + 1))
    n = len(fold)
    code = {pair: np.zeros((n, len(times))) for pair in PAIR_FRAMES}
    unsupported = np.zeros((n, len(PAIR_FRAMES), len(times)), dtype=bool)
    curves = {}
    pick = table["moving"] if kind == "moving points" else np.ones(len(table["label"]), dtype=bool)
    for k in range(n_folds):
        test = fold == k
        if not test.any():
            continue
        learn = pick & (table["fold"] != k)
        curves[k] = {}
        for j, told in enumerate(times):
            if kind != "steady":
                grid, correction, supported = conversion_curve(
                    table["shown"][told][learn], table["label"][learn], table["video"][learn], told, floor
                )
                curves[k][told] = (grid, correction, supported)
            for p, pair in enumerate(PAIR_FRAMES):
                shown = rows["x"][pair][test, 0].astype(np.float64)
                code[pair][test, j] = shown + np.log2(CANONICAL_FRAMES / told)
                if kind != "steady":
                    code[pair][test, j] += np.interp(shown, grid, correction)
                    nearest = np.clip(np.rint((shown - grid[0]) / CONVERSION_STEP).astype(int), 0, len(grid) - 1)
                    unsupported[test, p, j] = ~supported[nearest]
    out = {key: value for key, value in rows.items() if key not in ("x", "x_told")}

    def feature(pair, told):
        return np.concatenate([code[pair][:, [told - 1]], rows["x"][pair][:, 1:]], axis=1).astype(np.float32)

    out["x"] = {pair: feature(pair, pair) for pair in PAIR_FRAMES}
    out["x_told"] = {pair: {told: feature(pair, told) for told in several} for pair, several in told_cells().items()}
    return out, unsupported, curves


def unsupported_by_part(unsupported, length, report):
    """{pair: [share of the answers of each part of `by_motion` taken at a
    move no row shows at the time told]}.  report: that of `by_motion`."""
    out = {}
    for p, pair in enumerate(PAIR_FRAMES):
        entry = report["pairs"].get(str(pair))
        if entry is None:
            continue
        part = np.searchsorted(np.log2(entry["edges_px"]), np.log2(length), side="right")
        out[str(pair)] = [float(unsupported[part == b, p].mean()) for b in range(report["bins"])]
    return out


# --------------------------------------------------------------------------- #
# one frame for a figure
# --------------------------------------------------------------------------- #

FIGURE_POINTS = 5  # a frame is drawn from those at which at least this many moving labels start


def figure_sample(videos, seed=0, min_points=FIGURE_POINTS):
    """(name, frame) for a figure, drawn and not picked: a video at random
    among those that have a frame at which at least `min_points` moving
    labels start, then one such frame of it at random.  videos: [(name,
    labels)] as for `collect`, in any order."""
    found = {}
    for name, labels in videos:
        frames, counts = np.unique(labels["frame"][labels["moving"]], return_counts=True)
        if (counts >= min_points).any():
            found[name] = frames[counts >= min_points]
    if not found:
        raise ValueError(f"no frame at which {min_points} moving labels start")
    rng = np.random.default_rng(seed)
    name = sorted(found)[int(rng.integers(len(found)))]
    return name, int(found[name][int(rng.integers(len(found[name])))])


def dense_answers(rows, fold, video, dense, n_folds=N_FOLDS):
    """The answers, on every token of one frame, of the readouts that score
    that frame's video in `analyse`: those fitted on the folds its own fold
    is not in, so the video is held out here as it is there.

    rows, fold: as for `analyse`.  video: the video's number in rows["video"].
    dense: {pair: [tokens, D]}, the features of all the tokens of the pair
    (s, s + pair) fed alone.  Returns [fitted pair, tested pair, tokens] of
    log2 px in 0.25 s, pairs in the order of PAIR_FRAMES."""
    pairs = [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    mine = rows["video"] == video
    if not mine.any():
        raise ValueError("the video has no row")
    target = np.log2(np.hypot(rows["dx"], rows["dy"]))
    for test, validation, train in _folds(fold, n_folds):
        if not (test & mine).any():
            continue
        if not (test | ~mine).all():
            raise ValueError("the rows of a video are in more than one fold")
        out = np.zeros((len(pairs), len(pairs), len(dense[pairs[0]])))
        for q, fitted in enumerate(pairs):
            predict, _ = _readout(rows["x"][fitted], target, train, validation)
            for p, tested in enumerate(pairs):
                out[q, p] = predict(np.asarray(dense[tested], dtype=np.float32))[:, 0]
        return out
    raise ValueError("no readout scores this video: fewer than three folds have rows")


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #


def take(rows, mask):
    """The rows of a layout picked by `mask`."""
    out = {key: value[mask] for key, value in rows.items() if key not in ("x", "x_told")}
    out["x"] = {pair: x[mask] for pair, x in rows["x"].items()}
    if "x_told" in rows:
        out["x_told"] = {pair: {t: x[mask] for t, x in several.items()} for pair, several in rows["x_told"].items()}
    return out


def without_appearance(rows):
    """The layout "alone" with, in place of each feature, the feature minus
    that of the token's first frame shown twice (`MOTION`)."""
    if STATIC not in rows["x"]:
        raise ValueError("no features of the first frame shown twice: only tokens fed alone have them")
    out = {key: value for key, value in rows.items() if key not in ("x", "x_told")}
    out["x"] = {pair: x - rows["x"][STATIC] for pair, x in rows["x"].items() if pair != STATIC}
    if "x_told" in rows:
        out["x_told"] = {
            pair: {t: x - rows["x"][STATIC] for t, x in several.items()} for pair, several in rows["x_told"].items()
        }
    return out


def _readout(x, y, train, validation):
    """Ridge readout of y from x: the strength is chosen on the validation
    rows, and the readout is then refitted on the train and validation rows.
    Features are scaled by the mean and spread of the rows fitted on.
    Returns (predict(x) -> [n, K], the strength chosen)."""
    fit = train | validation
    scaler = probes.fit_scaler(x[fit])
    _, strength = probes.ridge_select(
        probes.scale(x[train], scaler), y[train], probes.scale(x[validation], scaler), y[validation]
    )
    model = probes.ridge_fit(probes.scale(x[fit], scaler), y[fit], strength)
    return (lambda rows: probes.ridge_predict(probes.scale(rows, scaler), model)), strength


def _folds(fold, n_folds):
    """(test, validation, train) row masks for each fold that has rows: of the
    other folds, the next one that has rows chooses the ridge strength and
    the rest are fitted on.  The folds are fixed over all videos of the file,
    so a layout that cannot use some videos may leave a fold empty."""
    have = [k for k in range(n_folds) if (fold == k).any()]
    if len(have) < 3:
        return
    for k in have:
        chooser = next(j % n_folds for j in range(k + 1, k + n_folds) if j % n_folds in have)
        test, validation = fold == k, fold == chooser
        yield test, validation, ~test & ~validation


def _video_mean(values, video, n_boot, seed):
    """Mean over videos of each video's mean, with an interval."""
    return probes.bootstrap_mean(probes.group_reduce(values, video, np.mean), n_boot, seed)


def _interval(value, draws, groups):
    draws = draws[np.isfinite(draws)]
    if not np.isfinite(value) or len(draws) == 0:
        return {"value": float("nan"), "low": float("nan"), "high": float("nan"), "groups": int(groups)}
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(value), "low": float(low), "high": float(high), "groups": int(groups)}


def _ratio(numerator, denominator, video, rows, n_boot, seed):
    """Sum of the numerator over the sum of the denominator, over the rows
    picked, with an interval from resampling videos."""
    groups = np.unique(video[rows])
    if len(groups) == 0:
        return _interval(float("nan"), np.array([]), 0)
    sums = np.array([[numerator[rows & (video == g)].sum(), denominator[rows & (video == g)].sum()] for g in groups])
    picks = np.random.default_rng(seed).integers(0, len(groups), size=(n_boot, len(groups)))
    drawn = sums[picks].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = sums[:, 0].sum() / sums[:, 1].sum() if sums[:, 1].sum() != 0 else float("nan")
        draws = np.where(drawn[:, 1] != 0, drawn[:, 0] / drawn[:, 1], np.nan)
    return _interval(value, draws, len(groups))


def _slope(signed, shift, video, rows, n_boot, seed):
    """Least-squares slope of the signed error [rows, pairs] against `shift`
    [pairs] over the rows picked, with an interval from resampling videos.
    See `_transfer`."""
    return _transfer(signed, shift, None, None, video, None, rows, n_boot, seed)["slope"]


def _transfer(signed, shift, answer, target, video, fold, rows, n_boot, seed):
    """What a readout fitted at one pair does at the others, over the rows
    picked, with intervals from resampling videos.

    signed [rows, pairs]: its error at every pair.  shift [pairs]: log2(pair /
    fitted pair).  answer, target [rows]: its answer at the fitted pair, and
    the label.  fold [rows]: the fold each row was scored in.

      slope        least squares of the signed error on the shift.  Every row
                   has every pair, so the mean shift is the same in every
                   resample and the slope is a ratio of two sums over videos.
      sensitivity  least squares of the answer on the label at the fitted
                   pair, within folds: how much of a change of the label the
                   readout follows.  Within folds, because each fold is
                   answered by its own readout, whose constant is high when
                   the videos left for fitting are fast, which is when the
                   fold's own are slow; pooled, that pulls the slope down.
      share        slope / sensitivity.
      readable     sensitivity at least MIN_SENSITIVITY, its interval above 0.
    """
    empty = {"value": float("nan"), "low": float("nan"), "high": float("nan"), "groups": 0}
    centred = shift - shift.mean()
    spread = float((centred**2).sum())
    if not rows.any() or not spread > 0:
        return {"slope": dict(empty), "sensitivity": dict(empty), "share": dict(empty), "readable": False}
    groups = np.unique(video[rows])
    with_answer = answer is not None
    sums = np.zeros((len(groups), 6))  # rows, sum of c x error, sum t, sum a, sum t a, sum t t
    fold_of_group = np.zeros(len(groups), dtype=np.int64)
    for g, group in enumerate(groups):
        pick = rows & (video == group)
        sums[g, 0] = pick.sum()
        sums[g, 1] = (signed[pick] * centred).sum()
        if with_answer:
            t, a = target[pick], answer[pick]
            sums[g, 2:] = t.sum(), a.sum(), (t * a).sum(), (t * t).sum()
            fold_of_group[g] = fold[pick][0]

    def numbers(chosen):
        """(slope, sensitivity, share) for videos `chosen` [..., groups]."""
        total = sums[chosen].sum(axis=-2)
        slope = total[..., 1] / (total[..., 0] * spread)
        if not with_answer:
            return slope, None, None
        together = np.zeros(total.shape[:-1])
        variance = np.zeros(total.shape[:-1])
        for k in np.unique(fold_of_group):
            part = (sums * (fold_of_group == k)[:, None])[chosen].sum(axis=-2)
            n = np.maximum(part[..., 0], 1.0)
            together += part[..., 4] - part[..., 2] * part[..., 3] / n
            variance += part[..., 5] - part[..., 2] ** 2 / n
        with np.errstate(divide="ignore", invalid="ignore"):
            # labels that are all alike (a spread under 0.001 octaves) cannot show what the answer follows
            sensitivity = np.where(variance > 1e-6 * total[..., 0], together / variance, np.nan)
            share = np.where(np.abs(sensitivity) > 1e-6, slope / sensitivity, np.nan)
        return slope, sensitivity, share

    picks = np.random.default_rng(seed).integers(0, len(groups), size=(n_boot, len(groups)))
    value, draws = numbers(np.arange(len(groups))), numbers(picks)
    out = {"slope": _interval(value[0], draws[0], len(groups))}
    if not with_answer:
        return out
    out["sensitivity"] = _interval(value[1], draws[1], len(groups))
    out["share"] = _interval(value[2], draws[2], len(groups))
    out["readable"] = bool(out["sensitivity"]["value"] >= MIN_SENSITIVITY and out["sensitivity"]["low"] > 0)
    return out


def analyse(rows, fold, n_folds=N_FOLDS, n_boot=1000, seed=0, places=False, keep=None):
    """Fit and score the readouts of one layout.

    rows: a layout of `collect` (or of `without_appearance`, or part of one).
    fold: [rows] the fold of each row's video.  Returns the report of the
    layout and the predictions [rows, fitted pair, tested pair] of log2 length
    (NaN for a row no readout was scored on).

    With `keep`, a dict, the answers under the false clocks are put in it, so
    that they can be saved with the predictions: "told" [rows, fitted pair,
    frames told 1..6] (the true clock at the pair's own time) and "other"
    [rows, fitted pair, pair shown] (the frames of another pair, told the
    fitted pair's time; the true clock where the two are the same pair).

    With `places`, the same again for the first, the middle and the last
    tokens of the clips, each with readouts FITTED AND SCORED on the rows of
    that place only: a readout fitted on all places is mostly fitted on the
    middle ones, and scoring another place with it mixes the two.  The places
    do not hold the same labels (the first token of a clip is early in its
    video, the last one late)."""
    pairs = [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    video = rows["video"]
    length = np.hypot(rows["dx"], rows["dy"])
    target = np.log2(length)
    angle = np.arctan2(rows["dy"], rows["dx"])
    prediction = np.full((len(target), len(pairs), len(pairs)), np.nan)
    direction = np.full((len(target), len(pairs)), np.nan)
    direction_own = np.full((len(target), len(pairs)), np.nan)
    of_mean = np.full(len(target), np.nan)
    static = np.full(len(target), np.nan) if STATIC in rows["x"] else None
    unit = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    strengths = {str(fitted): [] for fitted in pairs}
    # whole numbers as keys, pairs and times in rising order, however the rows were put together
    falsified = {
        int(pair): {int(t): rows["x_told"][pair][t] for t in sorted(rows["x_told"][pair], key=int)}
        for pair in sorted(rows.get("x_told", {}), key=int)
        if int(pair) in pairs
    }
    told = {pair: np.full((len(target), len(several)), np.nan) for pair, several in falsified.items()}
    # other[q][:, p]: the readout of pair q on the frames of pair p, told q frames
    other = {pair: np.full((len(target), len(pairs)), np.nan) for pair in falsified}
    for test, validation, train in _folds(fold, n_folds):
        of_mean[test] = np.abs(target[test] - target[train | validation].mean())
        for q, fitted in enumerate(pairs):
            predict, strength = _readout(rows["x"][fitted], target, train, validation)
            strengths[str(fitted)].append(strength)
            for p, tested in enumerate(pairs):
                prediction[test, q, p] = predict(rows["x"][tested][test])[:, 0]
            for j, frames_told in enumerate(falsified.get(fitted, ())):  # the same frames, told another clock
                told[fitted][test, j] = predict(falsified[fitted][frames_told][test])[:, 0]
            for p, shown in enumerate(pairs):  # other frames, told this readout's time
                if fitted in other and fitted in falsified.get(shown, {}):
                    other[fitted][test, p] = predict(falsified[shown][fitted][test])[:, 0]
        predict, _ = _readout(rows["x"][CANONICAL_FRAMES], unit, train, validation)
        for p, tested in enumerate(pairs):
            direction[test, p] = probes.angular_error_deg(predict(rows["x"][tested][test]), angle[test])
            if tested == CANONICAL_FRAMES:
                direction_own[test, p] = direction[test, p]
            else:  # each pair with a direction readout of its own
                own, _ = _readout(rows["x"][tested], unit, train, validation)
                direction_own[test, p] = probes.angular_error_deg(own(rows["x"][tested][test]), angle[test])
        if static is not None:
            predict, _ = _readout(rows["x"][STATIC], target, train, validation)
            static[test] = np.abs(predict(rows["x"][STATIC][test])[:, 0] - target[test])
    scored = np.isfinite(of_mean)
    signed = prediction - target[:, None, None]

    def readouts(pick):
        out = {}
        for q, fitted in enumerate(pairs):
            shift = np.log2(np.array(pairs, dtype=np.float64) / fitted)
            out[str(fitted)] = _transfer(
                signed[:, q], shift, prediction[:, q, q], target, video, fold, pick & scored, n_boot, seed
            )
        return out

    everything = np.ones(len(target), dtype=bool)
    fast = length >= FAST_MOVE
    report = {
        "rows": int(scored.sum()),
        "labels": int(len({(v, p, f) for v, p, f in zip(video[scored], rows["point"][scored], rows["frame"][scored])})),
        "videos": int(len(np.unique(video[scored]))),
        "pairs": pairs,
        "median_move_px": float(np.median(length[scored])) if scored.any() else float("nan"),
        "error_of_fit_mean": _video_mean(of_mean[scored], video[scored], n_boot, seed),
        "readout": readouts(everything),
        "ridge_strength": strengths,
        "fast": {"min_move_px": FAST_MOVE, "rows": int((fast & scored).sum()), "readout": readouts(fast)},
        "error": {
            str(fitted): {
                str(tested): _video_mean(np.abs(signed[scored, q, p]), video[scored], n_boot, seed)
                for p, tested in enumerate(pairs)
            }
            for q, fitted in enumerate(pairs)
        },
        "direction_error_deg": {
            str(tested): probes.bootstrap_mean(
                probes.group_reduce(direction[scored, p], video[scored], np.median), n_boot, seed
            )
            for p, tested in enumerate(pairs)
        },
        # the same, each pair read with a direction readout fitted at that pair
        "direction_error_own_deg": {
            str(tested): probes.bootstrap_mean(
                probes.group_reduce(direction_own[scored, p], video[scored], np.median), n_boot, seed
            )
            for p, tested in enumerate(pairs)
        },
    }
    if static is not None and CANONICAL_FRAMES in pairs:
        at = pairs.index(CANONICAL_FRAMES)
        moving = np.abs(signed[scored, at, at])
        report["appearance"] = {
            "error_first_frame_twice": _video_mean(static[scored], video[scored], n_boot, seed),
            "error_pair_of_0.25s": _video_mean(moving, video[scored], n_boot, seed),
            # how much the second frame adds: positive when motion is read
            "gain": _video_mean(static[scored] - moving, video[scored], n_boot, seed),
        }
    if falsified:
        report["clock"] = {}
        for fitted, several in falsified.items():
            q = pairs.index(fitted)
            true_clock = prediction[:, q, q]
            answer = {frames_told: told[fitted][:, j] for j, frames_told in enumerate(several)}
            answer[fitted] = true_clock

            def over(times):
                """Clock slope, sensitivity and clock share over these times told."""
                signed_error = np.stack([answer[t] for t in times], axis=1) - target[:, None]
                shift = -np.log2(np.array(times, dtype=np.float64))
                return _transfer(signed_error, shift, true_clock, target, video, fold, scored, n_boot, seed)

            times = sorted(answer)
            entry = {
                "told": times,
                # octaves the answer moves when the encoder is told this many frames
                "move": {
                    str(t): float(np.mean(answer[t][scored] - true_clock[scored])) if scored.any() else float("nan")
                    for t in times
                },
                "all": over(times),
                "steps": {f"{low}-{high}": over([low, high]) for low, high in zip(times[:-1], times[1:])},
            }
            first = [t for t in first_cells().get(fitted, ()) if t in answer]
            if len(first) == len(first_cells().get(fitted, ())):
                entry["first"] = over(sorted(first + [fitted]))
            if all(pair in answer for pair in pairs):
                entry["pairs"] = over(list(pairs))
                # the clock held at each pair's time, the frames changed: prediction[:, q, p] is the pair p
                # under its true clock, answer[p] the readout's own pair told p frames
                frames = np.stack([prediction[:, q, p] - answer[tested] for p, tested in enumerate(pairs)], axis=1)
                shift = np.log2(np.array(pairs, dtype=np.float64) / fitted)
                entry["frames"] = _transfer(frames, shift, true_clock, target, video, fold, scored, n_boot, seed)
                entry["wide_steps"] = {f"{low}-{high}": over([low, high]) for low, high in zip(pairs[:-1], pairs[1:])}
                if all(shown == fitted or shown in falsified and fitted in falsified[shown] for shown in pairs):
                    # every input told this readout's time: the frames of pair p against its own frames
                    own_time = np.stack(
                        [
                            np.zeros(len(target)) if shown == fitted else other[fitted][:, p] - true_clock
                            for p, shown in enumerate(pairs)
                        ],
                        axis=1,
                    )
                    for key, moved in (
                        ("frames_own_time", own_time),
                        ("frames_mean", (frames + own_time) / 2.0),  # the split that favours neither way
                        ("frames_difference", frames - own_time),  # 0 unless the clock's doing depends on the frames
                    ):
                        entry[key] = _transfer(moved, shift, true_clock, target, video, fold, scored, n_boot, seed)
            if all(t in answer for t in (4, 5, 6)):
                found = _ratio(answer[5] - answer[4], answer[6] - answer[4], video, scored, n_boot, seed)
                found["even"] = float(np.log(5 / 4) / np.log(6 / 4))
                # the move the ratio is taken over; if it may be 0 the ratio is of two noises
                span = _ratio(answer[6] - answer[4], np.ones(len(target)), video, scored, n_boot, seed)
                found["move_4_to_6"] = span
                found["read"] = bool(span["groups"] > 0 and (span["low"] > 0 or span["high"] < 0))
                entry["five_between_four_and_six"] = found
            if keep is not None:
                frames_told = range(1, int(round(realvideo.TRAINED_PAIR_FRAMES[1])) + 1)
                keep.setdefault("told", np.full((len(target), len(pairs), len(frames_told)), np.nan, dtype=np.float32))
                keep.setdefault("other", np.full((len(target), len(pairs), len(pairs)), np.nan, dtype=np.float32))
                for j, t in enumerate(frames_told):
                    if t in answer:
                        keep["told"][:, q, j] = answer[t]
                keep["other"][:, q] = other[fitted]
                keep["other"][:, q, q] = true_clock
            report["clock"][str(fitted)] = entry
    if places:
        report["by_place"] = {}
        for name, where in PLACES:
            here = np.isin(rows["position"], where)
            part, _ = analyse(take(rows, here), fold[here], n_folds, n_boot, seed)
            report["by_place"][name] = {
                key: part[key] for key in ("rows", "labels", "videos", "readout", "error", "error_of_fit_mean")
            }
    return report, prediction.astype(np.float32)


def _difference(values, first, second, video, fold, n_boot, seed):
    """Mean of `values` over the rows `first` minus their mean over the rows
    `second`, taken INSIDE each fold and averaged over the folds by the rows
    they hold of the two; interval from resampling the videos of each fold.
    A fold with rows of one of the two only is left out, as is a resample in
    which a fold loses one of them."""
    value, weight, groups = 0.0, 0.0, 0
    draws = np.zeros(n_boot)
    rng = np.random.default_rng(seed)

    def of(total):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                (total[..., 1] > 0) & (total[..., 3] > 0),
                total[..., 0] / total[..., 1] - total[..., 2] / total[..., 3],
                np.nan,
            )

    for k in np.unique(fold[first | second]):
        a, b = first & (fold == k), second & (fold == k)
        if not a.any() or not b.any():
            continue
        names = np.unique(video[a | b])
        sums = np.array(
            [
                [values[a & (video == g)].sum(), (a & (video == g)).sum(),
                 values[b & (video == g)].sum(), (b & (video == g)).sum()]
                for g in names
            ],
            dtype=np.float64,
        )  # fmt: skip
        picks = rng.integers(0, len(names), size=(n_boot, len(names)))
        rows = float(a.sum() + b.sum())
        value += rows * float(of(sums.sum(axis=0)))
        draws += rows * of(sums[picks].sum(axis=1))
        weight += rows
        groups += len(names)
    if weight == 0:
        return _interval(float("nan"), np.array([]), 0)
    return _interval(value / weight, draws / weight, groups)


def by_motion(arrays, layout="alone", bins=MOTION_BINS, n_boot=1000, seed=0):
    """The response to a false clock, by how far the point moves.

    arrays: the `_rows.npz` of a false-clock run ({layout}_video, _dx, _dy,
    _fold, _prediction [rows, fitted pair, tested pair], _told [rows, fitted
    pair, frames told 1..6]).  No encoder and no fit: the answers are those
    the run saved.  For the readout of each pair the rows are split into
    `bins` parts of equal size by the label, slowest first, and each part
    gets

      rows, videos, median_move_px     the label, px in 0.25 s
      median_shown_px                  that times pair / 6: the move between
                                       the two frames shown if the speed is even
      all, steps                       clock slope, the part's OWN sensitivity
                                       and their ratio (as `analyse`), over all
                                       six times told and over `MOTION_STEPS`
      response                         the same clock slopes over the
                                       sensitivity of the readout on ALL its
                                       rows (the number `analyse` divides by):
                                       1 is exact

    and, per pair, "fast_less_slow": the response of the fastest part minus
    that of the slowest, TAKEN INSIDE EACH FOLD and averaged over the folds
    (`_difference`).  Intervals resample videos.  The clock slope is in
    octaves of the answer per octave of the time told.  Each fold is answered
    by a readout of its own, with its own sensitivity, and the fast rows are
    not spread evenly over the folds (videos differ in speed), so the
    responses of two parts can differ by the folds alone; inside a fold the
    readout is one, and an encoder whose rows all follow the clock alike gives
    a difference of exactly 0.  Compare slow with fast by that number, not by
    the parts' responses."""
    names = [f"{layout}_{key}" for key in ("video", "dx", "dy", "fold", "prediction", "told")]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"no {', '.join(missing)}: these are not the rows of a false-clock run")
    video, dx, dy, fold, prediction, told = (np.asarray(arrays[name]) for name in names)
    pairs = list(PAIR_FRAMES)
    times = list(range(1, int(round(realvideo.TRAINED_PAIR_FRAMES[1])) + 1))
    if prediction.shape != (len(video), len(pairs), len(pairs)) or told.shape != (len(video), len(pairs), len(times)):
        raise ValueError(
            f"predictions {prediction.shape} and answers under false clocks {told.shape} for {len(video)} rows: "
            f"expected {len(pairs)} fitted pairs, {len(pairs)} tested pairs and {len(times)} times told"
        )
    if bins < 2:
        raise ValueError("at least two parts are needed to compare slow with fast")
    fold = fold.astype(np.int64)
    length = np.hypot(dx.astype(np.float64), dy.astype(np.float64))
    target = np.log2(length)
    report = {"layout": layout, "bins": int(bins), "times": times, "steps": [list(step) for step in MOTION_STEPS], "pairs": {}}
    for q, fitted in enumerate(pairs):
        true_clock = prediction[:, q, q].astype(np.float64)
        answer = told[:, q].astype(np.float64)  # [rows, time told]: the true clock at the pair's own time
        scored = np.isfinite(true_clock) & np.isfinite(answer).all(axis=1)
        if not scored.any():
            continue
        edges = np.quantile(target[scored], np.linspace(0.0, 1.0, bins + 1)[1:-1])
        part = np.searchsorted(edges, target, side="right")  # 0 the slowest
        signed = answer - target[:, None]

        def over(chosen, pick):
            shift = -np.log2(np.array(chosen, dtype=np.float64))
            columns = [t - 1 for t in chosen]
            return _transfer(signed[:, columns], shift, true_clock, target, video, fold, pick, n_boot, seed)

        def row_slope(chosen):
            """Per row, the clock slope of its own answers: the mean over rows is the slope of `over`."""
            shift = -np.log2(np.array(chosen, dtype=np.float64))
            centred = shift - shift.mean()
            return (answer[:, [t - 1 for t in chosen]] * centred).sum(axis=1) / float((centred**2).sum())

        chosen = {"all": times, **{f"{low}-{high}": [low, high] for low, high in MOTION_STEPS}}
        whole = {name: over(several, scored) for name, several in chosen.items()}
        sensitivity = whole["all"]["sensitivity"]["value"]
        if not np.isfinite(sensitivity) or abs(sensitivity) < 1e-6:
            continue  # a readout that follows nothing has no response to speak of
        unit = {name: row_slope(several) / sensitivity for name, several in chosen.items()}
        one = np.ones(len(target))
        entry = {
            "rows": int(scored.sum()),
            "sensitivity": whole["all"]["sensitivity"],
            "edges_px": [float(2.0**edge) for edge in edges],
            "whole": whole,
            "parts": [],
            "fast_less_slow": {
                name: _difference(unit[name], scored & (part == bins - 1), scored & (part == 0), video, fold, n_boot, seed)
                for name in chosen
            },
        }
        for b in range(bins):
            pick = scored & (part == b)
            found = {name: over(several, pick) for name, several in chosen.items()}
            median = float(np.median(length[pick])) if pick.any() else float("nan")
            entry["parts"].append(
                {
                    "rows": int(pick.sum()),
                    "videos": int(len(np.unique(video[pick]))),
                    "median_move_px": median,
                    "median_shown_px": median * fitted / CANONICAL_FRAMES,
                    "all": found["all"],
                    "steps": {name: value for name, value in found.items() if name != "all"},
                    "response": {name: _ratio(unit[name], one, video, pick, n_boot, seed) for name in chosen},
                }
            )
        report["pairs"][str(fitted)] = entry
    if not report["pairs"]:
        raise ValueError("no row was scored under every clock")
    return report


def format_by_motion(report):
    """A report of `by_motion` as text."""

    def cell(entry):
        if not entry.get("groups") or entry["value"] != entry["value"]:
            return "n/a"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    def wide(name):
        return "all times" if name == "all" else name.replace("-", " to ")

    names = ["slowest"] + [f"part {b + 1}" for b in range(1, report["bins"] - 1)] + ["fastest"]
    lines = [
        f"false clock by how far the point moves ({report['layout']}): the rows of each pair in {report['bins']} parts "
        "by the label.",
        "clock slope: octaves of the answer per octave of the time told.  response: that over the sensitivity, 1 if exact.",
    ]
    for fitted, entry in report["pairs"].items():
        lines.append(
            f"  pair of {fitted} frames and its own readout ({entry['rows']} rows, sensitivity {cell(entry['sensitivity'])}; "
            f"parts divide at {', '.join(f'{edge:.1f}' for edge in entry['edges_px'])} px in 0.25 s):"
        )
        for name, part in zip(names, entry["parts"]):
            lines.append(
                f"      {name}: {part['rows']} rows in {part['videos']} videos, median {part['median_move_px']:.1f} px "
                f"({part['median_shown_px']:.1f} between the two frames shown); its own sensitivity "
                f"{cell(part['all']['sensitivity'])}"
            )
            both = {"all": part["all"], **part["steps"]}
            lines.append(
                "          clock slope, "
                + "; ".join(f"{wide(key)} {cell(value['slope'])}" for key, value in both.items())
            )
            lines.append(
                "          response (over the sensitivity of the readout on all its rows; exact 1), "
                + "; ".join(f"{wide(key)} {cell(part['response'][key])}" for key in both)
            )
        lines.append(
            "      fastest less slowest inside each fold, response: "
            + "; ".join(f"{wide(key)} {cell(value)}" for key, value in entry["fast_less_slow"].items())
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# moving against still
# --------------------------------------------------------------------------- #

STILL_MOVE = 0.5  # pixels of the square: a still label stays this close to its place at s in every frame shown
STILL_VIDEOS = 10  # a comparison over fewer videos than this is given and not read
STILL_MOST = 400  # still labels kept per video, spread evenly over them: bounds the features held in memory
TWICE = "first frame twice"
STILL_PARTS = ("moving", "still", "separation", "same_point", "ranked_above")


def still_labels(
    points, occluded, width, height, size, order, labels, most=STILL_MOVE, keep=STILL_MOST, anchor="first"
):
    """Which labels of a video are of a point that does not move.

    labels: from `labels_of` for the same arrays, with "moving" as the test
    uses it (thinned to some frames or not).  A still label is one whose
    point stays within `most` pixels of its place at s in each of the frames
    s + 1, s + 2, s + 4 and s + 6; that starts at a frame at which a moving
    label of the video starts, so the encoder is shown nothing it is not
    shown in the test; and whose patch holds, at that frame, no label of a
    point that is not still.  Of more than `keep` such labels, `keep` are
    kept, spread evenly over them in the order of the labels (by frame, then
    by point).  Returns a mask over the labels.

    anchor="last" (labels of that anchor): the frames are s - 1, s - 2, s - 4
    and s - 6."""
    sign = _anchor_sign(anchor)
    square = to_square(points, width, height, size, order)
    point, frame = labels["point"], labels["frame"]
    start = square[point, frame]
    far = np.zeros(len(point))
    for offset in PAIR_FRAMES:
        far = np.maximum(far, np.linalg.norm(square[point, frame + sign * offset] - start, axis=1))
    quiet = far < most
    place = frame.astype(np.int64) * (int(labels["token"].max(initial=0)) + 1) + labels["token"]
    found = np.flatnonzero(quiet & np.isin(frame, frame[labels["moving"]]) & ~np.isin(place, place[~quiet]))
    if len(found) > keep:
        found = found[np.round(np.linspace(0, len(found) - 1, keep)).astype(np.int64)]
    still = np.zeros(len(point), dtype=bool)
    still[found] = True
    return still


def still_answers(rows, fold, n_folds=N_FOLDS):
    """The answers of the test's readouts on rows that hold still labels too.

    rows: a layout "alone" from `collect` run on the moving and the still
    labels together, with "still" [rows] bool.  fold: [rows].  The readouts
    are fitted on the moving rows alone, exactly as `analyse` fits them, and
    each row is answered by the readouts fitted on the folds its video is not
    in.  Returns [rows, fitted pair, shown] of log2 px in 0.25 s, where shown
    is each pair of PAIR_FRAMES and then the first frame twice (STATIC)."""
    pairs = [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    shown = pairs + [STATIC]
    moving = ~rows["still"]
    target = np.log2(np.hypot(rows["dx"][moving], rows["dy"][moving]))
    out = np.full((len(moving), len(pairs), len(shown)), np.nan, dtype=np.float32)
    for test, validation, train in _folds(fold[moving], n_folds):
        here = fold == fold[moving][test][0]
        for q, fitted in enumerate(pairs):
            predict, _ = _readout(rows["x"][fitted][moving], target, train, validation)
            for p, tested in enumerate(shown):
                out[here, q, p] = predict(rows["x"][tested][here])[:, 0]
    return out


def still_report(rows, answers, pairs=PAIR_FRAMES, n_boot=1000, seed=0):
    """How far apart the readouts put moving and still points, by the pair shown.

    rows: {"video", "point", "still"}, one entry per row.  answers: [rows,
    fitted pair, shown] from `still_answers` (log2 px; shown is each pair and
    then the first frame twice).  Every number is a mean over videos of one
    number per video, with an interval from resampling videos:
      moving, still   the mean answer on the video's moving rows, and on its
                      still rows, over the videos that have still rows
      separation      the first less the second, in octaves
      same_point      the same, inside each point that has rows of both kinds
                      (at other frames), averaged over the video's such points:
                      what the surface looks like is the same on both sides
      ranked_above    the share of (moving row, still row) of the video in
                      which the moving row is answered higher; ties count half
      above_itself    the moving rows' answer at a pair less their answer with
                      the first frame shown twice
      change          each of the first five at a pair, less itself at the
                      pair of CANONICAL_FRAMES"""
    still, video, point = np.asarray(rows["still"], dtype=bool), rows["video"], rows["point"]
    pairs = list(pairs)
    n_fitted, n_shown = answers.shape[1:]
    if n_shown != len(pairs) + 1 or n_fitted != len(pairs):
        raise ValueError("answers are [rows, fitted pair, each pair and then the first frame twice]")
    videos = np.unique(video)
    empty = np.full((len(videos), n_fitted, n_shown), np.nan)
    moving_mean, still_mean, same, above = empty.copy(), empty.copy(), empty.copy(), empty.copy()
    points_both = 0
    for i, v in enumerate(videos):
        of = video == v
        a, b = answers[of & ~still].astype(np.float64), answers[of & still].astype(np.float64)
        if len(a):
            moving_mean[i] = a.mean(axis=0)
        if len(a) == 0 or len(b) == 0:
            continue
        still_mean[i] = b.mean(axis=0)
        for q in range(n_fitted):
            for p in range(n_shown):
                higher = a[:, None, q, p] > b[None, :, q, p]
                level = a[:, None, q, p] == b[None, :, q, p]
                above[i, q, p] = higher.mean() + 0.5 * level.mean()
        both = np.intersect1d(point[of & still], point[of & ~still])
        if len(both):
            points_both += len(both)
            same[i] = np.mean(
                [
                    answers[of & ~still & (point == k)].astype(np.float64).mean(axis=0)
                    - answers[of & still & (point == k)].astype(np.float64).mean(axis=0)
                    for k in both
                ],
                axis=0,
            )
    have = np.isfinite(still_mean[:, 0, 0])
    parts = {
        "moving": np.where(have[:, None, None], moving_mean, np.nan),
        "still": still_mean,
        "separation": moving_mean - still_mean,
        "same_point": same,
        "ranked_above": above,
    }
    label = pairs.index(CANONICAL_FRAMES)

    def entries(values):  # [videos, shown] -> one entry per column
        return [probes.bootstrap_mean(values[:, p], n_boot, seed) for p in range(values.shape[1])]

    fitted = {}
    for q, pair in enumerate(pairs):
        fitted[str(pair)] = {
            **{name: entries(values[:, q]) for name, values in parts.items()},
            "above_itself": entries(moving_mean[:, q, : len(pairs)] - moving_mean[:, q, -1:]),
            "change": {
                name: entries(values[:, q, : len(pairs)] - values[:, q, label : label + 1])
                for name, values in parts.items()
            },
        }
    return {
        "pairs": pairs,
        "shown": [str(pair) for pair in pairs] + [TWICE],
        "still_move_px": STILL_MOVE,
        "still_labels_kept_per_video": STILL_MOST,
        "videos_needed": STILL_VIDEOS,
        "counts": {
            "videos": int(len(videos)),
            "moving_rows": int((~still).sum()),
            "still_rows": int(still.sum()),
            "videos_with_still_rows": int(have.sum()),
            "points_moving_and_still": int(points_both),
            "videos_with_such_points": int(np.isfinite(same[:, 0, 0]).sum()),
        },
        "fitted": fitted,
    }


def between_pairs(rows, n_boot=1000, seed=0, scale=None):
    """How far the token of a label moves when the pair it is shown at changes.

    No readout and no label: the distance itself.  It is what a training term
    that asks for the same token at two frame gaps starts from (term 1 of
    V3_STRING/TEACHER_FREE_DESIGN.md), and on points that do not move it is
    that term's floor: there is no motion there for the term to convert, so
    what is left is the part of the token that follows the other frame for
    any other reason.

    rows: a layout "alone" from `collect` ("x" {pair: [rows, D]} with STATIC,
    "video"), and "still" [rows] bool if still labels were run too.  For
    every two inputs a, b among the anchor frame twice and the pairs, per
    video: the mean over its rows of |x_a - x_b|^2, as a share of `scale`,
    the mean |x_i - x_j|^2 between rows of DIFFERENT videos at the pair of
    CANONICAL_FRAMES (each row with one other, drawn with `seed`): 0 if the
    token is the same at both pairs, 1 if it is as far as the tokens of
    unrelated points.  Means over videos with an interval from resampling
    videos, for the moving rows, the still rows, and the first less the
    second over the videos that have both.

    `scale`: a scale to use in place of the rows' own, so that a part of the
    tokens (`frame_mean_parts`) is given in the units of the whole."""
    shown = [STATIC] + [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    if STATIC not in rows["x"] or CANONICAL_FRAMES not in rows["x"]:
        raise ValueError("needs the anchor frame twice and the pair of the label among the inputs")
    video = np.asarray(rows["video"])
    still = np.asarray(rows["still"], dtype=bool) if "still" in rows else np.zeros(len(video), dtype=bool)

    def squared(a, b):
        apart = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
        return np.square(apart).sum(axis=1, dtype=np.float64)

    other = np.random.default_rng(seed).permutation(len(video))
    unrelated = video != video[other]
    if not unrelated.any():
        raise ValueError("needs rows of more than one video: the scale is the distance between videos")
    label = rows["x"][CANONICAL_FRAMES]
    if scale is None:
        scale = float(squared(label[unrelated], label[other[unrelated]]).mean())
    elif not scale > 0:
        raise ValueError("a scale given is a squared distance above 0")
    videos = np.unique(video)
    moving_rows = [np.flatnonzero((video == v) & ~still) for v in videos]
    still_rows = [np.flatnonzero((video == v) & still) for v in videos]

    def per_video(distance, picks):
        return np.array([distance[rows_of].mean() if len(rows_of) else np.nan for rows_of in picks])

    parts = {"moving": {}, "still": {}, "moving_less_still": {}}
    for i, a in enumerate(shown):
        for b in shown[i + 1 :]:
            distance = squared(rows["x"][a], rows["x"][b]) / scale
            moving, quiet = per_video(distance, moving_rows), per_video(distance, still_rows)
            key = f"{a}-{b}"
            parts["moving"][key] = probes.bootstrap_mean(moving, n_boot, seed)
            parts["still"][key] = probes.bootstrap_mean(quiet, n_boot, seed)
            parts["moving_less_still"][key] = probes.bootstrap_mean(moving - quiet, n_boot, seed)
    return {
        "shown": shown,
        "scale_squared_distance_between_videos": scale,
        "rows_paired_with_another_video": int(unrelated.sum()),
        "counts": {
            "videos": int(len(videos)),
            "moving_rows": int((~still).sum()),
            "still_rows": int(still.sum()),
            "videos_with_still_rows": int(sum(len(rows_of) > 0 for rows_of in still_rows)),
        },
        **parts,
    }


def frame_mean_parts(rows, n_boot=1000, seed=0):
    """`between_pairs` again for the two parts of every token: what all the
    patches of its frame share, and the rest.

    When the input changes, the token at a patch moves by d.  With m the
    mean of d over every patch of the frame (the part every token of the
    frame shares: `rows["mean"]`, from `collect(frame_means=True)`), d = m +
    (d - m), and over the patches of a frame |d|^2 = |m|^2 + |d - m|^2 on
    average.  A training term on every patch token (term 1 of
    V3_STRING/TEACHER_FREE_DESIGN.md) is that sum, so the two parts say how
    its value divides.

    Returns {"whole", "frame_mean", "rest": reports of `between_pairs`, all on
    the scale of the whole, "of_the_whole": {"moving" | "still": {inputs:
    the frame mean's value over the whole's}}}.  The labelled rows are not
    every patch, so the two parts need not add up to the whole exactly."""
    if "mean" not in rows:
        raise ValueError("needs the frame means: collect(..., frame_means=True)")
    if set(rows["mean"]) != set(rows["x"]):
        raise ValueError("the frame means and the tokens are of different inputs")
    whole = between_pairs(rows, n_boot, seed)
    scale = whole["scale_squared_distance_between_videos"]
    mean = {pair: np.asarray(rows["mean"][pair], dtype=np.float32) for pair in rows["x"]}
    rest = {pair: np.asarray(rows["x"][pair], dtype=np.float32) - mean[pair] for pair in rows["x"]}
    shared = between_pairs({**rows, "x": mean}, n_boot, seed, scale=scale)
    left = between_pairs({**rows, "x": rest}, n_boot, seed, scale=scale)

    def share(kind):
        out = {}
        for key, entry in whole[kind].items():
            value, part = entry["value"], shared[kind][key]["value"]
            out[key] = float(part / value) if entry.get("groups") and value == value and value > 0 else float("nan")
        return out

    return {
        "whole": whole,
        "frame_mean": shared,
        "rest": left,
        "of_the_whole": {"moving": share("moving"), "still": share("still")},
    }


def format_frame_mean_parts(report, twice=None):
    """A report of `frame_mean_parts` as text: the two parts, each as a table
    of `format_between_pairs`, then the share of the whole in the frame mean."""

    def share(value):
        return "n/a" if value != value else f"{value:.2f}"

    lines = ["the part every token of the frame shares (the mean over its patches), on the scale of the whole:"]
    lines += format_between_pairs(report["frame_mean"], twice).split("\n")[1:]
    lines.append("the rest (each token less the mean over the patches of its frame), on the scale of the whole:")
    lines += format_between_pairs(report["rest"], twice).split("\n")[1:]
    lines.append("share of the whole distance that is in the frame mean: inputs | moving | still")
    for key in report["of_the_whole"]["moving"]:
        a, b = key.split("-")
        moving, still = report["of_the_whole"]["moving"][key], report["of_the_whole"]["still"][key]
        lines.append(f"  {a} and {b} | {share(moving)} | {share(still)}")
    return "\n".join(lines)


def format_between_pairs(report, twice=None):
    """A report of `between_pairs` as text.  `twice`: what input 0 is called."""
    twice = twice or TWICE

    def cell(entry):
        if not entry.get("groups") or entry["value"] != entry["value"]:
            return "n/a"
        return f"{entry['value']:.3f} [{entry['low']:.3f}, {entry['high']:.3f}]"

    c = report["counts"]
    lines = [
        f"distance between the tokens of one label at two inputs, as a share of the distance between tokens of "
        f"different videos (squared; 0 = {twice}, else frames apart); {c['moving_rows']} moving rows in "
        f"{c['videos']} videos, {c['still_rows']} still rows in {c['videos_with_still_rows']}",
        "  inputs | moving | still | moving less still",
    ]
    for key in report["moving"]:
        a, b = key.split("-")
        lines.append(
            f"  {a} and {b} | {cell(report['moving'][key])} | {cell(report['still'][key])} | "
            f"{cell(report['moving_less_still'][key])}"
        )
    return "\n".join(lines)


def format_still(report, fitted=CANONICAL_FRAMES):
    """A report of `still_report` as text: the readout fitted at `fitted`
    frames in full, and the change of the separation for the others."""

    def cell(entry, signed=True, px=False):
        if not entry.get("groups") or entry["value"] != entry["value"]:
            return "n/a"
        if px:
            return f"{2.0 ** entry['value']:.1f}"
        form = "+.2f" if signed else ".2f"
        return f"{entry['value']:{form}} [{entry['low']:{form}}, {entry['high']:{form}}]"

    def row(values, **how):
        return " | ".join(cell(entry, **how) for entry in values)

    c, pairs = report["counts"], report["pairs"]
    part = report["fitted"][str(fitted)]
    short = pairs.index(min(pairs))
    lines = [
        f"moving against still: {c['moving_rows']} moving rows in {c['videos']} videos; {c['still_rows']} still rows "
        f"(under {report['still_move_px']} px in every frame shown) in {c['videos_with_still_rows']} videos; "
        f"{c['points_moving_and_still']} points with rows of both kinds in {c['videos_with_such_points']} videos",
        f"  readout fitted at {fitted} frames; shown {' | '.join(report['shown'])}",
        f"  answer at moving, px: {row(part['moving'], px=True)}",
        f"  answer at still, px: {row(part['still'], px=True)}",
        f"  separation, octaves: {row(part['separation'])}",
        f"  same point moving and still, octaves: {row(part['same_point'])}",
        f"  moving ranked above still, share: {row(part['ranked_above'], signed=False)}",
        f"  moving above itself with the {TWICE}, octaves: {row(part['above_itself'])}",
        f"  change from {CANONICAL_FRAMES} frames apart to {pairs[short]}: "
        + "; ".join(f"{name.replace('_', ' ')} {cell(part['change'][name][short])}" for name in STILL_PARTS),
        f"  change of the separation, {CANONICAL_FRAMES} frames apart to {pairs[short]}, by the pair the readout is fitted at: "
        + "; ".join(f"{pair}: {cell(report['fitted'][str(pair)]['change']['separation'][short])}" for pair in pairs),
    ]
    if min(c["videos_with_still_rows"], c["videos_with_such_points"]) < report["videos_needed"]:
        lines.append(f"  a comparison over fewer than {report['videos_needed']} videos is given and not read")
    return "\n".join(lines)


TOLD = ("as scored", "offset", "fitted offset")  # what is taken off a readout's answer by someone who knows the pair


def told_at_the_readout(prediction, target, video, fold, pairs=PAIR_FRAMES, n_boot=1000, seed=0):
    """The test again with the interval told to the READOUT and not to the
    encoder, from the answers a run saved: no encoder and no fit.

    prediction: [rows, fitted pair, tested pair] of log2 px, as `analyse`
    returns it (NaN on a row no readout answered).  target: [rows] the label.
    video, fold: [rows].

    A displacement code read at a pair other than the readout's own is off by
    the logarithm of the ratio of the two pairs, times how much of a change
    the readout follows.  Someone who knows the pair can take that off after
    the encoder, with no training.  For the readout of each pair:

      as scored      nothing is taken off: the test as it was run.
      offset         log2(pair / fitted pair) is taken off the answer, the
                     whole of what a perfect displacement readout is off by.
                     The slope falls by exactly 1 and the sensitivity does not
                     change, so the share falls by 1 / sensitivity.
      fitted offset  that logarithm times a coefficient is taken off.  The
                     coefficient used on a fold is how far the answers of the
                     OTHER folds' readouts move per octave of the pair, on
                     their own held-out rows.  No label enters it: a row has
                     one label at every pair, so the slope of the answers is
                     the slope of the errors.  It is not taken from the fold's
                     own rows, which would make that fold's slope 0 by
                     arithmetic.

    For each of the three: slope, sensitivity and share as in the test
    (`_transfer`), and the error in octaves at every pair.  "own" is the error
    at each pair of the readout fitted at that pair: a consumer that has
    labels at the interval it meets.  Intervals are from resampling videos,
    with the coefficients held as they are.

    What the fitted offset's share can and cannot show.  Over all folds its
    slope is near 0 whatever the answers are: exactly 0 when the folds hold
    the same number of rows, because each fold's own slope is then taken off
    once by the others together.  So that share is not a finding.  What is
    measured is "left_in_fold", each fold's own slope less the coefficient it
    was given (does one coefficient carry over to videos it was not measured
    on), and the error at each pair (does one coefficient put every row
    right, or only their mean)."""
    pairs = [int(pair) for pair in pairs]
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    video, fold = np.asarray(video), np.asarray(fold)
    if prediction.ndim != 3 or prediction.shape != (len(target), len(pairs), len(pairs)):
        raise ValueError(
            f"answers are [rows, fitted pair, tested pair] for the pairs {pairs}: got {prediction.shape} "
            f"for {len(target)} labels"
        )
    scored = np.isfinite(prediction).all(axis=(1, 2)) & np.isfinite(target)
    signed = prediction - target[:, None, None]
    folds = [int(k) for k in np.unique(fold[scored])]
    report = {
        "rows": int(scored.sum()),
        "videos": int(len(np.unique(video[scored]))),
        "pairs": pairs,
        "folds": folds,
        "fitted": {},
        "own": {
            str(tested): _video_mean(np.abs(signed[scored, p, p]), video[scored], n_boot, seed)
            for p, tested in enumerate(pairs)
        },
    }
    for q, fitted in enumerate(pairs):
        shift = np.log2(np.array(pairs, dtype=np.float64) / fitted)
        centred = shift - shift.mean()
        spread = float((centred**2).sum())

        def moves(rows):
            """Octaves the answer moves per octave of the pair, over these rows."""
            return float((prediction[rows, q] * centred).sum() / (rows.sum() * spread)) if rows.any() else float("nan")

        coefficient = np.full(len(target), np.nan)
        used = {}
        for k in folds:
            used[k] = moves(scored & (fold != k))
            coefficient[fold == k] = used[k]
        taken = {
            "as scored": np.zeros((len(target), len(pairs))),
            "offset": np.broadcast_to(shift, (len(target), len(pairs))),
            "fitted offset": coefficient[:, None] * shift[None, :],
        }
        entry = {}
        for name in TOLD:
            left = signed[:, q] - taken[name]
            usable = scored & np.isfinite(left).all(axis=1)
            entry[name] = _transfer(left, shift, prediction[:, q, q], target, video, fold, usable, n_boot, seed)
            entry[name]["error"] = {
                str(tested): _video_mean(np.abs(left[usable, p]), video[usable], n_boot, seed)
                for p, tested in enumerate(pairs)
            }
        own = {k: moves(scored & (fold == k)) for k in folds}
        entry["coefficient"] = {
            "used_on_fold": {str(k): value for k, value in used.items()},
            "of_fold": {str(k): value for k, value in own.items()},
            "left_in_fold": {str(k): own[k] - used[k] for k in folds},
            "all_rows": moves(scored),
        }
        report["fitted"][str(fitted)] = entry
    return report


def separation_by_readout(still, label=CANONICAL_FRAMES):
    """From a report of `still_report`: at each pair shown, moving against
    still for the readout fitted at the label's own interval (the one the
    test reports) and for the readout fitted at the pair shown.

    Taking a number off the answer that depends only on the pair shown, as
    `told_at_the_readout` does, moves the answers on moving and on still rows
    alike and changes none of these.  What someone who knows the pair can do
    here is use a readout fitted at that pair, which needs labels at it."""
    pairs = list(still["pairs"])
    names = ("separation", "same_point", "ranked_above")
    return {
        "pairs": pairs,
        "counts": still["counts"],
        "videos_needed": still["videos_needed"],
        "label_readout": {name: [still["fitted"][str(label)][name][p] for p in range(len(pairs))] for name in names},
        "own_readout": {
            name: [still["fitted"][str(pair)][name][p] for p, pair in enumerate(pairs)] for name in names
        },
    }


JOINT = ("not told", "told")  # one readout fitted on every pair together, and the same with the pair as an input


def ridge_with_free(x, y, free, lam):
    """Least squares of y on x and on one more input `free`, with the penalty
    `lam * n` on the weights of x alone: not on the coefficient of `free` and
    not on the intercept.  x: [n, D] already scaled; y, free: [n].
    Returns (weights [D], coefficient of `free`, intercept).

    `free` is taken out of x and of y first, the penalised weights are fitted
    on what is left, and the coefficient is then the least squares of what
    those weights leave of y on `free`: the same minimum as solving for all
    three together, without a matrix one larger."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    free = np.asarray(free, dtype=np.float64)
    x_mean, y_mean, free_mean = x.mean(axis=0), y.mean(), free.mean()
    c = free - free_mean
    spread = float(c @ c)
    if not spread > 0:
        raise ValueError("the free input is the same on every row: its coefficient cannot be fitted")
    xc, yc = x - x_mean, y - y_mean
    in_x, in_y = (c @ xc) / spread, float(c @ yc) / spread
    xr = xc - np.outer(c, in_x)
    weights = np.linalg.solve(xr.T @ xr + lam * len(x) * np.eye(x.shape[1]), xr.T @ (yc - c * in_y))
    coefficient = in_y - float(in_x @ weights)
    return weights, coefficient, float(y_mean - x_mean @ weights - coefficient * free_mean)


def joint_answers(rows, fold, n_folds=N_FOLDS, grid=probes.RIDGE_GRID):
    """One readout for every pair, told the pair or not: what someone does who
    has a released encoder, labels, and knows the interval of each input.

    rows: a layout "alone" as `still_answers` takes it ("still" [rows] bool,
    or none: every row is moving).  For each fold the readouts are fitted on
    the moving rows of the other folds with the four pairs stacked: every
    label four times, once with the token of each pair.
      not told   ridge of the label on the token.
      told       the same with log2(pair / 6 frames) as one more input, whose
                 coefficient is not penalised (`ridge_with_free`).
    The strength is chosen on the validation fold and the readout refitted on
    both, as in the test.  Features are scaled by the stacked rows fitted on.

    Returns (answers [rows, 2, pair shown] of log2 px in 0.25 s, with the told
    readout told the pair it is shown, and {"coefficient", "strength"} per
    fold).

    The told readout's slope against the pair is near 0 for any encoder: its
    coefficient is fitted to leave none on the rows fitted on.  What it can
    show is its error at each pair and how far apart it puts moving and still
    points; the readout not told the pair shows what the tokens alone give."""
    pairs = [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    moving = ~np.asarray(rows["still"], dtype=bool) if "still" in rows else np.ones(len(fold), dtype=bool)
    target = np.log2(np.hypot(rows["dx"][moving], rows["dy"][moving]))
    log_pair = np.log2(np.array(pairs, dtype=np.float64) / CANONICAL_FRAMES)
    out = np.full((len(moving), len(JOINT), len(pairs)), np.nan, dtype=np.float32)
    found = {"coefficient": {}, "strength": {}}

    def stacked(mask):
        x = np.concatenate([rows["x"][pair][moving][mask] for pair in pairs]).astype(np.float64)
        return x, np.tile(target[mask], len(pairs)), np.repeat(log_pair, int(mask.sum()))

    for test, validation, train in _folds(fold[moving], n_folds):
        k = int(fold[moving][test][0])
        here = fold == k
        x_train, y_train, c_train = stacked(train)
        x_val, y_val, c_val = stacked(validation)
        scaler = probes.fit_scaler(np.concatenate([x_train, x_val]))
        x_train, x_val = probes.scale(x_train, scaler), probes.scale(x_val, scaler)
        best = {}
        for lam in grid:
            weights, bias = probes.ridge_fit(x_train, y_train, lam)
            error = float(np.mean((x_val @ weights[:, 0] + bias[0] - y_val) ** 2))
            if "not told" not in best or error < best["not told"][0]:
                best["not told"] = (error, lam)
            weights, coefficient, bias = ridge_with_free(x_train, y_train, c_train, lam)
            error = float(np.mean((x_val @ weights + coefficient * c_val + bias - y_val) ** 2))
            if "told" not in best or error < best["told"][0]:
                best["told"] = (error, lam)
        x_fit = np.concatenate([x_train, x_val])
        y_fit, c_fit = np.concatenate([y_train, y_val]), np.concatenate([c_train, c_val])
        del x_train, x_val
        plain, plain_bias = probes.ridge_fit(x_fit, y_fit, best["not told"][1])
        weights, coefficient, bias = ridge_with_free(x_fit, y_fit, c_fit, best["told"][1])
        del x_fit
        for p, pair in enumerate(pairs):
            shown = probes.scale(rows["x"][pair][here], scaler)
            out[here, 0, p] = shown @ plain[:, 0] + plain_bias[0]
            out[here, 1, p] = shown @ weights + coefficient * log_pair[p] + bias
        found["coefficient"][str(k)] = float(coefficient)
        found["strength"][str(k)] = {"not told": best["not told"][1], "told": best["told"][1]}
    return out, found


def joint_report(rows, fold, answers, found, n_boot=1000, seed=0):
    """`joint_answers` scored as the test scores a readout, and on still rows.

    On the moving rows, for each of the two readouts: the error in octaves at
    every pair; the slope of the signed error against log2(pair / 6 frames);
    the sensitivity (answer against label, within folds) at the pair of the
    label; the share, slope / sensitivity.  On the still rows, if there are
    any: moving against still as `still_report` gives it, at every pair."""
    pairs = [pair for pair in PAIR_FRAMES if pair in rows["x"]]
    if answers.shape[1:] != (len(JOINT), len(pairs)):
        raise ValueError(f"answers are [rows, not told and told, pair shown]: got {answers.shape}")
    still = np.asarray(rows["still"], dtype=bool) if "still" in rows else np.zeros(len(fold), dtype=bool)
    target = np.full(len(still), np.nan)  # a still row has no label to be scored against
    target[~still] = np.log2(np.hypot(rows["dx"][~still], rows["dy"][~still]))
    scored = ~still & np.isfinite(answers).all(axis=(1, 2))
    shift = np.log2(np.array(pairs, dtype=np.float64) / CANONICAL_FRAMES)
    label = pairs.index(CANONICAL_FRAMES)
    report = {
        "pairs": pairs,
        "rows": int(scored.sum()),
        "videos": int(len(np.unique(rows["video"][scored]))),
        "coefficient_by_fold": found["coefficient"],
        "ridge_strength_by_fold": found["strength"],
        "readout": {},
    }
    for j, name in enumerate(JOINT):
        signed = answers[:, j].astype(np.float64) - target[:, None]
        entry = _transfer(
            signed, shift, answers[:, j, label].astype(np.float64), target, rows["video"], fold, scored, n_boot, seed
        )
        entry["error"] = {
            str(pair): _video_mean(np.abs(signed[scored, p]), rows["video"][scored], n_boot, seed)
            for p, pair in enumerate(pairs)
        }
        report["readout"][name] = entry
    if still.any():
        # `still_report` takes a readout per pair and the first frame twice: the two readouts go in its
        # first two places and the rest is left empty
        padded = np.full((len(still), len(pairs), len(pairs) + 1), np.nan, dtype=np.float64)
        padded[:, : len(JOINT), : len(pairs)] = answers
        whole = still_report(rows, padded, pairs=pairs, n_boot=n_boot, seed=seed)
        report["counts"] = whole["counts"]
        report["videos_needed"] = whole["videos_needed"]
        for j, name in enumerate(JOINT):
            part = whole["fitted"][str(pairs[j])]
            report["readout"][name]["moving_against_still"] = {
                key: part[key][: len(pairs)] for key in ("separation", "same_point", "ranked_above")
            }
    return report


def format_joint(report):
    """A report of `joint_report` as text."""

    def cell(entry, signed=True):
        if not entry.get("groups") or entry["value"] != entry["value"]:
            return "n/a"
        form = "+.2f" if signed else ".2f"
        return f"{entry['value']:{form}} [{entry['low']:{form}}, {entry['high']:{form}}]"

    pairs = report["pairs"]
    lines = [
        f"one readout fitted on the pairs {', '.join(str(pair) for pair in pairs)} together: "
        f"{report['rows']} moving rows in {report['videos']} videos; error in octaves at each pair"
    ]
    for name in JOINT:
        entry = report["readout"][name]
        share = cell(entry["share"]) if entry["readable"] else "not read: the readout follows the label too little"
        errors = ", ".join(f"{entry['error'][str(pair)]['value']:.2f}" for pair in pairs)
        line = (
            f"  {name + ' the pair:':19s} share {share}  slope {cell(entry['slope'])}  sensitivity "
            f"{cell(entry['sensitivity'])}  error {errors}"
        )
        if name == "told":
            values = list(report["coefficient_by_fold"].values())
            if values:
                line += f"  coefficient of log2 of the pair {min(values):+.2f} to {max(values):+.2f} over folds"
        lines.append(line)
    if "counts" in report:
        for name in JOINT:
            part = report["readout"][name]["moving_against_still"]
            lines.append(
                f"  {name + ' the pair:':19s} separation of moving from still, octaves: "
                + " | ".join(cell(entry) for entry in part["separation"])
            )
            lines.append(
                "      moving ranked above still, share: "
                + " | ".join(cell(entry, signed=False) for entry in part["ranked_above"])
            )
        c = report["counts"]
        if min(c["videos_with_still_rows"], c["videos_with_such_points"]) < report["videos_needed"]:
            lines.append(f"  a comparison over fewer than {report['videos_needed']} videos is given and not read")
    return "\n".join(lines)


def format_told(report, title="alone"):
    """A report of `told_at_the_readout` as text."""

    def cell(entry):
        if not entry.get("groups") or entry["value"] != entry["value"]:
            return "n/a"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    pairs = report["pairs"]
    lines = [
        f"{title}: {report['rows']} rows in {report['videos']} videos; the pair told to the readout, not to the "
        "encoder. share: speed code 0, displacement code 1; error in octaves at "
        f"{', '.join(str(pair) for pair in pairs)} frames"
    ]
    for fitted in pairs:
        entry = report["fitted"][str(fitted)]
        lines.append(f"  fitted at {fitted} frames: sensitivity {cell(entry['as scored']['sensitivity'])}")
        for name in TOLD:
            found = entry[name]
            share = cell(found["share"]) if found["readable"] else "not read: the readout follows the label too little"
            errors = ", ".join(f"{found['error'][str(tested)]['value']:.2f}" for tested in pairs)
            line = f"      {name:13s} share {share}  slope {cell(found['slope'])}  error {errors}"
            if name == "fitted offset":
                used = [value for value in entry["coefficient"]["used_on_fold"].values() if value == value]
                left = [value for value in entry["coefficient"]["left_in_fold"].values() if value == value]
                if used:
                    line += (
                        f"  coefficient {min(used):+.2f} to {max(used):+.2f} over folds,"
                        f" left in a fold {min(left):+.2f} to {max(left):+.2f}"
                    )
            lines.append(line)
    lines.append(
        "  each pair with the readout fitted at it: error "
        + ", ".join(f"{report['own'][str(tested)]['value']:.2f}" for tested in pairs)
    )
    return "\n".join(lines)


def format_separation_by_readout(report):
    """A report of `separation_by_readout` as text."""

    def row(values, signed=True):
        form = "+.2f" if signed else ".2f"
        return " | ".join(
            f"{e['value']:{form}} [{e['low']:{form}}, {e['high']:{form}}]"
            if e.get("groups") and e["value"] == e["value"]
            else "n/a"
            for e in values
        )

    c = report["counts"]
    lines = [
        f"moving against still, by the readout: {c['still_rows']} still rows in {c['videos_with_still_rows']} videos; "
        f"shown {' | '.join(str(pair) for pair in report['pairs'])} frames apart. "
        "Taking off a number that depends only on the pair shown changes none of these"
    ]
    for key, title in (
        ("label_readout", f"the readout fitted at {CANONICAL_FRAMES} frames"),
        ("own_readout", "the readout fitted at the pair shown"),
    ):
        part = report[key]
        lines.append(f"  {title}: separation, octaves: {row(part['separation'])}")
        lines.append(f"      same point moving and still, octaves: {row(part['same_point'])}")
        lines.append(f"      moving ranked above still, share: {row(part['ranked_above'], signed=False)}")
    if min(c["videos_with_still_rows"], c["videos_with_such_points"]) < report["videos_needed"]:
        lines.append(f"  a comparison over fewer than {report['videos_needed']} videos is given and not read")
    return "\n".join(lines)


def format_table(report):
    """The numbers of a report as text, one layout after the other."""

    def cell(entry, digits=2):
        if entry is None or not entry.get("groups") or entry["value"] is None or entry["value"] != entry["value"]:
            return "n/a"
        return f"{entry['value']:+.{digits}f} [{entry['low']:+.{digits}f}, {entry['high']:+.{digits}f}]"

    def readout(entry):
        share = cell(entry["share"]) if entry["readable"] else "not read: the readout follows the label too little"
        return f"slope {cell(entry['slope'])}  sensitivity {cell(entry['sensitivity'])}  share {share}"

    titles = {
        "clip": "clip",
        PAST: "past (the token last in a clip at an even frame rate)",
        "alone": "alone",
        MOTION: "alone, minus the feature of the first frame twice",
    }
    lines = [
        "slope: of the readout's signed error against log2(pair / fitted pair).  sensitivity: of its answer",
        "against the label at the fitted pair.  share = slope / sensitivity: speed code 0, displacement code 1.",
    ]
    for layout, title in titles.items():
        if layout not in report:
            continue
        part = report[layout]
        if not part:
            lines.append(f"{title}: no rows")
            continue
        lines.append(
            f"{title}: {part['labels']} labels in {part['videos']} videos ({part['rows']} rows); "
            f"median move {part['median_move_px']:.1f} px in 0.25 s"
        )
        for fitted in part["pairs"]:
            errors = part["error"][str(fitted)]
            lines.append(f"  fitted at {fitted} frames: {readout(part['readout'][str(fitted)])}")
            lines.append(
                f"      error {errors[str(fitted)]['value']:.2f} octaves at the fitted pair; at "
                + ", ".join(f"{tested}: {errors[str(tested)]['value']:.2f}" for tested in part["pairs"])
                + f"; ridge strength {', '.join(f'{v:g}' for v in part['ridge_strength'][str(fitted)])}"
            )
        lines.append(f"  error of answering the mean of the fitted videos: {part['error_of_fit_mean']['value']:.2f} octaves")
        lines.append(
            f"  labels of {part['fast']['min_move_px']:g} px or more ({part['fast']['rows']} rows): "
            + "; ".join(
                f"fitted at {fitted}: slope {cell(part['fast']['readout'][str(fitted)]['slope'])}"
                for fitted in part["pairs"]
            )
        )
        lines.append(
            "  direction, readout fitted at 6 frames, median error in degrees at "
            + ", ".join(f"{tested}: {part['direction_error_deg'][str(tested)]['value']:.0f}" for tested in part["pairs"])
        )
        if "direction_error_own_deg" in part:
            lines.append(
                "  direction, each pair with its own readout, median error in degrees at "
                + ", ".join(
                    f"{tested}: {part['direction_error_own_deg'][str(tested)]['value']:.0f}" for tested in part["pairs"]
                )
            )
        if "appearance" in part:
            a = part["appearance"]
            lines.append(
                f"  appearance: first frame twice {a['error_first_frame_twice']['value']:.2f} octaves, a pair 0.25 s apart "
                f"{a['error_pair_of_0.25s']['value']:.2f}; the second frame takes off {cell(a['gain'])}"
            )
        for fitted, entry in part.get("clock", {}).items():
            readable = entry["all"]["readable"]

            def share(found):
                return cell(found["share"]) if readable else "not read"

            lines.append(
                f"  false clock, pair of {fitted} frames and its own readout (sensitivity {cell(entry['all']['sensitivity'])}):"
            )
            lines.append(
                "      answer moves by, frames told "
                + ", ".join(f"{t}: {entry['move'][str(t)]:+.2f}" for t in entry["told"] if str(t) != str(fitted))
            )
            lines.append(
                "      response per octave of the clock over the sensitivity (exact 1), frames told "
                + ", ".join(f"{name.replace('-', ' to ')}: {share(found)}" for name, found in entry["steps"].items())
            )
            if "wide_steps" in entry:
                lines.append(
                    "      the same over wider steps, frames told "
                    + ", ".join(f"{name.replace('-', ' to ')}: {share(found)}" for name, found in entry["wide_steps"].items())
                )
            shares = [f"all times {share(entry['all'])}"]
            if "pairs" in entry:
                shares.append(f"1, 2, 4, 6 frames {share(entry['pairs'])}")
            if "first" in entry:
                shares.append(f"the times of the first run {share(entry['first'])}")
            lines.append("      clock share (follows the clock 1, ignores it 0) over " + "; ".join(shares))
            if "frames" in entry:
                lines.append(
                    f"      frame share (the clock held, the frames changed; displacement code 1): {share(entry['frames'])}"
                    f"; frame slope {cell(entry['frames']['slope'])} minus clock slope {cell(entry['pairs']['slope'])}"
                    " is the slope of the pair test (exactly, for the values)"
                )
            if "frames_own_time" in entry:
                lines.append(
                    "      frame share with every input told this pair's time (the same, if what the clock does"
                    f" does not depend on the frames): {share(entry['frames_own_time'])}"
                    f"; mean of the two {share(entry['frames_mean'])}; first less second {share(entry['frames_difference'])}"
                )
            if "five_between_four_and_six" in entry:
                found = entry["five_between_four_and_six"]
                where = cell(found) if found["read"] else "not read: the answer may not move from 4 to 6 frames"
                lines.append(
                    f"      the answer told 5 frames, between those told 4 (0) and 6 (1): {where}"
                    f"   (even in the logarithm of the time: {found['even']:.2f}; the move from 4 to 6: "
                    f"{cell(found['move_4_to_6'])})"
                )
        for name, place in part.get("by_place", {}).items():
            lines.append(f"  {name}, fitted and scored on its own rows ({place['rows']} rows):")
            for fitted in part["pairs"]:
                lines.append(f"      fitted at {fitted} frames: {readout(place['readout'][str(fitted)])}")
    return "\n".join(lines)
