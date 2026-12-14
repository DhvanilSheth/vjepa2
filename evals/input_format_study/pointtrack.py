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

One more input, for the readout and not for the encoder (`STATIC`): the token's
first frame shown twice.  A readout fitted on those features can only use what
the picture looks like (which objects are usually fast, motion blur).  If the
readout on a real pair is no better than that, the test measures appearance.
What a readout takes from appearance does not change with the pair, so it
lowers the share of a displacement code below 1.  A third analysis
(`MOTION`) therefore subtracts, from the feature of a token fed alone, the
feature of its first frame shown twice, and fits the readouts on the
difference.

A false clock (`dial_cells`, lone tokens of an encoder that takes times).
That the readout's answer does not move with the pair says the feature is in
units of time; it does not say the encoder got there by its clock.  So the
same two frames are fed again with their times multiplied by a dial c.  An
encoder that converts by its clock then describes a video c times slower,
whose point moves 1 / c as far in 0.25 s: the answer of the readout fitted
under the true clock should fall by log2(c) times its sensitivity.  The
CLOCK SHARE is the slope of the answer against -log2(c), over the
sensitivity: 1 if the clock is followed, 0 if it is ignored.  Only the times
change between the cells compared, never the frames.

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
LAYOUTS = ("clip", "alone")  # what `collect` runs
MOTION = "alone_motion"  # analysed from "alone": the feature minus the feature of the first frame twice
REFERENCES = ("displacement", "rescaled")  # encoders that do not exist: their feature is read off the annotations
REFERENCE_FLOOR = 0.25  # pixels: a shorter move between two frames is taken as this long
PLACES = (("first token", (0,)), ("middle tokens", tuple(range(1, N_TOKENS - 1))), ("last token", (N_TOKENS - 1,)))
ORDER_GAP = 6  # frames between the two pictures of the check of which number is x
ORDER_MOVE = 8.0  # pixels of the original frame: labels the check uses
ORDER_HALF = 4  # the check compares squares of 9 x 9 pixels
ORDER_MOST = 4000  # labels the check reads, spread evenly over the file


def dial_cells():
    """{pair: dials}: the false clocks a lone token of each pair can be told.
    A dial c tells the encoder that its two frames are c x pair frames apart.
    Kept: the dials of R2 for which that is a whole number of frames inside
    the range training drew (1 to 6), so that the encoder is never given a
    time it could not have seen.  The true clock, c = 1, is not listed."""
    low, high = realvideo.TRAINED_PAIR_FRAMES
    cells = {}
    for pair in PAIR_FRAMES:
        dials = tuple(
            dial
            for dial in realvideo.DIALS
            if dial != 1.0
            and low - 1e-9 <= dial * pair <= high + 1e-9
            and abs(dial * pair - round(dial * pair)) < 1e-9
        )
        if dials:
            cells[pair] = dials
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


def labels_of(points, occluded, width, height, size, patch, order="xy"):
    """The labels one video gives.

    points [points, frames, 2] and occluded [points, frames] as in the file.
    A label is a (point, frame s) at which the point is visible and inside
    the square in each of the frames s, s + 1, s + 2, s + 4 and s + 6: every
    frame an encoder is shown for that token at any pair, and the far end of
    the label.  Returns {"point", "frame", "dx", "dy" (pixels of the square
    from s to s + 6), "token" (index of the patch that holds the point at s,
    rows first), "moving" (length at least MIN_MOVE)}, one entry per label,
    ordered by frame and then by point."""
    square = to_square(points, width, height, size, order)  # [points, frames, 2]
    visible = ~np.asarray(occluded, dtype=bool)
    inside = (square >= 0).all(axis=-1) & (square < size).all(axis=-1)
    ok = visible & inside
    n_frames = ok.shape[1]
    span = max(SHOWN)
    if n_frames <= span:
        usable = np.zeros((len(ok), 0), dtype=bool)
    else:
        usable = np.ones((len(ok), n_frames - span), dtype=bool)
        for offset in SHOWN:
            usable &= ok[:, offset : offset + n_frames - span]
    frame, point = np.nonzero(usable.T)  # by frame, then by point
    start, end = square[point, frame], square[point, frame + CANONICAL_FRAMES]
    grid = size // patch
    column = np.floor(start[:, 0] / patch).astype(np.int64)
    row = np.floor(start[:, 1] / patch).astype(np.int64)
    moved = end - start
    return {
        "point": point.astype(np.int32),
        "frame": frame.astype(np.int32),
        "dx": moved[:, 0],
        "dy": moved[:, 1],
        "token": row * grid + column,
        "moving": np.linalg.norm(moved, axis=1) >= MIN_MOVE,
    }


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


def _alone(student, frames, firsts, pair, timed, batch_size, tokens_per_step, dial=1.0):
    """Features of the tokens (first, first + pair), each fed as a clip of two
    frames: [len(firsts), P, D] on the CPU.  pair = STATIC feeds the first
    frame twice; an encoder that takes times is told they are 0.25 s apart,
    which is how it is told that nothing moved.  `dial` multiplies the time
    told for the second frame of a real pair: a false clock."""
    firsts = torch.as_tensor(np.asarray(firsts), dtype=torch.long)
    told = CANONICAL_FRAMES / FPS if pair == STATIC else dial * pair / FPS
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


def collect(student, videos, load, timed, tokens_per_step, batch_size=16, log=None, layouts=LAYOUTS, dials=None):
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
    the others are None.  With `dials` ({pair: dials}, see `dial_cells`; the
    encoder must take times) "alone" also holds "x_dial": {pair: {dial:
    float32 [rows, D]}}, the same tokens told a false clock."""
    if dials and not timed:
        raise ValueError("an encoder that takes no times cannot be told a false clock")
    if dials and "alone" not in layouts:
        raise ValueError("a false clock is told to tokens fed alone")
    dialled = {(pair, dial): [] for pair, several in (dials or {}).items() for dial in several}
    parts = {layout: {key: [] for key in ("video", "point", "frame", "dx", "dy", "position")} for layout in LAYOUTS}
    features = {"clip": {pair: [] for pair in PAIR_FRAMES}, "alone": {pair: [] for pair in (STATIC,) + PAIR_FRAMES}}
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
        if "alone" in layouts:
            add("alone", np.arange(len(keep)), 0)
            for pair in features["alone"]:
                out = _alone(student, frames, firsts, pair, timed, batch_size * N_TOKENS, tokens_per_step)
                features["alone"][pair].append(out[torch.as_tensor(where), torch.as_tensor(token)].numpy())
            for pair, dial in dialled:
                out = _alone(student, frames, firsts, pair, timed, batch_size * N_TOKENS, tokens_per_step, dial)
                dialled[(pair, dial)].append(out[torch.as_tensor(where), torch.as_tensor(token)].numpy())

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
            )
    out = {"videos": names}
    for layout in LAYOUTS:
        part = parts[layout]
        if not part["video"]:
            out[layout] = None
            continue
        rows = {key: np.concatenate(values) for key, values in part.items()}
        rows["x"] = {pair: np.concatenate(values).astype(np.float32) for pair, values in features[layout].items()}
        if layout == "alone" and dialled:
            rows["x_dial"] = {pair: {} for pair in dials}
            for (pair, dial), values in dialled.items():
                rows["x_dial"][pair][dial] = np.concatenate(values).astype(np.float32)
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


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #


def take(rows, mask):
    """The rows of a layout picked by `mask`."""
    out = {key: value[mask] for key, value in rows.items() if key not in ("x", "x_dial")}
    out["x"] = {pair: x[mask] for pair, x in rows["x"].items()}
    if "x_dial" in rows:
        out["x_dial"] = {pair: {dial: x[mask] for dial, x in several.items()} for pair, several in rows["x_dial"].items()}
    return out


def without_appearance(rows):
    """The layout "alone" with, in place of each feature, the feature minus
    that of the token's first frame shown twice (`MOTION`)."""
    if STATIC not in rows["x"]:
        raise ValueError("no features of the first frame shown twice: only tokens fed alone have them")
    out = {key: value for key, value in rows.items() if key not in ("x", "x_dial")}
    out["x"] = {pair: x - rows["x"][STATIC] for pair, x in rows["x"].items() if pair != STATIC}
    if "x_dial" in rows:
        out["x_dial"] = {
            pair: {dial: x - rows["x"][STATIC] for dial, x in several.items()} for pair, several in rows["x_dial"].items()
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


def analyse(rows, fold, n_folds=N_FOLDS, n_boot=1000, seed=0, places=False):
    """Fit and score the readouts of one layout.

    rows: a layout of `collect` (or of `without_appearance`, or part of one).
    fold: [rows] the fold of each row's video.  Returns the report of the
    layout and the predictions [rows, fitted pair, tested pair] of log2 length
    (NaN for a row no readout was scored on).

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
    of_mean = np.full(len(target), np.nan)
    static = np.full(len(target), np.nan) if STATIC in rows["x"] else None
    unit = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    strengths = {str(fitted): [] for fitted in pairs}
    dialled = {pair: several for pair, several in rows.get("x_dial", {}).items() if pair in pairs}
    told = {pair: np.full((len(target), len(several)), np.nan) for pair, several in dialled.items()}
    for test, validation, train in _folds(fold, n_folds):
        of_mean[test] = np.abs(target[test] - target[train | validation].mean())
        for q, fitted in enumerate(pairs):
            predict, strength = _readout(rows["x"][fitted], target, train, validation)
            strengths[str(fitted)].append(strength)
            for p, tested in enumerate(pairs):
                prediction[test, q, p] = predict(rows["x"][tested][test])[:, 0]
            for j, dial in enumerate(dialled.get(fitted, ())):  # the same frames, told another clock
                told[fitted][test, j] = predict(dialled[fitted][dial][test])[:, 0]
        predict, _ = _readout(rows["x"][CANONICAL_FRAMES], unit, train, validation)
        for p, tested in enumerate(pairs):
            direction[test, p] = probes.angular_error_deg(predict(rows["x"][tested][test]), angle[test])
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
    if dialled:
        report["clock"] = {}
        for fitted, several in dialled.items():
            q = pairs.index(fitted)
            true_clock = prediction[:, q, q]
            answers = np.concatenate([true_clock[:, None], told[fitted]], axis=1)  # the true clock first
            shift = -np.log2(np.array((1.0,) + tuple(several), dtype=np.float64))
            entry = _transfer(answers - target[:, None], shift, true_clock, target, video, fold, scored, n_boot, seed)
            entry["dials"] = [float(dial) for dial in several]
            entry["mean_shift"] = {  # octaves the answer moves when the clock is multiplied by the dial
                f"{dial:g}": float(np.mean(told[fitted][scored, j] - true_clock[scored])) if scored.any() else float("nan")
                for j, dial in enumerate(several)
            }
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
        if "appearance" in part:
            a = part["appearance"]
            lines.append(
                f"  appearance: first frame twice {a['error_first_frame_twice']['value']:.2f} octaves, a pair 0.25 s apart "
                f"{a['error_pair_of_0.25s']['value']:.2f}; the second frame takes off {cell(a['gain'])}"
            )
        for fitted, entry in part.get("clock", {}).items():
            share = cell(entry["share"]) if entry["readable"] else "not read: the readout follows the label too little"
            lines.append(
                f"  false clock, pair of {fitted} frames and its own readout: slope {cell(entry['slope'])}  "
                f"clock share {share}   (follows the clock 1, ignores it 0); answer moves by "
                + ", ".join(f"{value:+.2f} at {dial} x" for dial, value in entry["mean_shift"].items())
            )
        for name, place in part.get("by_place", {}).items():
            lines.append(f"  {name}, fitted and scored on its own rows ({place['rows']} rows):")
            for fitted in part["pairs"]:
                lines.append(f"      fitted at {fitted} frames: {readout(place['readout'][str(fitted)])}")
    return "\n".join(lines)
