# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Which frames of a video make a training clip, and when each one was
(V-JEPA 3, experiment G1; the model side is models/utils/timing.py).

A clip of `fpc` frames is `fpc / tubelet` tokens.  Two intervals describe it:

  pair stride    frames between the frames of ONE token (0: the same frame
                 fed `tubelet` times, a static token);
  token stride   frames between the first frames of neighbouring tokens.

V-JEPA 2.1 ties them (token stride = tubelet x pair stride) and fixes both.
G0 showed why they have to be separated: a per-frame readout needs static
tokens with real time between them, an input the tied scheme never produces
(PROGRESS.md 3.2).

`data.interval_sampling`:

  none       V-JEPA 2.1's loader, untouched; no frame times.
  reference  V-JEPA 2.1's choice of frames, with their times.
  varied     per clip, one of
               reference    with probability `interval_p_reference`: keeps
                            the released model's own input in the mix;
               static pair  with probability `interval_p_static_pair`: pair
                            stride 0, token stride log-uniform;
               free         otherwise: pair stride log-uniform up to
                            `interval_max_pair_s`, token stride log-uniform
                            from there up to `interval_max_spacing_s`.

`data.canonical_interval_s` (used when `loss.canonical_targets` is on; G1b,
CANONICAL_TARGETS_DESIGN.md): with every clip come `fpc / tubelet` more
frames, one per token, each `round(canonical_interval_s x frame rate)` frames
after its token's first frame.  The frame choice leaves room for them, and a
video too short for that is refused (`ClipTooShort`), so no clip without a
valid canonical pair is ever produced.

`data.canonical_anchor`: "first", the canonical pair begins at a token's first
frame, so that for a token shorter than the canonical interval it shows frames
after the last one the token sees; "last", it ends at the token's last frame,
and a canonical target holds nothing of what comes (arm w17).

`data.interval_p_clock` (clock rescaling; needs canonical targets and a model
that takes frame times; PROGRESS.md 5.3).  Frames of a scene filmed with
intervals D are also frames of the scene c times slower filmed with intervals
c x D: nothing in the frames tells the two apart, only the clock does.  A free
clip is, with this probability, given the second description: every time it
reports is multiplied by c, and each token's canonical frame is the one
`canonical interval / c` of real time after its first frame, which is the
canonical interval on the clock reported.  c = canonical step / k for a whole
number of frames k, drawn log-uniformly, so that the canonical frame exists;
c stays within [1 / interval_clock_max, interval_clock_max], the interval
reported inside a token within [one frame, interval_max_pair_s], and the
spacing reported within interval_max_spacing_s.  Without this the time
reported always equals the real time, how far things move tells the model
much of what the clock says, and it follows a wrong clock only half way
(R2 of EVAL_PROTOCOL.md: 0.52).  0 (the default) draws nothing extra: the
clips are those of the runs before it.  A draw may land on k = canonical
step, the true clock: at 0.5 and 24 fps, 43% of the free clips (21% of all
clips) end up with c != 1.

`data.interval_p_reverse` (signed spacing, arm w16; needs a model that takes
frame times; EVAL_PROTOCOL.md section 11, S2 and S4).  A free clip is, with
this probability, shown backward with its true times: the frames of a free
clip in reverse order, so the times it reports decrease.  Every (frame, time)
the model receives is true.  A token of such a clip shows the frames
(a, a - pair) with the interval -pair, and neighbouring tokens are a negative
spacing apart.  Its canonical frame does not change meaning: it is the frame
the canonical interval after a, the frame the token shows first, in the video
as filmed.  The target is therefore a pair that runs forward in the scene,
and the student has to read the sign of the interval to produce it: frames
played backward at interval -D show the displacement of a scene moving the
other way, and only the clock says which it is.  0 (the default) draws
nothing extra: the clips are those of the runs before it.  Kind "reversed".
Not combined with `interval_p_clock`.

Times are frame index / frame rate, in seconds, relative to the clip's first
frame (times the clip's clock factor, when it has one).  That is exact for constant-frame-rate files (SA-V is 24 fps
throughout); a variable-frame-rate file would need its per-frame timestamps.

No decoder is imported here, so all of this is testable without one.
"""

import math

import numpy as np

SAMPLING_MODES = ("none", "reference", "varied")
CANONICAL_ANCHORS = ("first", "last")  # the frame of a token its canonical pair shares: its first, or its last
KINDS = ("reference", "static", "free", "reversed")


class ClipTooShort(ValueError):
    """The video cannot supply the clip asked for."""


def resolve_interval_settings(cfgs_data, canonical=False):
    """Read and check the `data.interval_*` keys.  Returns None for "none".

    canonical: the run uses canonical targets, so every clip must come with
    its canonical frames, `data.canonical_interval_s` after each token."""
    mode = cfgs_data.get("interval_sampling", "none") or "none"
    if mode not in SAMPLING_MODES:
        raise ValueError(f"data.interval_sampling must be one of {SAMPLING_MODES}, got {mode!r}")
    if mode == "none":
        for key in ("interval_p_clock", "interval_p_reverse"):
            if float(cfgs_data.get(key, 0.0) or 0.0) > 0:
                raise ValueError(f"data.{key} needs data.interval_sampling 'varied'")
        return None
    settings = {
        "mode": mode,
        "p_reference": float(cfgs_data.get("interval_p_reference", 0.25)),
        "p_static_pair": float(cfgs_data.get("interval_p_static_pair", 0.25)),
        "max_pair_s": float(cfgs_data.get("interval_max_pair_s", 0.25)),
        "max_spacing_s": float(cfgs_data.get("interval_max_spacing_s", 0.5)),
        "reference_fps": cfgs_data.get("fps"),
        "canonical_s": float(cfgs_data.get("canonical_interval_s", 0.25)) if canonical else None,
        "canonical_anchor": cfgs_data.get("canonical_anchor", "first") or "first",
        "p_clock": float(cfgs_data.get("interval_p_clock", 0.0) or 0.0),
        "clock_max": cfgs_data.get("interval_clock_max", 2.0),
        "p_reverse": float(cfgs_data.get("interval_p_reverse", 0.0) or 0.0),
    }
    settings["clock_max"] = 2.0 if settings["clock_max"] is None else float(settings["clock_max"])
    if not 0 <= settings["p_clock"] <= 1 or settings["clock_max"] < 1:
        raise ValueError("need 0 <= interval_p_clock <= 1 and interval_clock_max >= 1")
    if settings["p_clock"] > 0 and mode != "varied":
        raise ValueError("data.interval_p_clock needs data.interval_sampling 'varied'")
    if not 0 <= settings["p_reverse"] <= 1:
        raise ValueError("need 0 <= interval_p_reverse <= 1")
    if settings["p_reverse"] > 0 and mode != "varied":
        raise ValueError("data.interval_p_reverse needs data.interval_sampling 'varied'")
    if settings["p_reverse"] > 0 and settings["p_clock"] > 0:
        raise ValueError("data.interval_p_reverse and data.interval_p_clock are not combined")
    if canonical and settings["canonical_s"] <= 0:
        raise ValueError("data.canonical_interval_s must be > 0")
    anchor = settings["canonical_anchor"]
    if anchor not in CANONICAL_ANCHORS:
        raise ValueError(f"data.canonical_anchor must be one of {CANONICAL_ANCHORS}, got {anchor!r}")
    if anchor == "last" and (settings["p_clock"] > 0 or settings["p_reverse"] > 0):
        raise ValueError("data.canonical_anchor 'last' is not combined with interval_p_clock / interval_p_reverse")
    if settings["reference_fps"] is None:
        raise ValueError("interval sampling needs data.fps, the frame rate of the reference clips")
    if min(settings["p_reference"], settings["p_static_pair"]) < 0 or (
        settings["p_reference"] + settings["p_static_pair"] > 1
    ):
        raise ValueError("interval_p_reference and interval_p_static_pair must be >= 0 and sum to <= 1")
    if settings["max_pair_s"] <= 0 or settings["max_spacing_s"] < settings["max_pair_s"]:
        raise ValueError("need 0 < interval_max_pair_s <= interval_max_spacing_s")
    return settings


def reference_indices(n_video, fpc, frame_step, end=None, rng=None):
    """V-JEPA 2.1's frame choice for one clip (src/datasets/video_dataset.py,
    num_clips = 1, no clip overlap), reproduced so that its frame times can be
    reported.  `end` fixes the window's end frame; otherwise it is drawn.

    Note what 2.1 does: `fpc` points spread evenly over `fpc * frame_step`
    frames and truncated to integers, so neighbouring frames are
    `frame_step * fpc / (fpc - 1)` frames apart on average (6.4 at stride 6),
    not `frame_step`, and unevenly so.
    """
    clip_len = int(fpc * frame_step)
    if n_video > clip_len:
        if end is None:
            end = int(rng.integers(clip_len, n_video))
        start = end - clip_len
        indices = np.linspace(start, end, num=fpc)
        return np.clip(indices, start, end - 1).astype(np.int64)
    # a video shorter than the window: every frame_step-th frame, then the
    # last frame held
    indices = np.linspace(0, n_video, num=n_video // frame_step)
    indices = np.concatenate((indices, np.ones(fpc - n_video // frame_step) * n_video))
    return np.clip(indices, 0, n_video - 1).astype(np.int64)


def log_uniform_int(low, high, rng):
    """An integer in [low, high], uniform in its logarithm."""
    if high <= low:
        return int(low)
    return int(min(high, math.floor(math.exp(rng.uniform(math.log(low), math.log(high + 1))))))


def strided_indices(start, n_tokens, tubelet_size, pair_stride, token_stride):
    """Frame numbers of a clip: token k starts at `start + k * token_stride`
    and holds `tubelet_size` frames `pair_stride` apart."""
    tokens = start + token_stride * np.arange(n_tokens)[:, None]
    return (tokens + pair_stride * np.arange(tubelet_size)[None, :]).reshape(-1).astype(np.int64)


def canonical_step(fps, settings):
    """Frames between a token's first frame and its canonical frame; 0 when
    the run has no canonical targets.  The interval realised is this over the
    frame rate: exactly `canonical_s` at 24 fps and 0.25 s."""
    seconds = settings.get("canonical_s")
    return 0 if seconds is None else max(1, round(seconds * fps))


def clock_steps(pair, canonical, max_pair, clock_max):
    """(lowest, highest) number of frames k a rescaled clock may put between
    a token's first frame and its canonical frame, for a clip whose tokens
    hold frames `pair` apart.  The clock factor is c = canonical / k; the
    bounds keep c within [1 / clock_max, clock_max] and the interval reported
    inside a token, c x pair, within [1, max_pair] frames.  lowest > highest
    when no k qualifies."""
    lowest = max(math.ceil(canonical / clock_max), math.ceil(canonical * pair / max_pair))
    highest = min(math.floor(canonical * clock_max), canonical * pair)
    return lowest, highest


def sample_clip(n_video, fps, fpc, tubelet_size, settings, rng):
    """Draw one clip.  Returns (frame numbers [fpc], times in seconds [fpc]
    relative to the first frame, kind).  A "reversed" clip's frame numbers
    and times decrease.

    With canonical frames on, every token's first frame is at least
    `canonical_step` frames before the video's last, or ClipTooShort is
    raised."""
    return draw_clip(n_video, fps, fpc, tubelet_size, settings, rng)[:3]


def draw_clip(n_video, fps, fpc, tubelet_size, settings, rng):
    """`sample_clip`, and as a fourth value the number of frames from a
    token's first frame to its canonical frame (0 without canonical frames).
    That is `canonical_step` unless the clip's clock was rescaled; the times
    returned are then the real ones times `canonical_step` over this
    number.

    With `canonical_anchor` "last" the canonical frame lies that many frames
    BEFORE a token's last frame.  Nothing else changes: from the same random
    stream the canonical pairs of a free clip are the same frames of the
    video, and the token shows the end of its pair in place of the start."""
    n_tokens = fpc // tubelet_size
    reference_step = max(1, math.ceil(fps) // int(settings["reference_fps"]))
    canonical = canonical_step(fps, settings)
    target = canonical
    backward = False
    past = bool(canonical) and settings.get("canonical_anchor", "first") == "last"

    def reference():
        n_usable = n_video
        if past:
            # the first token's last frame lies this far into 2.1's window
            clip_len = int(fpc * reference_step)
            lead = max(0, canonical - (tubelet_size - 1) * clip_len // (fpc - 1))
            if n_video - lead <= clip_len:
                raise ClipTooShort(
                    f"{n_video} frames: too few for a reference clip and its canonical frames"
                )
            return lead + reference_indices(n_video - lead, fpc, reference_step, rng=rng), "reference"
        if canonical:
            # 2.1 puts the last token's first frame this far into its window
            clip_len = int(fpc * reference_step)
            last_token = (fpc - tubelet_size) * clip_len // (fpc - 1)
            n_usable = n_video - max(0, last_token + canonical - clip_len)
            if n_usable <= clip_len:
                raise ClipTooShort(
                    f"{n_video} frames: too few for a reference clip and its canonical frames"
                )
        indices = reference_indices(n_usable, fpc, reference_step, rng=rng)
        return indices, "reference"

    if settings["mode"] == "reference":
        indices, kind = reference()
    else:
        draw = rng.random()
        max_pair = max(1, round(settings["max_pair_s"] * fps))
        max_token = max(max_pair, round(settings["max_spacing_s"] * fps))
        if draw < settings["p_reference"]:
            pair = None
        elif draw < settings["p_reference"] + settings["p_static_pair"]:
            pair = 0
        else:
            pair = log_uniform_int(1, max_pair, rng)
            # -- clock rescaling: the canonical frame is `target` frames on,
            #    and the clip reports its times multiplied by canonical / target
            p_clock = settings.get("p_clock", 0.0)
            if canonical and p_clock > 0 and rng.random() < p_clock:
                low, high = clock_steps(pair, canonical, max_pair, settings["clock_max"])
                if low <= high:
                    target = log_uniform_int(low, high, rng)
            # -- signed spacing: the clip is shown backward with its true times
            p_reverse = settings.get("p_reverse", 0.0)
            backward = p_reverse > 0 and rng.random() < p_reverse
        if pair is not None:
            within = (tubelet_size - 1) * pair  # frames one token spans beyond its first
            # frames needed after the first frame of the token latest in the
            # video.  Shown backward, a token's first frame is its latest, and
            # its canonical frame lies `target` frames after that one.
            reach = within + target if backward else max(within, target)
            # the longest token stride this video allows
            fits = (n_video - 1 - reach) // max(1, n_tokens - 1)
            # ... and the longest whose reported spacing stays within max_token
            # (never below `pair`, because the reported pair is within max_pair)
            longest = max_token if target >= canonical else (max_token * target) // canonical
            lowest = max(1, within)
            if fits < lowest:
                pair = None  # too short for this draw: fall back to 2.1's choice, which pads
        if pair is None:
            target, backward = canonical, False
            indices, kind = reference()
        else:
            token = log_uniform_int(lowest, min(longest, fits), rng)
            span = (n_tokens - 1) * token + reach
            start = int(rng.integers(0, n_video - span))
            if past:  # the room `reach` keeps after the clip goes before it
                start += reach - within
            indices = strided_indices(start, n_tokens, tubelet_size, pair, token)
            kind = "static" if pair == 0 else "free"
            if backward:
                indices, kind = indices[::-1].copy(), "reversed"
    times = (indices - indices[0]) / float(fps)
    if target != canonical:
        times = times * (canonical / target)
    return indices, times.astype(np.float32), kind, target


def canonical_indices(indices, fps, tubelet_size, settings, step=None):
    """Frame numbers of the canonical frames of a clip: one per token, `step`
    frames after the token's first frame (`canonical_step` unless the clip's
    clock was rescaled: `draw_clip`).  "After" is in the video as filmed, also
    for a clip shown backward, whose tokens' first frames are their latest.
    With `canonical_anchor` "last": `step` frames before the token's last."""
    step = canonical_step(fps, settings) if step is None else step
    if settings.get("canonical_anchor", "first") == "last":
        return indices[tubelet_size - 1 :: tubelet_size] - step
    return indices[::tubelet_size] + step


def read_clip(reader, fpc, tubelet_size, settings, rng):
    """Decode one clip from an opened video (`len(reader)`,
    `reader.get_avg_fps()`, `reader.get_batch(indices).asnumpy()`).

    Returns (frames uint8 [fpc, H, W, 3], times float32 [fpc], kind).  With
    canonical frames on, the `fpc / tubelet` canonical frames follow the
    clip's own: frames is [fpc + fpc / tubelet, H, W, 3].
    Repeated frame numbers are decoded once.
    """
    n_video, fps = len(reader), float(reader.get_avg_fps())
    indices, times, kind, target = draw_clip(n_video, fps, fpc, tubelet_size, settings, rng)
    wanted = indices
    if settings.get("canonical_s") is not None:
        extra = canonical_indices(indices, fps, tubelet_size, settings, step=target)
        if extra.max() > n_video - 1:
            raise ClipTooShort(f"canonical frame {int(extra.max())} is past the video's end")
        if extra.min() < 0:
            raise ClipTooShort(f"canonical frame {int(extra.min())} is before the video's start")
        wanted = np.concatenate([indices, extra])
    unique, inverse = np.unique(wanted, return_inverse=True)
    frames = reader.get_batch(unique.tolist()).asnumpy()[inverse]
    return frames, times, kind


def timing_item(times, kind):
    """What a sample carries in place of V-JEPA 2.1's frame numbers: the
    frames' times, and a flag, 1 if the clip is 2.1's own choice of frames
    (the clips an anchor loss applies to), else 0.

    The flag is repeated once per frame: V-JEPA 2.1's mask collator, which is
    frozen, reads a clip's length off the LAST entry of this item."""
    times = np.asarray(times, dtype=np.float32)
    return [times, np.full(len(times), int(kind == "reference"), dtype=np.int64)]


def timing_summary(frame_times, tubelet_size, signed=False):
    """For a batch of frame times [B, T] (a tensor): the mean interval inside
    a token, the mean spacing between neighbouring tokens, both in seconds,
    and the share of clips whose tokens are static.

    signed: the batch may hold clips shown backward (`interval_p_reverse`),
    whose intervals and spacings are negative and cancel those of the forward
    clips in the two means.  Three more values are then returned: the mean
    sizes of the interval and of the spacing, and the share of clips shown
    backward."""
    grouped = frame_times.reshape(frame_times.shape[0], -1, tubelet_size).float()
    pair = grouped[:, :, -1] - grouped[:, :, 0]
    spacing = grouped[:, 1:, 0] - grouped[:, :-1, 0]
    static = (pair.abs().amax(dim=1) == 0).float().mean()
    summary = (float(pair.mean()), float(spacing.mean()), float(static))
    if signed:
        backward = (pair[:, 0] < 0).float().mean()
        summary += (float(pair.abs().mean()), float(spacing.abs().mean()), float(backward))
    return summary
