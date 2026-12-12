# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test S3 of V3_STRING/EVAL_PROTOCOL.md (section 11, 2026-12-12): can a
linear probe on an encoder's features tell a clip played forward from the same
clip played backward, and how much of that comes from the traces a video codec
leaves (Bader et al., arXiv 2612.17284)?

A clip is 16 frames; its feature is the mean of the encoder's output over all
tokens.  Every clip is used twice, in the order stored (label 1) and in reverse
(label 0).  An encoder that takes frame times is given the SAME increasing
times for both, so the clock cannot give the answer away.  When the frames are
evenly spaced these are their true times.  When they are not (16 frames
sampled unevenly from a longer video), the true gaps of the clip played
backward are the gaps of the clip played forward in reverse order, which a
timed encoder could read; both are then told the mean of the two, each gap
off by at most half the difference between two gaps, and the size of that
adjustment is reported.

  probe      logistic regression on standardised features, trained on clips
             of one source (DAVIS frames: no video codec; or decoded training
             videos: with one).  The penalty is chosen on every fifth training
             video and the probe refitted on all of them.
  test set   a folder of videos stored as frames (scripts/unpack_frame_parquet.py
             and scripts/encode_frame_copies.py write this layout): the 16
             frames, their frame numbers in the source video and its frame
             rate, which give the times.
  number     accuracy over both ways of playing every test video (chance 0.5),
             with a 95% interval from resampling videos; and for two test sets
             of the same videos (one coded forward, one backward) the
             difference, which is what the codec's traces alone do.
  checks     a set in which a video is another one backward (COCOCHAOS holds
             every clip in both directions) scores 0.5 without a codec whatever
             the probe: the number of such videos is reported.  Two sets of
             the same videos are compared frame by frame, so that a copy
             stored in the opposite order is seen.

Nothing here imports a decoder or a model: the encoder and the video reader are
passed in.
"""

import json
import os

import numpy as np
import torch
from PIL import Image

from evals.input_format_study import realvideo

CLIP_FRAMES = 16
STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
VALIDATION_EVERY = 5  # every fifth training video chooses the penalty
IMAGE_TYPES = (".jpg", ".jpeg", ".png")
# what training drew (app/vjepa_3/intervals.py), in seconds
TRAINED_PAIR_S = (1.0 / 24.0, 0.25)
TRAINED_SPACING_S = 0.5


# --------------------------------------------------------------------------- #
# test sets: folders of frames
# --------------------------------------------------------------------------- #


def read_frame_set(root):
    """[{"name", "paths" (the 16 frames), "source_frames" (their numbers in
    the source video)}] for every video folder under `root`.

    `root/index.json`, if present, maps a folder to {"sampled_indices": the 16
    frames to take of a longer folder (positions in the folder)} and/or
    {"frame_indices": the source frame numbers of the frames stored}.  A
    folder of exactly 16 frames with "sampled_indices" alone is taken to hold
    those frames of its source.  Without an entry a folder must hold exactly
    16 frames, taken to be consecutive.
    """
    index = {}
    index_path = os.path.join(root, "index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r") as f:
            index = json.load(f)
    videos = []
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
        entry = index.get(name, {})
        picks, numbers = entry.get("sampled_indices"), entry.get("frame_indices")
        if picks is not None and len(files) != len(picks):
            picks = [int(i) for i in picks]
            if min(picks) < 0 or max(picks) >= len(files):
                raise ValueError(
                    f"{folder}: sampled_indices run from {min(picks)} to {max(picks)}; "
                    f"the folder has {len(files)} frames"
                )
            if numbers is not None and len(numbers) != len(files):
                raise ValueError(f"{folder}: {len(numbers)} frame_indices for {len(files)} frames")
            source = picks if numbers is None else [int(numbers[i]) for i in picks]
            files = [files[i] for i in picks]
        elif numbers is not None:
            source = [int(i) for i in numbers]
        elif picks is not None:
            source = [int(i) for i in picks]
        else:
            source = list(range(len(files)))
        if len(files) != CLIP_FRAMES or len(source) != CLIP_FRAMES:
            raise ValueError(
                f"{folder}: {len(files)} frames and {len(source)} frame numbers; a clip needs {CLIP_FRAMES}"
            )
        if any(b <= a for a, b in zip(source, source[1:])):
            raise ValueError(f"{folder}: the frame numbers do not increase")
        videos.append({"name": name, "paths": [os.path.join(folder, f) for f in files], "source_frames": source})
    if not videos:
        raise ValueError(f"no video folders under {root}")
    return videos


def clip_times(source_frames, fps):
    """Seconds of every frame from the clip's first frame, [16] float32."""
    frames = np.asarray(source_frames, dtype=np.float64)
    return ((frames - frames[0]) / float(fps)).astype(np.float32)


def timing(times):
    """What a timed encoder is told about one clip, and whether training
    drew such times: the interval inside a token (frames 2i, 2i + 1) and the
    time between tokens."""
    times = np.asarray(times, dtype=np.float64)
    pair = times[1::2] - times[0::2]
    spacing = np.diff(times.reshape(-1, 2).mean(axis=1))
    inside = bool(
        pair.min() >= TRAINED_PAIR_S[0] - 1e-6
        and pair.max() <= TRAINED_PAIR_S[1] + 1e-6
        and spacing.max() <= TRAINED_SPACING_S + 1e-6
    )
    return {
        "pair_interval_s": float(np.median(pair)),
        "token_spacing_s": float(np.median(spacing)),
        "inside_trained_range": inside,
    }


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #


def reversed_times(times):
    """Times of the frames of a clip shown last frame first, counted from the
    first one shown: increasing, with every gap the true gap between the two
    frames.  Equal to `times` when the gaps read the same from either end."""
    times = torch.as_tensor(times, dtype=torch.float32)
    return times[-1] - times.flip(0)


def shared_times(times):
    """The times both ways of playing a clip are told: the mean of its true
    times played forward and played backward.  Equal to both when the gaps
    read the same from either end (evenly spaced frames among them)."""
    times = torch.as_tensor(times, dtype=torch.float32)
    return (times + reversed_times(times)) / 2


def both_ways(encode, frames, times):
    """frames [16, 3, H, W]; times [16] seconds or None.  Returns the clip's
    mean feature played as stored and played in reverse: ([D], [D]).  Both
    are told `shared_times(times)`."""
    clip = torch.stack([frames, frames.flip(0)]).permute(0, 2, 1, 3, 4)  # [2, 3, 16, H, W]
    told = None if times is None else shared_times(times)[None].expand(2, -1).to(clip.device)
    features = encode(clip, told).float().mean(dim=1).cpu()
    return features[0], features[1]


def stride_for(spacing_s, fps):
    """Frames between the frames of a training clip so that they are about
    `spacing_s` apart."""
    return max(1, int(round(spacing_s * fps)))


def clip_starts(n_frames, stride, step):
    """First frames of the training clips of a video: 16 frames `stride`
    apart, a new clip every `step` frames."""
    span = (CLIP_FRAMES - 1) * stride
    return list(range(0, n_frames - span, step))


def collect_frames(encode, videos, load, fps, spacings_s, step, timed, log=None):
    """Training examples from videos stored as frames.  videos: names;
    load(name) -> frames [n, 3, H, W]; spacings_s: clips are cut at each of
    these spacings.  Returns (x [2 * clips, D], y, group)."""
    strides = sorted({stride_for(spacing, fps) for spacing in spacings_s})
    x, y, group = [], [], []
    for number, name in enumerate(videos):
        frames = load(name)
        n_clips = 0
        for stride in strides:
            times = clip_times(np.arange(CLIP_FRAMES) * stride, fps) if timed else None
            for start in clip_starts(len(frames), stride, step):
                index = torch.as_tensor(start + stride * np.arange(CLIP_FRAMES))
                forward, backward = both_ways(encode, frames[index], times)
                x += [forward, backward]
                y += [1, 0]
                group += [number, number]
                n_clips += 1
        if log:
            log(f"train {number + 1}/{len(videos)} {name}: {n_clips} clips")
    if not x:
        raise ValueError("no training video is long enough for a clip")
    return torch.stack(x), np.array(y), np.array(group)


def collect_videos(
    encode, paths, open_video, size, spacings_s, clips_per_video, n_videos, timed, device, rng, log=None
):
    """Training examples from video files, `clips_per_video` clips at random
    starts from each of the first `n_videos` readable files of a shuffled
    list; clip i of file number v is cut at spacing v + i (mod the number of
    spacings), so every spacing is used whatever `clips_per_video` is.
    open_video(path) -> (n_frames, fps, get(indices) -> uint8 [T, H, W, 3]).
    A file that cannot be opened or read, or is too short, is skipped.
    Returns (x, y, group, {"used", "skipped", "frame_rates", "pair_intervals_s"})."""
    x, y, group = [], [], []
    used, skipped, rates, intervals = 0, 0, [], set()
    for index in rng.permutation(len(paths)):
        if used == n_videos:
            break
        try:
            n_frames, fps, get = open_video(paths[index])
        except Exception as error:  # an unreadable file must not end the run
            if log:
                log(f"skipped {paths[index]}: {error}")
            skipped += 1
            continue
        strides = [stride_for(spacings_s[(used + i) % len(spacings_s)], fps) for i in range(clips_per_video)]
        if n_frames <= (CLIP_FRAMES - 1) * max(strides):
            skipped += 1
            continue
        wanted = []
        for stride in strides:
            last_start = n_frames - 1 - (CLIP_FRAMES - 1) * stride
            start = int(rng.integers(0, last_start + 1))
            wanted.append((stride, start + stride * np.arange(CLIP_FRAMES)))
        try:
            pixels = [get([int(i) for i in frames]) for _, frames in wanted]
        except Exception as error:
            if log:
                log(f"skipped {paths[index]}: {error}")
            skipped += 1
            continue
        for (stride, _), clip in zip(wanted, pixels):
            frames = torch.stack([realvideo.square_image(Image.fromarray(frame), size) for frame in clip])
            times = clip_times(np.arange(CLIP_FRAMES) * stride, fps) if timed else None
            forward, backward = both_ways(encode, frames.to(device), times)
            x += [forward, backward]
            y += [1, 0]
            group += [used, used]
            intervals.add(round(stride / float(fps), 4))
        used += 1
        rates.append(round(float(fps), 2))
        if log and used % 50 == 0:
            log(f"train {used}/{n_videos} videos")
    if not x:
        raise ValueError("no training video could be read")
    info = {
        "used": used,
        "skipped": skipped,
        "frame_rates": sorted(set(rates)),
        "pair_intervals_s": sorted(intervals),
    }
    return torch.stack(x), np.array(y), np.array(group), info


def thumbnails(frames, grid=4):
    """frames [T, 3, H, W] -> [T, grid * grid] float32: every frame as a
    grid x grid grey image, enough to tell two orders of a clip apart."""
    return torch.nn.functional.adaptive_avg_pool2d(frames.float().mean(dim=1, keepdim=True), grid).flatten(1).cpu()


def collect_test(encode, videos, size, fps, timed, device, log=None):
    """Features of a test set.  Returns {"names", "forward" [v, D],
    "backward" [v, D], "thumbnails" [v, 16, 16], "timing"}.  "timing" is
    about the times told (`shared_times`): "largest_time_adjustment_s" is how
    far any of them is from a frame's true time, 0 when every clip's gaps
    read the same from either end."""
    forward, backward, told, small, moved = [], [], [], [], [0.0]
    for number, video in enumerate(videos):
        times = clip_times(video["source_frames"], fps)
        shared = shared_times(times).numpy()
        moved.append(float(np.abs(shared - times).max()))
        told.append(timing(shared))
        frames = realvideo.load_square(video["paths"], size).to(device)
        a, b = both_ways(encode, frames, times if timed else None)
        forward.append(a)
        backward.append(b)
        small.append(thumbnails(frames))
        if log and (number + 1) % 25 == 0:
            log(f"test {number + 1}/{len(videos)}")
    return {
        "names": [video["name"] for video in videos],
        "forward": torch.stack(forward),
        "backward": torch.stack(backward),
        "thumbnails": torch.stack(small),
        "timing": {
            "pair_interval_s": float(np.median([t["pair_interval_s"] for t in told])),
            "token_spacing_s": float(np.median([t["token_spacing_s"] for t in told])),
            "inside_trained_range": all(t["inside_trained_range"] for t in told),
            "largest_time_adjustment_s": max(moved),
        },
    }


def mirrored_videos(test, tolerance=1e-4):
    """How many videos of a set are another video of it backward.  The two
    of such a couple are scored 1 - each other, so they add exactly 0.5 to the
    accuracy without a codec, whatever the probe."""
    small = test["thumbnails"]
    flat = small.flatten(1)
    back = small.flip(1).flatten(1)
    count = 0
    for i in range(len(flat)):
        distance = (flat - back[i]).abs().amax(dim=1)
        distance[i] = float("inf")  # a clip that does not change is not its own twin
        count += int(bool((distance <= tolerance).any()))
    return count


def stored_order(first, second, ratio=0.8):
    """Two sets of the same videos (two codings): in how many is `second`
    stored in the order of `first`, in the opposite order, or too still to
    tell.  {"same", "reversed", "unclear"}, or None if the names differ."""
    if first["names"] != second["names"]:
        return None
    a, b = first["thumbnails"], second["thumbnails"]
    same = (a - b).flatten(1).norm(dim=1)
    other = (a - b.flip(1)).flatten(1).norm(dim=1)
    return {
        "same": int((same < ratio * other).sum()),
        "reversed": int((other < ratio * same).sum()),
        "unclear": int(((same >= ratio * other) & (other >= ratio * same)).sum()),
    }


# --------------------------------------------------------------------------- #
# the probe
# --------------------------------------------------------------------------- #


def _fit_logistic(x, y, strength, steps=200):
    """Weights and bias minimising the mean logistic loss plus
    strength / 2 x |w|^2.  x [n, D] float64, y [n] in {0, 1}."""
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([weight, bias], max_iter=steps, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ weight + bias, y)
        loss = loss + 0.5 * strength * weight.pow(2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return weight.detach(), bias.detach()


def _loss(x, y, weight, bias):
    return float(torch.nn.functional.binary_cross_entropy_with_logits(x @ weight + bias, y))


def fit_probe(x, y, group, strengths=STRENGTHS):
    """Standardise, choose the penalty on every fifth video, refit on all.
    Returns {"mean", "std", "weight", "bias", "strength", "validation_accuracy",
    "validation_loss", "examples", "videos"}."""
    x = torch.as_tensor(x, dtype=torch.float64)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.float64)
    group = np.asarray(group)
    videos = np.unique(group)
    if len(videos) < VALIDATION_EVERY:
        raise ValueError(
            f"{len(videos)} training videos; at least {VALIDATION_EVERY} are needed to choose the penalty"
        )
    held = np.isin(group, videos[VALIDATION_EVERY - 1 :: VALIDATION_EVERY])
    mean, std = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    z = (x - mean) / std
    held_t = torch.from_numpy(held)
    scored = []
    for strength in strengths:
        weight, bias = _fit_logistic(z[~held_t], y_t[~held_t], strength)
        logits = z[held_t] @ weight + bias
        accuracy = float(((logits > 0).double() == y_t[held_t]).double().mean())
        scored.append((_loss(z[held_t], y_t[held_t], weight, bias), strength, accuracy))
    loss, strength, accuracy = min(scored)
    weight, bias = _fit_logistic(z, y_t, strength)
    return {
        "mean": mean,
        "std": std,
        "weight": weight,
        "bias": bias,
        "strength": strength,
        "validation_loss": loss,
        "validation_accuracy": accuracy,
        "examples": int(len(y_t)),
        "videos": int(len(videos)),
    }


def says_forward(probe, x):
    """bool [n]: the probe calls the clip forward."""
    z = (torch.as_tensor(x, dtype=torch.float64) - probe["mean"]) / probe["std"]
    return ((z @ probe["weight"] + probe["bias"]) > 0).numpy()


def _interval(values, n_boot, seed, other=None, paired=True):
    """Mean of per-video `values` (minus the mean of `other`) with a 95%
    interval from resampling videos; the same videos are drawn for both when
    `paired`."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(values), size=len(values))
        draw = values[picked].mean()
        if other is not None:
            other_picked = picked if paired else rng.integers(0, len(other), size=len(other))
            draw -= np.asarray(other, dtype=np.float64)[other_picked].mean()
        draws.append(draw)
    value = values.mean() - (0.0 if other is None else np.mean(other))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": float(value), "low": float(low), "high": float(high), "videos": int(len(values))}


def per_video_accuracy(probe, test):
    """[videos] in {0, 0.5, 1}: of the two ways a video is played, how many
    the probe calls right."""
    right_forward = says_forward(probe, test["forward"])
    right_backward = ~says_forward(probe, test["backward"])
    return (right_forward.astype(np.float64) + right_backward.astype(np.float64)) / 2.0


def score(probe, test, n_boot=1000, seed=0):
    """Accuracy of the probe on a test set."""
    forward = says_forward(probe, test["forward"])
    backward = says_forward(probe, test["backward"])
    return {
        "accuracy": _interval(per_video_accuracy(probe, test), n_boot, seed),
        "called_forward_when_forward": float(forward.mean()),
        "called_forward_when_backward": float(backward.mean()),
        "videos_that_are_another_backward": mirrored_videos(test),
        "timing": test["timing"],
    }


def contrast(probe, first, second, n_boot=1000, seed=0):
    """Accuracy on `first` minus accuracy on `second`.  Paired when both hold
    the same videos in the same order (two codings of one set); "stored_order"
    then says whether their frames run the same way."""
    paired = first["names"] == second["names"]
    out = _interval(
        per_video_accuracy(probe, first), n_boot, seed, other=per_video_accuracy(probe, second), paired=paired
    )
    out["paired"] = paired
    out["stored_order"] = stored_order(first, second)
    return out
