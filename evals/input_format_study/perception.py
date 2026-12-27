# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Perception Test, single point tracking, written as the folder the point-track tests read (`tapvid.load`).

    python -m evals.input_format_study.perception VIDEOS ANNOTATIONS OUT [--only NAME] [--most-frames 300]

VIDEOS: the folder `point_tracking_valid_videos.zip` was unpacked into; ANNOTATIONS: the JSON file of
`point_tracking_valid_annotations.zip`.  Nothing of a model is run here.

What is taken from the files, and refused where it is not so: {video: {"metadata": {"frame_rate", ...}, <tracks>:
[{"frame_ids" [n], "points" [n, 2] or [2, n], ...}]}}, points as (y, x) shares of the frame.  A point that is hidden in
a frame is missing from it.  Written: points as (x, y) shares, hidden where missing, the frames with their short side
at `--short-side`, the first `--most-frames` of them, and the frame rate of every video (`fps.json`).

THIS SET IS SEALED (V3_STRING/D11_DESIGN.md, section 7): until the last weights of D11 are fixed nothing is read on it
but one video with the released model, to see that this file does what it says."""

import argparse
import glob
import json
import os

import numpy as np

from evals.input_format_study import tapvid

RATE, NEAR = 30.0, 0.02  # frames a second; a video further from it than this share is left out and named


def tracks_of(entry):
    """The list of tracks of a video's entry: the one list in it whose items have "frame_ids" and "points"."""
    needed = {"frame_ids", "points"}
    lists = [value for value in entry.values() if isinstance(value, list) and value]
    found = [value for value in lists if all(isinstance(one, dict) and needed <= set(one) for one in value)]
    if len(found) != 1:
        raise ValueError(f"expected one list of point tracks, found {len(found)} among {sorted(entry)}")
    return found[0]


def as_arrays(tracks, n_frames):
    """(points [tracks, n_frames, 2] as (x, y), occluded [tracks, n_frames]) of the frames before `n_frames`."""
    points = np.zeros((len(tracks), n_frames, 2), dtype=np.float32)
    hidden = np.ones((len(tracks), n_frames), dtype=bool)
    for i, track in enumerate(tracks):
        ids, where = np.asarray(track["frame_ids"]), np.asarray(track["points"], dtype=np.float64)
        whole = ids.ndim == 1 and len(ids) and np.array_equal(ids, ids.astype(np.int64))
        if not whole or ids.min() < 0 or len(set(ids)) != len(ids):
            raise ValueError(f"track {i}: its frame numbers are not whole, from 0 on and each once")
        if where.shape == (2, len(ids)) and len(ids) != 2:
            where = where.T
        if where.shape != (len(ids), 2):
            raise ValueError(f"track {i}: points of shape {where.shape} for {len(ids)} frames")
        if where.min() < -0.5 or where.max() > 1.5:
            raise ValueError(f"track {i}: points from {where.min():.3g} to {where.max():.3g}: not shares of a frame")
        ids = ids.astype(np.int64)
        some = ids < n_frames
        points[i, ids[some]] = where[some][:, ::-1]
        hidden[i, ids[some]] = ((where[some] < 0) | (where[some] > 1)).any(axis=1)  # outside of the picture
    return points, hidden


def smaller(frames, short_side):
    """uint8 [n, H, W, 3] with the short side made `short_side`, if it is longer."""
    from PIL import Image

    height, width = frames.shape[1:3]
    if min(height, width) <= short_side:
        return frames
    scale = short_side / min(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, Image.BICUBIC)) for frame in frames])


def open_video(path):
    """(number of frames, frames a second, read(n) -> the first n frames, uint8 [n, H, W, 3])."""
    from decord import VideoReader, cpu  # on the server: imported where it is used

    reader = VideoReader(path, num_threads=1, ctx=cpu(0))
    return len(reader), float(reader.get_avg_fps()), lambda n: reader.get_batch(list(range(n))).asnumpy()


def convert(videos, annotations, out, only=None, most_frames=300, short_side=256, open_=open_video, say=print):
    """Write the set into the folder `out`, new or empty.  Returns the names written."""
    if os.path.exists(out) and os.listdir(out):
        raise ValueError(f"{out} is not empty")
    with open(annotations) as handle:
        entries = json.load(handle)
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{annotations}: expected a table of videos")
    files = glob.glob(os.path.join(videos, "**", "*.mp4"), recursive=True)
    files = {os.path.splitext(os.path.basename(path))[0]: path for path in files}
    os.makedirs(out, exist_ok=True)
    names, rates, left = [], {}, []
    for name in sorted(entries) if only is None else [only]:
        entry = entries[name]
        if name not in files:
            raise ValueError(f"{name} has tracks and no video in {videos}")
        said = float(entry["metadata"]["frame_rate"])
        count, fps, read = open_(files[name])
        if abs(fps / said - 1) > NEAR:
            raise ValueError(f"{name}: the file is at {fps:g} frames a second and the annotations say {said:g}")
        if abs(said / RATE - 1) > NEAR:
            left.append(f"{name} at {said:g}")
            continue
        last = max(max(track["frame_ids"]) for track in tracks_of(entry))
        if last >= count:  # numbers from 1 on, or a file that lost frames: every point would be on another frame
            raise ValueError(f"{name}: a point at frame {last}, and the file has frames 0 to {count - 1}")
        n = min(count, most_frames)
        points, hidden = as_arrays(tracks_of(entry), n)
        some = ~hidden.all(axis=1)  # a track that begins after the last frame taken has nothing to give
        if not some.any():
            left.append(f"{name} with no point in its first {n} frames")
            continue
        frames = smaller(np.asarray(read(n), dtype=np.uint8), short_side)
        for field, value in zip(tapvid.FIELDS, (points[some], hidden[some], frames)):
            np.save(os.path.join(out, f"{len(names):04d}_{field}.npy"), value, allow_pickle=False)
        names.append(name)
        rates[name] = said
        say(f"{len(names)} {name}: {n} of {count} frames at {said:g} a second, {int(some.sum())} points")
    if not names:
        raise ValueError("no video was written")
    with open(os.path.join(out, tapvid.RATES), "w") as handle:
        json.dump(rates, handle)
    with open(os.path.join(out, tapvid.NAMES), "w") as handle:  # last: a folder without it is not read
        json.dump(names, handle)
    say(f"{len(names)} videos written to {out}; left out: {', '.join(left) or 'none'}")
    return names


def draw(folder, path, frames=4):
    """A picture of the first video of a folder `convert` wrote: some of its frames one above the other, the points
    drawn where the tests take them to be, each point in a colour of its own.  To be looked at: is every dot on the
    same thing in every frame?  Points stored the other way round (x for y) lie anywhere."""
    from PIL import Image, ImageDraw

    name, record = next(iter(tapvid.load(folder).items()))
    video, points, hidden = np.asarray(record["video"]), record["points"], record["occluded"]
    height, width = video.shape[1:3]
    sheet = Image.new("RGB", (width, height * frames))
    for row, t in enumerate(np.linspace(0, len(video) - 1, frames).round().astype(int)):
        picture = Image.fromarray(video[t])
        pen = ImageDraw.Draw(picture)
        for i in np.flatnonzero(~hidden[:, t]):
            x, y = points[i, t] * (width, height)
            colour = tuple(int(c) for c in np.random.default_rng(i).integers(80, 256, 3))
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colour, outline=(0, 0, 0))
        sheet.paste(picture, (0, row * height))
    sheet.save(path)
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("videos")
    parser.add_argument("annotations")
    parser.add_argument("out")
    parser.add_argument("--only", help="one video by name")
    parser.add_argument("--most-frames", type=int, default=300)
    parser.add_argument("--short-side", type=int, default=256)
    parser.add_argument("--draw", help="write a picture of the first video with its points, to be looked at")
    args = parser.parse_args(argv)
    names = convert(args.videos, args.annotations, args.out, args.only, args.most_frames, args.short_side)
    if args.draw:
        print(f"{draw(args.out, args.draw)} drawn in {args.draw}: look whether every dot stays on its thing")
    return names


if __name__ == "__main__":
    main()
