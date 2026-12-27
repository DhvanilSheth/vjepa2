"""Reading TAP-Vid-DAVIS: human point tracks on the 30 DAVIS val videos
(R3 of V3_STRING/EVAL_PROTOCOL.md).

The download is a pickle, and a pickle can run code when it is loaded.
`load` therefore accepts only what a table of arrays needs (numpy's array
and dtype constructors) and refuses a file that asks for anything else.

RoboTAP stores its videos as `mediapy._VideoArray`, a numpy array with a
note attached, defined in a library this file does not import.  For that
one name `load` hands the file numpy's own array class instead (STAND_INS),
so the frames are read and no code from outside numpy runs.  Every other
name is still refused.

This file imports numpy and the standard library only, so that it can be
run by path with an isolated interpreter, from a folder that is not the
download's:

    python -I evals/input_format_study/tapvid.py /path/tapvid_davis.pkl

which prints what the file holds and counts the labels R3 can use, without
any model.

RoboTAP is five such files of 6 to 9 GB.  `unpack` reads them one at a time
and writes each video into a folder as plain arrays (no pickle in them), and
`load` of that folder gives the same table with the frames left on disk
until they are used:

    python -I evals/input_format_study/tapvid.py --unpack /path/folder /path/a.pkl /path/b.pkl
    python -I evals/input_format_study/tapvid.py /path/folder"""
import json
import os
import pickle
import sys

import numpy as np

ALLOWED = frozenset(
    (module, name)
    for module in ("numpy.core.multiarray", "numpy._core.multiarray")
    for name in ("_reconstruct", "scalar")
) | {("numpy", "ndarray"), ("numpy", "dtype")}
# names a file may ask for that are answered with numpy's plain array: the
# class named is never imported
STAND_INS = {("mediapy", "_VideoArray"): np.ndarray}
PLAIN_KINDS = "biuf"  # bool, signed, unsigned, float: no array of Python objects


class _ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        if (module, name) in STAND_INS:
            return STAND_INS[(module, name)]
        raise pickle.UnpicklingError(
            f"refused: the file asks for {module}.{name}, which a table of arrays does not need"
        )


def load(path):
    """{video name: {field: array}} from a TAP-Vid pickle, or from a folder
    `unpack` wrote.  Raises pickle.UnpicklingError for a file that names any
    other class, and ValueError for one that is not such a table."""
    if os.path.isdir(path):
        return load_folder(path)
    with open(path, "rb") as handle:
        data = _ArraysOnly(handle).load()
    if not isinstance(data, dict) or not data:
        raise ValueError("expected a table of videos")
    for video, fields in data.items():
        if not isinstance(video, str) or not isinstance(fields, dict):
            raise ValueError(f"expected {video!r} to name a table of arrays")
        for field, value in fields.items():
            if not isinstance(field, str) or not isinstance(value, np.ndarray) or value.dtype.kind not in PLAIN_KINDS:
                raise ValueError(f"{video}.{field} is not an array of numbers")
    return data


NAMES = "names.json"  # written last by `unpack`: a folder without it is not read
FIELDS = ("points", "occluded", "video")
RATES = "fps.json"  # beside it, for a set whose files give one: {video name: frames a second}


def unpack(paths, folder, out=print):
    """Write every video of the TAP-Vid pickles `paths` into `folder`, which
    must be new or empty: `0000_points.npy`, `0000_occluded.npy`,
    `0000_video.npy`, ... and `names.json`, the videos' names in that order.
    One pickle is in memory at a time.  A name that two files share, and a
    video without points, occluded and video, are refused."""
    if os.path.exists(folder) and os.listdir(folder):
        raise ValueError(f"{folder} is not empty")
    os.makedirs(folder, exist_ok=True)
    names = []
    for path in paths:
        data = load(path)
        for name, record in data.items():
            if name in names:
                raise ValueError(f"{name} is in two of the files")
            if not set(FIELDS) <= set(record):
                raise ValueError(f"{name} of {path} has no points, occluded and video")
            for field in FIELDS:
                np.save(os.path.join(folder, f"{len(names):04d}_{field}.npy"), np.asarray(record[field]), allow_pickle=False)
            names.append(name)
        out(f"{path}: {len(data)} videos written, {len(names)} in all")
        del data
    with open(os.path.join(folder, NAMES), "w") as handle:
        json.dump(names, handle)
    return names


def load_folder(folder):
    """{video name: {"points", "occluded", "video"}} from a folder `unpack`
    wrote.  The frames stay on disk (a read-only memory map) until used.  No
    pickle is read: an array of objects in the folder is refused."""
    listed = os.path.join(folder, NAMES)
    if not os.path.isfile(listed):
        raise ValueError(f"{folder} has no {NAMES}: not a folder `unpack` finished writing")
    with open(listed) as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not names or len(set(map(str, names))) != len(names) or not all(
        isinstance(name, str) for name in names
    ):
        raise ValueError(f"{listed}: expected a list of video names, each once")
    rates = {}
    if os.path.isfile(os.path.join(folder, RATES)):
        with open(os.path.join(folder, RATES)) as handle:
            rates = {name: float(rate) for name, rate in json.load(handle).items()}
        if set(rates) != set(names) or not all(rate > 0 for rate in rates.values()):
            raise ValueError(f"{folder}: {RATES} does not give a rate for every video")
    data = {}
    for number, name in enumerate(names):
        record = {}
        for field in FIELDS:
            path = os.path.join(folder, f"{number:04d}_{field}.npy")
            value = np.load(path, mmap_mode="r" if field == "video" else None, allow_pickle=False)
            if value.dtype.kind not in PLAIN_KINDS:
                raise ValueError(f"{path} is not an array of numbers")
            record[field] = value
        if name in rates:
            record["fps"] = np.array(rates[name])
        data[name] = record
    return data


def usable_labels(points, occluded, gap):
    """Per point and start frame: is the point visible at the start and
    `gap` frames later?  [points, frames - gap] of bool."""
    visible = ~occluded.astype(bool)
    return visible[:, :-gap] & visible[:, gap:]


def displacement(points, gap):
    """How far each point moves over `gap` frames, in the units of
    `points`: [points, frames - gap]."""
    return np.linalg.norm(points[:, gap:] - points[:, :-gap], axis=-1)


def describe(data, gap=6, out=print):
    """What the file holds, and how many labels a gap of `gap` frames
    (0.25 s at 24 frames per second) leaves in each video."""
    out(f"{len(data)} videos")
    first = next(iter(data))
    for field, value in data[first].items():
        low, high = (float(value.min()), float(value.max())) if value.size else (float("nan"),) * 2
        out(f"  {first}.{field}: shape {value.shape}, {value.dtype}, min {low:.4g}, max {high:.4g}")
    fields = set(data[first])
    if not {"points", "occluded"} <= fields:
        out("no fields named points and occluded: the counts below are skipped")
        return
    out(f"video | frames | points | visible % | usable labels at a gap of {gap} | median move | share moving more than 1/256")
    total, lengths, medians = 0, [], []
    for video, record in data.items():
        points, occluded = record["points"].astype(np.float64), record["occluded"].astype(bool)
        frames = occluded.shape[1]
        lengths.append(frames)
        if frames <= gap:
            out(f"{video} | {frames} | {len(points)} | too short for the gap")
            continue
        usable = usable_labels(points, occluded, gap)
        moved = displacement(points, gap)[usable]
        total += int(usable.sum())
        median = float(np.median(moved)) if moved.size else float("nan")
        medians.append(median)
        share = float((moved > 1 / 256).mean()) if moved.size else float("nan")
        out(
            f"{video} | {frames} | {len(points)} | {100 * (~occluded).mean():.0f} | {int(usable.sum())} | "
            f"{median:.4f} | {100 * share:.0f}%"
        )
    out(
        f"frames per video: least {min(lengths)}, median {int(np.median(lengths))}, most {max(lengths)}; "
        f"median over videos of the median move: {float(np.nanmedian(medians)) if medians else float('nan'):.4f}"
    )
    out(f"usable labels in all: {total}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--unpack":
        unpack(sys.argv[3:], sys.argv[2])
    elif len(sys.argv) == 2:
        describe(load(sys.argv[1]))
    else:
        raise SystemExit(__doc__)
