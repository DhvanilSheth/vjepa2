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
any model."""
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
    """{video name: {field: array}} from a TAP-Vid pickle.  Raises
    pickle.UnpicklingError for a file that names any other class, and
    ValueError for one that is not such a table."""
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
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    describe(load(sys.argv[1]))
