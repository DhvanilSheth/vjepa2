# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unpack a dataset of videos stored as lists of images in parquet files (the
layout of AoT-CF and COCOCHAOS on Hugging Face) into folders of frames.
CPU only; needs `pyarrow`.

    python3 scripts/unpack_frame_parquet.py --parquet aotcf/data/*.parquet --out /data/aotcf/raw
    python3 scripts/unpack_frame_parquet.py --parquet cocochaos/data/*.parquet --out /data/cocochaos/full

WHAT IS READ
------------
One row per video: a text column `video_id`, a column `frames` (a list of
images, each {"bytes": a PNG or JPEG image, "path": ...}) and any other
columns that hold a number, a text or a list of numbers (`frame_indices`,
`sampled_indices`, `num_source_frames`, `num_frames`, ...).  A column of
another kind is named under "columns_not_kept"; if it is one of the two that
say which frames a video holds, that is an error, since without it the frames
would be taken to be consecutive.

Memory: parquet is read one row group at a time, so the script needs about as
much memory as the largest row group of the files, decoded; that size is
printed before reading starts.

WHAT IS WRITTEN
---------------
<out>/<row>_<video_id>/<frame>.png for every row, the frames in stored order,
and <out>/index.json with the other columns of every row.  The row number
comes first so that two rows with one `video_id` (COCOCHAOS stores every video
once in each direction) stay apart and the order of the files is the order of
the dataset.  `evals.input_format_study.run arrow --test` and
`scripts/encode_frame_copies.py --frames` read this layout.

The files are data from outside: only PNG and JPEG images are decoded, an
image of more than MAX_PIXELS is refused before it is decoded, every image is
written again as PNG (nothing is copied byte for byte), and a `video_id` is
reduced to letters, digits, `.`, `_` and `-` before it is used in a path.
"""

import argparse
import io
import json
import math
import os
import re
import sys

from PIL import Image

MAX_FRAMES = 2000  # per video: more than this is not one of the datasets this script is for
MAX_PIXELS = 4096 * 4096  # per image
IMAGE_FORMATS = ("PNG", "JPEG")
MAX_TEXT = 200  # characters of a text column kept in index.json
FRAME_COLUMNS = ("frame_indices", "sampled_indices")  # arrow.read_frame_set takes the times from these


def safe_name(text, limit=80):
    """A `video_id` as a folder name: only [A-Za-z0-9._-], never empty, never
    starting with a dot."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", str(text)).lstrip(".")[:limit]
    return name or "video"


def write_row(row, number, out):
    """Write the frames of one row; returns (folder name, index entry)."""
    frames = row.get("frames")
    if not frames:
        raise ValueError(f"row {number} has no frames")
    if len(frames) > MAX_FRAMES:
        raise ValueError(f"row {number} has {len(frames)} frames")
    name = f"{number:04d}_{safe_name(row.get('video_id', ''))}"
    folder = os.path.join(out, name)
    os.makedirs(folder)
    for position, frame in enumerate(frames):
        data = frame.get("bytes") if isinstance(frame, dict) else None
        if not data:
            raise ValueError(f"row {number}, frame {position}: no image bytes")
        try:
            image = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        except Exception as error:
            raise ValueError(f"row {number}, frame {position}: not a PNG or JPEG image ({error})")
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise ValueError(f"row {number}, frame {position}: {width} x {height} pixels")
        image.convert("RGB").save(os.path.join(folder, f"{position:05d}.png"))
    entry = {"video_id": str(row.get("video_id", "")), "frames": len(frames)}
    dropped = []
    for column, value in row.items():
        if column in ("frames", "video_id") or value is None:
            continue
        kept = _plain(value)
        if column in FRAME_COLUMNS and not (isinstance(kept, list) and all(isinstance(v, int) for v in kept)):
            raise ValueError(f"row {number}: column {column!r} is not a list of whole numbers")
        if kept is not None:
            entry[str(column)[:MAX_TEXT]] = kept
        else:
            dropped.append(str(column)[:MAX_TEXT])
    if dropped:
        entry["columns_not_kept"] = dropped
    return name, entry


def _plain(value):
    """A column's value as it goes into index.json: a number, a short text or
    a list of numbers; None for anything else."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None  # NaN is not JSON
    if isinstance(value, str):
        return value[:MAX_TEXT]
    if isinstance(value, (list, tuple)) and len(value) <= MAX_FRAMES:
        if all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            return [int(v) for v in value]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
            return [float(v) for v in value]
    return None


def largest_row_group(paths):
    """Bytes of the largest row group of the files, uncompressed: about what
    reading them holds in memory at once."""
    import pyarrow.parquet as pq

    largest = 0
    for path in paths:
        metadata = pq.ParquetFile(path).metadata
        for group in range(metadata.num_row_groups):
            largest = max(largest, metadata.row_group(group).total_byte_size)
    return largest


def read_rows(paths, batch_size=4):
    """Rows of the parquet files as dicts, in file order then row order."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
            yield from batch.to_pylist()


def unpack(rows, out, log=print):
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit(f"{out} already holds files; give an --out that does not exist yet")
    os.makedirs(out, exist_ok=True)
    index = {}
    for number, row in enumerate(rows):
        name, entry = write_row(row, number, out)
        index[name] = entry
        if log and (number + 1) % 25 == 0:
            log(f"{number + 1} videos")
    if not index:
        raise SystemExit("the parquet files hold no rows")
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parquet", nargs="+", required=True, help="the parquet files of one configuration")
    parser.add_argument("--out", required=True, help="folder to write; must not hold files already")
    args = parser.parse_args(argv)
    paths = sorted(args.parquet)
    print(f"largest row group: {largest_row_group(paths) / 2**30:.2f} GB; reading needs about that much memory")
    index = unpack(read_rows(paths), args.out)
    lengths = sorted({entry["frames"] for entry in index.values()})
    print(f"wrote {len(index)} videos to {args.out}; frames per video: {lengths}")
    return index


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
