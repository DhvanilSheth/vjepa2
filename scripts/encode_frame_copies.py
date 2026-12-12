# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Make a copy of a set of videos stored as frames in which every video has
been through a video codec: encoded with H.264, then decoded back to frames.
CPU only; needs the `ffmpeg` program.

    python3 scripts/encode_frame_copies.py --davis /data/DAVIS --out /data/DAVIS_h264_forward
    python3 scripts/encode_frame_copies.py --davis /data/DAVIS --out /data/DAVIS_h264_backward --direction backward
    python3 scripts/encode_frame_copies.py --frames /data/cocochaos/default --out ... --direction backward

WHY THIS EXISTS
---------------
Control C0 of V3_STRING/EVAL_PROTOCOL.md (section 11, 2026-12-12).  A video
codec does not treat frames alike: some are stored whole and the others as
changes from frames coded before them, so the quality of a frame depends on
where it sits in the coded sequence (Bader et al., arXiv 2612.17284).  Our
models were trained on compressed video (SA-V) and are tested on frames that
never went through a video codec (DAVIS).  The copies made here let the same
tests run with those traces present:

  forward    the frames are coded in the order they were filmed
  backward   the frames are coded in reverse order, decoded, and put back in
             filmed order: the same pictures, with the codec's traces running
             the other way in time

`--gop 1 --qp 23` codes every frame on its own at one fixed quantiser: the
loss of quality without any trace that depends on a frame's place, so its
forward and backward copies are the same pixels.  It is the copy that tells
the two apart if the forward copy changes a result.  (`--gop 1` with `--crf`
is not enough: x264's rate control still looks at the neighbouring frames.)

WHAT IS WRITTEN
---------------
--davis: a DAVIS-layout folder (JPEGImages/480p/<video>/<frame>.png and a copy
of ImageSets) that `evals.input_format_study.run realvideo|clocksign --davis`
reads as it reads DAVIS.  --frames: <out>/<video>/<frame>.png for every folder
<frames>/<video>/, and a copy of <frames>/index.json if there is one.  Frames
keep their names; a frame of odd width or height loses its last column or row
(H.264 with 4:2:0 colour needs even sizes).  <out>/copy.json records the
ffmpeg version, the exact encoder arguments and the colour conversion.

Two things are done so that the codec is what differs from the source.  The
conversion to the codec's colour format and back uses accurate rounding and
interpolated colour planes (ffmpeg's fast default darkens a PNG by a level or
two and smears colour edges).  And before any video is copied the script
tests itself: frames that show their own number as black and white squares go
through the same encode and decode, with the same settings, at the length of
the shortest and of the longest video to be copied.  A number that comes back
in another place means this ffmpeg drops, repeats or reorders frames with
these settings, and nothing is written.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
COLOUR = "scale=flags=accurate_rnd+full_chroma_int+bitexact"  # to and from the codec's 4:2:0 format
EVEN_SIZE = "crop=trunc(iw/2)*2:trunc(ih/2)*2"


def frame_names(folder):
    """Sorted frame file names of one video folder, all of one type."""
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
    if not names:
        raise ValueError(f"no frames under {folder}")
    if len({os.path.splitext(name)[1].lower() for name in names}) != 1:
        raise ValueError(f"frames of more than one type under {folder}")
    return names


def encoder_arguments(crf=23, preset="medium", gop=None, bframes=None, qp=None, extra=()):
    """ffmpeg arguments of the H.264 encode.  `gop`: frames between frames
    stored whole (1: every frame on its own); `bframes`: the most frames in a
    row coded from both a past and a future frame.  None leaves x264's
    default (250 and 3).  `qp`: one fixed quantiser for every frame, in place
    of `crf` (a quality target that x264 meets by looking across frames)."""
    quality = ["-crf", f"{crf:g}"] if qp is None else ["-qp", str(int(qp))]
    args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", str(preset), *quality]
    if gop is not None:
        args += ["-g", str(int(gop))]
    if bframes is not None:
        args += ["-bf", str(int(bframes))]
    return args + [str(item) for item in extra]


def _run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command[:1])} failed:\n{done.stderr.strip()[-2000:]}")
    return done


def coded_order(n_frames, direction):
    """Position in the coded sequence -> index of the frame as filmed."""
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction must be forward or backward, not {direction!r}")
    order = list(range(n_frames))
    return order if direction == "forward" else order[::-1]


COUNTER_BLOCK = 16  # pixels; a counter frame is 4 x 4 blocks, one per bit of its number


def counter_frame(number):
    """A 64 x 64 picture that shows `number` (below 65536) in binary: block i
    is white if bit i is set, black if not."""
    bits = (int(number) >> np.arange(16)) & 1
    blocks = np.where(bits.reshape(4, 4) == 1, 235, 20).astype(np.uint8)
    picture = blocks.repeat(COUNTER_BLOCK, axis=0).repeat(COUNTER_BLOCK, axis=1)
    return Image.fromarray(np.stack([picture] * 3, axis=2))


def read_counter(path):
    """The number a (decoded) counter frame shows."""
    with Image.open(path) as image:
        grey = np.asarray(image.convert("L"), dtype=np.float64)
    blocks = grey.reshape(4, COUNTER_BLOCK, 4, COUNTER_BLOCK).mean(axis=(1, 3)).reshape(-1)
    return int(((blocks > 127.5).astype(np.int64) << np.arange(16)).sum())


def self_test(lengths, direction, fps, codec, ffmpeg="ffmpeg", run=_run):
    """Round-trip videos of counter frames of the given lengths with the
    settings of the copy; every frame must come back in its own place.
    Returns the lengths tested."""
    lengths = sorted({min(int(n), 65535) for n in lengths})
    for n in lengths:
        with tempfile.TemporaryDirectory() as tmp:
            source, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
            os.makedirs(source)
            for number in range(n):
                counter_frame(number).save(os.path.join(source, f"{number:06d}.png"))
            roundtrip(source, out, direction, fps, codec, ffmpeg, run)
            came_back = [read_counter(os.path.join(out, f"{number:06d}.png")) for number in range(n)]
        wrong = [number for number, shown in enumerate(came_back) if shown != number]
        if wrong:
            raise RuntimeError(
                f"self-test failed: of {n} numbered frames coded {direction}, {len(wrong)} came back in another "
                f"place (the first: frame {wrong[0]} shows {came_back[wrong[0]]}).  This ffmpeg drops, repeats or "
                "reorders frames with these settings; nothing was written"
            )
    return lengths


def roundtrip(folder, out_folder, direction="forward", fps=24.0, codec=None, ffmpeg="ffmpeg", run=_run):
    """Encode the frames of `folder` in `direction`, decode them, and write
    them to `out_folder` under their own names (as .png), in filmed order.
    Returns the number of frames."""
    names = frame_names(folder)
    order = coded_order(len(names), direction)
    suffix = os.path.splitext(names[0])[1]
    codec = encoder_arguments() if codec is None else list(codec)
    os.makedirs(out_folder, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source, decoded = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(source)
        os.makedirs(decoded)
        for position, index in enumerate(order):
            original = os.path.abspath(os.path.join(folder, names[index]))
            os.symlink(original, os.path.join(source, f"{position:06d}{suffix}"))
        video = os.path.join(tmp, "coded.mp4")
        run(
            [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "0",
             "-i", os.path.join(source, f"%06d{suffix}"), "-vf", f"{EVEN_SIZE},{COLOUR}",
             *codec, "-an", video]
        )  # fmt: skip
        run(
            [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", video, "-vf", COLOUR, "-start_number", "0",
             os.path.join(decoded, "%06d.png")]
        )  # fmt: skip
        produced = sorted(os.listdir(decoded))
        if len(produced) != len(names):
            raise RuntimeError(f"{folder}: {len(names)} frames went in and {len(produced)} came out")
        for position, index in enumerate(order):
            target = os.path.join(out_folder, os.path.splitext(names[index])[0] + ".png")
            shutil.move(os.path.join(decoded, produced[position]), target)
    return len(names)


def ffmpeg_version(ffmpeg="ffmpeg"):
    try:
        return _run([ffmpeg, "-version"]).stdout.split("\n")[0]
    except FileNotFoundError:
        raise SystemExit(f"{ffmpeg!r} was not found; this script needs the ffmpeg program") from None


def copy_videos(pairs, direction, fps, codec, ffmpeg="ffmpeg", log=print):
    """pairs: [(name, folder of frames, folder to write)]."""
    total = 0
    for number, (name, folder, out_folder) in enumerate(pairs):
        if os.path.isdir(out_folder) and os.listdir(out_folder):
            raise SystemExit(f"{out_folder} already holds files; give an --out that does not exist yet")
        total += roundtrip(folder, out_folder, direction, fps, codec, ffmpeg)
        log(f"{number + 1}/{len(pairs)} {name}")
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--davis", help="DAVIS root (JPEGImages/480p/<video>/, ImageSets/)")
    source.add_argument("--frames", help="a folder of video folders, each holding the frames of one video")
    parser.add_argument("--out", required=True, help="folder to write; must not hold a copy already")
    parser.add_argument("--direction", default="forward", choices=("forward", "backward"))
    parser.add_argument("--fps", type=float, default=24.0, help="frame rate the encoder is told")
    parser.add_argument("--crf", type=float, default=23, help="x264 quality (higher: more compression)")
    parser.add_argument("--qp", type=int, help="a fixed quantiser for every frame, in place of --crf")
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--gop", type=int, help="frames between frames stored whole (x264 default 250)")
    parser.add_argument("--bframes", type=int, help="most two-sided frames in a row (x264 default 3)")
    parser.add_argument("--encoder-args", default="", help="further ffmpeg encoder arguments, space-separated")
    parser.add_argument("--resolution", default="480p", help="--davis: the folder under JPEGImages")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args(argv)

    version = ffmpeg_version(args.ffmpeg)
    codec = encoder_arguments(args.crf, args.preset, args.gop, args.bframes, args.qp, args.encoder_args.split())
    if args.davis:
        root = os.path.join(args.davis, "JPEGImages", args.resolution)
        out_root = os.path.join(args.out, "JPEGImages", args.resolution)
    else:
        root, out_root = args.frames, args.out
    videos = sorted(name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name)))
    if not videos:
        raise SystemExit(f"no video folders under {root}")
    pairs = [(name, os.path.join(root, name), os.path.join(out_root, name)) for name in videos]
    lengths = [len(frame_names(folder)) for _, folder, _ in pairs]
    tested = self_test([min(lengths), max(lengths)], args.direction, args.fps, codec, args.ffmpeg)
    print(f"self-test passed: numbered frames keep their places at {tested} frames")
    frames = copy_videos(pairs, args.direction, args.fps, codec, args.ffmpeg)
    if args.davis:
        shutil.copytree(os.path.join(args.davis, "ImageSets"), os.path.join(args.out, "ImageSets"), dirs_exist_ok=True)
    elif os.path.isfile(os.path.join(args.frames, "index.json")):
        shutil.copy(os.path.join(args.frames, "index.json"), os.path.join(args.out, "index.json"))
    record = {
        "source": os.path.abspath(args.davis or args.frames),
        "direction": args.direction,
        "fps": args.fps,
        "encoder_arguments": codec,
        "filters": {"encode": f"{EVEN_SIZE},{COLOUR}", "decode": COLOUR},
        "self_test_frames": tested,
        "ffmpeg": version,
        "videos": len(videos),
        "frames": frames,
    }
    with open(os.path.join(args.out, "copy.json"), "w") as f:
        json.dump(record, f, indent=2)
    print(f"wrote {frames} frames of {len(videos)} videos to {args.out}")
    return record


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
