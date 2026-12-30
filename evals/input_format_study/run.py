# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""G0: how a frozen encoder depends on the time format of its input.

Design and reading guide: V3_STRING/G0_DESIGN.md.  Nothing is trained except
linear probes.  Four subcommands, one per part of the design:

  weights    A   the tubelet embedding as average filter + difference filter
  synthetic  B   decodability of motion on rendered clips, real against
                 duplicated tubelets
  timescale  C1  what real-video features say about the sampling stride
  tracking   C2  DAVIS tracking under nine ways of feeding the same frames
  velocity   G1  one linear readout of velocity for several sampling
                 intervals (speed constancy): the test of a model that is
                 given the time of every frame
  pointtrack R3  the same readout on real video, against point tracks that
                 people annotated (TAP-Vid-DAVIS)
  clockcurve     the response to the time told, by how far a rendered pair
                 moves: is a small move followed less by the clock

Each takes the encoder like the tracking probe does (--released FILE,
--run FOLDER or --levjepa FOLDER) and writes one JSON file into --out.

    python -m evals.input_format_study.run weights   --released FILE --out DIR
    python -m evals.input_format_study.run synthetic --released FILE --out DIR --davis DAVIS
    python -m evals.input_format_study.run timescale --released FILE --out DIR --videos LIST.csv
    python -m evals.input_format_study.run tracking  --released FILE --out DIR --davis DAVIS
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch

from app.vjepa_3.pretrained import RELEASED_2_1
from evals.input_format_study import (
    acrossrates,
    ahead,
    arrow,
    clockcurve,
    clocksign,
    follow,
    formats,
    future,
    hidden,
    kinematics,
    loop,
    match,
    pictures,
    pointtrack,
    reach,
    probes,
    realvideo,
    stimuli,
    tapvid,
    timescale,
)
from evals.video_tracking_frozen import eval as tracking
from evals.video_tracking_frozen import external
from evals.video_tracking_frozen.davis import read_sequences
from src.utils.logging import get_logger

logger = get_logger("input_format_study")


# --------------------------------------------------------------------------- #
# shared
# --------------------------------------------------------------------------- #


def load_encoder(args, resolution, frames_per_clip=16):
    """(encoder, {"patch_size", "tubelet_size"}, name used in file names)."""
    sources = [args.run, args.released, args.levjepa]
    if sum(source is not None for source in sources) != 1:
        raise SystemExit("give exactly one of --run, --released and --levjepa")
    levjepa_weights = getattr(args, "levjepa_weights", None)
    if levjepa_weights is not None and args.levjepa is None:
        raise SystemExit("--levjepa-weights needs --levjepa: the folder of the released model they were trained from")
    released = None
    if args.released is not None:
        name = os.path.basename(args.released).replace(".pt", "")
        if name not in RELEASED_2_1:
            raise SystemExit(f"{name!r} is not a released V-JEPA 2.1 file name; known: {sorted(RELEASED_2_1)}")
        model_name, checkpoint_key = RELEASED_2_1[name]
        released = {"path": args.released, "model_name": model_name, "checkpoint_key": checkpoint_key}
    args_eval = {
        "folder": args.run,
        "released": released,
        "levjepa": args.levjepa,
        "levjepa_weights": levjepa_weights,
        "checkpoint": args.checkpoint,
        "random_init": args.random_init,
    }
    cfg = {"feature_mode": "clip", "frames_per_clip": frames_per_clip, "short_side": resolution}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder, checkpoint_name, _ = tracking.load_probe_encoder(args_eval, cfg, device)
    stem = os.path.basename(checkpoint_name).replace(".pth.tar", "").replace(".pt", "")
    if args.run is not None:
        stem = f"{os.path.basename(os.path.normpath(args.run))}_{stem}"
    geometry = {"patch_size": cfg["patch_size"], "tubelet_size": cfg["tubelet_size"]}
    return encoder, geometry, stem, device


def without_nan(value):
    """The same nested structure with every NaN replaced by None: NaN is not
    JSON, and it never equals itself, which makes two reports hard to compare."""
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nan(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def write_report(args, part, stem, report):
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"g0_{part}_{stem}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    logger.info(f"wrote {path}")
    return path


def video_embedding_weight(encoder):
    """The tubelet Conv3d weight, or None for an encoder without one."""
    proj = getattr(getattr(encoder, "patch_embed", None), "proj", None)
    weight = getattr(proj, "weight", None)
    if weight is None or weight.ndim != 5 or weight.shape[2] != 2:
        return None
    return weight.detach()


# --------------------------------------------------------------------------- #
# A
# --------------------------------------------------------------------------- #


def run_weights(args):
    encoder, _, stem, _ = load_encoder(args, 256)
    weight = video_embedding_weight(encoder)
    if weight is None:
        raise SystemExit("this encoder has no tubelet-2 patch embedding to split")
    image = getattr(getattr(encoder, "patch_embed_img", None), "proj", None)
    report = timescale.embedding_report(
        weight.cpu(), None if image is None else image.weight.detach().cpu()
    )
    logger.info(
        f"difference filter / average filter, Frobenius norm: "
        f"{report['difference_over_average_norm']:.3f}  "
        f"(per channel p10/p50/p90: "
        + "/".join(f"{q:.3f}" for q in report["per_channel_p10_p50_p90"])
        + ")"
    )
    logger.info(
        f"cosine between the filters of the two frames: "
        f"{report['cosine_between_the_two_frame_filters']:.3f}"
    )
    if "image_tokenizer_vs_static_video" in report:
        row = report["image_tokenizer_vs_static_video"]
        logger.info(
            f"image tokenizer against 2*Ws: cosine {row['cosine_mean']:.3f} "
            f"(p10/p50/p90 " + "/".join(f"{q:.3f}" for q in row["cosine_p10_p50_p90"]) + f"), "
            f"norm ratio {row['norm_ratio_image_over_video']:.3f}"
        )
    write_report(args, "weights", stem, report)
    return report


# --------------------------------------------------------------------------- #
# B
# --------------------------------------------------------------------------- #


def run_synthetic(args):
    encoder, geometry, stem, device = load_encoder(args, args.size)
    features = kinematics.make_feature_fn(encoder, tracking.DTYPES[args.dtype])
    if features.takes_frame_times and args.interval is None:
        raise SystemExit(
            "this encoder takes frame times: give --interval (seconds between sampled frames), "
            "or use the `velocity` subcommand, which covers several intervals"
        )
    object_size = args.object_size or round(0.375 * args.size)  # 96 px on a 256 px canvas
    sources = stimuli.load_davis_sources(args.davis, split=args.split, object_long_side=object_size)
    scenes = stimuli.make_scenes(sources, args.scenes, args.size, seed=args.seed)
    logger.info(
        f"{len(sources)} DAVIS {args.split} sequences -> "
        f"{sum(s['split'] == 'train' for s in scenes)} train and "
        f"{sum(s['split'] == 'test' for s in scenes)} test scenes"
    )
    fmts = ["R", "X"] + (["U"] if geometry["tubelet_size"] > 1 else [])
    report = {
        "settings": {
            "size": args.size,
            "object_size": object_size,
            "frames": args.frames,
            "scenes": args.scenes,
            "tokens_per_clip": args.tokens,
            "displacements": list(stimuli.DISPLACEMENTS),
            "directions": stimuli.N_DIRECTIONS,
            "seed": args.seed,
            "interval_s": args.interval,
            **geometry,
        },
        "families": {},
        "tokens": {},
    }
    for family in args.families.split(","):
        start, data = time.time(), {}
        for fmt in fmts:
            data[fmt] = kinematics.collect(
                features,
                sources,
                scenes,
                family,
                fmt,
                size=args.size,
                n_frames=args.frames,
                patch_size=geometry["patch_size"],
                tubelet_size=geometry["tubelet_size"],
                n_tokens=args.tokens,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed,
                # the reversed clips are only ever scored, with the R probe
                splits=("test",) if fmt == "X" else ("train", "test"),
                frame_interval_s=args.interval,
            )
            logger.info(f"{family} {fmt}: {len(data[fmt]['scene'])} tokens ({time.time() - start:.0f} s)")
        report["tokens"][family] = {fmt: int(len(rows["scene"])) for fmt, rows in data.items()}
        report["families"][family] = without_nan(kinematics.analyse(data, seed=args.seed))
        for line in kinematics.format_table(report["families"][family], family).split("\n"):
            logger.info(line)
    write_report(args, "synthetic", stem, report)
    return report


# --------------------------------------------------------------------------- #
# G1: speed constancy
# --------------------------------------------------------------------------- #


def run_velocity(args):
    """The primary measurement of experiment G1.  The same physical
    velocities are rendered at several sampling intervals; one linear readout
    is asked for the velocity at all of them (kinematics.analyse_velocity).
    An encoder that is not told the interval cannot beat the bound "from
    displacement alone"; one that is told can."""
    encoder, geometry, stem, device = load_encoder(args, args.size)
    features = kinematics.make_feature_fn(encoder, tracking.DTYPES[args.dtype])
    object_size = args.object_size or round(0.375 * args.size)
    sources = stimuli.load_davis_sources(args.davis, split=args.split, object_long_side=object_size)
    scenes = stimuli.make_scenes(sources, args.scenes, args.size, seed=args.seed, n_static=args.static)
    conditions = kinematics.velocity_conditions(
        kinematics.VELOCITIES, kinematics.INTERVALS, stimuli.N_DIRECTIONS, args.static
    )
    logger.info(
        f"encoder takes frame times: {features.takes_frame_times}; "
        f"{len(scenes)} scenes x {len(conditions)} clips"
    )
    report = {
        "settings": {
            "size": args.size,
            "object_size": object_size,
            "frames": args.frames,
            "scenes": args.scenes,
            "tokens_per_clip": args.tokens,
            "velocities_px_per_s": list(kinematics.VELOCITIES),
            "intervals_s": list(kinematics.INTERVALS),
            "directions": stimuli.N_DIRECTIONS,
            "takes_frame_times": features.takes_frame_times,
            "seed": args.seed,
            **geometry,
        },
        "families": {},
    }
    for family in args.families.split(","):
        start = time.time()
        rows = kinematics.collect(
            features,
            sources,
            scenes,
            family,
            "R",
            size=args.size,
            n_frames=args.frames,
            patch_size=geometry["patch_size"],
            tubelet_size=geometry["tubelet_size"],
            n_tokens=args.tokens,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
            conditions=conditions,
        )
        logger.info(f"{family}: {len(rows['scene'])} tokens ({time.time() - start:.0f} s)")
        report["families"][family] = without_nan(kinematics.analyse_velocity(rows, seed=args.seed))
        for line in kinematics.format_velocity_table(report["families"][family], family).split("\n"):
            logger.info(line)
    # a clip of another length is another test: it never replaces the 16-frame result
    write_report(args, "velocity", stem if args.frames == 16 else f"{stem}_frames{args.frames}", report)
    return report


def run_clockcurve(args):
    """Is the response to the time told weaker on small moves when the move is
    exact?  (clockcurve.py; protocol section 11, 2026-12-22.)  One still image
    is moved by 1/16 to 64 px, the pair is fed alone, and the encoder is told
    that 1 to 6 frames lie between the two."""
    encoder, geometry, stem, device = load_encoder(args, args.size)
    if geometry["tubelet_size"] != 2:
        raise SystemExit("clockcurve feeds one token of two frames: this encoder has another tubelet")
    features = kinematics.make_feature_fn(encoder, tracking.DTYPES[args.dtype])
    if not features.takes_frame_times:
        raise SystemExit("clockcurve: this encoder takes no frame times, so there is no clock to tell")
    object_size = args.object_size or round(0.375 * args.size)
    sources = stimuli.load_davis_sources(args.davis, split=args.split, object_long_side=object_size)
    scenes = stimuli.make_scenes(sources, args.scenes, args.size, seed=args.seed, n_static=args.static)
    report = {
        "settings": {
            "size": args.size,
            "object_size": object_size,
            "scenes": args.scenes,
            "tokens_per_clip": args.tokens,
            "static": args.static,
            "sizes_px": list(clockcurve.SIZES),
            "sizes_fitted_px": list(clockcurve.FITTED),
            "frames_told": list(clockcurve.TIMES),
            "fps": pointtrack.FPS,
            "directions": stimuli.N_DIRECTIONS,
            "seed": args.seed,
            **geometry,
        },
        "families": {},
    }
    tables = {}
    for family in args.families.split(","):
        start = time.time()
        rows = clockcurve.collect(
            features,
            sources,
            scenes,
            family,
            size=args.size,
            patch_size=geometry["patch_size"],
            n_tokens=args.tokens,
            n_static=args.static,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        logger.info(f"{family}: {len(rows['scene'])} tokens under {len(clockcurve.TIMES)} times ({time.time() - start:.0f} s)")
        found = clockcurve.answers(rows, seed=args.seed)
        part = clockcurve.analyse(found, seed=args.seed)
        for line in clockcurve.format_report(part, family).split("\n"):
            logger.info(line)
        report["families"][family] = without_nan(part)
        tables[f"{family}_scene"] = found["scenes"]
        tables.update({f"{family}_told{pair}": table for pair, table in found["table"].items()})
    path = write_report(args, "clockcurve", stem, report)
    np.savez_compressed(path.replace(".json", "_answers.npz"), **tables)
    return report


# --------------------------------------------------------------------------- #
# R1, R2
# --------------------------------------------------------------------------- #


def frame_files(root, sequence, resolution="480p"):
    """Sorted frame paths of one sequence of a DAVIS-layout folder.  Unlike
    `sequence_files` it needs no annotations and also takes .png frames, which
    is what a re-encoded copy of DAVIS holds (scripts/encode_frame_copies.py)."""
    folder = os.path.join(root, "JPEGImages", resolution, sequence)
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png")))
    if not names:
        raise ValueError(f"{sequence}: no frames under {folder}")
    if len({os.path.splitext(name)[1].lower() for name in names}) != 1:
        raise ValueError(f"{sequence}: .jpg and .png frames are mixed under {folder}")
    return [os.path.join(folder, name) for name in names]


def copy_record(folder):
    """What scripts/encode_frame_copies.py wrote about a folder of frames it
    made (`copy.json`), or None for a folder it did not make."""
    path = os.path.join(folder, "copy.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def frames_source(args, stem, resolution="480p"):
    """Which frames a test read: ({"davis", "frames_copy", "frame_type"} for
    the report, the stem of the files written).  `frames_copy` is the record
    that scripts/encode_frame_copies.py leaves in a copy (looked for in the
    root and beside the video folders), or None.  Frames that are a copy, or
    are not .jpg as DAVIS's own are, need `--tag`, so that their result cannot
    replace, or pass for, the result on the image files."""
    frames = os.path.join(args.davis, "JPEGImages", resolution)
    record = copy_record(args.davis) or copy_record(frames)
    kinds = set()
    for video in sorted(os.listdir(frames)) if os.path.isdir(frames) else []:
        folder = os.path.join(frames, video)
        if os.path.isdir(folder):
            kinds |= {os.path.splitext(f)[1].lower() for f in os.listdir(folder)} & {".jpg", ".png"}
    if args.tag:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
            raise SystemExit(f"--tag {args.tag!r}: letters, digits, '.', '_' and '-' only")
        if re.fullmatch(r"first\d+", args.tag):
            raise SystemExit(f"--tag {args.tag!r} is how a run with --max-videos is named; choose another")
    elif record is not None:
        raise SystemExit(f"{args.davis} is a copy made by encode_frame_copies.py: name it with --tag")
    elif ".png" in kinds:
        raise SystemExit(f"{args.davis} holds .png frames and DAVIS's own are .jpg: name these frames with --tag")
    source = {"davis": os.path.abspath(args.davis), "frames_copy": record, "frame_type": sorted(kinds)}
    return source, f"{stem}_{args.tag}" if args.tag else stem


def _student_and_teacher(args):
    """What the tests against a frozen teacher share: (student fn, teacher fn,
    load fn, timed, geometry, stem, fit videos, test videos)."""
    encoder, geometry, stem, device = load_encoder(args, args.size)
    if geometry["tubelet_size"] != realvideo.TUBELET:
        raise SystemExit(f"this test needs tubelets of {realvideo.TUBELET} frames")
    teacher_args = argparse.Namespace(
        run=None, released=args.teacher, levjepa=None, checkpoint=None, random_init=False
    )
    teacher, teacher_geometry, _, _ = load_encoder(teacher_args, args.size)
    if getattr(teacher, "takes_frame_times", False) or teacher_geometry != geometry:
        raise SystemExit("--teacher must be the released encoder the run started from")
    timed = bool(getattr(encoder, "takes_frame_times", False))
    dtype = tracking.DTYPES[args.dtype]

    @torch.no_grad()
    def student(clip, times):
        return tracking.encode(encoder, clip, times, dtype)

    @torch.no_grad()
    def teach(pairs):
        chunks = [pairs[i : i + args.batch_size] for i in range(0, len(pairs), args.batch_size)]
        return torch.cat([tracking.encode(teacher, chunk, None, dtype) for chunk in chunks])

    def load(sequence):
        return realvideo.load_square(frame_files(args.davis, sequence), args.size).to(device)

    fit = read_sequences(args.davis, args.fit_split)[: args.max_videos]
    test = read_sequences(args.davis, args.test_split)[: args.max_videos]
    logger.info(f"encoder takes frame times: {timed}; {len(fit)} fit videos, {len(test)} test videos")
    if args.max_videos:
        stem += f"_first{args.max_videos}"  # a quick check never overwrites a full run
    return student, teach, load, timed, geometry, stem, device, fit, test


def run_realvideo(args):
    """Tests R1 and R2 of V3_STRING/EVAL_PROTOCOL.md (realvideo.py): on DAVIS
    videos, which pair of real frames does the encoder's feature describe,
    under the true clock and under a wrong one."""
    frames_source(args, "")  # a copy without a tag is refused before a model is loaded
    try:
        layout = realvideo.check_layout(realvideo.Layout(args.tokens_per_clip, args.stride, args.alone))
    except ValueError as error:
        raise SystemExit(str(error))
    student, teach, load, timed, geometry, stem, device, fit, test = _student_and_teacher(args)
    source, stem = frames_source(args, stem)
    if layout.name:
        stem += f"_{layout.name}"  # another layout never replaces the result of the default one
        logger.info(f"layout: {layout.name}")
    start = time.time()
    data = realvideo.collect(
        student, teach, fit, test, load, timed, device=device, log=logger.info, layout=layout
    )
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "max_videos": args.max_videos,
            **source,
            "clip_step_frames": realvideo.CLIP_STEP,
            "ridge_grid": list(realvideo.RIDGE_GRID),
            "valid_share": realvideo.VALID_SHARE,
            "bootstrap_draws": 1000,
            "size": args.size,
            "fps": realvideo.FPS,
            "pair_frames": list(realvideo.PAIR_FRAMES),
            "candidate_frames": list(realvideo.CANDIDATE_FRAMES),
            "token_stride_frames": layout.stride,
            "tokens_per_clip": layout.n_tokens,
            "tokens_fed_alone": layout.alone,
            "dials": list(realvideo.DIALS),
            "fit_split": args.fit_split,
            "test_split": args.test_split,
            "teacher": os.path.basename(args.teacher),
            "takes_frame_times": timed,
            **geometry,
        },
        "map": data["map"],
        "videos_used": data["used"],
        "videos_skipped": data["skipped"],
        "seconds": time.time() - start,
        **realvideo.analyse(data, seed=args.seed),
    }
    for line in realvideo.format_table(report).split("\n"):
        logger.info(line)
    path = write_report(args, "realvideo", stem, without_nan(report))
    np.savez_compressed(path.replace(".json", "_tokens.npz"), **realvideo.raw_arrays(data))
    return report


def run_reanalyse(args):
    """R1 and R2 again from the per-token file of a `realvideo` run, with no
    encoder and no GPU, on parts of what the run scored
    (EVAL_PROTOCOL.md section 11, 2026-12-13):

    --videos-file: the test videos named in a list, and the rest.  Asks
        whether the results hold on the DAVIS-2016 sequences alone, whose
        frame rate is documented.
    by place in the clip (always, when the place of a row is known): the
        first token, the middle ones, the last.  Asks whether the model
        converts, or copies the frame 0.25 s later from the next token: the
        last token has no next token.  The last token is scored in fewer
        clips than the others, so the first and the middle tokens are also
        scored inside the clips that have one.  A file written before the
        place was saved needs --davis, to count the frames of each video."""
    with np.load(args.tokens, allow_pickle=False) as saved:
        data = realvideo.from_arrays({key: saved[key] for key in saved.files})
    layout = data["layout"]
    have = [str(name) for name in data["videos"]]
    rebuilt = (data["position"] is None or data["clip"] is None) and bool(args.davis)
    if rebuilt:
        lengths = {name: len(frame_files(args.davis, name)) for name in have}
        data["position"], data["clip"] = realvideo.token_layout(data["video"], have, lengths, layout)
    report = {
        "settings": {
            "tokens_file": os.path.basename(args.tokens),
            "videos_file": os.path.basename(args.videos_file) if args.videos_file else None,
            "places_from": None if data["position"] is None else ("frame counts" if rebuilt else "the file"),
            "layout": layout._asdict(),
            "bootstrap_draws": 1000,
        },
        "parts": {},
    }
    parts = [("all", {})]
    if args.videos_file:
        with open(args.videos_file) as f:
            listed = realvideo.video_names(f.read().splitlines())
        report["listed"] = [name for name in have if name in listed]
        report["not_listed"] = [name for name in have if name not in listed]
        parts += [("listed", {"only": report["listed"]}), ("not listed", {"only": report["not_listed"]})]
    if data["position"] is not None:
        by_place = realvideo.places(layout.n_tokens)
        parts += [(name, {"rows": choose(data["position"])}) for name, choose in by_place]
        if data["clip"] is not None and by_place:
            full = realvideo.in_clips_with_a_last_token(data["position"], data["clip"], layout.n_tokens)
            parts += [
                (f"{name}, clips with a last token", {"rows": choose(data["position"]) & full})
                for name, choose in by_place[:2]
            ]
        elif by_place:
            logger.info("the file does not number its clips: pass --davis to score the places inside the same clips")
    else:
        logger.info("the file does not say where a token sits in its clip: pass --davis to score by place")
    for name, chosen in parts:
        empty = ("only" in chosen and not chosen["only"]) or ("rows" in chosen and not chosen["rows"].any())
        if empty:
            logger.info(f"--- {name}: nothing to score")
            continue
        part = realvideo.analyse(data, seed=args.seed, **chosen)
        if not part["moving_tokens"]:
            logger.info(f"--- {name}: no moving token")
            continue
        report["parts"][name] = part
        logger.info(f"--- {name}: {len(part['tokens_per_video'])} videos")
        for line in realvideo.format_table(part).split("\n"):
            logger.info(line)
    logger.info("part | moving tokens | R1 | R2")
    for name, part in report["parts"].items():
        r1, r2 = part["r1"], part["r2"]
        logger.info(
            f"{name} | {part['moving_tokens']} | {r1['value']:.2f} [{r1['low']:.2f}, {r1['high']:.2f}] | "
            + (f"{r2['value']:.2f} [{r2['low']:.2f}, {r2['high']:.2f}]" if r2 else "-")
        )
    stem = os.path.basename(args.tokens).replace("_tokens.npz", "").replace("g0_realvideo_", "")
    write_report(args, "reanalyse", f"{stem}_{args.tag}", without_nan(report))
    return report


def run_clocksign(args):
    """Tests V0, S1 and S2 of V3_STRING/EVAL_PROTOCOL.md (clocksign.py): on
    DAVIS videos shown forward and backward, does the feature say which way
    things move, and does it use the sign of the clock."""
    frames_source(args, "")  # a copy without a tag is refused before a model is loaded
    student, teach, load, timed, geometry, stem, device, fit, test = _student_and_teacher(args)
    source, stem = frames_source(args, stem)
    start = time.time()
    data = clocksign.collect(student, teach, fit, test, load, timed, device=device, log=logger.info)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "max_videos": args.max_videos,
            **source,
            "clip_step_frames": realvideo.CLIP_STEP,
            "ridge_grid": list(realvideo.RIDGE_GRID),
            "valid_share": realvideo.VALID_SHARE,
            "direction_gate": clocksign.DIRECTION_GATE,
            "bootstrap_draws": 1000,
            "size": args.size,
            "fps": realvideo.FPS,
            "pair_frames": list(realvideo.PAIR_FRAMES),
            "signed_candidate_frames": list(clocksign.SIGNED_FRAMES),
            "token_stride_frames": realvideo.TOKEN_STRIDE,
            "fit_split": args.fit_split,
            "test_split": args.test_split,
            "teacher": os.path.basename(args.teacher),
            "takes_frame_times": timed,
            **geometry,
        },
        "map": data["map"],
        "videos_used": data["used"],
        "videos_skipped": data["skipped"],
        "seconds": time.time() - start,
        **clocksign.analyse(data, seed=args.seed),
    }
    for line in clocksign.format_table(report).split("\n"):
        logger.info(line)
    path = write_report(args, "clocksign", stem, without_nan(report))
    np.savez_compressed(path.replace(".json", "_tokens.npz"), **clocksign.raw_arrays(data))
    return report


def _point_labels(args, readouts=True):
    """What R3 reads before any encoder: the point-track file, checked; which
    of a point's two numbers is x, decided on the pixels; the labels of every
    video, counted.  Returns (data, {video: fold}, order, the order check,
    [(video, labels)], {video: counts}).  `args.anchor`, where the command
    has it, says which frame the pairs of a label share (`pointtrack.ANCHORS`).
    A command that fits no readout on the labels says `readouts=False`: few of
    them are then no reason to refuse."""
    anchor, rate = getattr(args, "anchor", "first"), pointtrack.FPS
    if args.tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        raise SystemExit(f"--tag {args.tag!r}: letters, digits, '.', '_' and '-' only")
    if args.every < 1:
        raise SystemExit("--every: a number of frames, 1 or more")
    data = tapvid.load(args.tapvid)
    missing = [name for name, record in data.items() if not {"points", "occluded", "video"} <= set(record)]
    if missing:
        raise SystemExit(f"no points, occluded and video for {missing[:3]}: not a TAP-Vid file of whole videos")
    for name, record in data.items():
        points, occluded, video = record["points"], record["occluded"], record["video"]
        fits = (
            points.ndim == 3
            and points.shape[2] == 2
            and video.ndim == 4
            and video.shape[3] == 3
            and occluded.shape == points.shape[:2]
            and points.shape[1] == len(video)
        )
        if not fits:
            raise SystemExit(
                f"{name}: points {points.shape}, occluded {occluded.shape} and video {video.shape} do not "
                f"describe the same frames"
            )
    other = [name for name, record in data.items() if abs(float(record.get("fps", rate)) / rate - 1) > 0.02]
    if other:
        raise SystemExit(
            f"{len(other)} videos are not at {rate:g} frames a second ({other[0]}: {float(data[other[0]]['fps']):g}), "
            "which the test goes by: the encoder would be told wrong times.  `pointtrack` takes --fps"
        )
    fold = pointtrack.fold_of(data)  # over every video of the file, whatever is run
    try:
        order, order_check = pointtrack.point_order(data)
    except ValueError as error:
        if not args.point_order:
            raise SystemExit(f"{error}; if the order is known from elsewhere, give it with --point-order")
        order, order_check = args.point_order, {"refused": str(error)}
        logger.info(f"{error}; taken as {order} because --point-order says so")
    else:
        if args.point_order and args.point_order != order:
            raise SystemExit(f"--point-order {args.point_order}, but the pixels say {order}: {order_check}")
        logger.info(
            f"a point is stored as {'(x, y)' if order == 'xy' else '(y, x)'}: following it beats staying in "
            f"{order_check[order]:.2f} of {order_check['labels'][order]} moving labels "
            f"({order_check['yx' if order == 'xy' else 'xy']:.2f} read the other way)"
        )
    names = sorted(data)[: args.max_videos]
    videos, counts = [], {}
    kept = "moving at least 2 px" + (f", at every {args.every}th frame" if args.every > 1 else "")
    if anchor == "last":
        logger.info("the pairs of a label END at its frame s: (s - pair, s); the label is the move from s - 6 to s")
    logger.info(f"video | frames | labels in the square | {kept} | clips")
    for name in names:
        record = data[name]
        height, width = record["video"].shape[1:3]
        labels = pointtrack.labels_of(
            record["points"], record["occluded"], width, height, args.size, args.patch_size, order, anchor
        )
        if args.every > 1:
            # a label spans 6 frames, so labels at every frame overlap; this keeps those that start at a
            # multiple of `every` and is what bounds the encoder's work on a large set of videos
            labels["moving"] = labels["moving"] & (labels["frame"] % args.every == 0)
        if getattr(args, "from_frame", None):
            labels["moving"] = labels["moving"] & (labels["frame"] >= args.from_frame)
        videos.append((name, labels))
        counts[name] = {
            "frames": int(len(record["video"])),
            "labels": int(len(labels["moving"])),
            "moving": int(labels["moving"].sum()),
            "clips": len(pointtrack.clip_starts(len(record["video"]))),
            "fold": fold[name],
        }
        c = counts[name]
        logger.info(f"{name} | {c['frames']} | {c['labels']} | {c['moving']} | {c['clips']}")
    moving = sum(c["moving"] for c in counts.values())
    logger.info(f"moving labels in all: {moving}, in {sum(c['moving'] > 0 for c in counts.values())} videos")
    if readouts and moving < pointtrack.MIN_LABELS and not args.max_videos:
        raise SystemExit(f"{moving} moving labels: fewer than {pointtrack.MIN_LABELS}, no encoder is run")
    return data, fold, order, order_check, videos, counts


def _spread(values):
    """(lowest, highest, mean) of the numbers that are numbers; NaN if none is."""
    found = [value for value in values if value is not None and np.isfinite(value)]
    if not found:
        return float("nan"), float("nan"), float("nan")
    return float(min(found)), float(max(found)), float(np.mean(found))


def _pair_student(encoder, geometry, args):
    """What the point-track commands feed: student(clip [b, 3, T, H, W], times)
    -> one token per patch of every PAIR of frames.  An encoder with tubelets
    of two frames gives that as it is.  An encoder with one token per frame
    (LeVJEPA) gives two tokens a patch, and the later frame's is read
    (`pointtrack.later_frame_tokens`).

    Returns (student, raw): raw(clip) is the encoder's own output for an
    encoder with one token per frame, and None otherwise."""
    tubelet = geometry["tubelet_size"]
    if geometry["patch_size"] != args.patch_size or tubelet not in (1, realvideo.TUBELET):
        raise SystemExit(
            f"this test needs patches of {args.patch_size} px and tokens of {realvideo.TUBELET} frames or of 1: "
            f"got patches of {geometry['patch_size']} px and tokens of {tubelet} frames"
        )
    dtype = tracking.DTYPES[args.dtype]
    tokens = (args.size // args.patch_size) ** 2

    @torch.no_grad()
    def raw(clip, times=None):
        return tracking.encode(encoder, clip, times, dtype)

    if tubelet == realvideo.TUBELET:
        return raw, None

    def student(clip, times):
        return pointtrack.later_frame_tokens(raw(clip, times), clip.shape[2], tokens)

    return student, raw


def _through_map(encoder, weights, which, seed, device):
    """(`encoder` with every token passed through a linear map, the spectrum
    of that map).  "saved": the map stage D trained with the encoder, the one
    its terms acted on.  "random": a map of the same shape that no loss
    trained, drawn by `seed`."""
    linear = external.saved_map(weights)
    if which == "random":
        linear = external.random_map(linear, seed)
    elif which != "saved":
        raise ValueError(f"the map is 'saved' or 'random', got {which!r}")
    found = external.spectrum(linear)
    values = found["singular_values"]
    logger.info(
        f"tokens are read through the {which} map, {linear.in_features} -> {linear.out_features}: singular values "
        f"{values[0]:.3f} (largest), {values[len(values) // 2]:.3f} (middle), {values[-1]:.3f} (smallest); "
        f"effective rank {found['effective_rank']:.1f} of {len(values)}; "
        f"{found['under_a_hundredth_of_the_largest']} under a hundredth of the largest"
    )
    return external.ThroughMap(encoder, linear.to(device)).eval(), found


def _per_frame_tokens(raw, frames, args):
    """What is on record for an encoder with one token per frame: which token
    is read, and whether the first frame's tokens see the second (measured on
    two frames of `frames`, 6 apart, the second then mirrored)."""
    later = min(pointtrack.CANONICAL_FRAMES, len(frames) - 1)
    tokens = (args.size // args.patch_size) ** 2
    # an encoder with a clock (one stage D trained) is told the time the two frames are apart; others ignore it
    times = torch.tensor([0.0, later / pointtrack.FPS])
    earlier_moves, later_moves = pointtrack.change_with_the_later_frame(
        lambda clip: raw(clip, times), frames[0], frames[later], frames[later].flip(-1), tokens
    )
    logger.info(
        f"one token per frame: the later frame's token of each pair is read; when the later frame is replaced "
        f"the first frame's tokens move by {earlier_moves:.4f} of their size and the later frame's by "
        f"{later_moves:.4f}"
    )
    where = "that frame" if getattr(args, "anchor", "first") == "last" else "the first"
    return {
        "token_read": f"of the later frame of each pair, at the patch that holds the point in {where}",
        "first_frame_tokens_move_when_the_later_frame_is_replaced": earlier_moves,
        "later_frame_tokens_move_when_the_later_frame_is_replaced": later_moves,
    }


def run_pointtrack(args):
    """`_run_pointtrack` with the frame rate, the pairs and the span of the label that were asked for."""
    if args.fps and not args.label_frames:
        raise SystemExit("--fps needs --label-frames, and --pairs: 6 frames are 0.25 s at 24 a second alone")
    try:
        with pointtrack.timing(args.fps, args.pairs, args.label_frames):
            return _run_pointtrack(args)
    except ValueError as error:
        if "label's span" in str(error):
            raise SystemExit(f"--fps, --pairs, --label-frames: {error}")
        raise


def _run_pointtrack(args):
    """Test R3 of V3_STRING/EVAL_PROTOCOL.md (pointtrack.py): against point
    tracks that people annotated, does a readout of how far a point moves in
    0.25 s, fitted at one frame interval, keep its answer at the others?

    The labels are read, checked and counted before an encoder is loaded:
    which of a point's two numbers is x is decided on the pixels, and a file
    that leaves fewer than `pointtrack.MIN_LABELS` moving labels is refused."""
    if args.partitions < 0:
        raise SystemExit("--partitions: a number of other partitions, 0 or more")
    if args.layouts and len(set(args.layouts)) != len(args.layouts):
        raise SystemExit("--layouts: each layout once")
    past = (args.past_tokens, args.past_stride)
    try:  # with pairs of their own, an even clip may reach further than training did: asked only where one is shown
        shown = args.pairs is None or pointtrack.PAST in (args.layouts or ())
        past_reach = pointtrack.past_reach(*past) if shown else None
    except ValueError as error:
        raise SystemExit(f"--past-tokens {args.past_tokens} --past-stride {args.past_stride}: {error}")
    through = getattr(args, "through_map", None)
    if through is not None and getattr(args, "levjepa_weights", None) is None:
        raise SystemExit("--through-map needs --levjepa-weights: the file that holds the map")
    data, fold, order, order_check, videos, counts = _point_labels(args)
    encoder, geometry, stem, device = load_encoder(args, args.size)
    map_spectrum = None
    if through is not None:
        encoder, map_spectrum = _through_map(encoder, args.levjepa_weights, through, args.seed, device)
        stem += "_map" if through == "saved" else "_randommap"  # never the name of the encoder's own tokens
    if args.pairs or args.fps or args.label_frames:  # another test: never the name of the common one
        stem += f"_{pointtrack.FPS:g}fps_pairs{'-'.join(map(str, pointtrack.PAIR_FRAMES))}"
        stem += f"_label{pointtrack.CANONICAL_FRAMES}"
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    logger.info(f"encoder takes frame times: {timed}")
    if args.false_clock and not timed:
        raise SystemExit("--false-clock: this encoder takes no frame times, so there is no clock to falsify")
    layouts = tuple(args.layouts) if args.layouts else pointtrack.LAYOUTS
    if args.anchor == "last":
        if "clip" in (args.layouts or ()):
            raise SystemExit('--anchor last: the layout "clip" is not built for pairs that end at the label')
        layouts = tuple(args.layouts) if args.layouts else ("alone",)
    if args.false_clock:
        if args.layouts and layouts != ("alone",):
            raise SystemExit("--false-clock feeds lone tokens only: leave --layouts out")
        layouts = ("alone",)
    told = pointtrack.told_cells() if args.false_clock else None

    def load(name):
        return pointtrack.square_frames(data[name]["video"], args.size).to(device)

    per_frame = _per_frame_tokens(raw, load(videos[0][0]), args) if raw is not None else None
    start = time.time()
    collected = pointtrack.collect(
        student,
        videos,
        load,
        timed,
        (args.size // args.patch_size) ** 2,
        args.batch_size,
        log=logger.info,
        layouts=layouts,
        told=told,
        past=past,
        anchor=args.anchor,
    )
    sign = -1 if args.anchor == "last" else 1
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "labels_at_every_nth_frame": args.every,
            "labels_from_frame": args.from_frame,
            "size": args.size,
            "fps": pointtrack.FPS,
            "pair_frames": list(pointtrack.PAIR_FRAMES),
            "label_frames": pointtrack.CANONICAL_FRAMES,
            "pairs_share_their": f"{args.anchor} frame",
            "frames_point_must_be_seen_in": [sign * offset for offset in pointtrack.SHOWN],
            "min_move_px": pointtrack.MIN_MOVE,
            "fast_move_px": pointtrack.FAST_MOVE,
            "min_sensitivity": pointtrack.MIN_SENSITIVITY,
            "tokens_per_clip": pointtrack.N_TOKENS,
            "token_stride_frames": pointtrack.TOKEN_STRIDE,
            "folds": pointtrack.N_FOLDS,
            "ridge_grid": list(probes.RIDGE_GRID),
            "bootstrap_draws": 1000,
            "point_order": order,
            "point_order_check": order_check,
            "takes_frame_times": timed,
            "per_frame_tokens": per_frame,
            "through_map": through,
            "map_spectrum": map_spectrum,
            "layouts": list(layouts),
            "past_tokens": args.past_tokens,
            "past_stride_pairs": args.past_stride,
            "past_frames_before_the_token": past_reach,
            "partitions": args.partitions,
            "false_clock_frames_told": {str(pair): list(several) for pair, several in told.items()} if told else None,
            **geometry,
        },
        "videos": counts,
    }
    arrays = {}
    for layout in (*layouts, pointtrack.MOTION):
        rows = collected["alone" if layout == pointtrack.MOTION else layout]
        if rows is None:
            report[layout] = None
            continue
        if layout == pointtrack.MOTION:
            rows = pointtrack.without_appearance(rows)
        row_fold = np.array([fold[collected["videos"][v]] for v in rows["video"]])
        kept = {}
        report[layout], prediction = pointtrack.analyse(
            rows, row_fold, seed=args.seed, places=layout == "clip", keep=kept
        )
        logger.info(f"{layout}: readouts fitted and scored")
        for key in ("video", "point", "frame", "dx", "dy", "position"):
            arrays[f"{layout}_{key}"] = rows[key]
        arrays[f"{layout}_fold"] = row_fold.astype(np.int8)
        arrays[f"{layout}_prediction"] = prediction  # [rows, fitted pair, tested pair], log2 px
        for key, value in kept.items():
            # false clocks: "told" [rows, fitted pair, frames told 1..6], "other" [rows, fitted pair, pair shown]
            arrays[f"{layout}_{key}"] = value
        if args.partitions and layout != "clip":
            # the same analysis with the videos dealt into folds other ways: the intervals above resample
            # videos without fitting the readouts again, and this shows what they leave out
            try:
                names = collected["videos"]
                draws = []
                for draw in range(args.partitions):
                    dealt = pointtrack.fold_draw(names, pointtrack.N_FOLDS, seed=args.seed + 1 + draw)
                    other_fold = np.array([dealt[names[v]] for v in rows["video"]])
                    other, _ = pointtrack.analyse(rows, other_fold, n_boot=2, seed=args.seed)
                    draws.append(pointtrack.headline(other))
                by_name = pointtrack.headline(report[layout])
                report[layout]["partitions"] = {
                    "draws": args.partitions,
                    "numbers": {
                        name: {
                            "by_name": value,
                            **dict(zip(("low", "high", "mean"), _spread([draw[name] for draw in draws]))),
                        }
                        for name, value in by_name.items()
                    },
                }
            except Exception as error:  # the run above is not to be lost to a repeat of its analysis
                report[layout]["partitions"] = {"draws": 0, "numbers": {}, "error": repr(error)}
                logger.info(f"{layout}: the other partitions failed and are left out: {error!r}")
                continue
            logger.info(f"{layout}: analysed again for {args.partitions} other ways of dealing the videos into folds")
    report["seconds"] = time.time() - start
    if args.anchor == "last":
        logger.info('pairs END at the frame of the label: below, "the first frame twice" is that frame twice')
    for line in pointtrack.format_table(report).split("\n"):
        logger.info(line)
    for layout in (*layouts, pointtrack.MOTION):
        found = (report.get(layout) or {}).get("partitions")
        if found and "error" in found:
            logger.info(f"{layout}, other partitions: failed, {found['error']}")
        elif found:
            logger.info(f"{layout}, videos dealt into folds {found['draws']} other ways: lowest to highest (as scored above)")
            for name, value in found["numbers"].items():
                logger.info(f"  {name}: {value['low']:+.2f} to {value['high']:+.2f} ({value['by_name']:+.2f})")
    if args.anchor == "last":
        stem += "_anchorlast"  # never overwrites a run whose pairs share their first frame
    if args.false_clock:
        # lone tokens only, with the false clocks: replaces neither the full run nor the first false-clock run
        stem += "_clockgrid"
    elif layouts != pointtrack.LAYOUTS:
        # part of the layouts, or the clip of the past: never overwrites the full run
        stem += "_" + "-".join(layouts)
        if pointtrack.PAST in layouts and past != (pointtrack.PAST_TOKENS, pointtrack.PAST_STRIDE):
            stem += f"_tokens{args.past_tokens}stride{args.past_stride}"
    if args.every > 1:
        stem += f"_every{args.every}"
    if args.from_frame:
        stem += f"_from{args.from_frame}"
    if args.max_videos:
        stem += f"_first{args.max_videos}"  # a quick check never overwrites a full run
    if args.tag:
        stem += f"_{args.tag}"
    path = write_report(args, "pointtrack", stem, without_nan(report))
    np.savez_compressed(path.replace(".json", "_rows.npz"), videos=np.array(collected["videos"]), **arrays)
    return report


def run_pointtrack_rows(args):
    """The response to a false clock by how far the point moves
    (pointtrack.by_motion), from the rows a false-clock run saved.  No
    encoder and no fit.  Writes `..._bymotion.json` beside each file."""
    reports = {}
    for path in args.rows:
        if not path.endswith("_rows.npz"):
            raise SystemExit(f"{path}: expected the `_rows.npz` a `pointtrack --false-clock` run wrote")
        with np.load(path) as saved:
            arrays = {name: saved[name] for name in saved.files}
        found = {}
        for layout in ("alone", pointtrack.MOTION):
            if f"{layout}_told" in arrays:
                found[layout] = pointtrack.by_motion(arrays, layout, bins=args.bins, seed=args.seed)
        if not found:
            raise SystemExit(f"{path}: no answers under false clocks in it; run `pointtrack --false-clock` first")
        logger.info(f"=== {os.path.basename(path)}")
        for part in found.values():
            for line in pointtrack.format_by_motion(part).split("\n"):
                logger.info(line)
        out = path[: -len("_rows.npz")] + "_bymotion.json"
        with open(out, "w") as f:
            json.dump(without_nan({"rows": os.path.abspath(path), "seed": args.seed, **found}), f, indent=2, allow_nan=False)
        logger.info(f"wrote {out}")
        reports[path] = found
    return reports


def run_pointtrack_distance(args):
    """What a readout's answer does when the pair changes, by how far the
    point moves (pointtrack.by_distance), from the rows any `pointtrack` run
    saved and the tracks it was made on.  No encoder: the tracks give what a
    perfect code of the distance and one of the speed answer on the same rows
    (`pointtrack.reference_predictions`), and the model is placed between
    them.  The size, the anchor and the order of a point are read from the
    run's `.json` beside its rows, and the rows are refused unless the tracks
    give their labels back.  What each token goes by is said by a rule in the
    code (`pointtrack.what_it_goes_by`), against the runs given as --control:
    models held to be a distance.  Writes `..._bydistance.json` beside each
    file, once every file has been read."""
    reports, tracks, sources, read_as = {}, {}, {}, {}
    for path in dict.fromkeys([*args.control, *args.rows]):  # each once
        if not path.endswith("_rows.npz"):
            raise SystemExit(f"{path}: expected the `_rows.npz` a `pointtrack` run wrote")
        beside = path[: -len("_rows.npz")] + ".json"
        if not os.path.isfile(beside):
            raise SystemExit(f"{path}: no {os.path.basename(beside)} beside it; the run's settings are read from it")
        with open(beside) as f:
            settings = json.load(f)["settings"]
        with np.load(path) as saved:
            arrays = {name: saved[name] for name in saved.files}
        if settings.get("pair_frames", list(pointtrack.PAIR_FRAMES)) != list(pointtrack.PAIR_FRAMES):
            raise SystemExit(f"{path}: read at pairs of {settings['pair_frames']} frames: not the common test")
        source = args.tapvid or settings["tapvid"]
        if source not in tracks:
            tracks[source] = tapvid.load(source)
        data = tracks[source]
        if "pairs_share_their" not in settings:
            raise SystemExit(f"{beside} does not say which frame the pairs of a label share: run `pointtrack` again")
        anchor = settings["pairs_share_their"].split()[0]
        size, order, patch = settings["size"], settings["point_order"], settings.get("patch_size") or 16
        names = [str(name) for name in arrays["videos"]] if "videos" in arrays else []
        at_label = list(pointtrack.PAIR_FRAMES).index(pointtrack.CANONICAL_FRAMES)
        squares, found = {}, {}
        for layout in (*pointtrack.EVERY_LAYOUT, pointtrack.MOTION):
            if f"{layout}_prediction" not in arrays:
                continue
            video, point, frame = (arrays[f"{layout}_{key}"] for key in ("video", "point", "frame"))
            moved = np.zeros((len(video), len(pointtrack.PAIR_FRAMES), 2))
            for v in np.unique(video):
                name = names[int(v)]
                if name not in data:
                    raise SystemExit(f"{path}: its video {name} is not among the tracks of {source}")
                if name not in squares:
                    height, width = data[name]["video"].shape[1:3]
                    squares[name] = pointtrack.to_square(data[name]["points"], width, height, size, order)
                pick = video == v
                try:
                    moved[pick] = pointtrack.moves_between(squares[name], point[pick], frame[pick], anchor)
                except ValueError as error:
                    raise SystemExit(f"{path}, {layout}, {name}: {error}: not the tracks the run was made on")
            label = np.stack([arrays[f"{layout}_dx"], arrays[f"{layout}_dy"]], axis=1)
            off = float(np.abs(moved[:, at_label] - label).max()) if len(label) else 0.0
            if not off <= 1e-3:
                raise SystemExit(
                    f"{path}, {layout}: the tracks of {source} do not give the labels of these rows back (off by up "
                    f"to {off:.3f} px): not the tracks the run was made on"
                )
            references = pointtrack.reference_predictions(moved, label[:, 0], label[:, 1], arrays[f"{layout}_fold"])
            try:
                found[layout] = pointtrack.by_distance(
                    arrays, layout, patch=patch, seed=args.seed, references=references, keep_draws=True
                )
            except ValueError as error:  # no readout of this layout follows its label: said, and the others go on
                found[layout] = {"layout": layout, "not_read": str(error)}
        if not found:
            raise SystemExit(f"{path}: no predictions of a layout in it")
        reports[path], sources[path], read_as[path] = found, source, settings
    for path, found in reports.items():
        for layout, part in found.items():
            # a clip of another length, or other labels, is another reading: nothing is taken off by it
            alike = ["size", "labels_at_every_nth_frame", "pairs_share_their"]
            alike += ["past_tokens", "past_stride_pairs"] if layout == pointtrack.PAST else []
            other = [
                f"{key} is {read_as[control].get(key)} in {os.path.basename(control)} "
                f"and {read_as[path].get(key)} here"
                for control in args.control
                for key in alike
                if read_as[control].get(key) != read_as[path].get(key)
            ]
            if other and "pairs" in part:
                logger.warning(f"{os.path.basename(path)}, {layout}: what it goes by is not said: {'; '.join(other)}")
                continue
            for fitted, entry in part.get("pairs", {}).items():
                controls = [reports[control].get(layout, {}).get("pairs", {}).get(fitted) for control in args.control]
                if None in controls:
                    logger.warning(
                        f"{os.path.basename(path)}, {layout}, fitted at {fitted} frames: a control has no such "
                        "reading; what the token goes by is not said"
                    )
                    continue
                entry["says"] = pointtrack.what_it_goes_by(entry, controls)
        source = sources[path]
        logger.info(f"=== {os.path.basename(path)}" + (" (a control)" if path in args.control else ""))
        for layout, part in found.items():
            if "not_read" in part:
                logger.info(f"by how far the point moves ({layout}): NOT READ, {part['not_read']}")
                continue
            if layout == pointtrack.MOTION and not args.all_layouts:
                continue  # in the file; the text keeps to the tokens as they are
            for line in pointtrack.format_by_distance(part, fitted=tuple(args.fitted)).split("\n"):
                logger.info(line)
        out = path[: -len("_rows.npz")] + "_bydistance.json"
        said = {
            "rows": os.path.abspath(path), "tracks": os.path.abspath(source), "seed": args.seed,
            "controls": [os.path.abspath(control) for control in args.control],
        }  # fmt: skip
        whole = without_nan(pointtrack.without_draws({**said, **found}))
        with open(out, "w") as f:
            json.dump(whole, f, indent=2, allow_nan=False)
        logger.info(f"wrote {out}")
    return reports


def run_pointtrack_told(args):
    """R3 with the pair told to the readout and not to the encoder
    (pointtrack.told_at_the_readout), from the rows a `pointtrack` or a
    `pointtrack-still` run saved.  No encoder and no fit.  A `pointtrack-still`
    file also gives moving against still for the readout fitted at the pair
    shown (pointtrack.separation_by_readout).  Writes `..._told.json` beside
    each file."""
    reports = {}
    n_pairs = len(pointtrack.PAIR_FRAMES)
    for path in args.rows:
        if not path.endswith("_rows.npz"):
            raise SystemExit(f"{path}: expected the `_rows.npz` a `pointtrack` or a `pointtrack-still` run wrote")
        with np.load(path) as saved:
            arrays = {name: saved[name] for name in saved.files}
        found = {}
        if "answers" in arrays and "still" in arrays:  # `pointtrack-still`: lone tokens, moving rows and still ones
            moving = ~arrays["still"].astype(bool)
            found["alone"] = pointtrack.told_at_the_readout(
                arrays["answers"][moving][:, :, :n_pairs],
                np.log2(np.hypot(arrays["dx"][moving], arrays["dy"][moving])),
                arrays["video"][moving],
                arrays["fold"][moving],
                seed=args.seed,
            )
            still = pointtrack.still_report(
                {key: arrays[key] for key in ("video", "point", "still")}, arrays["answers"], seed=args.seed
            )
            found["moving_against_still"] = pointtrack.separation_by_readout(still)
        else:
            for layout in (*pointtrack.EVERY_LAYOUT, pointtrack.MOTION):
                if f"{layout}_prediction" in arrays:
                    found[layout] = pointtrack.told_at_the_readout(
                        arrays[f"{layout}_prediction"],
                        np.log2(np.hypot(arrays[f"{layout}_dx"], arrays[f"{layout}_dy"])),
                        arrays[f"{layout}_video"],
                        arrays[f"{layout}_fold"],
                        seed=args.seed,
                    )
        if not found:
            raise SystemExit(f"{path}: no answers of the test's readouts in it")
        logger.info(f"=== {os.path.basename(path)}")
        for name, part in found.items():
            text = (
                pointtrack.format_separation_by_readout(part)
                if name == "moving_against_still"
                else pointtrack.format_told(part, name)
            )
            for line in text.split("\n"):
                logger.info(line)
        out = path[: -len("_rows.npz")] + "_told.json"
        with open(out, "w") as f:
            json.dump(without_nan({"rows": os.path.abspath(path), "seed": args.seed, **found}), f, indent=2, allow_nan=False)
        logger.info(f"wrote {out}")
        reports[path] = found
    return reports


def run_pointtrack_reach(args):
    """How far a point can move between two frames before the token loses which way it
    went and how far (`reach.py`), on the lone tokens of R3.  No label but the tracks."""
    data, fold, order, _, videos, counts = _point_labels(args)
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, raw = _pair_student(encoder, geometry, args)
    if raw is not None and args.anchor != "last":
        raise SystemExit(
            "a token per frame describes its own frame: with --anchor first it would be read at the patch the point "
            "has left, which looks like a wall at a patch. Give --anchor last"
        )

    def load(video):
        return pointtrack.square_frames(data[video]["video"], args.size).to(device)

    per_frame = _per_frame_tokens(raw, load(videos[0][0]), args) if raw is not None else None
    start = time.time()
    rows = pointtrack.collect(
        student, videos, load, bool(getattr(encoder, "takes_frame_times", False)),
        (args.size // args.patch_size) ** 2, args.batch_size, log=logger.info, layouts=("alone",), anchor=args.anchor,
    )  # fmt: skip
    names, rows = rows["videos"], rows["alone"]
    tracks = []
    for name in names:
        height, width = data[name]["video"].shape[1:3]
        tracks.append(pointtrack.to_square(data[name]["points"], width, height, args.size, order))
    move = reach.moves(tracks, rows, -1 if args.anchor == "last" else 1)
    widest = move[:, pointtrack.PAIR_FRAMES.index(pointtrack.CANONICAL_FRAMES)]
    if not np.allclose(widest, np.stack([rows["dx"], rows["dy"]], axis=1), atol=1e-3):
        raise RuntimeError("the moves read off the tracks are not the labels: the rows and the tracks do not match")
    found, each = reach.read(
        rows, move, np.array([fold[names[v]] for v in rows["video"]]), args.patch_size, seed=args.seed
    )
    for line in reach.format_report(found).split("\n"):
        logger.info(line)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "labels_at_every_nth_frame": args.every,
            "size": args.size,
            "point_order": order,
            "per_frame_tokens": per_frame,
            "pairs_share_their": f"{args.anchor} frame",
            "pair_frames": list(pointtrack.PAIR_FRAMES),
            **geometry,
        },
        "reach": found,
        "videos": counts,
        "seconds": time.time() - start,
    }
    stem += "_anchorlast" if args.anchor == "last" else ""
    stem += f"_every{args.every}" if args.every > 1 else ""
    stem += f"_first{args.max_videos}" if args.max_videos else ""  # a quick check never takes a full run's name
    path = write_report(args, "pointtrack_reach", stem + (f"_{args.tag}" if args.tag else ""), without_nan(report))
    np.savez_compressed(path.replace(".json", "_rows.npz"), names=np.array(names), **each)
    logger.info(f"wrote {path.replace('.json', '_rows.npz')}: one number a token and pair")
    return report


def run_pointtrack_follow(args):
    """Following things through real video by what they look like (`follow.py`): the look along a point's own path,
    the match between two frames, and memories of a point that are and are not kept up to date.  Nothing is
    trained and no readout is fitted."""
    os.makedirs(args.out, exist_ok=True)  # a folder that cannot be made is known now and not hours from now
    data, _, order, _, videos, counts = _point_labels(args)
    if len(videos) < 2:
        raise SystemExit("two videos or more: the mean token of a place is taken from the others")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    tokens = (args.size // args.patch_size) ** 2

    def looks_of(frames):
        """The tokens of every frame alone (shown twice), [T, P, D]."""
        return pointtrack._alone(
            student, frames, np.arange(len(frames)), pointtrack.STATIC, timed, args.batch_size, tokens
        )

    name_of = stem + (f"_size{args.size}" if args.size != 256 else "")
    name_of += f"_every{args.every}" if args.every > 1 else ""
    name_of += f"_first{args.max_videos}" if args.max_videos else ""  # a quick check never takes a full run's name
    name_of += f"_{args.tag}" if args.tag else ""
    rows_path = os.path.join(args.out, f"g0_pointtrack_follow_{name_of}_rows.npz")
    parts = {"path": [], "tokens": [], "pixels": [], "memory": []}

    def together():
        """The rows of the videos so far: the last axis of every one but the moves."""
        return {
            key: {
                name: np.concatenate([part[name] for part in several], axis=-1 if name in ("error", "sure") else 0)
                for name in several[0]
            }
            for key, several in parts.items()
            if several
        }

    def save(rows):
        flat = {
            f"{key}_{name}": value.astype(np.float32) if value.dtype == np.float64 else value
            for key, part in rows.items()
            for name, value in part.items()
        }
        np.savez_compressed(rows_path, names=np.array([name for name, _ in videos]), **flat)

    start = time.time()
    middles = []
    for name, _ in videos:
        video = data[name]["video"]
        middle = len(video) // 2
        middles.append(looks_of(pointtrack.square_frames(video[middle : middle + 1], args.size).to(device))[0])
    place = follow.places(torch.stack(middles))
    logger.info(f"the mean token of every place: a frame of each of {len(videos)} videos, {time.time() - start:.0f} s")
    generator = np.random.default_rng(args.seed)
    for number, (name, labels) in enumerate(videos):
        record = data[name]
        height, width = record["video"].shape[1:3]
        tracks = pointtrack.to_square(record["points"], width, height, args.size, order)
        seen = ~np.asarray(record["occluded"], dtype=bool)
        seen = seen & (tracks >= 0).all(axis=2) & (tracks < args.size).all(axis=2)
        frames = pointtrack.square_frames(record["video"], args.size).to(device)
        plain = looks_of(frames).to(device)
        looks, raw_looks = follow.as_looks(plain, place[number].to(device)), follow.as_looks(plain, 0.0)
        with torch.no_grad():
            found = follow.of_video(
                looks, frames, tracks, seen, labels, args.patch_size, args.every, generator, raw_looks,
                pixels=not args.no_pixels,
            )  # fmt: skip
        for key, rows in (("path", found["path"]), *found["match"].items(), ("memory", found["memory"])):
            if rows is not None and len(rows["alike" if key != "path" else "lag"]):
                size = len(rows["alike" if key != "path" else "lag"])
                parts[key].append({**rows, "video": np.full(size, number, dtype=np.int32)})
        logger.info(f"{number + 1}/{len(videos)} {name}: {len(frames)} frames, {time.time() - start:.0f} s")
        if (number + 1) % 25 == 0:
            save(together())  # a run that stops late has not lost what it saw
    asked = [key for key in parts if not (key == "pixels" and args.no_pixels)]
    if any(not parts[key] for key in asked):
        raise SystemExit(f"nothing to read for {[key for key in asked if not parts[key]]}")
    rows = together()
    save(rows)
    logger.info(f"wrote {rows_path}: one number a row")
    found = {"path": follow.read_path(rows["path"], seed=args.seed), "match": {}}
    for name in ("tokens", "pixels"):
        if name in rows:
            found["match"][name], _ = follow.read_match(rows[name], follow.WRONG[name], seed=args.seed)
    found["memory"] = follow.read_memory(rows["memory"], seed=args.seed)
    for line in follow.format_report(found).split("\n"):
        logger.info(line)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "every_nth_frame": args.every,
            "size": args.size,
            "point_order": order,
            "one_token_a_frame": raw is not None,
            "takes_frame_times": timed,
            **geometry,
        },
        "follow": found,
        "videos": counts,
        "seconds": time.time() - start,
    }
    write_report(args, "pointtrack_follow", name_of, without_nan(report))
    return report


MOST_HELD = 3_000_000  # tokens held at once: near 12 GB for tokens of 1,024 numbers, 12,000 frames of 256


def _learned_from(path, **its):
    """What `pointtrack-ahead` learned of how things move, if it was with this encoder, square and ways of matching."""
    with np.load(path, allow_pickle=False) as file:
        learned = {key: file[key] for key in file.files}
    for key, value in its.items():
        if key not in learned or learned[key].item() != value:
            had = learned[key].item() if key in learned else "nothing"
            raise SystemExit(f"{path} was made with {key} {had!r} and this run has {value!r}: it does not fit")
    return learned


def run_pointtrack_ahead(args):
    """What moving alone is worth on real video (`ahead.py`): is a thing where its velocity says it will be, and is
    its look there?  Nothing is trained and no readout is fitted."""
    os.makedirs(args.out, exist_ok=True)
    data, _, order, _, videos, counts = _point_labels(args)
    if len(videos) < 2:
        raise SystemExit("two videos or more: the mean token of a place is taken from the others")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    tokens = (args.size // args.patch_size) ** 2

    def looks_of(frames):
        """The tokens of every frame alone (shown twice), [T, P, D]."""
        return pointtrack._alone(
            student, frames, np.arange(len(frames)), pointtrack.STATIC, timed, args.batch_size, tokens
        )

    name_of = stem + (f"_size{args.size}" if args.size != 256 else "")
    name_of += f"_every{args.every}" if args.every > 1 else ""
    name_of += f"_first{args.max_videos}" if args.max_videos else ""
    name_of += "_nopixels" if args.no_pixels else ""  # `both` is then another thing: never a full run's name
    name_of += f"_{args.tag}" if args.tag else ""
    kinds = [kind for kind in ahead.KINDS if kind != "pixels" or not args.no_pixels] + list(ahead.PATH)
    learned, held = None, []
    if args.path_from:
        learned = _learned_from(args.path_from, encoder=stem, size=args.size, pixels=not args.no_pixels)
    elif sum(len(data[name]["video"]) for name, _ in videos) * tokens > MOST_HELD:
        raise SystemExit(f"over {MOST_HELD} tokens: give --path-from, a file `..._path.npz` this wrote of another set")
    start, middles = time.time(), []
    for name, _ in videos:
        video = data[name]["video"]
        middle = len(video) // 2
        middles.append(looks_of(pointtrack.square_frames(video[middle : middle + 1], args.size).to(device))[0])
    place, parts = follow.places(torch.stack(middles)), []

    def read(number, name, looks, tracks, seen, found):
        size = torch.empty((1, 3, args.size, args.size))  # the pixels have been matched: only their number is asked
        with torch.no_grad():
            got = ahead.of_video(
                looks, size, tracks, seen, args.patch_size, args.every, not args.no_pixels, found,
                ahead.learned_for(learned, name),
            )  # fmt: skip
        if got is not None:
            parts.append({**got, "video": np.full(len(got["gap"]), number, dtype=np.int32)})

    for number, (name, _) in enumerate(videos):
        record = data[name]
        height, width = record["video"].shape[1:3]
        tracks = pointtrack.to_square(record["points"], width, height, args.size, order)
        seen = ~np.asarray(record["occluded"], dtype=bool)
        seen = seen & (tracks >= 0).all(axis=2) & (tracks < args.size).all(axis=2)
        frames = pointtrack.square_frames(record["video"], args.size).to(device)
        looks = follow.as_looks(looks_of(frames).to(device), place[number].to(device))
        with torch.no_grad():
            found = ahead.before(looks, frames, tracks, seen, args.patch_size, args.every, not args.no_pixels)
        if learned is None:
            held.append((name, looks.cpu(), tracks, seen, found))  # read when all are there to learn from
        else:
            read(number, name, looks, tracks, seen, found)
        logger.info(f"{number + 1}/{len(videos)} {name}: {len(frames)} frames, {time.time() - start:.0f} s")
    if learned is None:
        scale = 256.0 / args.size
        lessons = [ahead.lesson(found, tracks, seen, scale) for _, _, tracks, seen, found in held]
        if sum(len(one["way"]) > 0 for one in lessons) < 2:
            raise SystemExit("no point is seen in two videos or more: how things move is learned from the others")
        learned = ahead.learn(lessons, [name for name, *_ in held])
        path = os.path.join(args.out, f"g0_pointtrack_ahead_{name_of}_path.npz")
        its = {"encoder": stem, "size": args.size, "pixels": not args.no_pixels}
        np.savez_compressed(path, **{**learned, "names": np.array(learned["names"]), **its})
        logger.info(f"wrote {path}: how things move, {time.time() - start:.0f} s")
        for number, (name, looks, tracks, seen, found) in enumerate(held):
            read(number, name, looks.to(device), tracks, seen, found)
    sizes = [round(float(one), 2) for one in learned["sizes"][-1]]
    logger.info(f"a match is off, in each direction, by {sizes} px: by pixels, by tokens for them, by any sure token")
    if not parts:
        raise SystemExit("no point is seen in the frames a velocity and what comes after it need")
    rows = {key: np.concatenate([part[key] for part in parts], axis=-1) for key in parts[0]}
    path = os.path.join(args.out, f"g0_pointtrack_ahead_{name_of}_rows.npz")
    flat = {key: value.astype(np.float32) if value.dtype == np.float64 else value for key, value in rows.items()}
    np.savez_compressed(path, names=np.array([name for name, _ in videos]), kinds=np.array(kinds), **flat)
    logger.info(f"wrote {path}: one number a row")
    found = ahead.read_ahead(
        rows, kinds, seed=args.seed, encoder="pair" if raw is None else "frame",
        patch=args.patch_size * 256.0 / args.size,
    )  # fmt: skip
    for line in ahead.format_report(found, kinds).split("\n"):
        logger.info(line)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "every_nth_frame": args.every,
            "size": args.size,
            "point_order": order,
            "one_token_a_frame": raw is not None,
            "takes_frame_times": timed,
            "pixels": not args.no_pixels,
            "path_from": os.path.abspath(args.path_from) if args.path_from else None,
            "a_match_is_off_px": sizes,
            **geometry,
        },
        "ahead": found,
        "videos": counts,
        "seconds": time.time() - start,
    }
    write_report(args, "pointtrack_ahead", name_of, without_nan(report))
    return report


def run_pointtrack_loop(args):
    """Foretell, compare, put right (`loop.py`): a point followed by its look through looks 1 to 12 frames apart, with
    and without foreseeing where it goes.  Nothing is trained."""
    os.makedirs(args.out, exist_ok=True)
    data, _, order, _, videos, counts = _point_labels(args, readouts=False)
    if len(videos) < 2:
        raise SystemExit("two videos or more: the mean token of a place is taken from the others")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    learned = _learned_from(args.path_from, encoder=stem, size=args.size, pixels=True)
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    tokens = (args.size // args.patch_size) ** 2

    def looks_of(frames):
        """The tokens of every frame alone (shown twice), [T, P, D]."""
        return pointtrack._alone(
            student, frames, np.arange(len(frames)), pointtrack.STATIC, timed, args.batch_size, tokens
        )

    name_of = stem + (f"_size{args.size}" if args.size != 256 else "")
    name_of += f"_first{args.max_videos}" if args.max_videos else ""
    name_of += f"_{args.tag}" if args.tag else ""
    start, middles, parts = time.time(), [], []
    for name, _ in videos:
        video = data[name]["video"]
        middle = len(video) // 2
        middles.append(looks_of(pointtrack.square_frames(video[middle : middle + 1], args.size).to(device))[0])
    place = follow.places(torch.stack(middles))
    for number, (name, _) in enumerate(videos):
        record = data[name]
        height, width = record["video"].shape[1:3]
        tracks = pointtrack.to_square(record["points"], width, height, args.size, order)
        seen = ~np.asarray(record["occluded"], dtype=bool)
        seen = seen & (tracks >= 0).all(axis=2) & (tracks < args.size).all(axis=2)
        frames = pointtrack.square_frames(record["video"], args.size).to(device)
        looks = follow.as_looks(looks_of(frames).to(device), place[number].to(device))
        with torch.no_grad():
            found = loop.of_video(looks, tracks, seen, args.patch_size, ahead.learned_for(learned, name))
        if found is not None:
            parts.append({**found, "video": np.full(len(found["away"]), number, dtype=np.int32)})
        logger.info(f"{number + 1}/{len(videos)} {name}: {len(frames)} frames, {time.time() - start:.0f} s")
    if not parts:
        raise SystemExit(f"no point is seen in two of the frames that {loop.BEAT} divides")
    rows = {key: np.concatenate([part[key] for part in parts], axis=-1) for key in parts[0]}
    path = os.path.join(args.out, f"g0_pointtrack_loop_{name_of}_rows.npz")
    flat = {key: value.astype(np.float32) if value.dtype == np.float64 else value for key, value in rows.items()}
    np.savez_compressed(
        path, names=np.array([name for name, _ in videos]), kinds=np.array(loop.NAMES), rates=np.array(loop.RATES),
        **flat,
    )  # fmt: skip
    logger.info(f"wrote {path}: one number a row")
    found = loop.read_loop(rows, seed=args.seed)
    for line in loop.format_report(found).split("\n"):
        logger.info(line)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "size": args.size,
            "point_order": order,
            "one_token_a_frame": raw is not None,
            "takes_frame_times": timed,
            "path_from": os.path.abspath(args.path_from),
            "a_match_is_off_px": round(float(learned["sizes"][-1][2]), 2),
            **geometry,
        },
        "loop": found,
        "videos": counts,
        "seconds": time.time() - start,
    }
    write_report(args, "pointtrack_loop", name_of, without_nan(report))
    return report


def run_pointtrack_hidden(args):
    """Is a thing still in the token of a place that is covered, and does it come from older frames?  And how large is
    motion in the tokens?  (`hidden.py`.)  Nothing is trained and no readout is fitted."""
    step = max(1, int(hidden.STEP_S * (args.fps or pointtrack.FPS) + 0.5))
    if args.fps:  # a frame after itself is told the label's span: that of a step, or the clock is taken for motion
        with pointtrack.timing(args.fps, sorted({1, 2, 4, step}), step):
            return _run_pointtrack_hidden(args, step)
    return _run_pointtrack_hidden(args, step)


def _run_pointtrack_hidden(args, step):
    os.makedirs(args.out, exist_ok=True)
    data, _, order, _, videos, counts = _point_labels(args, readouts=False)
    if len(videos) < 2:
        raise SystemExit("two videos or more: the mean token of a place is taken from the others")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    places = (args.size // args.patch_size) ** 2
    logger.info(f"clips of frames {step} apart at {pointtrack.FPS:g} frames a second")

    def encode(clip, back):
        """The tokens of the last frame of each clip.  An encoder with a token a pair of frames is shown each twice."""
        times = np.asarray(back[0] - back, dtype=np.float32) / pointtrack.FPS
        if raw is None:
            clip, times = clip.repeat_interleave(2, dim=2), np.repeat(times, 2)
        told = torch.from_numpy(times)[None].expand(len(clip), -1) if timed else None
        out = (student if raw is None else raw)(clip, told)
        return pointtrack._checked(out, len(clip), len(back), places)[:, -places:].float()

    name_of = stem + (f"_size{args.size}" if args.size != 256 else "")
    name_of += f"_{pointtrack.FPS:g}fps" if args.fps else ""
    name_of += f"_every{args.every}"
    name_of += f"_first{args.max_videos}" if args.max_videos else ""
    name_of += f"_{args.tag}" if args.tag else ""
    start, parts, tokens = time.time(), [], []
    for number, (name, _) in enumerate(videos):
        record = data[name]
        height, width = record["video"].shape[1:3]
        tracks = pointtrack.to_square(record["points"], width, height, args.size, order)
        seen = ~np.asarray(record["occluded"], dtype=bool)
        seen = seen & (tracks >= 0).all(axis=2) & (tracks < args.size).all(axis=2)
        frames = pointtrack.square_frames(record["video"], args.size).to(device)

        def alone(some, back):
            return pointtrack._alone(student, frames, some - back, back, timed, args.batch_size, places)

        with torch.no_grad():
            found = hidden.of_video(
                encode, alone, frames, tracks, seen, step, args.patch_size, args.every, args.batch_size,
                np.random.default_rng([args.seed, number]),
            )  # fmt: skip
        if found is not None:
            parts.append({**found[0], "video": np.full(len(found[0]["frame"]), number, dtype=np.int64)})
            tokens.append(found[1])
        given = 0 if found is None else len(found[0]["frame"])
        logger.info(
            f"{number + 1}/{len(videos)} {name}: {len(frames)} frames, {given} rows, {time.time() - start:.0f} s"
        )
    if len(parts) < 2:
        raise SystemExit(f"fewer than two videos have a point seen after {(hidden.LONGEST - 1) * step} frames")
    rows = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    tokens = {key: torch.cat([part.pop(key) for part in tokens]) for key in list(tokens[0])}
    # the videos that gave rows, numbered without gaps: `of_others` has a sum for each
    given, rows["video"] = np.unique(rows["video"], return_inverse=True)
    motion = hidden.motion_size(tokens.pop("after"), tokens["clear"], rows["moved"], rows["video"], seed=args.seed)
    rows = hidden.score(rows, tokens, places)
    path = os.path.join(args.out, f"g0_pointtrack_hidden_{name_of}_rows.npz")
    flat = {key: value.astype(np.float32) if value.dtype == np.float64 else value for key, value in rows.items()}
    np.savez_compressed(path, names=np.array([videos[number][0] for number in given]), **flat)
    logger.info(f"wrote {path}: one number a row")
    found = {**hidden.read_hidden(rows, seed=args.seed), "motion": motion}
    for line in hidden.format_report(found).split("\n"):
        logger.info(line)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "every_nth_frame": args.every,
            "size": args.size,
            "fps": pointtrack.FPS,
            "frames_between_two_of_a_clip": step,
            "block_patches": hidden.SIDE,
            "rows_of_a_video_at_most": hidden.MOST,
            "point_order": order,
            "one_token_a_frame": raw is not None,
            "takes_frame_times": timed,
            **geometry,
        },
        "hidden": found,
        "videos": counts,
        "seconds": time.time() - start,
    }
    write_report(args, "pointtrack_hidden", name_of, without_nan(report))
    return report


def run_pointtrack_future(args):
    """Where a point goes next, foretold from its frozen token by a small network that was fitted at one gap between
    frames and is shown others (`future.py`).  The tokens are kept before anything is fitted, and `--tokens` fits on
    kept ones; `--tracks-only` gives the references and loads no encoder."""
    os.makedirs(args.out, exist_ok=True)
    if args.trained not in pointtrack.PAIR_FRAMES:
        raise SystemExit(f"--trained {args.trained}: one of the gaps {list(pointtrack.PAIR_FRAMES)}")
    data, fold, order, _, videos, counts = _point_labels(args)
    start, kept, device, geometry, timed = time.time(), None, torch.device("cpu"), {}, None
    if args.tracks_only:
        stem = "tracks"
        rows = {key: [] for key in ("video", "point", "frame")}
        names = [name for name, labels in videos if labels["moving"].any()]
        for name, labels in videos:
            keep = np.flatnonzero(labels["moving"])
            if len(keep):
                rows["video"].append(np.full(len(keep), names.index(name)))
                rows["point"].append(labels["point"][keep])
                rows["frame"].append(labels["frame"][keep])
        rows = {key: np.concatenate(value) for key, value in rows.items()}
    elif args.tokens:
        with np.load(args.tokens, allow_pickle=False) as saved:
            kept = {key: saved[key] for key in saved.files}
        if str(kept["layout"]) != args.layout:
            raise SystemExit(f"{args.tokens} holds tokens of the layout {kept['layout']}, not of {args.layout}")
        stem, names = str(kept["stem"]), [str(name) for name in kept["names"]]
        rows = {key: kept[key] for key in ("video", "point", "frame")}
        rows["x"] = {int(key[1:]): value for key, value in kept.items() if re.fullmatch(r"x\d+", key)}
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        encoder, geometry, stem, device = load_encoder(args, args.size)
        student, _ = _pair_student(encoder, geometry, args)
        timed = bool(getattr(encoder, "takes_frame_times", False))

        def load(name):
            return pointtrack.square_frames(data[name]["video"], args.size).to(device)

        collected = pointtrack.collect(
            student, videos, load, timed, (args.size // args.patch_size) ** 2, args.batch_size, log=logger.info,
            layouts=(args.layout,), past=(args.past_tokens, args.past_stride), anchor="last",
        )  # fmt: skip
        rows, names = collected[args.layout], collected["videos"]
        if rows is None:
            raise SystemExit("no label can be read in this layout")
        del encoder, student
    name_of = stem + (f"_size{args.size}" if args.size != 256 else "") + f"_{args.layout}"
    name_of += f"_tokens{args.past_tokens}stride{args.past_stride}" if args.layout == pointtrack.PAST else ""
    name_of += f"_every{args.every}" if args.every > 1 else ""
    name_of += f"_first{args.max_videos}" if args.max_videos else ""
    name_of += f"_{args.tag}" if args.tag else ""
    if not args.tracks_only and not args.tokens:
        path = os.path.join(args.out, f"g0_pointtrack_future_{name_of}_tokens.npz")
        its = {key: rows[key] for key in ("video", "point", "frame")}
        np.savez(path, names=np.array(names), stem=stem, layout=args.layout, **its,
                 **{f"x{gap}": tokens for gap, tokens in rows["x"].items()})  # fmt: skip
        logger.info(f"wrote {path}: the tokens, {time.time() - start:.0f} s; --tokens fits on them again")
    shape = len(rows["video"]), len(future.HORIZONS)
    moves, there = np.zeros((*shape, 2)), np.zeros(shape, dtype=bool)
    past = np.zeros((shape[0], 2))
    span = pointtrack.PAIR_FRAMES.index(pointtrack.CANONICAL_FRAMES)
    for number, name in enumerate(names):
        record, some = data[name], rows["video"] == number
        height, width = record["video"].shape[1:3]
        square = pointtrack.to_square(record["points"], width, height, args.size, order)
        seen = ~np.asarray(record["occluded"], dtype=bool)
        seen = seen & (square >= 0).all(axis=2) & (square < args.size).all(axis=2)
        moves[some], there[some] = future.what_comes(square, seen, rows["point"][some], rows["frame"][some])
        past[some] = pointtrack.moves_between(square, rows["point"][some], rows["frame"][some], "last")[:, span]
    scale = 256.0 / args.size
    moves, past = moves * scale, past * scale
    row_fold = np.array([fold[names[v]] for v in rows["video"]])
    logger.info(f"{shape[0]} rows in {len(names)} videos, {int(there.any(axis=1).sum())} of them seen later")
    if args.tracks_only:
        nothing = np.full((1, shape[0], 3, len(pointtrack.PAIR_FRAMES), shape[1], 2), np.nan)
        drawn = np.random.default_rng(args.seed + 1).integers(0, len(pointtrack.PAIR_FRAMES), shape[0])
        found = {"said": nothing, "gap": drawn, "fits": []}
    else:
        found = future.foretell(
            rows, moves, there, row_fold, args.trained, seed=args.seed, device=device, log=logger.info
        )
    scored = {**future.errors(found, moves, there, past, args.trained), "gap": found["gap"]}
    scored.update({key: rows[key] for key in ("video", "point", "frame")})
    read = future.read(scored, args.trained, seed=args.seed)
    for line in future.format_report(read).split("\n"):
        logger.info(line)
    name_of += f"_fitted{args.trained}" + (f"_seed{args.seed}" if args.seed else "")
    path = os.path.join(args.out, f"g0_pointtrack_future_{name_of}_rows.npz")
    flat = {key: value.astype(np.float32) if value.dtype == np.float64 else value for key, value in scored.items()}
    np.savez_compressed(path, names=np.array(names), trained=args.trained, **flat)
    logger.info(f"wrote {path}: the errors of every row")
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None, "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid), "max_videos": args.max_videos, "every_nth_frame": args.every,
            "size": args.size, "fps": pointtrack.FPS, "gaps": list(pointtrack.PAIR_FRAMES), "layout": args.layout,
            "past": [args.past_tokens, args.past_stride], "point_order": order, "takes_frame_times": timed,
            "tokens_from": args.tokens, "seed": args.seed, "starts": future.SEEDS, **geometry,
        },
        "future": read,
        "fits": found["fits"],
        "videos": counts,
        "seconds": time.time() - start,
    }  # fmt: skip
    write_report(args, "pointtrack_future", name_of, without_nan(report))
    return report


def run_pointtrack_match(args):
    """The same motion at another frame rate, matched with no reader (`match.py`)."""
    if args.fps and not (args.label_frames and args.pairs):
        raise SystemExit("--fps needs --label-frames and --pairs: 6 frames are 0.25 s at 24 a second alone")
    try:
        with pointtrack.timing(args.fps, args.pairs, args.label_frames):
            return _run_pointtrack_match(args)
    except ValueError as error:
        if "label's span" in str(error):
            raise SystemExit(f"--fps, --pairs, --label-frames: {error}")
        raise


def _run_pointtrack_match(args):
    os.makedirs(args.out, exist_ok=True)
    data, fold, order, _, videos, counts = _point_labels(args)
    start, gaps, timed = time.time(), pointtrack.PAIR_FRAMES, None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.tokens and args.max_videos:
        raise SystemExit("--max-videos goes with an encoder: kept tokens are matched as they are")
    if args.tokens:
        with np.load(args.tokens, allow_pickle=False) as saved:
            kept = {key: saved[key] for key in saved.files}
        if str(kept["layout"]) != "alone":
            raise SystemExit(f"{args.tokens} holds the ends of clips: pairs are matched")
        # tokens of another command say nothing of their rate: those of this one do
        rate = float(kept["fps"]) if "fps" in kept else 24.0
        if rate != pointtrack.FPS or any(f"x{gap}" not in kept for gap in gaps):
            asked = f"gaps of {list(gaps)} at {pointtrack.FPS:g} frames a second"
            raise SystemExit(f"{args.tokens}: tokens at {rate:g} frames a second, and asked for {asked}")
        if "every" in kept and int(kept["every"]) != args.every:
            raise SystemExit(f"{args.tokens}: tokens at every {int(kept['every'])}th frame, and --every {args.every}")
        stem, names = str(kept["stem"]), [str(name) for name in kept["names"]]
        rows = {key: kept[key] for key in ("video", "point", "frame")}
        rows["x"] = {int(key[1:]): value for key, value in kept.items() if re.fullmatch(r"x\d+", key)}
    else:
        encoder, geometry, stem, device = load_encoder(args, args.size)
        student, _ = _pair_student(encoder, geometry, args)
        timed = bool(getattr(encoder, "takes_frame_times", False))

        def load(name):
            return pointtrack.square_frames(data[name]["video"], args.size).to(device)

        collected = pointtrack.collect(
            student, videos, load, timed, (args.size // args.patch_size) ** 2, args.batch_size, log=logger.info,
            layouts=("alone",), anchor="last",
        )  # fmt: skip
        rows, names = collected["alone"], collected["videos"]
        del encoder, student
    name_of = stem
    if args.pairs or args.fps or args.label_frames:  # another test: never the name of the common one
        name_of += f"_{pointtrack.FPS:g}fps_pairs{'-'.join(map(str, gaps))}_label{pointtrack.CANONICAL_FRAMES}"
    name_of += f"_size{args.size}" if args.size != 256 else ""
    name_of += f"_every{args.every}" if args.every > 1 else ""
    name_of += f"_first{args.max_videos}" if args.max_videos else ""
    name_of += f"_{args.tag}" if args.tag else ""
    if not args.tokens:
        path = os.path.join(args.out, f"g0_pointtrack_match_{name_of}_tokens.npz")
        its = {key: rows[key] for key in ("video", "point", "frame")}
        np.savez(path, names=np.array(names), stem=stem, layout="alone", fps=pointtrack.FPS, every=args.every, **its,
                 **{f"x{gap}": tokens for gap, tokens in rows["x"].items()})  # fmt: skip
        logger.info(f"wrote {path}: the tokens; --tokens matches them again")
    span, moved = gaps.index(pointtrack.CANONICAL_FRAMES), np.zeros((len(rows["video"]), 2))
    for number, name in enumerate(names):
        some = rows["video"] == number
        height, width = data[name]["video"].shape[1:3]
        square = pointtrack.to_square(data[name]["points"], width, height, args.size, order)
        moved[some] = pointtrack.moves_between(square, rows["point"][some], rows["frame"][some], "last")[:, span]
    moved = moved * 256.0 / args.size
    rows["dx"], rows["dy"] = moved.T
    far = match.moving(rows)
    rows = {**{key: rows[key][far] for key in ("video", "point", "frame", "dx", "dy")},
            "x": {gap: np.asarray(tokens)[far] for gap, tokens in rows["x"].items()}}  # fmt: skip
    row_fold = np.array([fold[names[v]] for v in rows["video"]])
    count = len(np.unique(rows["video"]))
    logger.info(f"{len(row_fold)} points that move {match.LEAST_MOVE:g} px or more, in {count} videos")
    report, flat = {}, {}
    for part in ("whole", "motion"):
        found = match.match(rows, row_fold, gaps, part, device=device, seed=args.seed, log=logger.info)
        report[part] = {**match.read(found, rows["video"], seed=args.seed), "strengths": found["strengths"]}
        for way in match.WAYS:
            for error in (*match.ERRORS, "said"):
                flat[f"{part}_{way}_{error}"] = found[way][error].astype(np.float32)
        flat["typical"] = found["typical"].astype(np.float32)
    for line in match.format_report(report, gaps).split("\n"):
        logger.info(line)
    path = os.path.join(args.out, f"g0_pointtrack_match_{name_of}_rows.npz")
    np.savez_compressed(path, names=np.array(names), gaps=np.array(gaps), fps=pointtrack.FPS,
                        **{key: rows[key] for key in ("video", "point", "frame", "dx", "dy")}, **flat)  # fmt: skip
    settings = {
        "checkpoint": args.checkpoint if args.run else None, "tapvid": os.path.abspath(args.tapvid),
        "every_nth_frame": args.every, "size": args.size, "fps": pointtrack.FPS, "gaps": list(gaps),
        "label_frames": pointtrack.CANONICAL_FRAMES, "nearest": match.NEAREST, "least_move": match.LEAST_MOVE,
        "ridges": list(match.RIDGES), "takes_frame_times": timed, "tokens_from": args.tokens, "seed": args.seed,
        "points": int(len(row_fold)), "max_videos": args.max_videos,
    }  # fmt: skip
    found = {"settings": settings, "match": report, "videos": counts, "seconds": time.time() - start}
    write_report(args, "pointtrack_match", name_of, without_nan(found))
    return found


def run_pointtrack_match_against(args):
    """Two encoders' rows of `pointtrack-match`, held against each other point by point.  No encoder."""
    both = []
    for path in (args.rows, args.other):
        with np.load(path, allow_pickle=False) as saved:
            both.append({key: saved[key] for key in saved.files})
    one, other = both
    for key in ("names", "gaps", "video", "point", "frame"):
        if not np.array_equal(one[key], other[key]):
            raise SystemExit(f"the two are not of the same points: {key} differs")
    if float(one["fps"]) != float(other["fps"]):
        raise SystemExit("the two are not at one frame rate")
    if not all(np.allclose(one[key], other[key], atol=1e-3) for key in ("dx", "dy")):
        raise SystemExit("the two are not of the same moves: another span of the label")
    found = {}
    for part in ("whole", "motion"):
        its = lambda rows, way: {error: rows[f"{part}_{way}_{error}"].astype(np.float64) for error in match.ERRORS}
        found[part] = {
            # as they are; and the one with its map between every two gaps, against the other with none
            "plain": match.against(its(one, "plain"), its(other, "plain"), one["video"], seed=args.seed),
            "one is aligned": match.against(its(one, "aligned"), its(other, "plain"), one["video"], seed=args.seed),
        }
    logger.info(f"{os.path.basename(args.other)} less {os.path.basename(args.rows)}")
    for line in match.format_against(found).split("\n"):
        logger.info(line)
    return found


def run_pointtrack_pictures(args):
    """The file the paper's pictures of one encoder are drawn from (`pictures.py`).  Its tokens are those that
    `pointtrack-future` kept; the encoder is run on the scenes alone."""
    os.makedirs(args.out, exist_ok=True)
    with np.load(args.tokens, allow_pickle=False) as saved:
        kept = {key: saved[key] for key in saved.files}
    if str(kept["layout"]) != "alone":
        raise SystemExit(f"{args.tokens} holds the ends of clips: the pictures are of pairs")
    data, fold, order, _, videos, _ = _point_labels(args)
    names = [str(name) for name in kept["names"]]
    rows = {key: kept[key] for key in ("video", "point", "frame")}
    rows["x"] = {int(key[1:]): value for key, value in kept.items() if re.fullmatch(r"x\d+", key)}
    squares = {}
    for name in names:
        height, width = data[name]["video"].shape[1:3]
        squares[name] = pointtrack.to_square(data[name]["points"], width, height, args.size, order)
    span = pointtrack.PAIR_FRAMES.index(pointtrack.CANONICAL_FRAMES)
    moved = np.zeros((len(rows["video"]), 2))
    for number, name in enumerate(names):
        some = rows["video"] == number
        point, frame = rows["point"][some], rows["frame"][some]
        moved[some] = pointtrack.moves_between(squares[name], point, frame, "last")[:, span]
    rows["dx"], rows["dy"] = moved.T
    row_fold = np.array([fold[names[v]] for v in rows["video"]])
    encoder, geometry, stem, device = load_encoder(args, args.size)
    if stem != str(kept["stem"]):
        raise SystemExit(f"the tokens are of {kept['stem']} and the encoder is {stem}")
    student, _ = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    seen = [(name, labels) for name, labels in videos if name in names]
    out = {"pairs": np.array(pointtrack.PAIR_FRAMES), "anchor": "last", "stem": stem, "map_size": args.map_size}
    scenes = pictures.drawn(seen, args.scenes, args.min_points, args.seed)
    for i, (name, frame) in enumerate(scenes):
        labels = dict(seen)[name]
        here = np.flatnonzero(labels["moving"] & (labels["frame"] == frame))
        frames = pointtrack.square_frames(data[name]["video"], args.size).to(device)
        places = (args.size // args.patch_size) ** 2
        dense = {
            gap: pointtrack._alone(student, frames, [frame - gap], gap, timed, 1, places)[0]
            for gap in pointtrack.PAIR_FRAMES
        }
        (mine,) = np.nonzero((rows["video"] == names.index(name)) & (rows["frame"] == frame))
        token = [labels["token"][here][list(labels["point"][here]).index(point)] for point in rows["point"][mine]]
        off = max(pictures.same_tokens(dense[gap][token].numpy(), rows["x"][gap][mine]) for gap in dense)
        answers = pointtrack.dense_answers(rows, row_fold, names.index(name), {k: v.numpy() for k, v in dense.items()})
        mean, std = (torch.tensor(its).view(1, 3, 1, 1) for its in (realvideo.IMAGENET_MEAN, realvideo.IMAGENET_STD))
        shown = [frame - gap for gap in (0, *pointtrack.PAIR_FRAMES)]
        picture = ((frames[shown].float().cpu() * std + mean) * 255.0).round().clamp(0, 255).permute(0, 2, 3, 1)
        out.update({
            f"video_{i}": name, f"frame_{i}": frame, f"pictures_{i}": picture.numpy().astype(np.uint8),
            f"points_{i}": squares[name].astype(np.float32), f"label_point_{i}": labels["point"][here],
            f"label_token_{i}": labels["token"][here], f"label_dx_{i}": labels["dx"][here],
            f"label_dy_{i}": labels["dy"][here], f"answers_{i}": answers.astype(np.float32),
        })  # fmt: skip
        logger.info(f"scene {i}: {name}, frame {frame}, {len(here)} moving points, tokens within {off:.4f}")
    if args.map_size != args.size:
        encoder, geometry, _, device = load_encoder(args, args.map_size)
        student, _ = _pair_student(encoder, geometry, argparse.Namespace(**{**vars(args), "size": args.map_size}))
    for i, (name, frame) in enumerate(scenes):
        large = pointtrack.square_frames(data[name]["video"][frame : frame + 1], args.map_size).to(device)
        still = pointtrack._alone(
            student, large, [0], pointtrack.STATIC, timed, 1, (args.map_size // args.patch_size) ** 2
        )  # fmt: skip
        out[f"looks_{i}"] = pictures.looks(still[0].numpy())
    out["scenes"] = len(scenes)
    out.update(pictures.plane(rows["x"], rows["video"], seed=args.seed))
    for key in ("video", "dx", "dy"):
        out[f"plane_{key}"] = rows[key][out["plane_row"]]
    out["course"] = pictures.course(rows["x"], rows["dx"], rows["dy"], row_fold, out["plane_row"])
    name_of = f"{stem}_seed{args.seed}" + (f"_every{args.every}" if args.every > 1 else "")
    path = os.path.join(args.out, f"g0_pictures_{name_of}" + (f"_{args.tag}" if args.tag else "") + ".npz")
    np.savez_compressed(path, **out)
    logger.info(f"wrote {path}: {len(scenes)} scenes, {os.path.getsize(path) / 1e6:.1f} MB")
    return {"path": path, "scenes": scenes}


def run_pointtrack_future_against(args):
    """Two encoders' rows of `pointtrack-future`, held against each other row by row.  No encoder."""
    both = []
    for path in (args.rows, args.other):
        with np.load(path, allow_pickle=False) as saved:
            both.append({key: saved[key] for key in saved.files})
    if int(both[0]["trained"]) != int(both[1]["trained"]):
        raise SystemExit("the two were fitted at different gaps")
    try:
        found = future.against(*both, seed=args.seed)
    except ValueError as error:
        raise SystemExit(str(error))
    logger.info(f"skill of {os.path.basename(args.other)} less that of {os.path.basename(args.rows)}")
    for line in future.format_against(found).split("\n"):
        logger.info(line)
    return found


def run_pointtrack_hidden_against(args):
    """Two models' rows of `pointtrack-hidden`, held against each other row by row (`hidden.against`).  No encoder."""
    both = []
    for path in (args.rows, args.other):
        with np.load(path, allow_pickle=False) as saved:
            both.append({key: saved[key] for key in saved.files})
    try:
        found = hidden.against(*both, seed=args.seed)
    except ValueError as error:
        raise SystemExit(str(error))
    logger.info(f"{os.path.basename(args.rows)} against {os.path.basename(args.other)}, moving points: how much more")
    for name, one in found.items():
        what, kind = name.split("_")
        logger.info(
            f"  M5-{kind}, {what} of 8 frames over {hidden.SHORTEST[kind]}: {one['value']:+.3f} [{one['low']:+.3f}, "
            f"{one['high']:+.3f}], {one['rows']} rows of {one['groups']} videos"
        )
    return found


def run_pointtrack_still(args):
    """Moving against still, on the lone tokens of R3: the test's readouts,
    fitted on the moving labels as in the test, also answer the labels of
    points that do not move (`pointtrack.still_labels`), and each token with
    its first frame shown twice.  Writes the report and, per row, the answers."""
    data, fold, order, order_check, videos, counts = _point_labels(args)
    both, n_still = [], 0
    for name, labels in videos:
        record = data[name]
        height, width = record["video"].shape[1:3]
        still = pointtrack.still_labels(
            record["points"], record["occluded"], width, height, args.size, order, labels, anchor=args.anchor
        )
        n_still += int(still.sum())
        both.append((name, {**labels, "moving": labels["moving"] | still}))
    logger.info(f"still labels in all: {n_still} (under {pointtrack.STILL_MOVE} px in every frame shown)")
    if n_still == 0:
        raise SystemExit("no still label at a frame the test encodes: nothing to compare")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, raw = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))

    def load(video):
        return pointtrack.square_frames(data[video]["video"], args.size).to(device)

    per_frame = _per_frame_tokens(raw, load(both[0][0]), args) if raw is not None else None
    start = time.time()
    collected = pointtrack.collect(
        student, both, load, timed, (args.size // args.patch_size) ** 2, args.batch_size, log=logger.info,
        layouts=("alone",), anchor=args.anchor, frame_means=args.frame_means,
    )  # fmt: skip
    rows = collected["alone"]
    # a row is of a moving label (2 px or more) or of a still one (under 0.5 px): nothing lies between
    rows["still"] = np.hypot(rows["dx"], rows["dy"]) < pointtrack.MIN_MOVE
    row_fold = np.array([fold[collected["videos"][v]] for v in rows["video"]])
    answers = pointtrack.still_answers(rows, row_fold)
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "labels_at_every_nth_frame": args.every,
            "size": args.size,
            "min_move_px": pointtrack.MIN_MOVE,
            "point_order": order,
            "takes_frame_times": timed,
            "per_frame_tokens": per_frame,
            "pairs_share_their": f"{args.anchor} frame",
            "bootstrap_draws": 1000,
            **geometry,
        },
        **pointtrack.still_report(rows, answers, seed=args.seed),
        "between_pairs": pointtrack.between_pairs(rows, seed=args.seed),
        "seconds": time.time() - start,
    }
    if args.frame_means:
        parts = pointtrack.frame_mean_parts(rows, seed=args.seed)
        report["between_pairs_parts"] = {key: parts[key] for key in ("frame_mean", "rest", "of_the_whole")}
    joint = None
    if args.joint:
        joint, found = pointtrack.joint_answers(rows, row_fold)
        report["joint"] = pointtrack.joint_report(rows, row_fold, joint, found, seed=args.seed)
    twice = pointtrack.TWICE
    if args.anchor == "last":
        twice = "last frame twice"
        report["shown"][-1] = twice
    for line in pointtrack.format_still(report).split("\n"):
        logger.info(line)
    for line in pointtrack.format_between_pairs(report["between_pairs"], twice).split("\n"):
        logger.info(line)
    if args.frame_means:
        for line in pointtrack.format_frame_mean_parts(report["between_pairs_parts"], twice).split("\n"):
            logger.info(line)
    if args.joint:
        for line in pointtrack.format_joint(report["joint"]).split("\n"):
            logger.info(line)
    if args.anchor == "last":
        stem += "_anchorlast"
    stem += "_still"
    if args.frame_means:
        stem += "_framemeans"
    if args.joint:
        stem += "_joint"
    if args.every > 1:
        stem += f"_every{args.every}"
    if args.max_videos:
        stem += f"_first{args.max_videos}"
    if args.tag:
        stem += f"_{args.tag}"
    path = write_report(args, "pointtrack", stem, without_nan(report))
    np.savez_compressed(
        path.replace(".json", "_rows.npz"),
        videos=np.array(collected["videos"]),
        fold=row_fold.astype(np.int8),
        answers=answers,  # [rows, fitted pair, each pair and then the first frame twice], log2 px
        **({"joint_answers": joint} if joint is not None else {}),  # [rows, not told and told, pair shown], log2 px
        **{key: rows[key] for key in ("video", "point", "frame", "dx", "dy", "still")},
    )
    if args.save_tokens:
        # the tokens themselves, for what is fitted on them later with no encoder (`pointtrack-tasks`)
        tokens = path.replace(".json", "_tokens.npz")
        np.savez(
            tokens,
            videos=np.array(collected["videos"]),
            fold=row_fold.astype(np.int8),
            **{f"x_{pair}": np.asarray(value, dtype=np.float32) for pair, value in rows["x"].items()},
            **{key: rows[key] for key in ("video", "point", "frame", "dx", "dy", "still")},
        )
        logger.info(f"wrote {tokens}")
    return report


def run_pointtrack_tasks(args):
    """The mixed-frame-rate task (evals/input_format_study/acrossrates.py)
    from the tokens a `pointtrack-still --save-tokens` run wrote: retrieval
    across pairs, and moving or still with a classifier fitted at one pair and
    used at the others.  No encoder.  Writes `..._tasks.json` and
    `..._tasks_rows.npz` beside each file."""
    reports = {}
    for path in args.tokens:
        if not path.endswith("_tokens.npz"):
            raise SystemExit(f"{path}: expected the `_tokens.npz` a `pointtrack-still --save-tokens` run wrote")
        with np.load(path, allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
        x = {int(name[2:]): arrays[name] for name in arrays if name.startswith("x_")}
        if not x or "still" not in arrays:
            raise SystemExit(f"{path}: no tokens of moving and still rows in it")
        rows = {"x": x, **{key: arrays[key] for key in ("video", "point", "frame", "dx", "dy")}}
        rows["still"] = arrays["still"].astype(bool)
        fold = arrays["fold"].astype(int)
        logger.info(f"{path}: {len(fold)} rows, tokens of {x[pointtrack.CANONICAL_FRAMES].shape[1]} numbers")
        kept = {}
        found = {"retrieval": acrossrates.retrieval(rows, fold, args.neighbours, seed=args.seed, keep=kept)}
        for line in acrossrates.format_retrieval(found["retrieval"]).split("\n"):
            logger.info(line)
        scores = acrossrates.moving_or_still_scores(rows, fold)
        found["moving_or_still"] = acrossrates.moving_or_still(rows, fold, scores, seed=args.seed)
        found["moving_or_still"]["strength"] = scores["strength"]
        for line in acrossrates.format_moving_or_still(found["moving_or_still"]).split("\n"):
            logger.info(line)
        out = path[: -len("_tokens.npz")] + "_tasks.json"
        with open(out, "w") as f:
            json.dump(
                without_nan({"tokens": os.path.abspath(path), "seed": args.seed, **found}), f, indent=2, allow_nan=False
            )
        np.savez_compressed(
            out.replace(".json", "_rows.npz"),
            fold=fold.astype(np.int8),
            **{key: arrays[key] for key in ("video", "point", "frame", "dx", "dy", "still")},
            **{f"retrieval_{kind}": value for kind, value in kept.items()},  # [moving rows, gallery pair, pair shown]
            **{f"score_{i}": scores["score"][name].astype(np.float32) for i, name in enumerate(acrossrates.READOUTS)},
            **{f"threshold_{i}": scores["threshold"][name].astype(np.float32) for i, name in enumerate(acrossrates.READOUTS)},
            rechosen=scores["rechosen"].astype(np.float32),
            **{
                f"matched_{i}": scores["matched"][name].astype(np.float32)
                for i, name in enumerate(acrossrates.READOUTS)
                if name in scores["matched"]
            },
            readouts=np.array(acrossrates.READOUTS),
        )
        logger.info(f"wrote {out}")
        reports[path] = found
    return reports


def run_pointtrack_figure(args):
    """One frame for a figure of R3: a video and a frame drawn at random
    (`pointtrack.figure_sample`), and on every token of that frame the answer
    of the readouts that score its video in the test.  The whole test is run
    for the lone tokens first, so the readouts are the test's own.  Writes one
    `.npz`: the frames as pictures, the points, the labels, the answers."""
    data, fold, order, order_check, videos, counts = _point_labels(args)
    if args.video or args.frame is not None:
        if args.video not in dict(videos) or args.frame is None:
            raise SystemExit("--video names a video of the file and comes with --frame")
        name, first = args.video, args.frame
    else:
        try:
            name, first = pointtrack.figure_sample(videos, args.seed, args.min_points)
        except ValueError as error:
            raise SystemExit(str(error))
    labels = dict(videos)[name]
    here = np.flatnonzero(labels["moving"] & (labels["frame"] == first))
    if len(here) == 0:
        raise SystemExit(f"{name}: no moving label starts at frame {first}")
    logger.info(f"figure: {name}, frame {first}, {len(here)} moving labels (seed {args.seed})")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    student, _ = _pair_student(encoder, geometry, args)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    tokens = (args.size // args.patch_size) ** 2

    def load(video):
        return pointtrack.square_frames(data[video]["video"], args.size).to(device)

    collected = pointtrack.collect(
        student, videos, load, timed, tokens, args.batch_size, log=logger.info, layouts=("alone",)
    )
    rows = collected["alone"]
    row_fold = np.array([fold[collected["videos"][v]] for v in rows["video"]])
    frames = load(name)
    dense = {
        pair: pointtrack._alone(student, frames, [first], pair, timed, 1, tokens)[0].numpy()
        for pair in pointtrack.PAIR_FRAMES
    }
    answers = pointtrack.dense_answers(rows, row_fold, collected["videos"].index(name), dense)
    shown = [first + offset for offset in pointtrack.SHOWN]
    mean = torch.tensor(realvideo.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(realvideo.IMAGENET_STD).view(1, 3, 1, 1)
    pictures = ((frames[shown].float().cpu() * std + mean) * 255.0).round().clamp(0, 255).permute(0, 2, 3, 1)
    height, width = data[name]["video"].shape[1:3]
    stem += f"_figure_seed{args.seed}"
    if args.every > 1:
        stem += f"_every{args.every}"
    if args.tag:
        stem += f"_{args.tag}"
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"g0_pointtrack_{stem}.npz")
    np.savez_compressed(
        path,
        video=np.array(name),
        frame=np.array(first),
        seed=np.array(args.seed),
        min_points=np.array(args.min_points),
        every=np.array(args.every),
        takes_frame_times=np.array(timed),
        pairs=np.array(pointtrack.PAIR_FRAMES),
        shown_frames=np.array(shown),
        pictures=pictures.numpy().astype(np.uint8),  # [5, size, size, 3]: frames s, s + 1, s + 2, s + 4, s + 6
        points=pointtrack.to_square(data[name]["points"], width, height, args.size, order).astype(np.float32),
        occluded=np.asarray(data[name]["occluded"], dtype=bool),
        label_point=labels["point"][here],
        label_token=labels["token"][here],
        label_dx=labels["dx"][here],
        label_dy=labels["dy"][here],
        answers=answers.astype(np.float32),  # [fitted pair, tested pair, tokens], log2 px in 0.25 s
        rows_fitted_on=np.array(int((row_fold != fold[name]).sum())),
        mean_label=np.array(float(np.log2(np.hypot(rows["dx"], rows["dy"]))[row_fold != fold[name]].mean())),
    )
    logger.info(f"wrote {path}")
    return {"path": path, "video": name, "frame": first, "labels": int(len(here))}


def run_reference(args):
    """R3 for encoders that do not exist (pointtrack.reference_rows): a code
    of displacement and a code of speed read off the annotations themselves,
    through the analysis every model goes through.  No encoder, no GPU.  It
    says what a perfect code scores on these labels, where real motion is not
    steady and the annotations are not exact."""
    data, fold, order, order_check, videos, counts = _point_labels(args)
    squares = {}
    for name, _ in videos:
        height, width = data[name]["video"].shape[1:3]
        squares[name] = pointtrack.to_square(data[name]["points"], width, height, args.size, order)
    report = {
        "settings": {
            "tapvid": os.path.abspath(args.tapvid),
            "max_videos": args.max_videos,
            "labels_at_every_nth_frame": args.every,
            "size": args.size,
            "patch_size": args.patch_size,
            "fps": pointtrack.FPS,
            "pair_frames": list(pointtrack.PAIR_FRAMES),
            "label_frames": pointtrack.CANONICAL_FRAMES,
            "frames_point_must_be_seen_in": list(pointtrack.SHOWN),
            "min_move_px": pointtrack.MIN_MOVE,
            "fast_move_px": pointtrack.FAST_MOVE,
            "min_sensitivity": pointtrack.MIN_SENSITIVITY,
            "floor_px": args.floor,
            "folds": pointtrack.N_FOLDS,
            "ridge_grid": list(probes.RIDGE_GRID),
            "bootstrap_draws": 1000,
            "point_order": order,
            "point_order_check": order_check,
        },
        "videos": counts,
    }
    for kind in pointtrack.REFERENCES:
        rows, names, floored = pointtrack.reference_rows(videos, squares, kind, args.floor)
        row_fold = np.array([fold[names[v]] for v in rows["video"]])
        part, _ = pointtrack.analyse(rows, row_fold, seed=args.seed)
        label = np.log2(np.hypot(rows["dx"], rows["dy"]))
        part["floored"] = {str(pair): share for pair, share in floored.items()}
        # how the code moves with the pair, before any readout: 0 at every pair for a code of speed,
        # log2(pair / 6) for a code of displacement, if motion were steady and the annotations exact
        part["mean_code_minus_label"] = {
            str(pair): float(np.mean(rows["x"][pair][:, 0] - label)) for pair in pointtrack.PAIR_FRAMES
        }
        report[kind] = part
        logger.info(f"reference: {kind}")
        logger.info(
            "  mean of the code minus the label, octaves, at "
            + ", ".join(f"{pair}: {value:+.2f}" for pair, value in part["mean_code_minus_label"].items())
            + "; moves under the floor at "
            + ", ".join(f"{pair}: {100 * share:.1f}%" for pair, share in part["floored"].items())
        )
        for line in pointtrack.format_table({"alone": part}).split("\n")[2:]:
            logger.info(line)
    if args.clock:
        report["clock"] = _reference_clock(args, data, videos, squares, fold)
    stem = "reference"
    if args.clock:
        stem += "_clock"
    if args.every > 1:
        stem += f"_every{args.every}"
    if args.max_videos:
        stem += f"_first{args.max_videos}"
    if args.tag:
        stem += f"_{args.tag}"
    write_report(args, "pointtrack", stem, without_nan(report))
    return report


def _reference_clock(args, data, videos, squares, fold):
    """`reference --clock`: is the response of a trained encoder to a false
    clock, which depends on how far the point moves, what real motion asks
    for?  An encoder that does not exist converts the move the annotations
    show by the time it is told, as steady motion would or as the tracks of
    other videos teach (pointtrack.convert), and goes through the analysis of
    a `pointtrack --false-clock` run and of `pointtrack-rows`."""
    seen = {
        name: np.where(np.asarray(data[name]["occluded"], dtype=bool)[..., None], np.nan, squares[name])
        for name, _ in videos
    }
    table = pointtrack.conversion_table(videos, seen, fold, args.floor)
    rows, names, _ = pointtrack.reference_rows(videos, squares, "displacement", args.floor)
    row_fold = np.array([fold[names[v]] for v in rows["video"]])
    length = np.hypot(rows["dx"], rows["dy"])
    out = {
        "learned_from": {
            "rows": int(len(table["label"])),
            "moving_rows": int(table["moving"].sum()),
            "band_octaves": pointtrack.CONVERSION_BAND,
            "rows_needed": pointtrack.CONVERSION_ROWS,
            "videos_needed": pointtrack.CONVERSION_VIDEOS,
        }
    }
    for kind in pointtrack.CONVERSIONS:
        converted, unsupported, curves = pointtrack.convert(rows, row_fold, table, kind, floor=args.floor)
        kept = {}
        part, prediction = pointtrack.analyse(converted, row_fold, seed=args.seed, keep=kept)
        arrays = {
            **{f"alone_{key}": rows[key] for key in ("video", "dx", "dy")},
            "alone_fold": row_fold,
            "alone_prediction": prediction,
            "alone_told": kept["told"],
        }
        split = pointtrack.by_motion(arrays, seed=args.seed)
        split["unsupported"] = pointtrack.unsupported_by_part(unsupported, length, split)
        out[kind] = {
            "error": part["error"],
            "readout": part["readout"],
            "by_motion": split,
            "correction": {
                str(k): {
                    str(told): {
                        "log2_px": grid.tolist(),
                        "octaves": correction.tolist(),
                        "supported": supported.tolist(),
                    }
                    for told, (grid, correction, supported) in several.items()
                }
                for k, several in curves.items()
            },
        }
        logger.info(f"a clock told to a perfect reading of the move, converted as: {kind}")
        for fitted in pointtrack.PAIR_FRAMES:
            errors = ", ".join(
                f"{part['error'][str(fitted)][str(tested)]['value']:.2f}" for tested in pointtrack.PAIR_FRAMES
            )
            logger.info(f"  readout fitted at {fitted}: error at 1, 2, 4, 6 frames {errors} octaves")
        for pair, entry in split["pairs"].items():
            cells = "; ".join(
                f"{found['median_shown_px']:.1f} px {found['response']['all']['value']:+.2f} "
                f"[{found['response']['all']['low']:+.2f}, {found['response']['all']['high']:+.2f}]"
                f" ({100 * share:.0f}% unsupported)"
                for found, share in zip(entry["parts"], split["unsupported"][pair])
            )
            logger.info(f"  pair of {pair}, response by the move shown (slowest, middle, fastest third): {cells}")
    return out


def parse_test_sets(specs):
    """["name=folder@fps", ...] -> [(name, folder, fps)].  The frame rate of
    the source video is asked for, never assumed: it sets the clock a timed
    encoder is told."""
    out = []
    for spec in specs:
        name, _, rest = spec.partition("=")
        folder, _, fps = rest.rpartition("@")
        try:
            rate = float(fps)
        except ValueError:
            rate = 0.0
        if not name or not folder or rate <= 0:
            raise SystemExit(f"--test {spec!r} must be NAME=FOLDER@FPS, e.g. aotcf_raw=/data/aotcf/raw@10")
        out.append((name, folder, rate))
    if len({name for name, _, _ in out}) != len(out):
        raise SystemExit("two --test sets have the same name")
    return out


def run_arrow(args, open_video=timescale.open_with_decord):
    """Test S3 of V3_STRING/EVAL_PROTOCOL.md (arrow.py): a linear probe for
    forward against backward, trained on one source and tested on sets of
    videos stored as frames, with and without a video codec's traces."""
    if (args.train_davis is None) == (args.train_videos is None):
        raise SystemExit("give exactly one of --train-davis and --train-videos")
    tests = parse_test_sets(args.test)
    contrasts = [tuple(item.split(",")) for item in args.contrast]
    for pair in contrasts:
        if len(pair) != 2 or not set(pair) <= {name for name, _, _ in tests}:
            raise SystemExit(f"--contrast {','.join(pair)!r} must name two --test sets")
    encoder, geometry, stem, device = load_encoder(args, args.size)
    timed = bool(getattr(encoder, "takes_frame_times", False))
    dtype = tracking.DTYPES[args.dtype]

    @torch.no_grad()
    def encode(clip, times):
        return tracking.encode(encoder, clip.to(device), times, dtype)

    start = time.time()
    if args.train_davis:
        videos = read_sequences(args.train_davis, args.train_split)

        def load(sequence):
            return realvideo.load_square(frame_files(args.train_davis, sequence), args.size).to(device)

        x, y, group = arrow.collect_frames(
            encode, videos, load, realvideo.FPS, args.train_spacing_s, args.clip_step, timed, log=logger.info
        )
        strides = sorted({arrow.stride_for(spacing, realvideo.FPS) for spacing in args.train_spacing_s})
        source = {
            "kind": "frames",
            "davis": os.path.abspath(args.train_davis),
            "split": args.train_split,
            "pair_intervals_s": [round(stride / realvideo.FPS, 4) for stride in strides],
        }
    else:
        paths = timescale.read_video_list(args.train_videos)
        listed = len(paths)
        if args.exclude:
            seen = set(timescale.read_video_list(args.exclude))
            paths = [path for path in paths if path not in seen]
        x, y, group, info = arrow.collect_videos(
            encode, paths, open_video, args.size, args.train_spacing_s, args.clips_per_video, args.n_videos,
            timed, device, np.random.default_rng(args.seed), log=logger.info,
        )  # fmt: skip
        source = {
            "kind": "video files",
            "list": os.path.abspath(args.train_videos),
            "listed": listed,
            "excluded": listed - len(paths),
            **info,
        }
    probe = arrow.fit_probe(x, y, group)
    logger.info(
        f"probe: {probe['examples']} examples of {probe['videos']} videos, penalty {probe['strength']:g}, "
        f"{100 * probe['validation_accuracy']:.1f}% on the held-out training videos"
    )
    features = {"train_x": x.numpy().astype(np.float32), "train_y": y, "train_group": group}
    sets, results = {}, {}
    for name, folder, fps in tests:
        videos = arrow.read_frame_set(folder)
        sets[name] = arrow.collect_test(encode, videos, args.size, fps, timed, device, logger.info)
        results[name] = {
            "folder": os.path.abspath(folder),
            "frames_copy": copy_record(folder),
            "fps": fps,
            **arrow.score(probe, sets[name], seed=args.seed),
        }
        features[f"{name}_forward"] = sets[name]["forward"].numpy().astype(np.float32)
        features[f"{name}_backward"] = sets[name]["backward"].numpy().astype(np.float32)
        features[f"{name}_names"] = np.array(sets[name]["names"])
        accuracy, told = results[name]["accuracy"], results[name]["timing"]
        twins = results[name]["videos_that_are_another_backward"]
        if twins:
            logger.info(
                f"{name}: {twins} of {accuracy['videos']} videos are another one backward; "
                "without a codec they score 0.5 whatever the probe"
            )
        forward, backward = results[name]["called_forward_when_forward"], results[name]["called_forward_when_backward"]
        logger.info(
            f"{name}: {100 * accuracy['value']:.1f}% [{100 * accuracy['low']:.1f}, {100 * accuracy['high']:.1f}] "
            f"of {accuracy['videos']} videos; called forward {100 * forward:.0f}% of the clips played forward "
            f"and {100 * backward:.0f}% of those played backward"
            + ("" if not timed or told["inside_trained_range"] else "  (times outside what training drew)")
        )
        if timed and told["largest_time_adjustment_s"] > 1e-6:
            logger.info(
                f"{name}: frames unevenly spaced; both ways of playing are told the same times, up to "
                f"{1000 * told['largest_time_adjustment_s']:.1f} ms from a frame's true time"
            )
    differences = {}
    for first, second in contrasts:
        differences[f"{first} - {second}"] = arrow.contrast(probe, sets[first], sets[second], seed=args.seed)
        d = differences[f"{first} - {second}"]
        logger.info(
            f"{first} minus {second}: {100 * d['value']:+.1f} points [{100 * d['low']:+.1f}, {100 * d['high']:+.1f}]"
            + ("" if d["paired"] else "  (not the same videos: unpaired)")
        )
    orders = {}
    names = [name for name, _, _ in tests]
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            order = arrow.stored_order(sets[first], sets[second])
            if order is None:
                continue
            orders[f"{first} / {second}"] = order
            if order["reversed"] > 0:
                logger.info(
                    f"CHECK: {order['reversed']} of {sum(order.values())} videos of {second} are stored in the "
                    f"reverse order of {first}: for them forward and backward are swapped"
                )
    report = {
        "settings": {
            "checkpoint": args.checkpoint if args.run else None,
            "dtype": args.dtype,
            "size": args.size,
            "clip_frames": arrow.CLIP_FRAMES,
            "train_spacings_asked_s": list(args.train_spacing_s),
            "clip_step_frames": args.clip_step,
            "strengths": list(arrow.STRENGTHS),
            "bootstrap_draws": 1000,
            "takes_frame_times": timed,
            "seed": args.seed,
            **geometry,
        },
        "train": source,
        "probe": {
            key: probe[key] for key in ("strength", "validation_loss", "validation_accuracy", "examples", "videos")
        },
        "tests": results,
        "contrasts": differences,
        "stored_order": orders,
        "seconds": time.time() - start,
    }
    path = write_report(args, "arrow", f"{stem}_{args.tag}", without_nan(report))
    np.savez_compressed(path.replace(".json", "_features.npz"), **features)
    return report


# --------------------------------------------------------------------------- #
# C1
# --------------------------------------------------------------------------- #


def run_timescale(args, open_video=timescale.open_with_decord):
    encoder, geometry, stem, device = load_encoder(args, args.size)
    weight = video_embedding_weight(encoder)
    paths = timescale.read_video_list(args.videos)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(paths))
    rows = {"clip": [], "dup": [], "frames": [], "pixels": []}
    strides, videos, energy = [], [], {s: [] for s in timescale.STRIDES}
    used, skipped, rates = 0, 0, []
    for index in order:
        if used == args.n_videos:
            break
        try:
            clips, fps = timescale.stride_clips(
                paths[index], n_frames=args.frames, size=args.size, rng=rng, open_video=open_video
            )
        except Exception as error:  # an unreadable file must not end the run
            logger.info(f"skipped {paths[index]}: {error}")
            skipped += 1
            continue
        if clips is None:
            skipped += 1
            continue
        for stride, clip in clips.items():
            variants = timescale.clip_feature_variants(
                encoder,
                clip,
                geometry["tubelet_size"],
                args.batch_size,
                tracking.DTYPES[args.dtype],
                device,
                interval_s=stride / fps,
            )
            for name, feature in variants.items():
                rows[name].append(feature)
            rows["pixels"].append(timescale.pixel_statistics(clip))
            strides.append(stride)
            videos.append(int(index))
            if weight is not None:
                energy[stride].append(
                    timescale.term_energy(weight, stimuli.normalize(clip.to(device)))
                )
        used += 1
        rates.append(fps)
        if used % 20 == 0:
            logger.info(f"{used}/{args.n_videos} videos")
    if used < 10:
        raise SystemExit(f"only {used} usable videos ({skipped} skipped); need at least 10")

    report = {
        "settings": {
            "videos": used,
            "skipped": skipped,
            "frames": args.frames,
            "size": args.size,
            "strides": list(timescale.STRIDES),
            "frame_rates": sorted(set(round(r, 2) for r in rates)),
            "seed": args.seed,
            **geometry,
        },
        "stride_from": {},
    }
    logger.info(f"{used} videos, frame rates {report['settings']['frame_rates']}, {skipped} skipped")
    logger.info(f"{'features':>10} | {'accuracy':>22} | {'log2 stride error, octaves':>28} (training mean)")
    for name in ("pixels", "frames", "dup", "clip"):
        if not rows[name]:
            continue
        result = timescale.stride_report(np.stack(rows[name]), strides, videos, seed=args.seed)
        report["stride_from"][name] = result
        acc, octaves = result["accuracy"], result["log2_stride_error_octaves"]
        logger.info(
            f"{name:>10} | {100 * acc['value']:5.1f}% [{100 * acc['low']:4.1f},{100 * acc['high']:5.1f}] | "
            f"{octaves['value']:6.2f} [{octaves['low']:4.2f},{octaves['high']:5.2f}]"
            f"         ({result['log2_stride_error_octaves_of_training_mean']:.2f})"
        )
    logger.info(f"chance: {100 / len(timescale.STRIDES):.1f}%")
    if weight is not None:
        report["embedding_term_variance"] = {}
        logger.info("variance of the embedding's two terms on these clips:")
        for stride, pairs in energy.items():
            average = float(np.mean([p[0] for p in pairs]))
            difference = float(np.mean([p[1] for p in pairs]))
            report["embedding_term_variance"][str(stride)] = {
                "average_term": average,
                "difference_term": difference,
                "ratio": difference / average,
            }
            logger.info(
                f"  stride {stride:2d}: difference term / average term = {difference / average:.4f}"
            )
    report = without_nan(report)
    write_report(args, "timescale", stem, report)
    return report


# --------------------------------------------------------------------------- #
# C2
# --------------------------------------------------------------------------- #


def run_tracking(args):
    encoder, geometry, stem, device = load_encoder(args, args.short_side)
    cfg = tracking.resolve_config(
        {
            "experiment": {
                "feature_mode": "clip",
                "dtype": args.dtype,
                "data": {"davis_root": args.davis, "split": args.split, "short_side": args.short_side},
            }
        }
    )
    cfg.update(geometry)
    has_image = getattr(encoder, "patch_embed_img", None) is not None and args.released is not None
    codes = args.formats.split(",") if args.formats else list(formats.FORMATS)
    sequences = read_sequences(args.davis, args.split)
    if args.sequences:
        wanted = args.sequences.split(",")
        missing = sorted(set(wanted) - set(sequences))
        if missing:
            raise SystemExit(f"not in the {args.split} split: {missing}")
        sequences = wanted

    settings = {**cfg, "fps": args.fps, "sequences": sequences}
    path = os.path.join(args.out, f"g0_tracking_{stem}.json")
    results = {}
    if os.path.exists(path) and not args.fresh:
        # a format takes minutes to half an hour: keep what an earlier,
        # interrupted call finished, if it was scored under the same settings
        with open(path, "r") as f:
            earlier = json.load(f)
        if earlier.get("settings") == json.loads(json.dumps(settings)):
            results = {code: row for code, row in earlier["formats"].items() if code in codes}
            if results:
                logger.info(f"kept from {path}: {sorted(results)}")
    for code in codes:
        if code not in formats.FORMATS:
            raise SystemExit(f"unknown format {code!r}; known: {sorted(formats.FORMATS)}")
        if code in results:
            continue
        fmt = formats.FORMATS[code]
        ok, reason = formats.supported(
            fmt,
            geometry["tubelet_size"],
            has_image,
            formats.can_rescale_time(encoder),
            getattr(encoder, "takes_frame_times", False),
        )
        if not ok:
            logger.info(f"{code} skipped: {reason}")
            continue
        stats, clamped, start, records = {}, [], time.time(), []

        def feature_fn(model, frames, settings, fmt=fmt, stats=stats):
            return formats.tracking_features(
                model,
                frames,
                fmt,
                patch_size=settings["patch_size"],
                tubelet_size=settings["tubelet_size"],
                fps=args.fps,
                frames_per_clip=settings["frames_per_clip"],
                batch_size=settings["batch_size"],
                sliding_batch_size=args.sliding_batch_size,
                autocast_dtype=tracking.DTYPES[settings["dtype"]],
                stats=stats,
            )

        for i, sequence in enumerate(sequences):
            rows = tracking.evaluate_sequence(encoder, args.davis, sequence, device, cfg, feature_fn)
            records.extend(rows)
            clamped.append(stats.get("clamped_share", 0.0))
            if rows:
                jf = np.mean([(r["J"] + r["F"]) / 2 for r in rows])
                logger.info(f"{code} [{i + 1}/{len(sequences)}] {sequence}: J&F {100 * jf:.1f}")
        summary = tracking.summarize(records)
        results[code] = {
            "summary": fmt.summary,
            "time_scale": stats.get("time_scale", 1.0),
            "clamped_share": float(np.mean(clamped)) if clamped else 0.0,
            "seconds": time.time() - start,
            "scores": summary,
            "per_object": records,
        }
        overall = summary["all"]
        logger.info(
            f"{code} ({fmt.summary}): J&F {100 * overall['J&F']:.1f}  J {100 * overall['J']:.1f}  "
            f"F {100 * overall['F']:.1f}  [{time.time() - start:.0f} s, "
            f"clamped {100 * results[code]['clamped_share']:.0f}%]"
        )
        write_report(
            args,
            "tracking",
            stem,
            without_nan({"settings": settings, "formats": results, "contrasts": []}),
        )

    results = {code: results[code] for code in codes if code in results}
    report = without_nan({"settings": settings, "formats": results, "contrasts": contrasts(results)})
    logger.info("")
    logger.info(f"{'format':>6} | {'J&F':>5} | {'small':>5} {'medium':>6} {'large':>5} | fed as")
    for code, row in results.items():
        sizes = [
            f"{100 * row['scores']['by_size'][k]['J&F']:.1f}" if row["scores"]["by_size"][k] else "-"
            for k in ("small", "medium", "large")
        ]
        logger.info(
            f"{code:>6} | {100 * row['scores']['all']['J&F']:5.1f} | "
            f"{sizes[0]:>5} {sizes[1]:>6} {sizes[2]:>5} | {row['summary']}"
        )
    logger.info("")
    logger.info("differences (first minus second), 95% interval over videos:")
    for row in report["contrasts"]:
        logger.info(
            f"  {row['a']} - {row['b']}: {row['difference']:+5.1f} [{row['low']:+5.1f}, {row['high']:+5.1f}]"
            f"  {row['isolates']}"
        )
    write_report(args, "tracking", stem, report)
    return report


def contrasts(results, n_boot=2000, seed=0):
    """Paired J&F differences between formats, in points, with an interval
    from resampling videos.  One fixed checkpoint, so that interval is the
    right one: there is no training variance in it to miss."""

    def scores(code):
        return {(r["sequence"], r["object"]): 50.0 * (r["J"] + r["F"]) for r in results[code]["per_object"]}

    pairs = list(formats.CONTRASTS)
    others = [code for code in results if code != "F0"]
    if "F0" in results and others:
        best = max(others, key=lambda code: results[code]["scores"]["all"]["J&F"])
        pairs.append((best, "F0", "the best format with temporal input against none"))
    out = []
    for a, b, isolates in pairs:
        if a not in results or b not in results:
            continue
        score_a, score_b = scores(a), scores(b)
        keys = sorted(score_a)
        diff = np.array([score_a[k] - score_b[k] for k in keys])
        videos = np.array([k[0] for k in keys])
        interval = probes.group_bootstrap(lambda pick: float(diff[pick].mean()), videos, n_boot, seed)
        out.append(
            {
                "a": a,
                "b": b,
                "isolates": isolates,
                "difference": interval["value"],
                "low": interval["low"],
                "high": interval["high"],
                "objects": len(keys),
                "videos": interval["groups"],
            }
        )
    return out


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="part", required=True)

    def common(p):
        p.add_argument("--run", help="pre-training run folder")
        p.add_argument("--released", help="a released V-JEPA 2.1 file")
        p.add_argument("--levjepa", help="folder of a downloaded LeVJEPA model")
        p.add_argument("--levjepa-weights", help="with --levjepa: weights app/rate_views/stage_d.py trained from it")
        p.add_argument("--checkpoint", default="latest.pth.tar", help="with --run")
        p.add_argument("--random-init", action="store_true", help="with --run: untrained weights")
        p.add_argument("--out", required=True, help="folder for the result file")
        p.add_argument("--dtype", default="float32", choices=sorted(tracking.DTYPES))
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("weights", help="part A")
    common(p)
    p.set_defaults(fn=run_weights)

    p = sub.add_parser("synthetic", help="part B")
    common(p)
    p.add_argument("--davis", required=True, help="DAVIS root: source of images and objects")
    p.add_argument("--split", default="train", help="DAVIS split the sources come from")
    p.add_argument("--families", default="pan,object")
    p.add_argument("--scenes", type=int, default=240)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--tokens", type=int, default=8, help="tokens kept per clip")
    p.add_argument("--object-size", type=int, help="object's long side, px (default 0.375 x size)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--interval", type=float, help="seconds between sampled frames, for an encoder that takes frame times"
    )
    p.set_defaults(fn=run_synthetic)

    p = sub.add_parser("velocity", help="G1: one velocity readout for several sampling intervals")
    common(p)
    p.add_argument("--davis", required=True, help="DAVIS root: source of images and objects")
    p.add_argument("--split", default="train", help="DAVIS split the sources come from")
    p.add_argument("--families", default="pan,object")
    p.add_argument("--scenes", type=int, default=120)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--tokens", type=int, default=8, help="tokens kept per clip")
    p.add_argument("--static", type=int, default=4, help="static clips per scene and interval")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--object-size", type=int, help="object's long side, px (default 0.375 x size)")
    p.set_defaults(fn=run_velocity)

    p = sub.add_parser("clockcurve", help="the response to the time told, by how far a rendered pair moves")
    common(p)
    p.add_argument("--davis", required=True, help="DAVIS root: source of images and objects")
    p.add_argument("--split", default="train", help="DAVIS split the sources come from")
    p.add_argument("--families", default="pan,object")
    p.add_argument("--scenes", type=int, default=240)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--tokens", type=int, default=4, help="tokens kept per pair")
    p.add_argument("--static", type=int, default=4, help="still pairs per scene")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--object-size", type=int, help="object's long side, px (default 0.375 x size)")
    p.set_defaults(fn=run_clockcurve)

    p = sub.add_parser("realvideo", help="R1 and R2 of EVAL_PROTOCOL.md")
    common(p)
    p.add_argument("--teacher", required=True, help="the released V-JEPA 2.1 file the run started from")
    p.add_argument("--davis", required=True, help="DAVIS root")
    p.add_argument("--fit-split", default="train")
    p.add_argument("--test-split", default="val")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32, help="teacher pairs per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos of each split (a quick check)")
    p.add_argument("--tag", help="added to the names of the files written; needed for a copy of DAVIS")
    p.add_argument("--alone", action="store_true", help="feed each token by itself: two frames and their times")
    p.add_argument("--stride", type=int, default=realvideo.TOKEN_STRIDE, help="frames between the tokens of a clip")
    p.add_argument("--tokens-per-clip", type=int, default=realvideo.N_TOKENS)
    p.set_defaults(fn=run_realvideo)

    p = sub.add_parser("reanalyse", help="R1 and R2 again on parts of the test set, from a saved _tokens.npz")
    p.add_argument("--tokens", required=True, help="g0_realvideo_<model>_tokens.npz of a realvideo run")
    p.add_argument("--videos-file", help="names of the videos of a subset, one per line: scored apart from the rest")
    p.add_argument("--davis", help="DAVIS root, to count frames: needed for the parts by place with an older file")
    p.add_argument("--tag", required=True, help="added to the name of the file written, e.g. davis2016")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_reanalyse)

    p = sub.add_parser("clocksign", help="V0, S1 and S2 of EVAL_PROTOCOL.md: the sign of the clock")
    common(p)
    p.add_argument("--teacher", required=True, help="the released V-JEPA 2.1 file the run started from")
    p.add_argument("--davis", required=True, help="DAVIS root")
    p.add_argument("--fit-split", default="train")
    p.add_argument("--test-split", default="val")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32, help="teacher pairs per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos of each split (a quick check)")
    p.add_argument("--tag", help="added to the names of the files written; needed for a copy of DAVIS")
    p.set_defaults(fn=run_clocksign)

    p = sub.add_parser("pointtrack", help="R3 of EVAL_PROTOCOL.md: a readout of motion against human point tracks")
    common(p)
    p.add_argument(
        "--tapvid",
        required=True,
        help="tapvid_davis.pkl (read with the restricted loader of tapvid.py), or a folder `tapvid.py --unpack` wrote",
    )
    p.add_argument(
        "--every",
        type=int,
        default=1,
        help="use only the labels that start at a multiple of this many frames (1: all of them)",
    )
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16, help="checked against the encoder once it is loaded")
    p.add_argument("--batch-size", type=int, default=8, help="clips per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the names of the files written")
    p.add_argument(
        "--point-order",
        choices=("xy", "yx"),
        help="which of a point's two numbers is x: only used when the check on the pixels cannot tell",
    )
    p.add_argument(
        "--partitions",
        type=int,
        default=0,
        help="analyse the lone tokens again for this many other ways of dealing the videos into folds",
    )
    p.add_argument(
        "--false-clock",
        action="store_true",
        help="lone tokens only, fed again told every number of frames from 1 to 6: does the encoder convert by its clock",
    )
    p.add_argument(
        "--layouts",
        nargs="+",
        choices=pointtrack.EVERY_LAYOUT,
        help="how the token is shown (default: clip alone); past is the token last in a clip at an even frame rate",
    )
    p.add_argument(
        "--anchor",
        choices=pointtrack.ANCHORS,
        default="first",
        help="the frame the pairs of a label share: first, (s, s + pair), or last, (s - pair, s), for an encoder "
        "whose token describes its own frame from that frame and earlier ones",
    )
    p.add_argument(
        "--through-map",
        choices=("saved", "random"),
        help="with --levjepa-weights: read every token through the linear map stage D's terms acted on (saved), "
        "or through a map of that shape no loss trained, drawn by --seed (random)",
    )
    p.add_argument("--past-tokens", type=int, default=pointtrack.PAST_TOKENS, help="tokens of the past clip")
    p.add_argument(
        "--past-stride",
        type=int,
        default=pointtrack.PAST_STRIDE,
        help="frames between the tokens of the past clip, in pairs: 2 is an even frame rate, 1 shows each frame "
        "twice, 0 puts the frames before the last two at uneven gaps",
    )
    p.add_argument(
        "--from-frame", type=int,
        help="labels at this frame or later only: 30 gives even clips of 4 frames the rows that uneven ones have",
    )  # fmt: skip
    p.add_argument("--fps", type=float, help="frames a second of the videos (default: 24)")
    p.add_argument("--pairs", type=int, nargs="+", help="frames between the two shown (default: 1 2 4 6)")
    p.add_argument("--label-frames", type=int, help="frames the label is the move over, one of the pairs (default: 6)")
    p.set_defaults(fn=run_pointtrack)

    p = sub.add_parser("pointtrack-reach", help="how far a point can move before a token loses which way (reach.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=1, help="as for pointtrack: labels that start at every Nth frame")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument("--anchor", choices=pointtrack.ANCHORS, default="first", help="as for pointtrack")
    p.set_defaults(fn=run_pointtrack_reach)

    p = sub.add_parser("pointtrack-follow", help="following things by their look: path, match and memory (follow.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=12, help="starts of the path and labels of the match: every Nth frame")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32, help="frames per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument("--no-pixels", action="store_true", help="leave out the match by pixels: it is no encoder's")
    p.set_defaults(fn=run_pointtrack_follow, anchor="last")  # the rows of `pointtrack-reach --anchor last`

    p = sub.add_parser(
        "pointtrack-ahead", help="is a thing, and its look, where its velocity says it will be?  (ahead.py)"
    )
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=12, help="the frames from which is foreseen: every Nth")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32, help="frames per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument("--no-pixels", action="store_true", help="no match by pixels: `both` is then the tokens' alone")
    p.add_argument("--path-from", help="how things move, from a file `..._path.npz` this wrote; else from the others")
    p.set_defaults(fn=run_pointtrack_ahead, anchor="last")

    p = sub.add_parser("pointtrack-hidden", help="is a thing in the token of a place that is covered?  (hidden.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=4, help="the last frames of the clips: every Nth")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32, help="clips per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--fps", type=float, help="frames a second of the videos (default: 24)")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.set_defaults(fn=run_pointtrack_hidden, anchor="last")

    p = sub.add_parser("pointtrack-future", help="where a point goes next, at frame rates not trained on (future.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--trained", type=int, default=future.TRAINED, help="the gap the network is fitted at, in frames")
    p.add_argument("--tokens", help="fit on the `..._tokens.npz` an earlier run kept, and load no encoder")
    p.add_argument("--tracks-only", action="store_true", help="the references from the tracks alone, no encoder")
    p.add_argument("--layout", choices=("alone", pointtrack.PAST), default="alone", help="pairs, or the end of a clip")
    p.add_argument("--past-tokens", type=int, default=2, help="with --layout past: pairs of frames in the clip")
    p.add_argument("--past-stride", type=int, default=2, help="as for pointtrack; 0: older gaps are drawn, uneven")
    p.add_argument("--every", type=int, default=1, help="labels at every Nth frame")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8, help="clips per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.set_defaults(fn=run_pointtrack_future, anchor="last")

    p = sub.add_parser("pointtrack-match", help="the same motion at another frame rate, with no reader (match.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--tokens", help="match the `..._tokens.npz` this or pointtrack-future kept, and load no encoder")
    p.add_argument("--every", type=int, default=1, help="labels at every Nth frame")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8, help="clips per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--fps", type=float, help="frames a second of the videos (default: 24)")
    p.add_argument("--pairs", type=int, nargs="+", help="frames between the two shown (default: 1 2 4 6)")
    p.add_argument("--label-frames", type=int, help="frames the label is the move over, one of the pairs (default: 6)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.set_defaults(fn=run_pointtrack_match, anchor="last")

    p = sub.add_parser("pointtrack-match-against", help="two encoders' rows of pointtrack-match, held together")
    p.add_argument("rows", help="the `..._rows.npz` of the one")
    p.add_argument("other", help="and of the other, on the same points")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_match_against)

    p = sub.add_parser("pointtrack-pictures", help="what the paper's pictures are drawn from (pictures.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--tokens", required=True, help="the `..._tokens.npz` that pointtrack-future kept of this encoder")
    p.add_argument("--every", type=int, default=1, help="as it was for the tokens")
    p.add_argument("--scenes", type=int, default=6, help="scenes, each of another video, drawn with --seed")
    p.add_argument("--min-points", type=int, default=pointtrack.FIGURE_POINTS, help="moving points of a scene")
    p.add_argument("--map-size", type=int, default=512, help="pixels a side for the picture of the still tokens")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--max-videos", type=int, help="as it was for the tokens")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.set_defaults(fn=run_pointtrack_pictures, anchor="last")

    p = sub.add_parser("pointtrack-future-against", help="two encoders' rows of pointtrack-future, held together")
    p.add_argument("rows", help="the `..._rows.npz` of the one")
    p.add_argument("other", help="and of the other, on the same rows")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_future_against)

    p = sub.add_parser("pointtrack-hidden-against", help="two models' rows of pointtrack-hidden, held together")
    p.add_argument("rows", help="the `..._rows.npz` of the one")
    p.add_argument("other", help="and of the other, on the same videos with the same --every and --seed")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_hidden_against)

    p = sub.add_parser("pointtrack-loop", help="foretell, compare, put right, at looks 1 to 12 frames apart (loop.py)")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--path-from", required=True, help="the file `..._path.npz` that pointtrack-ahead wrote")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32, help="frames per forward pass")
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.set_defaults(fn=run_pointtrack_loop, anchor="last", every=12)

    p = sub.add_parser("pointtrack-still", help="R3, lone tokens: the readouts' answers on points that do not move")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=1, help="as for pointtrack: labels that start at every Nth frame")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the files written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument(
        "--anchor",
        choices=pointtrack.ANCHORS,
        default="first",
        help="the frame the pairs of a label share: first, (s, s + pair), or last, (s - pair, s), for an encoder "
        "whose token describes its own frame from that frame and earlier ones",
    )
    p.add_argument(
        "--frame-means",
        action="store_true",
        help="also split the distance between pairs into the part every token of a frame shares and the rest",
    )
    p.add_argument(
        "--joint",
        action="store_true",
        help="also fit one readout on the four pairs together, not told the pair and told it (log2 of the pair as "
        "an input that is not penalised), and score both on the moving and on the still rows",
    )
    p.add_argument(
        "--save-tokens",
        action="store_true",
        help="also write the tokens of every row (`..._tokens.npz`, float32), for `pointtrack-tasks`; changes no number",
    )
    p.set_defaults(fn=run_pointtrack_still)

    p = sub.add_parser(
        "pointtrack-tasks",
        help="the mixed-frame-rate task from saved tokens: retrieval across pairs, and moving or still: no encoder",
    )
    p.add_argument("tokens", nargs="+", help="the `_tokens.npz` files of `pointtrack-still --save-tokens` runs")
    p.add_argument("--neighbours", type=int, default=acrossrates.NEIGHBOURS)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_tasks)

    p = sub.add_parser("pointtrack-figure", help="one frame of R3 for a figure: the readout's answer on every token")
    common(p)
    p.add_argument("--tapvid", required=True, help="a TAP-Vid file, or a folder `tapvid.py --unpack` wrote")
    p.add_argument("--every", type=int, default=1, help="as for pointtrack: the labels the readouts are fitted on")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument(
        "--min-points",
        type=int,
        default=pointtrack.FIGURE_POINTS,
        help="the frame is drawn among those at which at least this many moving labels start",
    )
    p.add_argument("--video", help="with --frame: this video and frame, in place of the ones drawn with --seed")
    p.add_argument("--frame", type=int)
    p.set_defaults(fn=run_pointtrack_figure)

    p = sub.add_parser(
        "pointtrack-rows", help="the response to a false clock by how far the point moves, from saved rows: no encoder"
    )
    p.add_argument("rows", nargs="+", help="the `_rows.npz` files of `pointtrack --false-clock` runs")
    p.add_argument("--bins", type=int, default=pointtrack.MOTION_BINS, help="parts the rows of a pair are split into")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_rows)

    p = sub.add_parser(
        "pointtrack-distance",
        help="what a readout does when the pair changes, by how far the point moves, from saved rows: no encoder",
    )
    p.add_argument("rows", nargs="+", help="`_rows.npz` files that `pointtrack` runs wrote, each beside its `.json`")
    p.add_argument("--tapvid", help="the tracks the runs were made on, if no longer where the runs say they were")
    p.add_argument(
        "--control", nargs="+", default=[],
        help="`_rows.npz` of models held to be a distance for every point: what they show is not a token's but the "
        "reading's own, and is not read in the others",
    )  # fmt: skip
    p.add_argument("--all-layouts", action="store_true", help="print the tokens less the still frame's too")
    p.add_argument(
        "--fitted",
        type=int,
        nargs="+",
        default=[pointtrack.CANONICAL_FRAMES],
        choices=pointtrack.PAIR_FRAMES,
        help="print the readouts fitted at these pairs (every one is in the file written)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_distance)

    p = sub.add_parser(
        "pointtrack-told", help="R3 with the pair told to the readout, not to the encoder, from saved rows: no encoder"
    )
    p.add_argument("rows", nargs="+", help="the `_rows.npz` files of `pointtrack` or `pointtrack-still` runs")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_pointtrack_told)

    p = sub.add_parser("reference", help="R3 for a perfect code of displacement and of speed: no encoder")
    p.add_argument(
        "--tapvid",
        required=True,
        help="tapvid_davis.pkl (read with the restricted loader of tapvid.py), or a folder `tapvid.py --unpack` wrote",
    )
    p.add_argument(
        "--every",
        type=int,
        default=1,
        help="use only the labels that start at a multiple of this many frames (1: all of them)",
    )
    p.add_argument("--out", required=True, help="folder for the result file")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--floor", type=float, default=pointtrack.REFERENCE_FLOOR, help="px: a shorter move counts as this")
    p.add_argument(
        "--clock",
        action="store_true",
        help="also the response to a false clock of a perfect reading of the move, converted as real tracks teach",
    )
    p.add_argument("--max-videos", type=int, help="first N videos by name (a quick check)")
    p.add_argument("--tag", help="added to the name of the file written")
    p.add_argument("--point-order", choices=("xy", "yx"), help="only used when the check on the pixels cannot tell")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=run_reference)

    p = sub.add_parser("arrow", help="S3 of EVAL_PROTOCOL.md: forward against backward, and the codec's part in it")
    common(p)
    p.add_argument("--tag", required=True, help="names the probe's training source in the file written")
    p.add_argument("--train-davis", help="train the probe on a DAVIS root (frames: no video codec)")
    p.add_argument("--train-split", default="train")
    p.add_argument("--train-videos", help="train the probe on a list of video files (first column: path)")
    p.add_argument("--exclude", help="a list of video files to leave out of --train-videos")
    p.add_argument("--n-videos", type=int, default=500, help="--train-videos: files to read")
    p.add_argument("--clips-per-video", type=int, default=2, help="--train-videos: clips per file")
    p.add_argument("--clip-step", type=int, default=8, help="--train-davis: frames between clip starts")
    p.add_argument(
        "--train-spacing-s", type=float, nargs="+", default=[1.0 / 12.0, 1.0 / 8.0],
        help="times between the frames of a training clip; clips are cut at each (default: 2 and 3 frames at 24 fps, "
        "on either side of AoT-CF's 0.1 s)",
    )  # fmt: skip
    p.add_argument(
        "--test", action="append", required=True, metavar="NAME=FOLDER@FPS",
        help="a folder of videos stored as frames, and the frame rate of the videos they were taken from",
    )  # fmt: skip
    p.add_argument("--contrast", action="append", default=[], metavar="A,B", help="report accuracy on A minus on B")
    p.add_argument("--size", type=int, default=256)
    p.set_defaults(fn=run_arrow)

    p = sub.add_parser("timescale", help="part C1")
    common(p)
    p.add_argument("--videos", required=True, help="video list (first column: path)")
    p.add_argument("--n-videos", type=int, default=200)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.set_defaults(fn=run_timescale)

    p = sub.add_parser("tracking", help="part C2")
    common(p)
    p.add_argument("--davis", required=True, help="DAVIS root")
    p.add_argument("--split", default="val")
    p.add_argument("--short-side", type=int, default=480)
    p.add_argument("--fps", type=float, default=24.0, help="frame rate of the DAVIS frames")
    p.add_argument("--formats", help="comma-separated codes; default: all that apply")
    p.add_argument("--sequences", help="comma-separated subset of the split")
    p.add_argument("--sliding-batch-size", type=int, default=2)
    p.add_argument("--fresh", action="store_true", help="ignore results of an earlier call")
    p.set_defaults(fn=run_tracking)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
