# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic clips with known motion, for the input-format study (part B).

A frame can be drawn at any real-valued time: a renderer takes the content's
displacement for every frame, in pixels, and resamples bilinearly.  There is
no motion blur.

TWO FAMILIES
------------
  pan     a window moving over one still image (extended by reflection), so
          every token has the same displacement;
  object  one cut-out object moving over a static background.

DISPLACEMENT, NOT VELOCITY
--------------------------
Frame i shows the content displaced by `times[i] * d`, where d is the
displacement per sampled frame.  A velocity v sampled at interval D gives
d = v * D, so two (v, D) pairs with the same product give the same clip
exactly.  Nothing here can therefore say anything about velocity in physical
units; see V3_STRING/G0_DESIGN.md section 2.

SIGN CONVENTION
---------------
x to the right, y downwards, as in image arrays.  A displacement (dx, dy)
moves the CONTENT by that much, so a pan of (+3, 0) shows what was 3 px to
the left before.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISPLACEMENTS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # px per sampled frame
N_DIRECTIONS = 8
FORMATS = ("R", "U", "X")


def format_times(fmt, n_frames, tubelet_size):
    """Time of every FED frame, in sampled-frame units.

    R  real pairs: 0, 1, 2, ...
    U  duplicated pairs: 0, 0, 2, 2, ...  Same token times as R; the two
       frames of a tubelet are the same instant, so its temporal-difference
       term is zero.
    X  R reversed in time.
    """
    times = torch.arange(n_frames, dtype=torch.float32)
    if fmt == "R":
        return times
    if fmt == "U":
        return torch.div(times, tubelet_size, rounding_mode="floor") * tubelet_size
    if fmt == "X":
        return times.flip(0)
    raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")


def direction(index, n_directions=N_DIRECTIONS):
    """Unit vector and angle (radians) of direction `index`."""
    angle = 2 * math.pi * index / n_directions
    return (math.cos(angle), math.sin(angle)), angle


def _window_grid(top_left, size, source_hw):
    """grid_sample grid for `size` x `size` windows whose top-left corners are
    at `top_left` [T, 2] (x, y; real-valued) in a source of `source_hw`."""
    height, width = source_hw
    steps = torch.arange(size, dtype=torch.float32, device=top_left.device)
    xs = top_left[:, 0, None] + steps[None]  # [T, size]
    ys = top_left[:, 1, None] + steps[None]
    grid_x = (2 * xs + 1) / width - 1  # pixel centres, align_corners=False
    grid_y = (2 * ys + 1) / height - 1
    return torch.stack(
        [grid_x[:, None, :].expand(-1, size, -1), grid_y[:, :, None].expand(-1, -1, size)],
        dim=-1,
    )


def render_pan(image, offsets, size, origin=(0.0, 0.0)):
    """A `size` px window over `image` [3, H, W]; the content is displaced by
    `offsets` [T, 2] px.  Returns [3, T, size, size].

    The image is extended by reflection, so any displacement is valid.
    """
    offsets = torch.as_tensor(offsets, dtype=torch.float32, device=image.device)
    top_left = torch.tensor(origin, dtype=torch.float32, device=image.device) - offsets
    grid = _window_grid(top_left, size, image.shape[-2:])
    frames = F.grid_sample(
        image[None].expand(len(offsets), -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )
    return frames.permute(1, 0, 2, 3)


def render_object(background, obj_rgb, obj_alpha, positions):
    """`obj_rgb` [3, h, w] with opacity `obj_alpha` [1, h, w], its top-left
    corner at `positions` [T, 2] (x, y; real-valued), over the static
    `background` [3, S, S].

    Returns (clip [3, T, S, S], opacity of the object in each frame [T, S, S]).
    """
    size = background.shape[-1]
    positions = torch.as_tensor(positions, dtype=torch.float32, device=background.device)
    # the canvas pixel (u, v) shows the object's pixel (u - px, v - py)
    grid = _window_grid(-positions, size, obj_rgb.shape[-2:])
    layers = torch.cat([obj_rgb, obj_alpha], dim=0)[None].expand(len(positions), -1, -1, -1)
    sampled = F.grid_sample(
        layers, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    rgb, alpha = sampled[:, :3], sampled[:, 3:]
    frames = alpha * rgb + (1 - alpha) * background[None]
    return frames.permute(1, 0, 2, 3), alpha[:, 0]


def normalize(clip):
    """[0, 1] RGB [..., 3, T, H, W] -> ImageNet-normalised, as the encoders expect."""
    mean = torch.tensor(IMAGENET_MEAN, device=clip.device).view(3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=clip.device).view(3, 1, 1, 1)
    return (clip - mean) / std


def object_tokens(alpha, patch_size, tubelet_size, threshold=0.5):
    """Which tokens the object covers: [T / tubelet, S / patch, S / patch]
    bool, true where at least `threshold` of the patch is object in the
    tubelet's FIRST frame."""
    coverage = F.avg_pool2d(alpha[::tubelet_size][:, None], patch_size)[:, 0]
    return coverage >= threshold


def pan_clip(image, d, direction_index, fmt, n_frames, size, tubelet_size, origin):
    """One pan clip, [3, T, size, size] in [0, 1]."""
    (ux, uy), _ = direction(direction_index)
    times = format_times(fmt, n_frames, tubelet_size).to(image.device)
    offsets = times[:, None] * torch.tensor([d * ux, d * uy], device=image.device)
    return render_pan(image, offsets, size, origin)


def object_clip(
    background, obj_rgb, obj_alpha, d, direction_index, fmt, n_frames, tubelet_size, centre
):
    """One object clip and the object's opacity per frame.

    The object's centre passes `centre` (x, y) at the middle of the clip, so
    it is on the canvas for as many frames as its speed allows.
    """
    (ux, uy), _ = direction(direction_index)
    times = format_times(fmt, n_frames, tubelet_size).to(background.device)
    travelled = (times - (n_frames - 1) / 2)[:, None] * torch.tensor(
        [d * ux, d * uy], device=background.device
    )
    half = torch.tensor(
        [obj_rgb.shape[-1] / 2, obj_rgb.shape[-2] / 2], device=background.device
    )
    positions = torch.tensor(centre, dtype=torch.float32, device=background.device) - half + travelled
    return render_object(background, obj_rgb, obj_alpha, positions)


# --------------------------------------------------------------------------- #
# sources and scenes
# --------------------------------------------------------------------------- #


def cut_object(image, mask, long_side=96):
    """Crop the object's bounding box out of `image` [3, H, W] with its
    `mask` [H, W] (bool), and resize so the longer side is `long_side`.
    Returns (rgb [3, h, w], alpha [1, h, w])."""
    rows = torch.where(mask.any(dim=1))[0]
    cols = torch.where(mask.any(dim=0))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    rgb = image[:, top:bottom, left:right]
    alpha = mask[None, top:bottom, left:right].float()
    scale = long_side / max(bottom - top, right - left)
    new_hw = (max(1, round((bottom - top) * scale)), max(1, round((right - left) * scale)))
    rgb = F.interpolate(rgb[None], size=new_hw, mode="bilinear", align_corners=False)[0]
    alpha = F.interpolate(alpha[None], size=new_hw, mode="bilinear", align_corners=False)[0]
    return rgb, alpha


def load_davis_sources(
    davis_root, split="train", frames_per_sequence=3, min_object_area=0.01, object_long_side=96
):
    """Still images and cut-out objects from DAVIS 2017.

    Returns a list of {"sequence", "images": [[3, H, W] in [0, 1], ...],
    "object": (rgb, alpha) or None}.  The object is the largest one of the
    first frame, kept if it covers at least `min_object_area` of the frame,
    and resized so its longer side is `object_long_side` px.
    """
    from PIL import Image

    from evals.video_tracking_frozen.davis import (
        read_annotation,
        read_sequences,
        sequence_files,
    )

    def read_image(path):
        pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).permute(2, 0, 1)

    sources = []
    for sequence in read_sequences(davis_root, split):
        frame_paths, mask_paths = sequence_files(davis_root, sequence)
        picks = np.unique(np.linspace(0, len(frame_paths) - 1, frames_per_sequence).round().astype(int))
        images = [read_image(frame_paths[i]) for i in picks]
        ids = torch.from_numpy(read_annotation(mask_paths[0]).astype(np.int64))
        obj = None
        if int(ids.max()) > 0:
            areas = [(float((ids == k).float().mean()), k) for k in range(1, int(ids.max()) + 1)]
            area, largest = max(areas)
            if area >= min_object_area:
                obj = cut_object(images[0], ids == largest, object_long_side)
        sources.append({"sequence": sequence, "images": images, "object": obj})
    return sources


def make_scenes(sources, n_scenes, size, train_share=2 / 3, seed=0, n_static=8):
    """Draw `n_scenes` scenes.  A scene fixes a background image, a window
    position, an object and where the object crosses the canvas.

    Sources are split by SEQUENCE into train and test first, and a scene only
    combines sources of its own side, so no image or object is on both sides.
    Returns a list of dicts.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sources))
    n_train = max(1, min(len(sources) - 1, round(train_share * len(sources))))
    sides = {"train": order[:n_train], "test": order[n_train:]}
    n_test_scenes = max(1, round(n_scenes * (1 - train_share)))
    scenes = []
    for side, count in (("train", n_scenes - n_test_scenes), ("test", n_test_scenes)):
        with_object = [i for i in sides[side] if sources[i]["object"] is not None]
        for _ in range(count):
            background = int(rng.choice(sides[side]))
            image_index = int(rng.integers(len(sources[background]["images"])))
            height, width = sources[background]["images"][image_index].shape[-2:]
            others = [i for i in with_object if i != background] or with_object
            scenes.append(
                {
                    "id": len(scenes),
                    "split": side,
                    "background": background,
                    "image": image_index,
                    "origin": (
                        float(rng.uniform(0, max(1, width - size))),
                        float(rng.uniform(0, max(1, height - size))),
                    ),
                    # further window positions for the static (d = 0) clips
                    "static_origins": [
                        (
                            float(rng.uniform(0, max(1, width - size))),
                            float(rng.uniform(0, max(1, height - size))),
                        )
                        for _ in range(n_static)
                    ],
                    "object": int(rng.choice(others)) if others else None,
                    "centre": (
                        float(rng.uniform(0.35 * size, 0.65 * size)),
                        float(rng.uniform(0.35 * size, 0.65 * size)),
                    ),
                    "static_centres": [
                        (
                            float(rng.uniform(0.3 * size, 0.7 * size)),
                            float(rng.uniform(0.3 * size, 0.7 * size)),
                        )
                        for _ in range(n_static)
                    ],
                }
            )
    return scenes
