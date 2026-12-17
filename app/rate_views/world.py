# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rendered motion with known speed, for stage A of
V3_STRING/TEACHER_FREE_DESIGN.md.

A scene is a ground texture moving at one steady velocity and, in half of the
scenes, a round object with a texture of its own moving at another.  A frame
can be drawn at any real-valued time, so the gap between two frames is free
and the speed in pixels per second is known for every patch.

Textures are periodic and band-limited and are moved in the Fourier domain,
so a move by a fraction of a pixel is exact: no resampling blur tells the
length of the move.  What a texture looks like is drawn independently of how
fast it moves, so speed cannot be had from the look of one frame.

Everything is drawn on the CPU from a `torch.Generator`: a seed gives the
same scenes on every device.

SIGN CONVENTION
---------------
x to the right, y downwards.  A velocity (vx, vy) moves the CONTENT that way:
at time t the content of time 0 is found (vx * t, vy * t) further on.
"""

import math

import torch

FRAME = 64  # pixels, the side of a frame
CANVAS = 96  # pixels, the period of a texture
SPEEDS = (8.0, 96.0)  # pixels per second, log-uniform: 2 to 24 px in 0.25 s
P_OBJECT = 0.5  # share of scenes with an object
P_STILL_GROUND = 0.5  # among those, share whose ground does not move
RADIUS = (10.0, 18.0)  # pixels, of the object
EDGE = 1.0  # pixels over which the object's rim fades
CUTOFF = 0.25  # cycles per pixel: the textures hold nothing finer
COARSEST = 1.0 / 32.0  # cycles per pixel: nor anything coarser, so a patch looks different once moved a few pixels
COLOUR = 0.25  # spread of the colour a texture has all over, which a move does not change
OBJECT_SHARE = 0.75  # a patch is the object's if at least this much of it is covered
GROUND_SHARE = 0.05  # and the ground's if at most this much is


def textures(n, generator, size=CANVAS, cutoff=CUTOFF, coarsest=COARSEST):
    """[n, 3, size, size] periodic textures with a 1/f spectrum between
    `coarsest` and `cutoff` cycles per pixel, each of unit spread, plus a
    colour of its own.

    Nothing coarser than `coarsest`: a texture whose look barely changes
    under a move can be predicted a horizon ahead without knowing the move,
    and the prediction term would then ask for no motion (the first pilot of
    stage A, 2026-12-17)."""
    fy = torch.fft.fftfreq(size)[:, None]
    fx = torch.fft.rfftfreq(size)[None, :]
    radius = torch.sqrt(fx**2 + fy**2)
    kept = (radius >= coarsest) & (radius <= cutoff)
    weight = torch.where(kept, 1.0 / radius.clamp_min(1.0 / size), torch.zeros(()))
    noise = torch.randn((n, 3, size, size), generator=generator)
    picture = torch.fft.irfft2(torch.fft.rfft2(noise) * weight, s=(size, size))
    picture = picture / picture.flatten(1).std(dim=1)[:, None, None, None]
    colour = COLOUR * torch.randn((n, 3, 1, 1), generator=generator)
    return 0.8 * picture + colour


def moved(spectrum, shift):
    """The texture whose spectrum [n, 3, S, S // 2 + 1] is given, with its
    content moved by `shift` [n, 2] (x, y) pixels.  Exact for any real shift."""
    size = spectrum.shape[-2]
    fy = torch.fft.fftfreq(size)[None, :, None]
    fx = torch.fft.rfftfreq(size)[None, None, :]
    phase = -2.0 * math.pi * (fx * shift[:, 0, None, None] + fy * shift[:, 1, None, None])
    return torch.fft.irfft2(spectrum * torch.polar(torch.ones_like(phase), phase)[:, None], s=(size, size))


def _velocity(n, generator, speeds):
    low, high = (math.log(s) for s in speeds)
    speed = torch.exp(low + (high - low) * torch.rand(n, generator=generator))
    angle = 2.0 * math.pi * torch.rand(n, generator=generator)
    return torch.stack([speed * angle.cos(), speed * angle.sin()], dim=1)


def draw_scenes(n, generator, speeds=SPEEDS, p_object=P_OBJECT, p_still_ground=P_STILL_GROUND, frame=FRAME):
    """`n` scenes.  A scene without an object always has a moving ground."""
    has_object = torch.rand(n, generator=generator) < p_object
    still = has_object & (torch.rand(n, generator=generator) < p_still_ground)
    ground_velocity = _velocity(n, generator, speeds) * (~still)[:, None]
    low, high = RADIUS
    return {
        "ground": torch.fft.rfft2(textures(n, generator)),
        "object": torch.fft.rfft2(textures(n, generator)),
        "ground_velocity": ground_velocity,
        "object_velocity": _velocity(n, generator, speeds),
        "has_object": has_object,
        # where the object's centre is at time 0: inside the frame, a radius from its edge at most
        "centre": low + (frame - 2 * low) * torch.rand((n, 2), generator=generator),
        "radius": low + (high - low) * torch.rand(n, generator=generator),
        "frame": frame,
    }


def take(scenes, index):
    """The scenes picked by `index` (a mask or a list of indices)."""
    return {key: value if key == "frame" else value[index] for key, value in scenes.items()}


def coverage(scenes, time):
    """[n, frame, frame] how much of each pixel the object covers at `time` [n]."""
    frame = scenes["frame"]
    at = scenes["centre"] + scenes["object_velocity"] * time[:, None]
    ys, xs = torch.meshgrid(torch.arange(frame) + 0.5, torch.arange(frame) + 0.5, indexing="ij")
    distance = torch.sqrt((xs[None] - at[:, 0, None, None]) ** 2 + (ys[None] - at[:, 1, None, None]) ** 2)
    inside = torch.sigmoid((scenes["radius"][:, None, None] - distance) / EDGE)
    return inside * scenes["has_object"][:, None, None]


def render(scenes, times):
    """Frames of every scene at `times` [n, T] seconds: [n, 3, T, frame, frame]."""
    frame = scenes["frame"]
    frames = []
    for t in range(times.shape[1]):
        time = times[:, t]
        ground = moved(scenes["ground"], scenes["ground_velocity"] * time[:, None])[..., :frame, :frame]
        thing = moved(scenes["object"], scenes["object_velocity"] * time[:, None])[..., :frame, :frame]
        cover = coverage(scenes, time)[:, None]
        frames.append(cover * thing + (1.0 - cover) * ground)
    return torch.stack(frames, dim=2)


def patch_labels(scenes, time, patch):
    """What each patch of the frame at `time` [n] holds.

    Returns (velocity [n, P, 2] in pixels per second, kind [n, P]): kind 1
    for a patch of the object, 0 for a patch of the ground, -1 for a patch
    that holds some of both, whose velocity is given as zero and is to be
    left out.  Patches in row-major order, as an encoder's tokens.
    """
    grid = scenes["frame"] // patch
    cover = coverage(scenes, time)
    share = cover.reshape(-1, grid, patch, grid, patch).mean(dim=(2, 4)).reshape(-1, grid * grid)
    kind = torch.full(share.shape, -1, dtype=torch.long)
    kind[share >= OBJECT_SHARE] = 1
    kind[share <= GROUND_SHARE] = 0
    velocity = torch.zeros(share.shape + (2,))
    velocity = torch.where((kind == 1)[..., None], scenes["object_velocity"][:, None], velocity)
    velocity = torch.where((kind == 0)[..., None], scenes["ground_velocity"][:, None], velocity)
    return velocity, kind
