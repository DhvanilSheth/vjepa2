# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parts A and C1 of the input-format study.

A   The video patch embedding in weight space.  Its Conv3d weight
    W [D, 3, 2, 16, 16] splits exactly into a temporal-average filter and a
    temporal-difference filter,

        Ws = (W[:, :, 0] + W[:, :, 1]) / 2,   Wd = (W[:, :, 0] - W[:, :, 1]) / 2,
        token = Ws(xa + xb) + Wd(xa - xb) + bias,

    and `embedding_report` compares the two, and the image tokenizer with Ws.
    `term_energy` measures the two TERMS on real frame pairs, which is what
    matters: frame differences are far smaller than frame sums.

C1  How much real-video features already say about the sampling interval.
    The same videos are sampled at several strides from one start frame;
    `stride_report` asks a linear classifier for the stride.  Baselines that
    use no temporal input of the encoder show how much of that comes from
    frame differences as such, or from single frames.
"""

import numpy as np
import torch
import torch.nn.functional as F

from evals.input_format_study import probes, stimuli
from evals.video_tracking_frozen.eval import encode

STRIDES = (1, 2, 3, 6, 12)


# --------------------------------------------------------------------------- #
# A: the patch embedding
# --------------------------------------------------------------------------- #


def split_embedding(weight):
    """W [D, C, 2, p, p] -> (Ws, Wd), each [D, C, p, p]."""
    if weight.ndim != 5 or weight.shape[2] != 2:
        raise ValueError(f"expected a tubelet-2 Conv3d weight [D, C, 2, p, p], got {tuple(weight.shape)}")
    return (weight[:, :, 0] + weight[:, :, 1]) / 2, (weight[:, :, 0] - weight[:, :, 1]) / 2


def embedding_report(video_weight, image_weight=None):
    """Norm of the difference filter against the average filter, overall and
    per output channel; and, if given, how the image tokenizer's filters
    relate to 2 * Ws (what a duplicated frame meets in the video tokenizer)."""
    average, difference = split_embedding(video_weight.double())
    per_channel = difference.flatten(1).norm(dim=1) / average.flatten(1).norm(dim=1).clamp_min(1e-12)
    quantiles = torch.quantile(per_channel, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
    report = {
        "channels": int(video_weight.shape[0]),
        "difference_over_average_norm": float(difference.norm() / average.norm()),
        "per_channel_p10_p50_p90": [float(q) for q in quantiles],
        # 1 would mean the two frames meet unrelated filters
        "cosine_between_the_two_frame_filters": float(
            F.cosine_similarity(
                video_weight[:, :, 0].double().flatten(1), video_weight[:, :, 1].double().flatten(1)
            ).mean()
        ),
    }
    if image_weight is not None:
        image = image_weight.double().reshape(image_weight.shape[0], -1)
        static = (2 * average).flatten(1)
        cosine = F.cosine_similarity(image, static)
        report["image_tokenizer_vs_static_video"] = {
            "cosine_mean": float(cosine.mean()),
            "cosine_p10_p50_p90": [
                float(q)
                for q in torch.quantile(cosine, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
            ],
            "norm_ratio_image_over_video": float(image.norm() / static.norm()),
        }
    return report


@torch.no_grad()
def term_energy(video_weight, clip):
    """Variance of the two terms of the embedding on a real clip.

    clip [3, T, H, W], ImageNet-normalised; pairs are frames (0, 1), (2, 3), ...
    Returns (variance of Ws(xa + xb), variance of Wd(xa - xb)), each the mean
    over channels of the variance over tokens.
    """
    average, difference = split_embedding(video_weight.float())
    patch = video_weight.shape[-1]
    first, second = clip[:, 0::2].transpose(0, 1), clip[:, 1::2].transpose(0, 1)  # [T/2, 3, H, W]
    average_term = F.conv2d(first + second, average, stride=patch)
    difference_term = F.conv2d(first - second, difference, stride=patch)

    def variance(term):  # over tokens (pairs and positions), then mean over channels
        return float(term.transpose(0, 1).flatten(1).var(dim=1).mean())

    return variance(average_term), variance(difference_term)


# --------------------------------------------------------------------------- #
# C1: clips of one video at several strides
# --------------------------------------------------------------------------- #


def read_video_list(path):
    """First column of a V-JEPA data list ("<path> <label>" per line)."""
    with open(path, "r") as f:
        return [line.split()[0] for line in f if line.strip()]


def open_with_decord(path):
    from decord import VideoReader, cpu  # the training loader's dependency

    reader = VideoReader(path, num_threads=1, ctx=cpu(0))
    return len(reader), float(reader.get_avg_fps()), lambda index: reader.get_batch(index).asnumpy()


def _resize_crop(frames, size):
    """uint8 [T, H, W, 3] -> float [3, T, size, size] in [0, 1]: short side to
    `size`, then a centre crop."""
    video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    height, width = video.shape[-2:]
    scale = size / min(height, width)
    new_hw = (max(size, round(height * scale)), max(size, round(width * scale)))
    video = F.interpolate(video, size=new_hw, mode="bilinear", align_corners=False, antialias=True)
    top, left = (new_hw[0] - size) // 2, (new_hw[1] - size) // 2
    return video[:, :, top : top + size, left : left + size].permute(1, 0, 2, 3).clamp(0, 1)


def stride_clips(path, strides=STRIDES, n_frames=16, size=256, rng=None, open_video=open_with_decord):
    """{stride: clip [3, n_frames, size, size] in [0, 1]} for one video, all
    from the same start frame; None if the video is too short for the
    largest stride.  Also returns the video's frame rate."""
    length, fps, read = open_video(path)
    needed = (n_frames - 1) * max(strides) + 1
    if length < needed:
        return None, fps
    rng = rng or np.random.default_rng(0)
    start = int(rng.integers(0, length - needed + 1))
    clips = {}
    for stride in strides:
        index = [start + i * stride for i in range(n_frames)]
        clips[stride] = _resize_crop(read(index), size)
    return clips, fps


def pixel_statistics(clip):
    """Baseline features from raw frames only: mean and three quantiles of
    the absolute difference of consecutive grey frames.  [4]."""
    gray = clip.mean(dim=0)  # [T, H, W]
    change = (gray[1:] - gray[:-1]).abs().flatten()
    quantiles = torch.quantile(change, torch.tensor([0.5, 0.9, 0.99]))
    return torch.cat([change.mean()[None], quantiles]).numpy()


@torch.no_grad()
def clip_feature_variants(
    encoder, clip, tubelet_size, batch_size=8, autocast_dtype=None, device="cpu", interval_s=None
):
    """Pooled features of one clip [3, T, H, W] (in [0, 1]) under three ways
    of feeding it.  Returns {"clip", "dup", "frames"} -> [D] numpy; "dup" is
    absent for an encoder with one token per frame.

      clip    as sampled: the encoder's temporal input is used in full;
      dup     frames 0, 0, 2, 2, ...: motion between tokens only;
      frames  every frame encoded alone: no temporal input at all.
    """
    device = torch.device(device)
    normalised = stimuli.normalize(clip.to(device))
    # `interval_s`, the time between sampled frames, reaches only an encoder
    # that takes frame times (V-JEPA 3 G1), as the true time of each fed frame
    step = torch.arange(clip.shape[1], dtype=torch.float32)

    def run(batch, frame_numbers):
        times = None if interval_s is None else frame_numbers * interval_s
        return encode(encoder, batch, times, autocast_dtype).mean(dim=1)

    out = {"clip": run(normalised[None], step)[0].cpu().numpy()}
    if tubelet_size > 1:
        keep = (torch.arange(clip.shape[1]) // tubelet_size) * tubelet_size
        out["dup"] = run(normalised[:, keep][None], keep.float())[0].cpu().numpy()
    singles = normalised.transpose(0, 1)[:, :, None].expand(-1, -1, tubelet_size, -1, -1)
    still = torch.zeros(tubelet_size)
    out["frames"] = (
        torch.cat([run(chunk, still) for chunk in singles.split(batch_size)]).mean(dim=0).cpu().numpy()
    )
    return out


def stride_report(features, strides, videos, test_share=0.3, n_boot=1000, seed=0):
    """Can a linear classifier tell the stride from `features` [n, D]?

    strides [n] and videos [n] label every row.  Videos are split into train
    and test; the L2 strength is chosen by video-wise cross-validation on the
    training videos.  Returns accuracy and the error of a ridge fit of
    log2(stride), with intervals over test videos, and the confusion matrix.
    """
    features = np.asarray(features, dtype=np.float64)
    strides, videos = np.asarray(strides), np.asarray(videos)
    classes = np.unique(strides)
    labels = np.searchsorted(classes, strides)
    unique = np.unique(videos)
    order = np.random.default_rng(seed).permutation(len(unique))
    n_test = max(1, round(test_share * len(unique)))
    test = np.isin(videos, unique[order[:n_test]])
    train = ~test

    scaler = probes.fit_scaler(features[train])
    x = probes.scale(features, scaler)
    model, l2, cv_accuracy = probes.logistic_select(
        x[train], labels[train], videos[train], len(classes), seed=seed
    )
    predicted = probes.logistic_scores(x, model).argmax(axis=1)
    correct = (predicted == labels).astype(np.float64)
    accuracy = probes.bootstrap_mean(
        probes.group_reduce(correct[test], videos[test], np.mean), n_boot, seed
    )
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for truth, guess in zip(labels[test], predicted[test]):
        confusion[truth, guess] += 1

    log_stride = np.log2(strides.astype(np.float64))
    validation = np.zeros(len(x), dtype=bool)
    train_videos = np.unique(videos[train])
    held = set(np.random.default_rng(seed + 1).permutation(train_videos)[: max(1, len(train_videos) // 5)].tolist())
    validation[train] = [v in held for v in videos[train]]
    ridge, _ = probes.ridge_select(
        x[train & ~validation], log_stride[train & ~validation], x[validation], log_stride[validation]
    )
    octaves = np.abs(probes.ridge_predict(x, ridge)[:, 0] - log_stride)
    return {
        "classes": [int(c) for c in classes],
        "chance": 1.0 / len(classes),
        "videos": {"train": int(len(unique) - n_test), "test": int(n_test)},
        "l2": l2,
        "cross_validated_accuracy": cv_accuracy,
        "accuracy": accuracy,
        "confusion_rows_true_columns_predicted": confusion.tolist(),
        "log2_stride_error_octaves": probes.bootstrap_mean(
            probes.group_reduce(octaves[test], videos[test], np.mean), n_boot, seed
        ),
        "log2_stride_error_octaves_of_training_mean": float(
            np.abs(log_stride[test] - log_stride[train].mean()).mean()
        ),
    }
