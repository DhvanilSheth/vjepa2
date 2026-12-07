# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""Gates for the input-format study (evals/input_format_study, G0).

Everything runs on CPU with synthetic data and stand-in or untrained encoders.
NOT covered: a released checkpoint, the real DAVIS set, real video decoding.
"""

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from app.vjepa_3.pretrained import released_2_1_pretrain_config
from evals.feature_clustering_frozen.eval import build_encoder
from evals.input_format_study import formats, kinematics, probes, run, stimuli, timescale
from evals.video_tracking_frozen import eval as tracking

REPO_ROOT = Path(__file__).resolve().parents[2]
PROXY_BASE = REPO_ROOT / "configs" / "train_3" / "proxy" / "base-1gpu.yaml"


def _smooth_image(height, width, seed):
    """A band-limited random image: has gradients everywhere, no fine noise."""
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, height // 8, width // 8, generator=generator)
    return F.interpolate(coarse, size=(height, width), mode="bicubic", align_corners=False)[0].clamp(0, 1)


def _centroid(frame):
    """(x, y) centre of mass of a non-negative [H, W] image."""
    total = frame.sum()
    ys, xs = torch.meshgrid(
        torch.arange(frame.shape[0], dtype=torch.float32),
        torch.arange(frame.shape[1], dtype=torch.float32),
        indexing="ij",
    )
    return float((frame * xs).sum() / total), float((frame * ys).sum() / total)


def _blob(size=64, centre=(30.0, 26.0), sigma=4.0):
    ys, xs = torch.meshgrid(
        torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij"
    )
    return torch.exp(-((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / (2 * sigma**2))


class _PoolingEncoder(torch.nn.Module):
    """A token is the mean pixel of its tubelet-patch, in PatchEmbed3D's
    token order (time, then rows, then columns)."""

    def __init__(self, tubelet_size=2, patch_size=16):
        super().__init__()
        self.kernel = (tubelet_size, patch_size, patch_size)

    def forward(self, clip):
        return F.avg_pool3d(clip, self.kernel).flatten(2).transpose(1, 2)


class _FlowEncoder(torch.nn.Module):
    """Stand-in with a known answer: per token, patch means of Ix*It and
    Iy*It (signed, so they carry the direction of small displacements), of
    |It| (grows with the displacement, zero for a static tubelet) and of
    Ix^2, Iy^2.  It, the within-tubelet difference, is all it knows of time."""

    def forward(self, clip):
        gray = clip.mean(dim=1)  # [B, T, H, W]
        first, second = gray[:, 0::2], gray[:, 1::2]
        it = second - first
        ix = F.pad(first[..., :, 2:] - first[..., :, :-2], (1, 1)) / 2
        iy = F.pad(first[..., 2:, :] - first[..., :-2, :], (0, 0, 1, 1)) / 2
        maps = torch.stack([ix * it, iy * it, it.abs(), ix * ix, iy * iy], dim=2)  # [B, T', 5, H, W]
        b, t, c, h, w = maps.shape
        pooled = F.avg_pool2d(maps.reshape(b * t, c, h, w), 16)
        return pooled.reshape(b, t, c, -1).permute(0, 1, 3, 2).reshape(b, -1, c)


def _fake_sources(n=12, height=160, width=240):
    sources = []
    for i in range(n):
        mask = torch.zeros(height, width, dtype=torch.bool)
        mask[40:100, 60:140] = True
        sources.append(
            {
                "sequence": f"s{i}",
                "images": [_smooth_image(height, width, i)],
                "object": stimuli.cut_object(_smooth_image(height, width, 100 + i), mask, 40),
            }
        )
    return sources


def _write_fake_davis(root, split="train", n_sequences=6, n_frames=5, h=96, w=128):
    """A DAVIS-layout folder with textured frames and one moving square."""
    names = [f"seq{i}" for i in range(n_sequences)]
    (root / "ImageSets" / "2017").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets" / "2017" / f"{split}.txt").write_text("\n".join(names) + "\n")
    for s, name in enumerate(names):
        frame_dir = root / "JPEGImages" / "480p" / name
        mask_dir = root / "Annotations" / "480p" / name
        frame_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        texture = (_smooth_image(h, w, s).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        for t in range(n_frames):
            ids = np.zeros((h, w), dtype=np.uint8)
            ids[24:64, 16 + 6 * t : 56 + 6 * t] = 1
            image = texture.copy()
            image[ids == 1] = (230, 60, 60)
            Image.fromarray(image).save(frame_dir / f"{t:05d}.jpg", quality=95)
            mask = Image.fromarray(ids, mode="P")
            mask.putpalette([0, 0, 0, 128, 0, 0] + [0] * (254 * 3))
            mask.save(mask_dir / f"{t:05d}.png")
    return names


# --------------------------------------------------------------------------- #
# stimuli
# --------------------------------------------------------------------------- #


class TestRenderer(unittest.TestCase):
    def test_pan_moves_the_content_by_the_offset(self):
        image = _blob()[None].expand(3, -1, -1)
        offsets = torch.tensor([[0.0, 0.0], [3.0, 0.0], [0.0, -2.0], [1.5, 2.5]])
        clip = stimuli.render_pan(image, offsets, 64)
        self.assertEqual(tuple(clip.shape), (3, 4, 64, 64))
        self.assertTrue(torch.allclose(clip[:, 0], image, atol=1e-6))
        x0, y0 = _centroid(clip[0, 0])
        for i, (dx, dy) in enumerate(offsets.tolist()):
            x, y = _centroid(clip[0, i])
            self.assertAlmostEqual(x - x0, dx, delta=0.02)
            self.assertAlmostEqual(y - y0, dy, delta=0.02)

    def test_pan_reflects_beyond_the_image(self):
        image = _smooth_image(64, 64, 0)
        clip = stimuli.render_pan(image, torch.tensor([[500.0, -300.0]]), 64)
        self.assertTrue(bool(clip.isfinite().all()))
        self.assertGreater(float(clip.std()), 0.01)  # not a constant fill

    def test_only_the_product_of_velocity_and_interval_enters(self):
        """Section 2 of the design: (v, D) and (v D / D', D') are one clip."""
        image = _smooth_image(96, 96, 1)
        a = stimuli.pan_clip(image, 6.0 * 0.5, 1, "R", 8, 64, 2, (10.0, 12.0))  # v = 6, D = 0.5
        b = stimuli.pan_clip(image, 24.0 * 0.125, 1, "R", 8, 64, 2, (10.0, 12.0))  # v = 24, D = 1/8
        self.assertTrue(torch.equal(a, b))

    def test_formats(self):
        self.assertEqual(stimuli.format_times("R", 6, 2).tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(stimuli.format_times("U", 6, 2).tolist(), [0, 0, 2, 2, 4, 4])
        self.assertEqual(stimuli.format_times("X", 6, 2).tolist(), [5, 4, 3, 2, 1, 0])
        with self.assertRaises(ValueError):
            stimuli.format_times("Z", 6, 2)
        image = _smooth_image(96, 96, 2)
        real = stimuli.pan_clip(image, 2.0, 3, "R", 8, 64, 2, (5.0, 5.0))
        dup = stimuli.pan_clip(image, 2.0, 3, "U", 8, 64, 2, (5.0, 5.0))
        rev = stimuli.pan_clip(image, 2.0, 3, "X", 8, 64, 2, (5.0, 5.0))
        self.assertTrue(torch.equal(rev, real.flip(1)))
        for k in range(4):
            self.assertTrue(torch.equal(dup[:, 2 * k], real[:, 2 * k]))
            self.assertTrue(torch.equal(dup[:, 2 * k + 1], real[:, 2 * k]))
        self.assertFalse(torch.equal(real[:, 1], real[:, 0]))

    def test_object_moves_over_a_static_background(self):
        background = _smooth_image(64, 64, 3)
        rgb = torch.ones(3, 16, 16) * torch.tensor([0.9, 0.1, 0.1]).view(3, 1, 1)
        alpha = torch.ones(1, 16, 16)
        clip, opacity = stimuli.object_clip(background, rgb, alpha, 2.0, 0, "R", 8, 2, (32.0, 32.0))
        self.assertEqual(tuple(clip.shape), (3, 8, 64, 64))
        self.assertEqual(tuple(opacity.shape), (8, 64, 64))
        xs = [_centroid(opacity[i])[0] for i in range(8)]
        for a, b in zip(xs, xs[1:]):
            self.assertAlmostEqual(b - a, 2.0, delta=0.02)
        self.assertAlmostEqual(sum(xs) / 8, 32.0, delta=0.6)  # crosses the centre mid-clip
        outside = opacity.max(dim=0).values == 0
        self.assertTrue(bool(outside.any()))
        for i in range(8):
            self.assertTrue(torch.equal(clip[:, i][:, outside], background[:, outside]))
        inside = opacity[0] > 0.999
        self.assertTrue(torch.allclose(clip[0, 0][inside], torch.tensor(0.9), atol=1e-5))

    def test_object_tokens(self):
        alpha = torch.zeros(4, 64, 64)
        alpha[0, 16:32, 16:32] = 1  # exactly token (1, 1) of the first tubelet
        alpha[1, 0:16, 0:16] = 1  # second frame of that tubelet: not looked at
        alpha[2, 32:48, 40:56] = 1  # half of tokens (2, 2) and (2, 3)
        covered = stimuli.object_tokens(alpha, 16, 2)
        self.assertEqual(tuple(covered.shape), (2, 4, 4))
        self.assertEqual(covered[0].nonzero().tolist(), [[1, 1]])
        self.assertEqual(covered[1].nonzero().tolist(), [[2, 2], [2, 3]])

    def test_cut_object_keeps_the_box_and_scales_it(self):
        image = _smooth_image(80, 120, 4)
        mask = torch.zeros(80, 120, dtype=torch.bool)
        mask[10:30, 20:80] = True
        rgb, alpha = stimuli.cut_object(image, mask, long_side=30)
        self.assertEqual(tuple(rgb.shape), (3, 10, 30))
        self.assertEqual(tuple(alpha.shape), (1, 10, 30))
        self.assertTrue(torch.allclose(alpha, torch.ones_like(alpha)))


class TestScenes(unittest.TestCase):
    def test_no_source_is_on_both_sides(self):
        sources = _fake_sources(12)
        scenes = stimuli.make_scenes(sources, 30, 64, seed=0)
        self.assertEqual(len(scenes), 30)
        self.assertEqual(sorted(s["id"] for s in scenes), list(range(30)))
        used = {"train": set(), "test": set()}
        for scene in scenes:
            used[scene["split"]] |= {scene["background"], scene["object"]}
            self.assertNotEqual(scene["background"], scene["object"])
        self.assertEqual(used["train"] & used["test"], set())
        self.assertEqual(sum(s["split"] == "test" for s in scenes), 10)
        self.assertEqual(scenes, stimuli.make_scenes(sources, 30, 64, seed=0))
        self.assertNotEqual(scenes, stimuli.make_scenes(sources, 30, 64, seed=1))

    def test_sources_from_a_davis_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = _write_fake_davis(root)
            sources = stimuli.load_davis_sources(root, "train", frames_per_sequence=3)
            self.assertEqual([s["sequence"] for s in sources], names)
            for source in sources:
                self.assertEqual(len(source["images"]), 3)
                self.assertEqual(tuple(source["images"][0].shape), (3, 96, 128))
                rgb, alpha = source["object"]
                self.assertEqual(max(rgb.shape[-2:]), 96)  # long side
            small = stimuli.load_davis_sources(root, "train", object_long_side=24)
            self.assertEqual(max(small[0]["object"][0].shape[-2:]), 24)
            for source in sources:
                rgb, alpha = source["object"]
                self.assertGreater(float(rgb[0].mean()), 0.7)  # the red square
            # an object too small to use is dropped, not kept as a speck
            tiny = stimuli.load_davis_sources(root, "train", min_object_area=0.9)
            self.assertTrue(all(s["object"] is None for s in tiny))


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #


class TestProbes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_ridge_recovers_a_planted_map(self):
        x = self.rng.normal(size=(400, 6))
        true = self.rng.normal(size=(6, 2))
        y = x @ true + 3.0
        weights, bias = probes.ridge_fit(x, y, 1e-9)
        self.assertTrue(np.allclose(weights, true, atol=1e-5))
        self.assertTrue(np.allclose(bias, 3.0, atol=1e-5))
        shrunk, _ = probes.ridge_fit(x, y, 100.0)
        self.assertLess(np.abs(shrunk).sum(), 0.1 * np.abs(true).sum())
        noisy = y + self.rng.normal(scale=2.0, size=y.shape)
        _, lam = probes.ridge_select(x[:300], noisy[:300], x[300:], noisy[300:])
        self.assertIn(lam, probes.RIDGE_GRID)

    def test_scaler_ignores_constant_dimensions(self):
        x = np.stack([np.arange(5.0), np.full(5, 7.0)], axis=1)
        scaled = probes.scale(x, probes.fit_scaler(x))
        self.assertTrue(np.isfinite(scaled).all())
        self.assertAlmostEqual(float(scaled[:, 0].std()), 1.0)
        self.assertTrue(np.allclose(scaled[:, 1], 0.0))

    def test_logistic_separates_planted_classes_and_not_noise(self):
        centres = np.array([[4.0, 0.0], [-4.0, 0.0], [0.0, 4.0]])
        y = self.rng.integers(0, 3, size=300)
        x = centres[y] + self.rng.normal(size=(300, 2))
        groups = np.arange(300) // 5
        model, l2, cv = probes.logistic_select(x, y, groups, 3)
        self.assertGreater(cv, 0.95)
        self.assertIn(l2, probes.LOGISTIC_GRID)
        self.assertGreater(float((probes.logistic_scores(x, model).argmax(1) == y).mean()), 0.95)
        _, _, cv_noise = probes.logistic_select(self.rng.normal(size=(300, 2)), y, groups, 3)
        self.assertLess(cv_noise, 0.5)

    def test_folds_keep_a_group_together(self):
        groups = np.repeat(np.arange(10), 7)
        folds = probes.group_folds(groups, 5)
        for g in range(10):
            self.assertEqual(len(set(folds[groups == g])), 1)
        self.assertEqual(sorted(np.unique(folds).tolist()), [0, 1, 2, 3, 4])

    def test_auc(self):
        self.assertEqual(probes.auc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(probes.auc([4, 3, 2, 1], [0, 0, 1, 1]), 0.0)
        self.assertEqual(probes.auc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)
        self.assertTrue(math.isnan(probes.auc([1, 2], [1, 1])))
        scores = self.rng.integers(0, 6, size=80).astype(float)  # many ties
        labels = self.rng.random(80) < 0.4
        wins = sum(
            1.0 if p > n else 0.5 if p == n else 0.0 for p in scores[labels] for n in scores[~labels]
        )
        self.assertAlmostEqual(
            probes.auc(scores, labels), wins / (labels.sum() * (~labels).sum()), places=12
        )

    def test_angular_error(self):
        error = probes.angular_error_deg(
            np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0], [1.0, -0.01]]),
            np.array([0.0, 0.0, 0.0, 2 * math.pi - 0.01]),
        )
        self.assertTrue(np.allclose(error, [0.0, 90.0, 180.0, 0.0], atol=0.1))
        random_xy = self.rng.normal(size=(20000, 2))
        self.assertAlmostEqual(
            float(probes.angular_error_deg(random_xy, np.zeros(20000)).mean()), 90.0, delta=1.5
        )

    def test_intervals_resample_groups(self):
        values = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 9.0])
        groups = np.array([0, 0, 0, 1, 1, 2])
        self.assertEqual(probes.group_reduce(values, groups).tolist(), [1.0, 5.0, 9.0])
        self.assertEqual(probes.group_reduce(values, groups, np.mean).tolist(), [1.0, 5.0, 9.0])
        interval = probes.bootstrap_mean([1.0, 5.0, 9.0], n_boot=2000)
        self.assertEqual(interval["value"], 5.0)
        self.assertEqual(interval["groups"], 3)
        self.assertLess(interval["low"], 3.0)
        self.assertGreater(interval["high"], 7.0)
        same = probes.bootstrap_mean([4.0, 4.0, 4.0])
        self.assertEqual((same["low"], same["high"]), (4.0, 4.0))
        self.assertEqual(probes.bootstrap_mean([float("nan")])["groups"], 0)
        # many samples in ONE group: no between-group spread, so no width,
        # however much the samples differ
        spread = probes.group_bootstrap(
            lambda pick: float(values[pick].mean()), np.zeros(6, dtype=int), n_boot=200
        )
        self.assertEqual((spread["low"], spread["high"]), (spread["value"], spread["value"]))
        wide = probes.group_bootstrap(lambda pick: float(values[pick].mean()), groups, n_boot=500)
        self.assertLess(wide["low"], wide["value"])
        self.assertGreater(wide["high"], wide["value"])


# --------------------------------------------------------------------------- #
# part B
# --------------------------------------------------------------------------- #


class TestKinematics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = _fake_sources(12)
        cls.scenes = stimuli.make_scenes(cls.sources, 30, 64, seed=0, n_static=4)
        cls.kwargs = dict(
            size=64, n_frames=8, displacements=(0.5, 1.0, 2.0, 8.0), n_static=4, n_tokens=6, batch_size=32
        )
        features = kinematics.make_feature_fn(_FlowEncoder())
        cls.data = {
            family: {
                fmt: kinematics.collect(
                    features,
                    cls.sources,
                    cls.scenes,
                    family,
                    fmt,
                    splits=("test",) if fmt == "X" else ("train", "test"),
                    **cls.kwargs,
                )
                for fmt in ("R", "U", "X")
            }
            for family in ("pan", "object")
        }
        cls.report = {
            family: kinematics.analyse(cls.data[family], n_boot=200) for family in ("pan", "object")
        }

    def test_conditions(self):
        conditions = kinematics.scene_conditions((1.0, 2.0), 8, 3)
        self.assertEqual(len(conditions), 2 * 8 + 3)
        self.assertEqual(conditions[0], (1.0, 0, -1))
        self.assertEqual(conditions[-1], (0.0, -1, 2))

    def test_collected_rows(self):
        pan = self.data["pan"]["R"]
        # 30 scenes x (4 displacements x 8 directions + 4 static) clips x 6 tokens
        self.assertEqual(len(pan["scene"]), 30 * 36 * 6)
        self.assertEqual(pan["output"].shape, (30 * 36 * 6, 5))
        self.assertNotIn("embed", pan)  # the stand-in has no patch embedding
        self.assertEqual(sorted(np.unique(pan["d"]).tolist()), [0.0, 0.5, 1.0, 2.0, 8.0])
        self.assertTrue((pan["direction"][pan["d"] == 0] == -1).all())
        self.assertTrue((pan["object"] == 1).all())
        self.assertEqual(int(pan["test"].sum()), 10 * 36 * 6)
        self.assertTrue((self.data["pan"]["X"]["test"] == 1).all())
        obj = self.data["object"]["R"]
        self.assertEqual(int((obj["object"] == 1).sum()), int((obj["object"] == 0).sum()))

    def test_formats_are_probed_at_the_same_tokens(self):
        for family in ("pan", "object"):
            real, dup = self.data[family]["R"], self.data[family]["U"]
            for key in ("scene", "d", "direction", "object", "token"):
                self.assertTrue(np.array_equal(real[key], dup[key]), (family, key))
        # and not at one fixed place in every clip
        self.assertGreater(len(np.unique(self.data["pan"]["R"]["token"])), 30)

    def test_direction_comes_from_the_within_tubelet_difference(self):
        """The stand-in knows time only through xb - xa, so direction must
        decode from real pairs and be at chance for duplicated ones."""
        for family in ("pan", "object"):
            out = self.report[family]["output"]
            for d in ("0.5", "1", "2"):
                self.assertLess(out["R"]["direction_error_deg"][d]["value"], 30.0, (family, d))
                self.assertGreater(out["U"]["direction_error_deg"][d]["high"], 75.0, (family, d))
                self.assertGreater(out["U"]["direction_error_deg"][d]["value"], 70.0, (family, d))

    def test_reversing_time_turns_the_decoded_direction(self):
        for family in ("pan", "object"):
            turned = self.report[family]["output"]["X"]["direction_error_deg_turned"]
            unturned = self.report[family]["output"]["X"]["direction_error_deg_unturned"]
            for d in ("0.5", "1", "2"):
                self.assertLess(turned[d]["value"], 30.0, (family, d))
                self.assertGreater(unturned[d]["value"], 150.0, (family, d))

    def test_moving_is_told_from_static(self):
        out = self.report["pan"]["output"]
        for d in ("1", "2", "8"):
            self.assertGreater(out["R"]["moving_auc"][d]["value"], 0.9, d)
            # duplicated pairs look static to this stand-in whatever the motion
            self.assertLess(abs(out["U"]["moving_auc"][d]["value"] - 0.5), 0.15, d)
        self.assertIn("object_against_background_auc", self.report["object"]["output"]["R"])
        self.assertNotIn("object_against_background_auc", out["R"])

    def test_magnitude_beats_the_training_mean(self):
        out = self.report["pan"]["output"]["R"]
        probe = np.mean([row["value"] for row in out["magnitude_error_octaves"].values()])
        mean = np.mean(list(out["magnitude_error_octaves_of_training_mean"].values()))
        self.assertLess(probe, 0.7 * mean)

    def test_shuffled_features_decode_nothing(self):
        rows = {k: v.copy() for k, v in self.data["pan"]["R"].items()}
        rows["output"] = np.random.default_rng(0).permutation(rows["output"])
        out = kinematics.analyse({"R": rows}, n_boot=100)["output"]["R"]
        for d in ("0.5", "1", "2"):
            self.assertGreater(out["direction_error_deg"][d]["value"], 75.0)

    def test_probes_are_scored_on_scenes_they_did_not_see(self):
        """More dimensions than training tokens: a probe can fit noise
        perfectly, so any score on tokens it was fitted on would look good."""
        rows = {k: v.copy() for k, v in self.data["pan"]["R"].items()}
        keep = np.random.default_rng(1).choice(len(rows["scene"]), size=1200, replace=False)
        rows = {k: v[keep] for k, v in rows.items()}
        rows["output"] = np.random.default_rng(2).normal(size=(1200, 1500)).astype(np.float32)
        out = kinematics.analyse({"R": rows}, n_boot=50)["output"]["R"]
        for d in ("0.5", "1", "2", "8"):
            self.assertGreater(out["direction_error_deg"][d]["value"], 70.0, d)
            self.assertLess(abs(out["moving_auc"][d]["value"] - 0.5), 0.2, d)
        probe = np.mean([row["value"] for row in out["magnitude_error_octaves"].values()])
        mean = np.mean(list(out["magnitude_error_octaves_of_training_mean"].values()))
        self.assertGreater(probe, 0.8 * mean)

    def test_table_has_a_row_per_displacement(self):
        text = kinematics.format_table(self.report["pan"], "pan")
        self.assertEqual(sum(line.strip().startswith(("0.5", "1 ", "2 ", "8 ")) for line in text.split("\n")), 4)
        # a report read back from JSON has None where a number was missing
        holes = json.loads(json.dumps(run.without_nan(self.report["pan"])))
        holes["output"]["R"]["direction_error_deg"]["1"] = {"value": None, "low": None, "high": None}
        holes["output"]["R"]["moving_auc"]["1"] = None
        self.assertIn(" - ", kinematics.format_table(holes, "pan"))
        cleaned = run.without_nan({"a": [1.0, float("nan")], "b": (float("nan"),)})
        self.assertEqual(cleaned, {"a": [1.0, None], "b": [None]})

    def test_a_real_encoder_gives_both_depths(self):
        cfg = yaml.safe_load(PROXY_BASE.read_text())
        cfg["model"]["model_name"] = "vit_tiny"
        encoder = build_encoder(cfg, 64, 8).eval()
        features = kinematics.make_feature_fn(encoder)
        out = features(torch.randn(2, 3, 8, 64, 64))
        self.assertEqual(tuple(out["output"].shape[:2]), (2, 4 * 16))
        self.assertEqual(tuple(out["embed"].shape[:2]), (2, 4 * 16))
        rows = kinematics.collect(
            features,
            self.sources,
            self.scenes[:2],
            "object",
            "U",
            size=64,
            n_frames=8,
            displacements=(1.0,),
            n_static=1,
            n_tokens=3,
            batch_size=4,
        )
        self.assertEqual(rows["embed"].shape[0], rows["output"].shape[0])
        self.assertTrue(np.isfinite(rows["output"]).all())


# --------------------------------------------------------------------------- #
# G1: the velocity study, and encoders that take frame times
# --------------------------------------------------------------------------- #


class _SpeedEncoder(torch.nn.Module):
    """Stand-in with a known answer for the velocity study.  Per token: patch
    means of Ix*It and Iy*It, and the log of the mean |It| (roughly the log
    of the displacement).  With `timed`, it is given the frame times and
    divides It by the interval inside each tubelet, so the same features
    describe velocity instead."""

    def __init__(self, timed):
        super().__init__()
        self.takes_frame_times = timed
        self.seen = []

    def forward(self, clip, frame_times=None):
        self.seen.append(frame_times)
        gray = clip.mean(dim=1)
        first, second = gray[:, 0::2], gray[:, 1::2]
        it = second - first
        if self.takes_frame_times:
            interval = (frame_times[:, 1::2] - frame_times[:, 0::2]).clamp_min(1e-6)
            it = it / interval[:, :, None, None]
        ix = F.pad(first[..., :, 2:] - first[..., :, :-2], (1, 1)) / 2
        iy = F.pad(first[..., 2:, :] - first[..., :-2, :], (0, 0, 1, 1)) / 2
        b, t, h, w = it.shape
        pooled = F.avg_pool2d(torch.stack([ix * it, iy * it, it.abs()], dim=2).reshape(b * t, 3, h, w), 16)
        pooled = pooled.reshape(b, t, 3, -1).permute(0, 1, 3, 2).reshape(b, -1, 3)
        return torch.cat([pooled[..., :2], torch.log(pooled[..., 2:] + 1e-8)], dim=-1)


class TestVelocityStudy(unittest.TestCase):
    VELOCITIES = (2.0, 4.0, 8.0, 16.0)  # px per second: displacements of 0.08 to 4 px per frame

    @classmethod
    def setUpClass(cls):
        cls.sources = _fake_sources(12)
        cls.scenes = stimuli.make_scenes(cls.sources, 30, 64, seed=0, n_static=2)
        cls.conditions = kinematics.velocity_conditions(cls.VELOCITIES, kinematics.INTERVALS, 8, 2)
        cls.reports, cls.rows, cls.encoders = {}, {}, {}
        for timed in (False, True):
            encoder = _SpeedEncoder(timed)
            cls.encoders[timed] = encoder
            cls.rows[timed] = kinematics.collect(
                kinematics.make_feature_fn(encoder),
                cls.sources,
                cls.scenes,
                "pan",
                "R",
                size=64,
                n_frames=8,
                n_tokens=6,
                batch_size=32,
                conditions=cls.conditions,
            )
            cls.reports[timed] = kinematics.analyse_velocity(cls.rows[timed], n_boot=200)

    def test_conditions(self):
        self.assertEqual(len(self.conditions), 4 * 4 * 8 + 4 * 2)
        self.assertEqual(self.conditions[0], (2.0 / 24, 0, -1, 1 / 24))
        self.assertEqual(self.conditions[-1], (0.0, -1, 1, 1 / 4))
        rows = self.rows[False]
        moving = rows["d"] > 0
        self.assertTrue(np.allclose(rows["v"][moving] * rows["interval"][moving], rows["d"][moving]))
        self.assertEqual(sorted(set(np.round(rows["v"][moving]).tolist())), [2.0, 4.0, 8.0, 16.0])

    def test_only_a_timed_encoder_is_given_times_and_they_are_the_frames_times(self):
        self.assertTrue(all(times is None for times in self.encoders[False].seen))
        seen = torch.cat(self.encoders[True].seen)
        self.assertEqual(seen.shape[1], 8)
        steps = seen[:, 1] - seen[:, 0]
        drawn = np.unique(np.round(steps.numpy(), 5))
        self.assertTrue(np.allclose(drawn, sorted(kinematics.INTERVALS), atol=1e-4))
        self.assertTrue(torch.allclose(seen, torch.arange(8.0)[None] * steps[:, None], atol=1e-6))
        # duplicated pairs are two samples of one instant
        encoder = _SpeedEncoder(True)
        kinematics.collect(
            kinematics.make_feature_fn(encoder), self.sources, self.scenes[:1], "pan", "U",
            size=64, n_frames=8, n_tokens=2, conditions=[(1.0, 0, -1, 0.1)],
        )  # fmt: skip
        self.assertTrue(torch.allclose(encoder.seen[0][0], torch.tensor([0, 0, 0.2, 0.2, 0.4, 0.4, 0.6, 0.6])))
        with self.assertRaisesRegex(ValueError, "frame times"):
            kinematics.collect(
                kinematics.make_feature_fn(_SpeedEncoder(True)), self.sources, self.scenes[:1], "pan", "R",
                size=64, n_frames=8, n_tokens=2, displacements=(1.0,), n_static=1,
            )  # fmt: skip

    def test_displacement_bound(self):
        # d = 1 is produced by v = 4 at 0.25 s and v = 8 at 0.125 s: an exact
        # reader of d is half an octave off either way.  d = 3 is unique.
        d = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0])
        log_v = np.log2(np.array([4.0, 8.0, 4.0, 8.0, 12.0, 12.0]))
        everything = np.ones(6, dtype=bool)
        self.assertAlmostEqual(kinematics.displacement_bound(d, log_v, everything, everything), 2 / 6)
        self.assertAlmostEqual(kinematics.displacement_bound(d, log_v, everything, d == 3.0), 0.0)
        self.assertAlmostEqual(kinematics.displacement_bound(d, log_v, everything, d == 1.0), 0.5)

    def test_speed_constancy_needs_the_interval(self):
        untimed, timed = self.reports[False]["overall"], self.reports[True]["overall"]
        bound = untimed["log2_v_error_from_d"]
        self.assertGreater(bound, 0.3)  # the design leaves real ambiguity in d
        self.assertAlmostEqual(timed["log2_v_error_from_d"], bound)  # same clips, same labels
        # not told the interval: no better than an exact reader of displacement
        self.assertGreater(untimed["log2_v_error"], 0.9 * bound)
        # told the interval: clearly better than the encoder that is not
        self.assertLess(timed["log2_v_error"], 0.7 * untimed["log2_v_error"])
        for key, row in self.reports[True]["log2_v_error"].items():
            self.assertLess(row["high"], self.reports[False]["log2_v_error"][key]["low"], key)

    def test_the_transfer_row_separates_the_two(self):
        """Fit the readout at 0.25 s, use it at 1/24 s: a displacement reader
        is off by log2(6) = 2.6 octaves, an encoder with speed constancy by
        what it is off at 0.25 s."""
        untimed, timed = self.reports[False], self.reports[True]
        far, near = min(untimed["log2_v_error_transfer"], key=float), "0.25"
        self.assertAlmostEqual(untimed["displacement_reader"][far], 2.585, places=2)
        self.assertAlmostEqual(untimed["displacement_reader"][near], 0.0, places=5)
        self.assertGreater(untimed["log2_v_error_transfer"][far]["value"], 1.5)
        self.assertLess(
            abs(timed["log2_v_error_transfer"][far]["value"] - timed["log2_v_error_transfer"][near]["value"]), 0.2
        )
        self.assertLess(timed["log2_v_error_transfer"][far]["value"], 0.8)

    def test_every_interval_takes_a_turn_and_the_slope_tells_the_two_apart(self):
        untimed, timed = self.reports[False], self.reports[True]
        keys = sorted(untimed["transfer"], key=float)
        self.assertEqual(len(keys), len(kinematics.INTERVALS))
        self.assertEqual(untimed["log2_v_error_transfer"], untimed["transfer"]["0.25"])
        for fitted in keys:
            self.assertEqual(sorted(untimed["transfer"][fitted], key=float), keys)
            # a reader of displacement: slope near 1; speed constancy: near 0
            self.assertGreater(untimed["transfer_slope"][fitted]["low"], 0.6, fitted)
            self.assertLess(abs(timed["transfer_slope"][fitted]["value"]), 0.25, fitted)
            self.assertLess(timed["transfer_slope"][fitted]["high"], untimed["transfer_slope"][fitted]["low"])
        # both directions: fitted at the smallest interval and used at the
        # largest is as wrong for the displacement reader as the reverse
        small, large = keys[0], keys[-1]
        self.assertGreater(untimed["transfer"][small][large]["value"], 1.5)
        self.assertGreater(untimed["transfer"][large][small]["value"], 1.5)
        self.assertLess(timed["transfer"][small][large]["value"], 0.8)
        text = kinematics.format_velocity_table(untimed, "pan")
        self.assertIn("slope 0 = speed constancy", text)
        # slope 0 counts only with a low error: the timed stand-in is well
        # below the error of always answering the mean, on the diagonal
        baseline = timed["overall"]["log2_v_error_of_training_mean"]
        self.assertGreater(baseline, 0.8)
        for fitted in keys:
            self.assertLess(timed["transfer"][fitted][fitted]["value"], 0.6 * baseline, fitted)

    def test_an_encoder_without_velocity_has_slope_zero_and_the_error_of_the_mean(self):
        """Why slope 0 is not enough: features that carry no motion give a
        readout that answers the mean, which has no slope either."""
        rows = {k: v.copy() for k, v in self.rows[False].items()}
        rows["output"] = np.random.default_rng(0).normal(size=rows["output"].shape).astype(np.float32)
        report = kinematics.analyse_velocity(rows, n_boot=100)
        baseline = report["overall"]["log2_v_error_of_training_mean"]
        for fitted, entry in report["transfer_slope"].items():
            self.assertLess(abs(entry["value"]), 0.2, fitted)
            self.assertGreater(report["transfer"][fitted][fitted]["value"], 0.9 * baseline, fitted)

    def test_what_each_encoder_can_and_cannot_read(self):
        untimed, timed = self.reports[False], self.reports[True]
        for key in untimed["direction_error_deg"]:
            self.assertLess(untimed["direction_error_deg"][key]["value"], 45.0, key)
            self.assertLess(timed["direction_error_deg"][key]["value"], 45.0, key)
            # displacement is what the untimed encoder sees
            self.assertLess(untimed["log2_d_error"][key]["value"], untimed["log2_v_error"][key]["value"], key)
        self.assertEqual(sorted(untimed["log2_v_error_transfer"]), sorted(untimed["log2_v_error"]))
        # fitted at 0.25 s only, the untimed readout is wrong elsewhere by
        # about the ratio of the intervals: log2(0.25 * 24) = 2.6 octaves at 1/24 s
        far = min(untimed["log2_v_error_transfer"], key=float)  # the 1/24 s row
        self.assertAlmostEqual(float(far), 1 / 24, places=4)
        self.assertGreater(untimed["log2_v_error_transfer"][far]["value"], 1.5)
        self.assertLess(timed["log2_v_error_transfer"][far]["value"], 1.0)

    def test_table(self):
        text = kinematics.format_velocity_table(self.reports[True], "pan")
        # a header and one row per interval, twice: the joint table and the transfer matrix
        self.assertEqual(sum("|" in line for line in text.split("\n")), 2 * (1 + len(kinematics.INTERVALS)))
        self.assertIn("from displacement alone", text)


class _RecordingTimedEncoder(_PoolingEncoder):
    """A pooling encoder that insists on frame times and remembers them."""

    takes_frame_times = True

    def __init__(self, tubelet_size=2):
        super().__init__(tubelet_size)
        self.seen = []

    def forward(self, clip, frame_times=None):
        if frame_times is None:
            raise ValueError("frame_times")
        self.seen.append(frame_times.clone())
        return super().forward(clip)


class TestFrameTimesInTheProbes(unittest.TestCase):
    def setUp(self):
        self.frames = _index_frames()  # 11 frames
        self.encoder = _RecordingTimedEncoder()

    def _times(self, code, **kwargs):
        self.encoder.seen.clear()
        feats = formats.tracking_features(
            self.encoder, self.frames, formats.FORMATS[code], frames_per_clip=4, fps=4, **kwargs
        )
        self.assertEqual(feats.shape[0], 11)
        return torch.cat(self.encoder.seen)

    def test_each_format_reports_the_true_time_of_every_fed_frame(self):
        # frame mode: one instant, fed twice
        self.assertTrue(torch.equal(self._times("F0"), torch.zeros(11, 2)))
        # clip mode at 4 fps: 0.25 s apart; the padded tail stands still
        clip = self._times("F2")
        self.assertEqual(clip[0].tolist(), [0.0, 0.25, 0.5, 0.75])
        self.assertEqual(clip[2].tolist(), [0.0, 0.25, 0.5, 0.5])  # frames 8, 9, 10, (10)
        # block windows, each frame fed twice: pairs share a time
        block = self._times("F3")
        self.assertEqual(block[0].tolist(), [t for k in range(8) for t in (k / 4, k / 4)])
        self.assertEqual(block[1][:8].tolist(), [2.0, 2.0, 2.25, 2.25, 2.5, 2.5, 2.5, 2.5])
        # a window around every frame: frame numbers / fps, clamped frames keep their time
        sliding = self._times("F5")
        self.assertEqual(sliding[6].tolist(), [t for k in range(2, 10) for t in (k / 4, k / 4)])
        self.assertEqual(sliding[0][:10].tolist(), [0.0] * 10)
        # real pairs at the trained interval: 0.25 s inside a token, 0.5 s between tokens
        pairs = self._times("F7")
        self.assertEqual(pairs[4].tolist(), [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])

    def test_index_rescaling_is_not_offered_to_a_timed_encoder(self):
        ok, reason = formats.supported(formats.FORMATS["F4"], 2, False, True, takes_frame_times=True)
        self.assertFalse(ok)
        self.assertIn("frame times", reason)
        self.assertTrue(formats.supported(formats.FORMATS["F3"], 2, False, True, takes_frame_times=True)[0])
        self.assertTrue(formats.supported(formats.FORMATS["F4"], 2, False, True)[0])

    def test_the_tracking_probe_and_the_stride_study_supply_times(self):
        feats = tracking.frame_features(self.encoder, self.frames, "frame", batch_size=4)
        self.assertEqual(feats.shape[0], 11)
        self.assertTrue(all(torch.equal(t, torch.zeros_like(t)) for t in self.encoder.seen))
        self.encoder.seen.clear()
        tracking.frame_features(self.encoder, self.frames, "clip", frames_per_clip=4, fps=24.0)
        self.assertTrue(torch.allclose(self.encoder.seen[0], torch.arange(4.0)[None] / 24))
        with self.assertRaisesRegex(ValueError, "frame times"):
            tracking.encode(self.encoder, torch.zeros(1, 3, 2, 16, 16))
        # an encoder that does not take times is called exactly as before
        self.assertEqual(tracking.encode(_PoolingEncoder(), torch.zeros(1, 3, 2, 16, 16), [0.0, 0.0]).shape[1], 1)

        self.encoder.seen.clear()
        variants = timescale.clip_feature_variants(self.encoder, torch.rand(3, 8, 32, 32), 2, interval_s=0.125)
        self.assertEqual(sorted(variants), ["clip", "dup", "frames"])
        self.assertEqual(self.encoder.seen[0][0].tolist(), [0.125 * i for i in range(8)])
        self.assertEqual(self.encoder.seen[1][0].tolist(), [0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75])
        self.assertTrue(torch.equal(self.encoder.seen[2], torch.zeros_like(self.encoder.seen[2])))


# --------------------------------------------------------------------------- #
# part C2
# --------------------------------------------------------------------------- #


def _index_frames(n=11, h=32, w=48):
    """Frames that are constant images holding their own index."""
    return torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, 3, h, w).contiguous()


class TestTrackingFormats(unittest.TestCase):
    def setUp(self):
        self.frames = _index_frames()
        self.pool = _PoolingEncoder()

    def _values(self, code, **kwargs):
        feats = formats.tracking_features(
            self.pool, self.frames, formats.FORMATS[code], frames_per_clip=4, **kwargs
        )
        self.assertEqual(tuple(feats.shape), (11, 2, 3, 3))
        return feats[:, 0, 0, 0].tolist()

    def test_which_frames_each_feature_is_made_of(self):
        own = [float(i) for i in range(11)]
        self.assertEqual(self._values("F0"), own)
        self.assertEqual(self._values("F3"), own)
        self.assertEqual(self._values("F5"), own)
        self.assertEqual(self._values("F8", fps=4), own)
        # clip mode: one feature for the two frames of a tubelet; last window held
        self.assertEqual(
            self._values("F2"), [0.5, 0.5, 2.5, 2.5, 4.5, 4.5, 6.5, 6.5, 8.5, 8.5, 10.0]
        )
        # real pairs at the trained interval: frame t and the frame 0.25 s later
        self.assertEqual(
            self._values("F7", fps=8), [(t + min(t + 2, 10)) / 2 for t in range(11)]
        )

    def test_sliding_windows(self):
        index, clamped = formats.sliding_indices(20, formats.FORMATS["F5"], 2, 24)
        self.assertEqual(tuple(index.shape), (20, 16))
        self.assertEqual(index[10].tolist(), [6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13])
        self.assertEqual(index[0].tolist(), [0] * 10 + [1, 1, 2, 2, 3, 3])
        self.assertEqual(index[19].tolist()[-8:], [19] * 8)
        self.assertGreater(clamped, 0.0)
        # trained spacing at 24 fps: pairs 6 frames apart, tokens 12 apart
        index, _ = formats.sliding_indices(60, formats.FORMATS["F7"], 2, 24)
        self.assertEqual(index[30].tolist(), [18, 24, 30, 36, 42, 48, 54, 59])
        index, _ = formats.sliding_indices(60, formats.FORMATS["F8"], 2, 24)
        self.assertEqual(index[30].tolist(), [18, 18, 30, 30, 42, 42, 54, 54])
        _, none = formats.sliding_indices(200, formats.FORMATS["F5"], 2, 24)
        self.assertLess(none, 0.05)
        # one token per frame: no pair to duplicate
        index, _ = formats.sliding_indices(20, formats.FORMATS["F5"], 1, 24)
        self.assertEqual(index[10].tolist(), [6, 7, 8, 9, 10, 11, 12, 13])

    def test_an_encoder_with_one_token_per_frame(self):
        pool = _PoolingEncoder(tubelet_size=1)
        own = [float(i) for i in range(11)]
        for code in ("F0", "F2", "F3", "F5", "F8"):
            feats = formats.tracking_features(
                pool, self.frames, formats.FORMATS[code], tubelet_size=1, fps=4, frames_per_clip=4
            )
            self.assertEqual(feats[:, 0, 0, 0].tolist(), own, code)

    def test_token_spacing(self):
        self.assertAlmostEqual(formats.token_spacing_s(formats.FORMATS["F2"], 2, 24), 1 / 12)
        self.assertAlmostEqual(formats.token_spacing_s(formats.FORMATS["F3"], 2, 24), 1 / 24)
        self.assertAlmostEqual(formats.token_spacing_s(formats.FORMATS["F5"], 2, 24), 1 / 24)
        self.assertAlmostEqual(formats.token_spacing_s(formats.FORMATS["F7"], 2, 24), 0.5)
        self.assertAlmostEqual(formats.token_spacing_s(formats.FORMATS["F8"], 2, 24), 0.5)

    def test_supported(self):
        self.assertFalse(formats.supported(formats.FORMATS["F1"], 2, False, True)[0])
        self.assertTrue(formats.supported(formats.FORMATS["F1"], 2, True, True)[0])
        self.assertFalse(formats.supported(formats.FORMATS["F4"], 2, True, False)[0])
        self.assertFalse(formats.supported(formats.FORMATS["F7"], 1, True, True)[0])
        self.assertTrue(formats.supported(formats.FORMATS["F8"], 1, False, False)[0])
        self.assertEqual({c[0] for c in formats.CONTRASTS} | {c[1] for c in formats.CONTRASTS}, set(formats.FORMATS))


class TestTrackingFormatsOnARealEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.encoder = build_encoder(cls._cfg(), 32, 4).eval()
        cls.frames = torch.randn(7, 3, 32, 48)

    @staticmethod
    def _cfg():
        cfg = released_2_1_pretrain_config("vit_base")
        cfg["model"]["model_name"] = "vit_tiny"  # same switches as a released model, small
        return cfg

    def _features(self, code, **kwargs):
        return formats.tracking_features(
            self.encoder, self.frames, formats.FORMATS[code], frames_per_clip=4, **kwargs
        )

    def test_f0_and_f2_are_the_tracking_probe_s_two_modes(self):
        for code, mode in (("F0", "frame"), ("F2", "clip")):
            expected = tracking.frame_features(self.encoder, self.frames, mode, frames_per_clip=4)
            self.assertTrue(torch.equal(self._features(code), expected), code)

    def test_image_tokenizer_is_a_different_path(self):
        self.assertIsNotNone(self.encoder.patch_embed_img)
        image = self._features("F1")
        expected = self.encoder(self.frames[:, :, None]).reshape(7, 2, 3, -1)
        self.assertTrue(torch.allclose(image, expected, atol=1e-5))
        self.assertFalse(torch.allclose(image, self._features("F0"), atol=1e-3))

    def test_rescaling_time_changes_features_only_when_the_scale_is_not_one(self):
        self.assertTrue(formats.can_rescale_time(self.encoder))
        stats = {}
        plain = self._features("F3")
        scaled = self._features("F4", stats=stats)
        self.assertAlmostEqual(stats["time_scale"], (1 / 24) / 0.5)
        self.assertFalse(torch.allclose(plain, scaled, atol=1e-4))
        # at 2 fps a token per frame IS the trained 0.5 s spacing: nothing to rescale
        same = self._features("F4", fps=2, stats=stats)
        self.assertAlmostEqual(stats["time_scale"], 1.0)
        self.assertTrue(torch.equal(plain, same))
        # and the encoder is left as it was
        for module in self.encoder.modules():
            if hasattr(module, "rope_temporal_scale"):
                self.assertEqual(module.rope_temporal_scale, 1.0)
        self.assertTrue(torch.equal(self._features("F3"), plain))

    def test_scale_is_restored_after_an_error(self):
        with self.assertRaises(RuntimeError):
            with formats.temporal_position_scale(self.encoder, 0.25) as n:
                self.assertGreater(n, 0)
                raise RuntimeError("inside")
        self.assertTrue(
            all(m.rope_temporal_scale == 1.0 for m in self.encoder.modules() if hasattr(m, "rope_temporal_scale"))
        )

    def test_context_reaches_the_feature(self):
        """A per-frame window must depend on the neighbouring frames, and
        block windows on which block a frame fell into."""
        changed = self.frames.clone()
        changed[4] += 1.0
        # (format, a frame whose window holds frame 4, one whose window does not)
        # at 4 fps the trained spacing is 2 frames: F8 feeds t-2, t, t+2, t+4
        for code, sees, blind in (("F3", 3, None), ("F5", 3, None), ("F7", 3, None), ("F8", 2, 3)):
            before, after = self._features(code, fps=4), formats.tracking_features(
                self.encoder, changed, formats.FORMATS[code], frames_per_clip=4, fps=4
            )
            self.assertFalse(torch.allclose(before[sees], after[sees], atol=1e-5), code)
            if blind is not None:
                self.assertTrue(torch.equal(before[blind], after[blind]), code)
        # frame mode sees one frame only
        before = self._features("F0")
        after = formats.tracking_features(self.encoder, changed, formats.FORMATS["F0"])
        self.assertTrue(torch.equal(before[3], after[3]))


# --------------------------------------------------------------------------- #
# parts A and C1
# --------------------------------------------------------------------------- #


class TestEmbedding(unittest.TestCase):
    def test_the_split_is_exact(self):
        torch.manual_seed(0)
        conv = torch.nn.Conv3d(3, 5, (2, 16, 16), stride=(2, 16, 16), bias=False)
        clip = torch.randn(3, 4, 32, 32)
        average, difference = timescale.split_embedding(conv.weight.detach())
        first, second = clip[:, 0::2].transpose(0, 1), clip[:, 1::2].transpose(0, 1)
        rebuilt = F.conv2d(first + second, average, stride=16) + F.conv2d(first - second, difference, stride=16)
        direct = conv(clip[None])[0].transpose(0, 1)  # [T/2, D, h, w]
        self.assertTrue(torch.allclose(rebuilt, direct, atol=1e-5))
        with self.assertRaises(ValueError):
            timescale.split_embedding(torch.zeros(5, 3, 1, 16, 16))

    def test_report_closed_forms(self):
        torch.manual_seed(0)
        one = torch.randn(4, 3, 16, 16)
        same = torch.stack([one, one], dim=2)
        report = timescale.embedding_report(same, image_weight=(2 * one)[:, :, None])
        self.assertAlmostEqual(report["difference_over_average_norm"], 0.0)
        self.assertAlmostEqual(report["cosine_between_the_two_frame_filters"], 1.0, places=6)
        image = report["image_tokenizer_vs_static_video"]
        self.assertAlmostEqual(image["cosine_mean"], 1.0, places=6)
        self.assertAlmostEqual(image["norm_ratio_image_over_video"], 1.0, places=6)
        other = torch.randn(4, 3, 16, 16)
        mixed = timescale.embedding_report(torch.stack([one + other, one - other], dim=2))
        expected = float(other.norm() / one.norm())
        self.assertAlmostEqual(mixed["difference_over_average_norm"], expected, places=5)
        self.assertNotIn("image_tokenizer_vs_static_video", mixed)
        self.assertEqual(len(mixed["per_channel_p10_p50_p90"]), 3)

    def test_term_energy(self):
        torch.manual_seed(0)
        weight = torch.randn(4, 3, 2, 16, 16)
        moving = torch.randn(3, 4, 32, 32)
        static = moving[:, [0, 0, 2, 2]]
        average, difference = timescale.term_energy(weight, moving)
        self.assertGreater(average, 0.0)
        self.assertGreater(difference, 0.0)
        self.assertEqual(timescale.term_energy(weight, static)[1], 0.0)
        # doubling the frame difference quadruples the difference term's variance
        mid = (moving[:, 0::2] + moving[:, 1::2]) / 2
        half = (moving[:, 0::2] - moving[:, 1::2]) / 2
        wider = torch.stack([mid + 2 * half, mid - 2 * half], dim=2).flatten(1, 2)
        self.assertAlmostEqual(timescale.term_energy(weight, wider)[1] / difference, 4.0, places=3)
        self.assertAlmostEqual(timescale.term_energy(weight, wider)[0] / average, 1.0, places=3)


def _stand_in_video(length, height=40, width=56, speed=1.0, fps=24.0):
    """A reader over a drifting texture: frame i is the texture shifted by
    i * speed px, with the frame index written into pixel (0, 0)."""
    texture = (_smooth_image(height, width * 4, 7).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    asked = []

    def read(index):
        asked.append(list(index))
        frames = []
        for i in index:
            shift = int(round(i * speed)) % (3 * width)
            frame = texture[:, shift : shift + width].copy()
            frame[0, 0] = i % 256
            frames.append(frame)
        return np.stack(frames)

    return (lambda path: (length, fps, read)), asked


class TestStrideClips(unittest.TestCase):
    def test_all_strides_share_one_start(self):
        open_video, asked = _stand_in_video(100)
        clips, fps = timescale.stride_clips(
            "v", strides=(1, 3, 6), n_frames=8, size=32, rng=np.random.default_rng(0), open_video=open_video
        )
        self.assertEqual(fps, 24.0)
        self.assertEqual(sorted(clips), [1, 3, 6])
        starts = {index[0] for index in asked}
        self.assertEqual(len(starts), 1)
        start = starts.pop()
        self.assertLessEqual(start + 7 * 6, 99)
        self.assertEqual(asked[1], [start + 3 * i for i in range(8)])
        for clip in clips.values():
            self.assertEqual(tuple(clip.shape), (3, 8, 32, 32))
            self.assertGreaterEqual(float(clip.min()), 0.0)
            self.assertLessEqual(float(clip.max()), 1.0)
        # the start is drawn, not always the first frame
        drawn = set()
        for seed in range(6):
            asked.clear()
            timescale.stride_clips(
                "v", strides=(1, 6), n_frames=8, size=32, rng=np.random.default_rng(seed), open_video=open_video
            )
            drawn.add(asked[0][0])
        self.assertGreater(len(drawn), 2)

    def test_a_video_too_short_for_the_largest_stride_is_skipped(self):
        open_video, _ = _stand_in_video(40)
        clips, _ = timescale.stride_clips("v", strides=(1, 6), n_frames=8, size=32, open_video=open_video)
        self.assertIsNone(clips)
        clips, _ = timescale.stride_clips("v", strides=(1, 5), n_frames=8, size=32, open_video=open_video)
        self.assertIsNotNone(clips)

    def test_pixel_change_grows_with_the_stride(self):
        open_video, _ = _stand_in_video(200, speed=1.0)
        clips, _ = timescale.stride_clips(
            "v", strides=(1, 3, 6), n_frames=8, size=32, rng=np.random.default_rng(0), open_video=open_video
        )
        means = [float(timescale.pixel_statistics(clips[s])[0]) for s in (1, 3, 6)]
        self.assertEqual(timescale.pixel_statistics(clips[1]).shape, (4,))
        self.assertLess(means[0], means[1])
        self.assertLess(means[1], means[2])

    def test_feature_variants(self):
        clip = torch.rand(3, 8, 32, 32)
        variants = timescale.clip_feature_variants(_PoolingEncoder(), clip, 2, batch_size=3)
        self.assertEqual(sorted(variants), ["clip", "dup", "frames"])
        normalised = stimuli.normalize(clip)
        self.assertTrue(np.allclose(variants["clip"], normalised.mean(dim=(1, 2, 3)).numpy(), atol=1e-5))
        self.assertTrue(np.allclose(variants["frames"], variants["clip"], atol=1e-5))  # a pooling encoder
        self.assertTrue(
            np.allclose(variants["dup"], normalised[:, 0::2].mean(dim=(1, 2, 3)).numpy(), atol=1e-5)
        )
        single = timescale.clip_feature_variants(_PoolingEncoder(1), clip, 1)
        self.assertEqual(sorted(single), ["clip", "frames"])
        # an encoder that reads the within-tubelet difference (its third
        # feature is mean |xb - xa|) sees motion only in the clip as sampled
        moving = stimuli.pan_clip(_smooth_image(96, 96, 5), 2.0, 0, "R", 8, 32, 2, (4.0, 4.0))
        flow = timescale.clip_feature_variants(_FlowEncoder(), moving, 2, batch_size=3)
        self.assertGreater(flow["clip"][2], 1e-3)
        self.assertEqual(flow["dup"][2], 0.0)
        self.assertEqual(flow["frames"][2], 0.0)

    def test_video_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "list.csv"
            path.write_text("/a/one.mp4 0\n/b/two.mp4 0\n\n")
            self.assertEqual(timescale.read_video_list(path), ["/a/one.mp4", "/b/two.mp4"])


class TestStrideReport(unittest.TestCase):
    def _rows(self, informative, n_videos=40, seed=0, dim=6):
        rng = np.random.default_rng(seed)
        strides = np.tile(np.array(timescale.STRIDES), n_videos)
        videos = np.repeat(np.arange(n_videos), len(timescale.STRIDES))
        features = rng.normal(size=(len(strides), dim))
        if informative:
            features[:, 0] += 4 * np.log2(strides)
        return features, strides, videos

    def test_a_planted_stride_code_is_found(self):
        report = timescale.stride_report(*self._rows(True), n_boot=200)
        self.assertEqual(report["classes"], list(timescale.STRIDES))
        self.assertEqual(report["chance"], 0.2)
        self.assertEqual(report["videos"], {"train": 28, "test": 12})
        self.assertGreater(report["accuracy"]["value"], 0.8)
        self.assertGreater(report["accuracy"]["low"], 0.5)
        self.assertEqual(int(np.sum(report["confusion_rows_true_columns_predicted"])), 12 * 5)
        self.assertLess(
            report["log2_stride_error_octaves"]["value"],
            0.5 * report["log2_stride_error_octaves_of_training_mean"],
        )

    def test_test_videos_are_not_fitted_on(self):
        # more dimensions than training rows: fitted rows would be classified perfectly
        report = timescale.stride_report(*self._rows(False, dim=400), n_boot=100)
        self.assertLess(report["accuracy"]["value"], 0.45)
        self.assertGreater(
            report["log2_stride_error_octaves"]["value"],
            0.8 * report["log2_stride_error_octaves_of_training_mean"],
        )

    def test_uninformative_features_stay_near_chance(self):
        report = timescale.stride_report(*self._rows(False), n_boot=200)
        self.assertLess(report["accuracy"]["value"], 0.4)
        self.assertLess(report["accuracy"]["low"], 0.2 + 0.05)
        self.assertGreater(
            report["log2_stride_error_octaves"]["value"],
            0.8 * report["log2_stride_error_octaves_of_training_mean"],
        )


# --------------------------------------------------------------------------- #
# command line, end to end
# --------------------------------------------------------------------------- #


class TestCommandLine(unittest.TestCase):
    def _run_folder(self, root, resolution=64):
        cfg = yaml.safe_load(PROXY_BASE.read_text())
        cfg["model"]["model_name"] = "vit_tiny"
        folder = root / "run"
        folder.mkdir()
        (folder / "params-pretrain.yaml").write_text(yaml.safe_dump(cfg))
        torch.manual_seed(0)
        encoder = build_encoder(cfg, resolution, 2)
        state = {f"module.backbone.{k}": v for k, v in encoder.state_dict().items()}
        torch.save({"target_encoder": state, "epoch": 3}, folder / "latest.pth.tar")
        return folder

    def test_exactly_one_source(self):
        with self.assertRaises(SystemExit):
            run.main(["weights", "--out", "/tmp/unused"])
        with self.assertRaises(SystemExit):
            run.main(["weights", "--out", "/tmp/unused", "--run", "a", "--levjepa", "b"])
        with self.assertRaises(SystemExit):
            run.main(["weights", "--out", "/tmp/unused", "--released", "/x/not_a_release.pt"])

    def test_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._run_folder(root)
            report = run.main(["weights", "--run", str(folder), "--out", str(root / "out")])
            self.assertEqual(report["channels"], 192)
            self.assertGreater(report["difference_over_average_norm"], 0.0)
            saved = json.loads((root / "out" / "g0_weights_run_latest.json").read_text())
            self.assertEqual(saved, report)

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            _write_fake_davis(davis, "train", n_sequences=6)
            folder = self._run_folder(root)
            argv = [
                "synthetic", "--run", str(folder), "--out", str(root / "out"), "--davis", str(davis),
                "--scenes", "9", "--size", "64", "--frames", "4", "--tokens", "4", "--batch-size", "8",
            ]  # fmt: skip
            report = run.main(argv)
            self.assertEqual(sorted(report["families"]), ["object", "pan"])
            for family in ("pan", "object"):
                for depth in kinematics.DEPTHS:
                    section = report["families"][family][depth]
                    self.assertEqual(sorted(section), ["R", "U", "X"])
                    table = section["R"]["direction_error_deg"]
                    self.assertEqual(len(table), len(stimuli.DISPLACEMENTS))
                    for row in table.values():
                        self.assertTrue(0.0 <= row["value"] <= 180.0)
            self.assertEqual(report["settings"]["object_size"], 24)
            # reversed clips are rendered for the test scenes only (3 of 9)
            tokens = report["tokens"]["pan"]
            self.assertEqual(tokens["R"], tokens["U"])
            self.assertEqual(tokens["X"] * 3, tokens["R"])
            # the object is smaller than the canvas, so both kinds of token exist
            which = report["families"]["object"]["output"]["R"]["object_against_background_auc"]
            self.assertTrue(any(row is not None for row in which.values()))
            saved = (root / "out" / "g0_synthetic_run_latest.json").read_text()
            self.assertNotIn("NaN", saved)
            self.assertEqual(json.loads(saved), report)
            again = run.main(argv)
            self.assertEqual(again, report)  # same seed, same numbers

    def test_timescale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._run_folder(root)
            videos = root / "videos.csv"
            videos.write_text("".join(f"/nowhere/{i}.mp4 0\n" for i in range(16)))
            lengths = iter([200] * 14 + [20, 200])  # one video is too short

            def open_video(path):
                opener, _ = _stand_in_video(next(lengths), speed=1.5)
                return opener(path)

            args = run.build_parser().parse_args(
                ["timescale", "--run", str(folder), "--out", str(root / "out"), "--videos", str(videos),
                 "--n-videos", "14", "--size", "32", "--frames", "8"]  # fmt: skip
            )
            report = run.run_timescale(args, open_video=open_video)
            self.assertEqual(report["settings"]["videos"], 14)
            self.assertEqual(report["settings"]["frame_rates"], [24.0])
            self.assertEqual(sorted(report["stride_from"]), ["clip", "dup", "frames", "pixels"])
            # a texture drifting at constant speed: raw frame differences give the stride away
            self.assertGreater(report["stride_from"]["pixels"]["accuracy"]["value"], 0.6)
            ratios = [report["embedding_term_variance"][str(s)]["ratio"] for s in timescale.STRIDES]
            self.assertLess(ratios[0], ratios[2])  # larger stride, larger frame difference

    def test_tracking_reproduces_the_probe_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            davis = root / "DAVIS"
            _write_fake_davis(davis, "val", n_sequences=2, n_frames=6, h=64, w=96)
            folder = self._run_folder(root)
            base = [
                "tracking", "--run", str(folder), "--out", str(root / "out"), "--davis", str(davis),
                "--short-side", "64", "--fps", "4",
            ]  # fmt: skip
            report = run.main(base + ["--formats", "F0,F2,F3,F5"])
            self.assertEqual(list(report["formats"]), ["F0", "F2", "F3", "F5"])
            for code, mode in (("F0", "frame"), ("F2", "clip")):
                probe = tracking.main(
                    {
                        "folder": str(folder),
                        "experiment": {
                            "feature_mode": mode,
                            "data": {"davis_root": str(davis), "short_side": 64},
                        },
                    }
                )
                self.assertEqual(report["formats"][code]["per_object"], probe["per_object"], code)
            pairs = {(row["a"], row["b"]) for row in report["contrasts"]}
            self.assertIn(("F3", "F2"), pairs)
            self.assertIn(("F5", "F3"), pairs)
            for row in report["contrasts"]:
                self.assertLessEqual(row["low"], row["difference"])
                self.assertLessEqual(row["difference"], row["high"])
                self.assertEqual(row["videos"], 2)
            # F1 needs a trained image tokenizer: only offered for released models
            skipped = run.main(base + ["--formats", "F0,F1"])
            self.assertEqual(list(skipped["formats"]), ["F0"])

            # an interrupted call is picked up: finished formats are not scored again
            calls = []
            original = tracking.evaluate_sequence

            def counting(*args, **kwargs):
                calls.append(1)
                return original(*args, **kwargs)

            tracking.evaluate_sequence = counting
            try:
                resumed = run.main(base + ["--formats", "F0,F8"])
                self.assertEqual(len(calls), 2)  # F8 only, two sequences
                self.assertEqual(resumed["formats"]["F0"], skipped["formats"]["F0"])
                calls.clear()
                run.main(base + ["--formats", "F0", "--fresh"])
                self.assertEqual(len(calls), 2)
                calls.clear()
                run.main(base + ["--formats", "F0", "--fps", "8"])  # other settings: not reused
                self.assertEqual(len(calls), 2)
            finally:
                tracking.evaluate_sequence = original

    def test_contrasts_are_paired_by_object(self):
        def rows(scores):
            return {
                "scores": {"all": {"J&F": float(np.mean(list(scores.values()))) / 100}},
                "per_object": [
                    {"sequence": seq, "object": obj, "J": value / 100, "F": value / 100}
                    for (seq, obj), value in scores.items()
                ],
            }

        base = {("a", 1): 50.0, ("a", 2): 60.0, ("b", 1): 70.0, ("c", 1): 40.0}
        results = {"F2": rows(base), "F3": rows({k: v + 3.0 for k, v in base.items()}), "F0": rows(base)}
        out = {(r["a"], r["b"]): r for r in run.contrasts(results, n_boot=200)}
        row = out[("F3", "F2")]
        self.assertAlmostEqual(row["difference"], 3.0)
        self.assertAlmostEqual(row["low"], 3.0)  # every object moved by the same amount
        self.assertAlmostEqual(row["high"], 3.0)
        self.assertEqual((row["objects"], row["videos"]), (4, 3))
        self.assertIn(("F3", "F0"), out)  # the best format with temporal input, against none


if __name__ == "__main__":
    unittest.main()
