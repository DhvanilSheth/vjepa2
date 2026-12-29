# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical-interval targets (experiment G1b): the frames the loader adds
(app/vjepa_3/intervals.py, data.py) and what is computed from them
(app/vjepa_3/canonical.py).  The training loop is in
tests/train/test_vjepa3_train_loop.py.
"""

import os
import tempfile
import unittest
import warnings

import numpy as np
import torch

from app.vjepa_3 import canonical, data, intervals
from app.vjepa_3.models import predictor as vit_pred
from app.vjepa_3.models import vision_transformer as vit
from app.vjepa_3.transforms import make_transforms
from app.vjepa_3.utils import init_opt
from app.vjepa_3.wrappers import MultiSeqWrapper, PredictorMultiSeqWrapper

PLAIN = {
    "mode": "varied",
    "p_reference": 0.25,
    "p_static_pair": 0.25,
    "max_pair_s": 0.25,
    "max_spacing_s": 0.5,
    "reference_fps": 4,
}
CANONICAL = dict(PLAIN, canonical_s=0.25)


def _draws(settings, n=600, n_video=400, fps=24.0, seed=0):
    rng = np.random.default_rng(seed)
    return [intervals.sample_clip(n_video, fps, 16, 2, settings, rng) for _ in range(n)]


class _Reader:
    """Frames are 2 x 2 images holding their own number."""

    def __init__(self, length, fps=24.0, size=2):
        self.length, self.fps, self.size, self.asked = length, fps, size, []

    def __len__(self):
        return self.length

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        self.asked.append(list(indices))
        shape = (self.size, self.size, 3)
        frames = np.stack([np.full(shape, i % 251, dtype=np.uint8) for i in indices])

        class _Batch:
            def asnumpy(_self):
                return frames

        return _Batch()


class TestSettings(unittest.TestCase):
    CFG = {"interval_sampling": "varied", "fps": 4}

    def test_only_a_canonical_run_asks_for_the_frames(self):
        self.assertIsNone(intervals.resolve_interval_settings(self.CFG)["canonical_s"])
        on = intervals.resolve_interval_settings(self.CFG, canonical=True)
        self.assertEqual(on["canonical_s"], 0.25)
        cfg = dict(self.CFG, canonical_interval_s=0.125)
        self.assertEqual(intervals.resolve_interval_settings(cfg, canonical=True)["canonical_s"], 0.125)
        # the key by itself asks for nothing
        self.assertIsNone(intervals.resolve_interval_settings(cfg)["canonical_s"])
        with self.assertRaisesRegex(ValueError, "canonical_interval_s"):
            intervals.resolve_interval_settings(dict(self.CFG, canonical_interval_s=0.0), canonical=True)

    def test_the_step_in_frames(self):
        self.assertEqual(intervals.canonical_step(24.0, PLAIN), 0)
        self.assertEqual(intervals.canonical_step(24.0, dict(PLAIN, canonical_s=None)), 0)
        self.assertEqual(intervals.canonical_step(24.0, CANONICAL), 6)
        self.assertEqual(intervals.canonical_step(60.0, CANONICAL), 15)
        self.assertEqual(intervals.canonical_step(2.0, CANONICAL), 1)  # never the same frame


class TestSampler(unittest.TestCase):
    def test_every_canonical_frame_is_inside_the_video(self):
        for mode in ("varied", "reference"):
            for fps in (24.0, 30.0, 60.0):
                for seconds in (0.25, 0.5):
                    settings = dict(CANONICAL, mode=mode, canonical_s=seconds)
                    step = intervals.canonical_step(fps, settings)
                    for n_video in (int(5 * fps), int(5 * fps) + 1, int(17 * fps)):
                        for indices, times, kind in _draws(settings, 200, n_video, fps):
                            extra = intervals.canonical_indices(indices, fps, 2, settings)
                            self.assertTrue(np.array_equal(extra, indices[0::2] + step))
                            self.assertLessEqual(int(extra.max()), n_video - 1, (mode, fps, n_video, kind))
                            self.assertGreaterEqual(int(indices.min()), 0)

    def test_all_three_kinds_are_still_drawn(self):
        kinds = [kind for _, _, kind in _draws(CANONICAL, 2000)]
        for kind, share in (("reference", 0.25), ("static", 0.25), ("free", 0.5)):
            self.assertAlmostEqual(kinds.count(kind) / len(kinds), share, delta=0.04)

    def test_at_2_1_s_own_interval_the_reference_clips_are_the_same_clips(self):
        """24 fps, 0.25 s: 2.1's last token starts 7 frames before the end of
        its window, so the canonical frame (6 later) needs no extra room and
        the draw is unchanged."""
        plain = _draws(dict(PLAIN, mode="reference"), 100)
        with_frames = _draws(dict(CANONICAL, mode="reference"), 100)
        self.assertTrue(all(np.array_equal(a[0], b[0]) for a, b in zip(plain, with_frames)))

    def test_a_longer_interval_takes_room_from_the_end(self):
        settings = dict(CANONICAL, mode="reference", canonical_s=0.5)  # 12 frames; 5 beyond the window
        latest = max(int(indices[14]) for indices, _, _ in _draws(settings, 3000, n_video=140))
        self.assertEqual(latest, 139 - 12)
        for n_video in (97, 101):
            with self.assertRaises(intervals.ClipTooShort):
                _draws(settings, 1, n_video=n_video)
        self.assertEqual(len(_draws(settings, 20, n_video=102)), 20)

    def test_a_short_video_gives_a_valid_clip_or_none(self):
        """Without canonical frames a short video gets 2.1's padded clip (the
        last frame held).  A padded clip has no canonical pair, so here it is
        refused; what does fit is still drawn."""
        for n_video, fits in ((8, False), (20, True), (96, True)):
            rng = np.random.default_rng(0)
            kinds, refused = set(), 0
            for _ in range(400):
                try:
                    indices, _, kind = intervals.sample_clip(n_video, 24.0, 16, 2, CANONICAL, rng)
                except intervals.ClipTooShort:
                    refused += 1
                    continue
                kinds.add(kind)
                self.assertLessEqual(int(indices[14]) + 6, n_video - 1)
            self.assertGreater(refused, 0)
            self.assertNotIn("reference", kinds)
            self.assertEqual(bool(kinds), fits, n_video)
        # and with canonical frames off, nothing is refused
        self.assertEqual(len(_draws(PLAIN, 400, n_video=8)), 400)

    def test_off_is_the_g1_sampler(self):
        a, b = _draws(PLAIN, 300), _draws(dict(PLAIN, canonical_s=None), 300)
        self.assertTrue(all(np.array_equal(x[0], y[0]) and x[2] == y[2] for x, y in zip(a, b)))


CLOCK = dict(CANONICAL, p_clock=0.5, clock_max=2.0)


class TestClockRescaling(unittest.TestCase):
    """`data.interval_p_clock`: a free clip may report its times multiplied
    by c and take its canonical frame 6 / c frames on."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.clips = [intervals.draw_clip(400, 24.0, 16, 2, CLOCK, rng) for _ in range(6000)]

    def _free(self):
        for indices, times, kind, target in self.clips:
            if kind == "free":
                pair, token = int(indices[1] - indices[0]), int(indices[2] - indices[0])
                yield indices, times, pair, token, target, 6.0 / target

    @staticmethod
    def _fingerprint(settings):
        """Of 400 clips and of the state the random stream is left in."""
        import hashlib

        rng, digest = np.random.default_rng(5), hashlib.sha256()
        for _ in range(400):
            indices, times, kind = intervals.sample_clip(400, 24.0, 16, 2, settings, rng)
            digest.update(indices.astype(np.int64).tobytes())
            digest.update(times.astype(np.float32).tobytes())
            digest.update(kind.encode())
        digest.update(np.float64(rng.random()).tobytes())
        return digest.hexdigest()[:16]

    def test_off_draws_the_clips_of_the_earlier_runs(self):
        # fingerprints taken from the sampler as it was before this switch
        # existed (commit 3ac5419): the clips, their times, and the stream
        for base, expected in ((PLAIN, "c2c0c19cad0f1738"), (CANONICAL, "f22e7a1169f10f83")):
            for settings in (
                base,
                dict(base, p_clock=0.0, clock_max=2.0),
                dict(base, p_clock=0.0, clock_max=3.0),
                dict(base, p_reverse=0.0),
            ):
                self.assertEqual(self._fingerprint(settings), expected)
        self.assertNotEqual(self._fingerprint(CLOCK), "f22e7a1169f10f83")
        rng = np.random.default_rng(5)
        for _ in range(300):
            self.assertEqual(intervals.draw_clip(400, 24.0, 16, 2, CANONICAL, rng)[3], 6)

    def test_other_frame_rates_and_ranges_keep_the_bounds(self):
        for fps, clock_max in ((30.0, 2.0), (60.0, 1.5), (24.0, 3.0), (30.0, 1.2)):
            settings = dict(CLOCK, p_clock=1.0, clock_max=clock_max)
            step = intervals.canonical_step(fps, settings)
            max_pair, max_token = round(0.25 * fps), round(0.5 * fps)
            rng, rescaled = np.random.default_rng(int(fps)), 0
            for _ in range(3000):
                indices, times, kind, target = intervals.draw_clip(900, fps, 16, 2, settings, rng)
                if kind != "free":
                    self.assertEqual(target, step)
                    continue
                c = step / target
                pair, token = int(indices[1] - indices[0]), int(indices[2] - indices[0])
                self.assertTrue(1 / clock_max - 1e-9 <= c <= clock_max + 1e-9, (fps, target))
                self.assertTrue(1 - 1e-9 <= c * pair <= max_pair + 1e-9, (fps, pair, target))
                self.assertTrue(c * token <= max_token + 1e-9, (fps, token, target))
                self.assertTrue(np.allclose(times, (indices - indices[0]) / fps * c, rtol=1e-6))
                self.assertLess(int(indices[::2].max()) + target, 900)
                rescaled += target != step
            self.assertGreater(rescaled, 300)

    def test_the_clock_is_drawn_evenly_in_its_logarithm(self):
        # a 1/12 s pair may take any k from 3 to 12; log-uniform puts 1/log(13/3) of
        # the draws per unit of log k: 19.6% on k = 3 and 5.5% on k = 12 (uniform: 10% each)
        settings = dict(CLOCK, p_clock=1.0)
        rng, counts = np.random.default_rng(1), {}
        for _ in range(40000):
            indices, _, kind, target = intervals.draw_clip(400, 24.0, 16, 2, settings, rng)
            if kind == "free" and indices[1] - indices[0] == 2:
                counts[target] = counts.get(target, 0) + 1
        total = sum(counts.values())
        self.assertAlmostEqual(counts[3] / total, 0.196, delta=0.02)
        self.assertAlmostEqual(counts[12] / total, 0.055, delta=0.015)

    def test_only_free_clips_are_rescaled_and_about_half_of_them(self):
        for indices, times, kind, target in self.clips:
            if kind != "free":
                self.assertEqual(target, 6)
                self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0))
        kinds = [clip[2] for clip in self.clips]
        self.assertAlmostEqual(kinds.count("reference") / len(kinds), 0.25, delta=0.03)
        self.assertAlmostEqual(kinds.count("static") / len(kinds), 0.25, delta=0.03)
        targets = [target for *_, target, _ in self._free()]
        # a draw may also land on 6 frames, the true clock
        self.assertAlmostEqual(sum(t != 6 for t in targets) / len(targets), 0.5 * (1 - 0.16), delta=0.05)
        self.assertEqual(set(targets), set(range(3, 13)))

    def test_the_times_reported_are_the_real_times_times_c(self):
        for indices, times, pair, token, target, c in self._free():
            self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0 * c, rtol=1e-6))
            self.assertEqual(times.dtype, np.float32)
            self.assertEqual(float(times[0]), 0.0)

    def test_the_canonical_frame_is_a_quarter_second_on_the_clock_reported(self):
        for indices, times, pair, token, target, c in self._free():
            extra = intervals.canonical_indices(indices, 24.0, 2, CLOCK, step=target)
            self.assertTrue(np.array_equal(extra, indices[::2] + target))
            self.assertLess(int(extra.max()), 400)
            real_seconds = target / 24.0
            self.assertAlmostEqual(real_seconds * c, 0.25, places=9)

    def test_what_is_reported_stays_inside_what_the_model_is_given_otherwise(self):
        cells = set()
        for indices, times, pair, token, target, c in self._free():
            self.assertTrue(0.5 - 1e-9 <= c <= 2 + 1e-9)
            self.assertTrue(1 - 1e-9 <= c * pair <= 6 + 1e-9, (pair, target))  # 1/24 to 1/4 s
            self.assertTrue(c * token <= 12 + 1e-9, (token, target))  # 0.5 s
            self.assertTrue(1 <= pair <= 6 and pair <= token <= 12)  # the real clip is an ordinary one
            cells.add((pair, target))
        # a 1/24 s pair is never called shorter, a 1/4 s pair never longer
        self.assertEqual({t for p, t in cells if p == 1}, {3, 4, 5, 6})
        self.assertEqual({t for p, t in cells if p == 6}, set(range(6, 13)))
        self.assertEqual({t for p, t in cells if p == 2}, set(range(3, 13)))
        # every cell of the real-video test R2 is drawn (pair, 6 / dial)
        for pair, dial in ((1, 2.0), (2, 0.5), (2, 2.0), (4, 0.5), (4, 1.5), (6, 0.5), (1, 1.5), (4, 0.75)):
            self.assertIn((pair, round(6 / dial)), cells)

    def test_clock_steps(self):
        self.assertEqual(intervals.clock_steps(1, 6, 6, 2.0), (3, 6))
        self.assertEqual(intervals.clock_steps(4, 6, 6, 2.0), (4, 12))
        self.assertEqual(intervals.clock_steps(6, 6, 6, 2.0), (6, 12))
        self.assertEqual(intervals.clock_steps(3, 6, 6, 1.0), (6, 6))  # no rescaling allowed
        low, high = intervals.clock_steps(1, 15, 15, 1.2)  # 60 fps, a narrow range
        self.assertEqual((low, high), (13, 15))

    def test_a_short_video_is_never_overrun(self):
        for n_video in (9, 16, 24, 40, 60):
            rng = np.random.default_rng(n_video)
            for _ in range(400):
                try:
                    indices, times, kind, target = intervals.draw_clip(n_video, 24.0, 16, 2, CLOCK, rng)
                except intervals.ClipTooShort:
                    continue
                self.assertGreaterEqual(int(indices.min()), 0)
                self.assertLess(int(indices[::2].max()) + target, n_video)
                self.assertLess(int(indices.max()), n_video)

    def test_read_clip_decodes_the_frame_the_clock_implies(self):
        seen = set()
        for seed in range(200):
            rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
            indices, times, kind, target = intervals.draw_clip(300, 24.0, 16, 2, CLOCK, rng_a)
            frames, read_times, read_kind = intervals.read_clip(_Reader(300), 16, 2, CLOCK, rng_b)
            self.assertEqual(frames.shape[0], 24)
            self.assertTrue(np.array_equal(read_times, times))
            self.assertTrue(np.array_equal(frames[:16, 0, 0, 0], indices % 251))
            self.assertTrue(np.array_equal(frames[16:, 0, 0, 0], (indices[::2] + target) % 251))
            seen.add(target)
        self.assertGreater(len(seen), 5)


SIGNED = dict(CANONICAL, p_reverse=0.5)


class TestSignedSpacing(unittest.TestCase):
    """`data.interval_p_reverse` (arm w16): a free clip may be shown backward
    with its true times.  Its canonical frame stays 6 frames after the frame
    each token shows first, in the video as filmed."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.clips = [intervals.draw_clip(400, 24.0, 16, 2, SIGNED, rng) for _ in range(6000)]

    def _of(self, wanted):
        return [clip for clip in self.clips if clip[2] == wanted]

    def test_a_quarter_of_the_clips_are_reversed_and_the_other_kinds_keep_their_share(self):
        kinds = [clip[2] for clip in self.clips]
        self.assertEqual(set(kinds), set(intervals.KINDS))
        self.assertAlmostEqual(kinds.count("reference") / len(kinds), 0.25, delta=0.03)
        self.assertAlmostEqual(kinds.count("static") / len(kinds), 0.25, delta=0.03)
        self.assertAlmostEqual(kinds.count("free") / len(kinds), 0.25, delta=0.03)
        self.assertAlmostEqual(kinds.count("reversed") / len(kinds), 0.25, delta=0.03)
        # every free clip, with the share at 1
        rng = np.random.default_rng(1)
        kinds = [intervals.draw_clip(400, 24.0, 16, 2, dict(SIGNED, p_reverse=1.0), rng)[2] for _ in range(800)]
        self.assertNotIn("free", kinds)
        self.assertAlmostEqual(kinds.count("reversed") / len(kinds), 0.5, delta=0.06)

    def test_the_other_kinds_run_forward_with_the_usual_target(self):
        for indices, times, kind, target in self.clips:
            self.assertEqual(target, 6)
            if kind != "reversed":
                self.assertTrue((np.diff(indices) >= 0).all(), kind)
                self.assertTrue((times >= 0).all())
                self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0))

    def test_a_reversed_clip_is_a_free_clip_read_from_its_end(self):
        self.assertGreater(len(self._of("reversed")), 1000)
        for indices, times, kind, target in self._of("reversed"):
            forward = indices[::-1]
            pair, token = int(forward[1] - forward[0]), int(forward[2] - forward[0])
            self.assertTrue(1 <= pair <= 6 and pair <= token <= 12, (pair, token))
            self.assertTrue(np.array_equal(forward, intervals.strided_indices(int(forward[0]), 8, 2, pair, token)))
            # as shown: a token's second frame is `pair` frames EARLIER than
            # its first, and the next token starts `token` frames earlier
            self.assertTrue((indices[1::2] - indices[0::2] == -pair).all())
            self.assertTrue((np.diff(indices[0::2]) == -token).all())
            self.assertGreaterEqual(int(indices.min()), 0)

    def test_the_times_are_the_true_times_and_they_decrease(self):
        for indices, times, kind, target in self._of("reversed"):
            self.assertTrue(np.allclose(times, (indices - indices[0]) / 24.0, rtol=1e-6))
            self.assertEqual(times.dtype, np.float32)
            self.assertEqual(float(times[0]), 0.0)
            self.assertTrue((np.diff(times[0::2]) < 0).all())
            self.assertTrue((times[1::2] - times[0::2] < 0).all())

    def test_the_canonical_frame_is_six_frames_after_the_frame_shown_first_as_filmed(self):
        latest = 0
        for indices, times, kind, target in self._of("reversed"):
            extra = intervals.canonical_indices(indices, 24.0, 2, SIGNED, step=target)
            self.assertTrue(np.array_equal(extra, indices[0::2] + 6))
            # it is later in the video than both frames the token shows
            self.assertTrue((extra > indices[0::2]).all() and (extra > indices[1::2]).all())
            self.assertLess(int(extra.max()), 400)
            latest = max(latest, int(extra.max()))
        self.assertEqual(latest, 399)  # the room left at the end is exactly what is needed

    def test_pairs_and_spacings_are_drawn_as_for_the_free_clips(self):
        def shares(clips):
            pairs = np.array([abs(int(c[0][1] - c[0][0])) for c in clips])
            tokens = np.array([abs(int(c[0][2] - c[0][0])) for c in clips])
            return [(pairs == k).mean() for k in range(1, 7)], tokens.mean()

        (free_pairs, free_token), (back_pairs, back_token) = shares(self._of("free")), shares(self._of("reversed"))
        for a, b in zip(free_pairs, back_pairs):
            self.assertAlmostEqual(a, b, delta=0.04)
        self.assertAlmostEqual(free_token, back_token, delta=0.4)

    def test_it_is_the_clip_the_sign_test_calls_condition_c(self):
        """evals/input_format_study/clocksign.py, condition C: the video
        flipped, a clip taken from it as usual, every time multiplied by -1."""
        from evals.input_format_study import realvideo

        n_video = 400
        seen = 0
        for indices, times, kind, target in self._of("reversed"):
            pair, token = int(indices[0] - indices[1]), int(indices[0] - indices[2])
            if token != realvideo.TOKEN_STRIDE:
                continue
            seen += 1
            position = n_video - 1 - indices  # frame numbers in the flipped video
            self.assertTrue(np.array_equal(position, realvideo.student_frames(int(position[0]), pair)))
            self.assertTrue(np.allclose(times, realvideo.claimed_times(position, -1.0), atol=1e-6))
        self.assertGreater(seen, 20)

    def test_a_short_video_is_never_overrun(self):
        reversed_seen = 0
        for n_video in (9, 16, 24, 40, 60):
            rng = np.random.default_rng(n_video)
            for _ in range(600):
                try:
                    indices, times, kind, target = intervals.draw_clip(
                        n_video, 24.0, 16, 2, dict(SIGNED, p_reverse=1.0), rng
                    )
                except intervals.ClipTooShort:
                    continue
                self.assertGreaterEqual(int(indices.min()), 0)
                self.assertLess(int(indices.max()), n_video)
                self.assertLess(int(indices[::2].max()) + target, n_video)
                reversed_seen += kind == "reversed"
        self.assertGreater(reversed_seen, 100)

    def test_without_canonical_frames_it_needs_no_room_past_the_clip(self):
        rng, last = np.random.default_rng(3), 0
        for _ in range(3000):
            indices, times, kind, target = intervals.draw_clip(60, 24.0, 16, 2, dict(PLAIN, p_reverse=1.0), rng)
            self.assertEqual(target, 0)
            if kind == "reversed":
                last = max(last, int(indices.max()))
        self.assertEqual(last, 59)

    def test_other_frame_rates_and_tubelets(self):
        for fps, tubelet in ((30.0, 2), (60.0, 2), (24.0, 4)):
            settings = dict(SIGNED, p_reverse=1.0)
            step = intervals.canonical_step(fps, settings)
            rng, n = np.random.default_rng(int(fps) + tubelet), 0
            for _ in range(1500):
                indices, times, kind, target = intervals.draw_clip(900, fps, 16, tubelet, settings, rng)
                if kind != "reversed":
                    continue
                n += 1
                tokens = indices.reshape(-1, tubelet)
                self.assertTrue((np.diff(tokens, axis=1) < 0).all())  # inside a token: backward
                self.assertTrue((np.diff(tokens[:, 0]) < 0).all())  # token to token: backward
                self.assertLess(int(tokens[:, 0].max()) + step, 900)
                self.assertTrue(np.allclose(times, (indices - indices[0]) / fps, rtol=1e-6))
            self.assertGreater(n, 300)

    def test_same_seed_same_clips_and_a_different_stream_from_off(self):
        a = [intervals.draw_clip(400, 24.0, 16, 2, SIGNED, np.random.default_rng(7)) for _ in range(1)]
        b = [intervals.draw_clip(400, 24.0, 16, 2, SIGNED, np.random.default_rng(7)) for _ in range(1)]
        self.assertTrue(np.array_equal(a[0][0], b[0][0]))
        self.assertNotEqual(
            TestClockRescaling._fingerprint(SIGNED), TestClockRescaling._fingerprint(CANONICAL)
        )

    def test_read_clip_decodes_the_frames_shown_and_the_frame_ahead_as_filmed(self):
        kinds = set()
        for seed in range(200):
            rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
            indices, times, kind, target = intervals.draw_clip(300, 24.0, 16, 2, SIGNED, rng_a)
            reader = _Reader(300)
            frames, read_times, read_kind = intervals.read_clip(reader, 16, 2, SIGNED, rng_b)
            self.assertEqual(read_kind, kind)
            self.assertTrue(np.array_equal(read_times, times))
            self.assertTrue(np.array_equal(frames[:16, 0, 0, 0], indices % 251))
            self.assertTrue(np.array_equal(frames[16:, 0, 0, 0], (indices[::2] + 6) % 251))
            self.assertEqual(reader.asked[0], sorted(set(reader.asked[0])))  # each frame decoded once
            kinds.add(kind)
        self.assertEqual(kinds, set(intervals.KINDS))

    def test_only_the_reference_clips_are_flagged_native(self):
        for kind in intervals.KINDS:
            flag = intervals.timing_item(np.zeros(16, dtype=np.float32), kind)[1]
            self.assertEqual(int(flag[0]), int(kind == "reference"))

    def test_the_summary_counts_no_reversed_clip_as_static(self):
        times = torch.tensor(np.stack([clip[1] for clip in self._of("reversed")[:50]]))
        pair, spacing, static = intervals.timing_summary(times, 2)
        self.assertLess(pair, 0)
        self.assertLess(spacing, 0)
        self.assertEqual(static, 0.0)

    def test_the_signed_summary_does_not_let_the_two_directions_cancel(self):
        back = torch.tensor(np.stack([clip[1] for clip in self._of("reversed")[:40]]))
        mixed = torch.cat([back, -back, torch.zeros(20, back.shape[1])])  # 40 backward, 40 forward, 20 static
        pair, spacing, static, pair_abs, spacing_abs, share = intervals.timing_summary(mixed, 2, signed=True)
        self.assertEqual(intervals.timing_summary(mixed, 2), (pair, spacing, static))
        self.assertAlmostEqual(pair, 0.0, places=5)
        self.assertAlmostEqual(spacing, 0.0, places=5)
        self.assertAlmostEqual(static, 0.2, places=5)
        self.assertAlmostEqual(share, 0.4, places=5)
        grouped = back.reshape(len(back), -1, 2)
        self.assertAlmostEqual(pair_abs, 0.8 * float((grouped[:, :, 1] - grouped[:, :, 0]).abs().mean()), places=5)
        self.assertGreater(spacing_abs, 0.0)

    def test_the_teacher_s_pair_runs_forward_and_the_token_is_not_instant(self):
        """What canonical.py makes of a reversed clip: the pair (first frame
        shown, the frame 6 on as filmed), told the interval +0.25 s."""
        indices, times, kind, target = self._of("reversed")[0]
        clip = torch.tensor(indices, dtype=torch.float32).reshape(1, 1, 16, 1, 1)
        extra = torch.tensor(indices[::2] + 6, dtype=torch.float32).reshape(1, 1, 8, 1, 1)
        instant = canonical.instant_tokens(torch.tensor(times)[None], 2)
        self.assertFalse(bool(instant.any()))
        pairs = canonical.canonical_pairs(clip, extra, 2, instant)
        self.assertTrue(torch.equal(pairs[:, 0, 0, 0, 0], torch.tensor(indices[::2], dtype=torch.float32)))
        self.assertTrue(torch.equal(pairs[:, 0, 1, 0, 0] - pairs[:, 0, 0, 0, 0], torch.full((8,), 6.0)))
        told = []

        def teacher(clips, gram_mode, training_mode, frame_times):
            told.extend(frame_times)
            return [torch.zeros(len(c), 1, 4) for c in clips]

        canonical.canonical_features(teacher, [clip], [extra], 2, interval_s=0.25, instant=[instant])
        self.assertTrue(torch.equal(told[0], torch.tensor([[0.0, 0.25]]).repeat(8, 1)))


PAST = dict(CANONICAL, canonical_anchor="last")


class TestThePairThatEndsAtTheToken(unittest.TestCase):
    """`data.canonical_anchor: last` (arm w17): no target shows anything after
    the last frame its token sees."""

    @staticmethod
    def _of(settings, n=1500, n_video=400, fps=24.0, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            indices, times, kind, target = intervals.draw_clip(n_video, fps, 16, 2, settings, rng)
            out.append((indices, times, kind, intervals.canonical_indices(indices, fps, 2, settings, step=target)))
        return out

    def test_no_target_shows_what_comes_after_its_token(self):
        ahead = 0
        for fps, step in ((24.0, 6), (30.0, 8), (12.0, 3), (25.0, 6)):
            for indices, _, _, extra in self._of(PAST, fps=fps):
                last = indices[1::2]
                np.testing.assert_array_equal(last - extra, step)  # before it, by the canonical interval
                self.assertGreaterEqual(int(extra.min()), 0)
                self.assertLess(int(indices.max()), 400)
            free = [clip for clip in self._of(CANONICAL, fps=fps) if clip[2] == "free"]
            ahead += sum(int((extra > indices[1::2]).any()) for indices, _, _, extra in free)
        self.assertGreater(ahead, 1000)  # as w14 was trained, most free clips had such a target

    def test_from_the_same_draws_the_teacher_sees_the_same_pair_and_the_student_its_end(self):
        kinds = set()
        for (a, at, akind, aextra), (b, bt, bkind, bextra) in zip(self._of(CANONICAL), self._of(PAST)):
            self.assertEqual(akind, bkind)
            np.testing.assert_array_equal(at, bt)  # the times the student is told
            if akind == "free":
                np.testing.assert_array_equal(bextra, a[::2])  # (first, canonical) of the one ...
                np.testing.assert_array_equal(b[1::2], aextra)  # ... is (canonical, last) of the other
            kinds.add(akind)
        self.assertEqual(kinds, {"reference", "static", "free"})

    def test_reference_clips_are_2_1_s_own(self):
        for fps in (24.0, 30.0):
            for indices, times, kind, extra in self._of(PAST, fps=fps):
                if kind == "reference":
                    window = 16 * (int(np.ceil(fps)) // 4)
                    native = intervals.reference_indices(400, 16, window // 16, end=window)
                    np.testing.assert_array_equal(indices - indices[0], native - native[0])

    def test_a_short_video_is_never_overrun(self):
        kinds, short = set(), 0
        for n_video in range(20, 140):
            rng = np.random.default_rng(n_video)
            for fps in (24.0, 30.0):
                for _ in range(20):
                    try:
                        frames, _, kind = intervals.read_clip(_Reader(n_video, fps), 16, 2, PAST, rng)
                    except intervals.ClipTooShort as why:
                        self.assertIn("too few for a reference clip", str(why))  # never a frame outside the video
                        short += 1
                        continue
                    self.assertEqual(len(frames), 24)
                    kinds.add(kind)
        self.assertEqual(kinds, {"reference", "static", "free"})
        self.assertGreater(short, 0)

    def test_read_clip_decodes_the_frame_before(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            frames, times, kind = intervals.read_clip(_Reader(200), 16, 2, PAST, rng)
            number = frames[:, 0, 0, 0].astype(int)
            np.testing.assert_array_equal(number[16:], number[1:16:2] - 6)
        with self.assertRaisesRegex(intervals.ClipTooShort, "before the video's start"):
            real = intervals.draw_clip
            self.addCleanup(setattr, intervals, "draw_clip", real)
            intervals.draw_clip = lambda *a: (np.arange(16), np.arange(16) / 24, "free", 6)
            intervals.read_clip(_Reader(200), 16, 2, PAST, rng)

    def test_the_teacher_s_pair_is_the_frame_before_and_the_token_s_last(self):
        clip, extra = _clip_and_extra()
        instant = torch.zeros(2, 4, dtype=torch.bool)
        instant[1, 2] = True
        pairs = canonical.canonical_pairs(clip, extra, 2, instant, anchor="last")
        for b in range(2):
            for k in range(4):
                last = clip[b, :, 2 * k + 1]
                self.assertTrue(torch.equal(pairs[4 * b + k][:, 1], last))
                self.assertTrue(torch.equal(pairs[4 * b + k][:, 0], last if (b, k) == (1, 2) else extra[b, :, k]))
        with self.assertRaisesRegex(ValueError, "anchor must be"):
            canonical.canonical_pairs(clip, extra, 2, anchor="middle")
        encoder = _tiny_encoder()
        (features,) = canonical.canonical_features(encoder, [clip], [extra], 2, anchor="last")
        (alone,) = encoder([torch.stack([extra[1, :, 2], clip[1, :, 5]], dim=1)[None]], training_mode=True)
        self.assertTrue(torch.allclose(features[1, 8:12], alone[0], atol=1e-5))
        blank = clip.clone()
        blank[:, :, ::2] = 0.0  # the first frames of the tokens have no part in it
        (same,) = canonical.canonical_features(encoder, [blank], [extra], 2, anchor="last")
        self.assertTrue(torch.equal(same, features))

    def test_what_is_refused(self):
        cfg = {"interval_sampling": "varied", "fps": 4}
        resolve = intervals.resolve_interval_settings
        self.assertEqual(resolve(cfg, canonical=True)["canonical_anchor"], "first")
        self.assertEqual(resolve(dict(cfg, canonical_anchor="last"), canonical=True)["canonical_anchor"], "last")
        for wrong, message in (
            (dict(canonical_anchor="end"), "must be one of"),
            (dict(canonical_anchor="last", interval_p_clock=0.5), "not combined"),
            (dict(canonical_anchor="last", interval_p_reverse=0.5), "not combined"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                resolve(dict(cfg, **wrong), canonical=True)


class TestReadClip(unittest.TestCase):
    def test_the_canonical_frames_follow_the_clip(self):
        for seed in range(20):
            reader = _Reader(300)
            frames, times, kind = intervals.read_clip(reader, 16, 2, CANONICAL, np.random.default_rng(seed))
            self.assertEqual(frames.shape, (24, 2, 2, 3))
            self.assertEqual(times.shape, (16,))
            numbers = frames[:, 0, 0, 0].astype(int)
            drawn, _, _ = intervals.sample_clip(300, 24.0, 16, 2, CANONICAL, np.random.default_rng(seed))
            self.assertTrue(np.array_equal(numbers[:16], drawn % 251))
            self.assertTrue(np.array_equal(numbers[16:], (drawn[0::2] + 6) % 251))
            self.assertEqual(len(reader.asked), 1)  # one decode call, each frame once
            self.assertEqual(reader.asked[0], sorted(set(reader.asked[0])))

    def test_off_reads_the_clip_only(self):
        frames, _, _ = intervals.read_clip(_Reader(300), 16, 2, PLAIN, np.random.default_rng(0))
        self.assertEqual(frames.shape, (16, 2, 2, 3))


class TestItem(unittest.TestCase):
    """What the dataset hands the collator."""

    def test_one_crop_and_one_flip_for_the_clip_and_its_canonical_frames(self):
        """24 copies of one picture go in; if the clip and the canonical
        frames were cropped or flipped separately they would come out as
        different pictures."""
        transform = make_transforms(crop_size=32)
        flipped = set()
        for seed in range(12):
            torch.manual_seed(seed)
            np.random.seed(seed)
            picture = np.random.randint(0, 255, (48, 64, 3), dtype=np.uint8)
            buffer = np.repeat(picture[None], 24, axis=0)
            clip, extra = data.split_canonical(buffer, 16, transform)
            self.assertEqual(tuple(clip.shape), (3, 16, 32, 32))
            self.assertEqual(tuple(extra.shape), (3, 8, 32, 32))
            for t in range(16):
                self.assertTrue(torch.equal(clip[:, t], clip[:, 0]))
            for k in range(8):
                self.assertTrue(torch.equal(extra[:, k], clip[:, 0]), (seed, k))
            flipped.add(bool(clip[0, 0, 0, 0] > clip[0, 0, 0, -1]))
        self.assertEqual(len(flipped), 2)  # the pictures did differ from seed to seed

    def test_without_a_transform_the_split_is_along_time(self):
        buffer = np.arange(24)[:, None, None, None] * np.ones((1, 2, 2, 3))
        clip, extra = data.split_canonical(buffer, 16, None)
        self.assertEqual(clip[:, 0, 0, 0].tolist(), list(range(16)))
        self.assertEqual(extra[:, 0, 0, 0].tolist(), list(range(16, 24)))

    def _dataset(self, settings, length=300):
        """A TimedVideoDataset over one pretend file, built without the
        decoder (its constructor needs decord)."""
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        dataset = data.TimedVideoDataset.__new__(data.TimedVideoDataset)
        dataset.samples, dataset.labels = [tmp.name], [7]
        dataset.per_dataset_indices, dataset.dataset_fpcs = [(0, 0)], [16]
        dataset.shared_transform, dataset.transform = None, lambda buffer: torch.as_tensor(buffer).permute(3, 0, 1, 2)
        dataset.filter_long_videos = int(10**9)
        dataset.interval_settings, dataset.tubelet_size, dataset._rng = settings, 2, None
        readers = []

        def open_video(path, num_threads=-1, ctx=None):
            readers.append(_Reader(length, size=4))
            return readers[-1]

        real = data.VideoReader, data.cpu
        data.VideoReader, data.cpu = open_video, lambda index: None
        self.addCleanup(setattr, data, "VideoReader", real[0])
        self.addCleanup(setattr, data, "cpu", real[1])
        return dataset

    def test_an_item_carries_the_clip_and_one_canonical_frame_per_token(self):
        dataset = self._dataset(CANONICAL)
        (clip, extra), label, timing = dataset.get_item_video(0)
        self.assertEqual(tuple(clip.shape), (3, 16, 4, 4))
        self.assertEqual(tuple(extra.shape), (3, 8, 4, 4))
        self.assertEqual(label, 7)
        # token k's canonical frame is the frame 6 after token k's first frame
        first, later = clip[0, 0::2, 0, 0].long(), extra[0, :, 0, 0].long()
        self.assertTrue(torch.equal(later, (first + 6) % 251))
        # the collator reads the clip length off the last entry of the third item
        self.assertEqual(len(timing[-1]), 16)
        self.assertEqual(tuple(timing[0].shape), (16,))

    def test_a_video_too_short_is_skipped_like_an_unreadable_one(self):
        dataset = self._dataset(CANONICAL, length=8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(dataset.get_item_video(0))
        self.assertTrue(any("skipping" in str(w.message) for w in caught))


def _tiny_encoder(**flags):
    torch.manual_seed(0)
    return MultiSeqWrapper(
        vit.vit_tiny(img_size=32, num_frames=8, tubelet_size=2, use_rope=True, **flags)
    ).eval()


def _clip_and_extra(batch=2, frames=8, size=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    clip = torch.randn(batch, 3, frames, size, size, generator=generator)
    extra = torch.randn(batch, 3, frames // 2, size, size, generator=generator)
    return clip, extra


class _PatchMeans:
    """Stands in for an encoder: a token's feature is the mean of its patch
    in the first frame and in the second."""

    def __init__(self):
        self.calls = []

    def __call__(self, clips, gram_mode=False, training_mode=False, frame_times=None):
        self.calls.append((clips, training_mode, frame_times))
        pool = torch.nn.functional.avg_pool2d
        return [
            torch.stack([pool(c[:, :, t], 16).mean(dim=1).flatten(1) for t in range(2)], dim=-1)
            for c in clips
        ]


class TestPairs(unittest.TestCase):
    def test_a_pair_is_a_token_s_first_frame_and_its_canonical_frame(self):
        clip, extra = _clip_and_extra()
        pairs = canonical.canonical_pairs(clip, extra, 2)
        self.assertEqual(tuple(pairs.shape), (8, 3, 2, 32, 32))
        for b in range(2):
            for k in range(4):
                self.assertTrue(torch.equal(pairs[4 * b + k][:, 0], clip[b, :, 2 * k]))
                self.assertTrue(torch.equal(pairs[4 * b + k][:, 1], extra[b, :, k]))

    def test_the_wrong_number_of_canonical_frames_is_refused(self):
        clip, extra = _clip_and_extra()
        with self.assertRaisesRegex(ValueError, "one canonical frame per token"):
            canonical.canonical_pairs(clip, extra[:, :, :3], 2)
        with self.assertRaisesRegex(ValueError, "one canonical frame per token"):
            canonical.canonical_pairs(clip, extra, 4)

    def test_features_come_back_in_the_student_s_token_order(self):
        clip, extra = _clip_and_extra()
        encoder = _PatchMeans()
        (features,) = canonical.canonical_features(encoder, [clip], [extra], 2)
        self.assertEqual(tuple(features.shape), (2, 4 * 4, 2))  # 4 tokens in time, 2 x 2 patches
        pool = torch.nn.functional.avg_pool2d
        for b in range(2):
            for k in range(4):
                first = pool(clip[b : b + 1, :, 2 * k], 16).mean(dim=1).flatten()
                later = pool(extra[b : b + 1, :, k], 16).mean(dim=1).flatten()
                self.assertTrue(torch.allclose(features[b, 4 * k : 4 * k + 4, 0], first))
                self.assertTrue(torch.allclose(features[b, 4 * k : 4 * k + 4, 1], later))
        (clips, training_mode, frame_times) = encoder.calls[0]
        self.assertTrue(training_mode)  # all output levels, as the targets need
        self.assertIsNone(frame_times)

    def test_the_teacher_sees_each_pair_alone(self):
        """A token's target depends on its own pair and on nothing else in
        the clip or the batch."""
        encoder = _tiny_encoder()
        clip, extra = _clip_and_extra()
        (features,) = canonical.canonical_features(encoder, [clip], [extra], 2)
        self.assertEqual(tuple(features.shape), (2, 16, features.shape[-1]))
        self.assertFalse(features.requires_grad)
        pair = torch.stack([clip[1, :, 4], extra[1, :, 2]], dim=1)[None]  # clip 1, token 2
        (alone,) = encoder([pair], training_mode=True)
        self.assertTrue(torch.allclose(features[1, 8:12], alone[0], atol=1e-5))
        other_clip, other_extra = clip.clone(), extra.clone()
        other_clip[1, :, :4], other_extra[1, :, :2] = 0.0, 0.0  # tokens 0 and 1 of clip 1
        other_clip[0], other_extra[0] = 0.0, 0.0
        (changed,) = canonical.canonical_features(encoder, [other_clip], [other_extra], 2)
        self.assertTrue(torch.allclose(changed[1, 8:], features[1, 8:], atol=1e-5))
        self.assertFalse(torch.allclose(changed[1, :8], features[1, :8], atol=1e-3))

    def test_the_canonical_frame_decides_the_target(self):
        encoder = _tiny_encoder()
        clip, extra = _clip_and_extra()
        (a,) = canonical.canonical_features(encoder, [clip], [extra], 2)
        moved = extra.clone()
        moved[0, :, 3] += 1.0
        (b,) = canonical.canonical_features(encoder, [clip], [moved], 2)
        self.assertFalse(torch.allclose(a[0, 12:], b[0, 12:], atol=1e-3))
        self.assertTrue(torch.equal(a[0, :12], b[0, :12]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_a_timed_frozen_copy_computes_what_the_plain_model_computes(self):
        plain = _tiny_encoder()
        timed = _tiny_encoder(time_positions=True, interval_embedding=True)
        missing = timed.load_state_dict(plain.state_dict(), strict=False)
        self.assertTrue(all("interval_embed." in key for key in missing.missing_keys))
        clip, extra = _clip_and_extra()
        (reference,) = canonical.canonical_features(plain, [clip], [extra], 2)
        (features,) = canonical.canonical_features(timed, [clip], [extra], 2, interval_s=0.25)
        self.assertTrue(torch.allclose(features, reference, atol=1e-5))
        with self.assertRaisesRegex(ValueError, "frame_times"):
            canonical.canonical_features(timed, [clip], [extra], 2)


class TestInstantTokens(unittest.TestCase):
    """`loss.canonical_instant`: a token whose two frames are the same frame
    gets the feature of that frame, not of the canonical pair."""

    # clip 0: tokens 0 and 2 are a frame fed twice; clip 1: none is
    TIMES = torch.tensor(
        [
            [0.0, 0.0, 0.5, 0.75, 1.0, 1.0, 1.5, 1.6],
            [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
        ]
    )
    FLAGS = torch.tensor([[True, False, True, False], [False, False, False, False]])

    def test_a_token_is_instant_when_its_two_frames_have_one_time(self):
        self.assertTrue(torch.equal(canonical.instant_tokens(self.TIMES, 2), self.FLAGS))
        # a small real interval is not an instant
        tiny = torch.tensor([[0.0, 1e-4, 1.0, 1.0]])
        self.assertEqual(canonical.instant_tokens(tiny, 2).tolist(), [[False, True]])

    def test_an_instant_token_s_pair_is_its_first_frame_twice(self):
        clip, extra = _clip_and_extra()
        pairs = canonical.canonical_pairs(clip, extra, 2, self.FLAGS)
        for b in range(2):
            for k in range(4):
                pair = pairs[4 * b + k]
                self.assertTrue(torch.equal(pair[:, 0], clip[b, :, 2 * k]))
                later = clip[b, :, 2 * k] if self.FLAGS[b, k] else extra[b, :, k]
                self.assertTrue(torch.equal(pair[:, 1], later))

    def test_no_flag_set_is_the_canonical_pair_everywhere(self):
        clip, extra = _clip_and_extra()
        plain = canonical.canonical_pairs(clip, extra, 2)
        self.assertTrue(torch.equal(canonical.canonical_pairs(clip, extra, 2, None), plain))
        none = torch.zeros(2, 4, dtype=torch.bool)
        self.assertTrue(torch.equal(canonical.canonical_pairs(clip, extra, 2, none), plain))

    def test_flags_of_the_wrong_shape_are_refused(self):
        clip, extra = _clip_and_extra()
        for flags in (self.FLAGS[:, :3], self.FLAGS[:1], self.FLAGS.T):
            with self.assertRaisesRegex(ValueError, "one instant flag per token"):
                canonical.canonical_pairs(clip, extra, 2, flags)

    def test_an_instant_target_is_the_feature_of_the_frame_fed_twice(self):
        """And it does not depend on the canonical frame; the other tokens'
        targets are what they were."""
        encoder = _tiny_encoder()
        clip, extra = _clip_and_extra()
        (plain,) = canonical.canonical_features(encoder, [clip], [extra], 2)
        (features,) = canonical.canonical_features(encoder, [clip], [extra], 2, instant=[self.FLAGS])
        twice = torch.stack([clip[0, :, 4], clip[0, :, 4]], dim=1)[None]  # clip 0, token 2
        (alone,) = encoder([twice], training_mode=True)
        self.assertTrue(torch.allclose(features[0, 8:12], alone[0], atol=1e-5))
        self.assertFalse(torch.allclose(features[0, 8:12], plain[0, 8:12], atol=1e-3))
        for b, k in ((0, 1), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)):
            self.assertTrue(torch.equal(features[b, 4 * k : 4 * k + 4], plain[b, 4 * k : 4 * k + 4]))
        (moved,) = canonical.canonical_features(
            encoder, [clip], [torch.randn_like(extra)], 2, instant=[self.FLAGS]
        )
        for k in (0, 2):
            self.assertTrue(torch.equal(moved[0, 4 * k : 4 * k + 4], features[0, 4 * k : 4 * k + 4]))
        self.assertFalse(torch.allclose(moved[0, 4:8], features[0, 4:8], atol=1e-3))

    def test_each_clip_group_is_marked_by_its_own_flags(self):
        """Two clip groups of different lengths: the flags of a group go to
        that group's tokens."""
        encoder = _tiny_encoder()
        long_clip, long_extra = _clip_and_extra(frames=8, seed=1)
        short_clip, short_extra = _clip_and_extra(frames=4, seed=2)
        long_flags = self.FLAGS
        short_flags = torch.tensor([[False, True], [True, False]])
        groups = dict(clips=[long_clip, short_clip], extras=[long_extra, short_extra])
        long_out, short_out = canonical.canonical_features(
            encoder, groups["clips"], groups["extras"], 2, instant=[long_flags, short_flags]
        )
        (long_alone,) = canonical.canonical_features(encoder, [long_clip], [long_extra], 2, instant=[long_flags])
        (short_alone,) = canonical.canonical_features(encoder, [short_clip], [short_extra], 2, instant=[short_flags])
        self.assertTrue(torch.allclose(long_out, long_alone, atol=1e-5))
        self.assertTrue(torch.allclose(short_out, short_alone, atol=1e-5))
        (short_plain,) = canonical.canonical_features(encoder, [short_clip], [short_extra], 2)
        self.assertFalse(torch.allclose(short_out, short_plain, atol=1e-3))
        with self.assertRaisesRegex(ValueError, "one instant flag per token"):
            canonical.canonical_features(
                encoder, groups["clips"], groups["extras"], 2, instant=[short_flags, long_flags]
            )

    def test_the_teacher_is_told_interval_0_for_an_instant_token(self):
        clip, extra = _clip_and_extra()
        encoder = _PatchMeans()
        canonical.canonical_features(encoder, [clip], [extra], 2, interval_s=0.25, instant=[self.FLAGS])
        (_, _, frame_times) = encoder.calls[0]
        expected = torch.tensor([[0.0, 0.0 if flag else 0.25] for flag in self.FLAGS.reshape(-1)])
        self.assertTrue(torch.equal(frame_times[0], expected))
        # without flags: every pair at the canonical interval, as before
        canonical.canonical_features(encoder, [clip], [extra], 2, interval_s=0.25)
        (_, _, frame_times) = encoder.calls[1]
        self.assertTrue(torch.equal(frame_times[0], torch.tensor([[0.0, 0.25]]).expand(8, -1)))

    def test_a_timed_frozen_copy_gives_an_instant_token_the_plain_model_s_feature(self):
        plain = _tiny_encoder()
        timed = _tiny_encoder(time_positions=True, interval_embedding=True)
        timed.load_state_dict(plain.state_dict(), strict=False)
        clip, extra = _clip_and_extra()
        (reference,) = canonical.canonical_features(plain, [clip], [extra], 2, instant=[self.FLAGS])
        (features,) = canonical.canonical_features(
            timed, [clip], [extra], 2, interval_s=0.25, instant=[self.FLAGS]
        )
        self.assertTrue(torch.allclose(features, reference, atol=1e-5))


class TestEncoderTerm(unittest.TestCase):
    def test_the_head_starts_as_the_identity(self):
        head = canonical.CanonicalHead(12)
        x = torch.randn(3, 5, 12)
        self.assertTrue(torch.equal(head(x), x))

    def test_kinds(self):
        times = torch.tensor(
            [
                [0.0, 0.25, 0.5, 0.75],  # flagged native below
                [0.0, 0.0, 0.5, 0.5],
                [0.0, 0.04, 0.3, 0.34],
                [0.0, 0.0, 0.5, 0.75],  # decided by the first token
                [0.0, -0.04, -0.3, -0.34],  # shown backward
                [0.0, -0.25, -0.5, -0.75],  # flagged native below: the flag wins
            ]
        )
        native = torch.tensor([True, False, False, False, False, True])
        self.assertEqual(canonical.clip_kinds(times, native, 2).tolist(), [0, 1, 2, 1, 3, 0])

    def test_the_loss_is_reported_for_reversed_clips_apart(self):
        torch.manual_seed(0)
        target = torch.randn(4, 6, 4)
        mask = torch.arange(6)[None].repeat(4, 1)
        mapped = target + torch.tensor([1.0, 2.0, 3.0, 4.0])[:, None, None]
        loss, per_kind = canonical.canonical_encoder_loss(
            [[mapped]], [target], [[mask]], 4, kinds=[torch.tensor([0, 1, 2, 3])]
        )
        self.assertEqual(len(per_kind), canonical.N_KINDS)
        for got, want in zip(per_kind, (1.0, 4.0, 9.0, 16.0)):
            self.assertAlmostEqual(got, want, places=4)
        self.assertAlmostEqual(float(loss), 7.5, places=4)
        _, per_kind = canonical.canonical_encoder_loss(
            [[mapped]], [target], [[mask]], 4, kinds=[torch.tensor([0, 1, 2, 2])]
        )
        self.assertIsNone(per_kind[3])

    def test_the_loss_by_hand(self):
        torch.manual_seed(0)
        target = torch.randn(3, 6, 8)  # two levels of width 4
        mask = torch.tensor([[0, 2], [1, 5], [3, 4]])
        mapped = torch.randn(3, 2, 4)
        kinds = torch.tensor([0, 2, 2])
        loss, per_kind = canonical.canonical_encoder_loss([[mapped]], [target], [[mask]], 4, [kinds])
        per_clip = []
        for b in range(3):
            wanted = target[b, mask[b], 4:]
            per_clip.append(float(((mapped[b] - wanted) ** 2).mean()))
        self.assertAlmostEqual(float(loss), sum(per_clip) / 3, places=6)
        self.assertAlmostEqual(per_kind[0], per_clip[0], places=6)
        self.assertIsNone(per_kind[1])
        self.assertAlmostEqual(per_kind[2], (per_clip[1] + per_clip[2]) / 2, places=6)
        # only the final level is compared
        other = target.clone()
        other[:, :, :4] += 5.0
        same, _ = canonical.canonical_encoder_loss([[mapped]], [other], [[mask]], 4)
        self.assertEqual(float(same), float(loss))

    def test_zero_when_met_and_averaged_over_masks(self):
        target = torch.randn(2, 6, 4)
        masks = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[4, 5], [0, 5]])]
        met = [torch.stack([target[b, m[b]] for b in range(2)]) for m in masks]
        loss, per_kind = canonical.canonical_encoder_loss([met], [target], [masks], 4)
        self.assertEqual(float(loss), 0.0)
        self.assertIsNone(per_kind)
        off = [met[0], met[1] + 1.0]
        loss, _ = canonical.canonical_encoder_loss([off], [target], [masks], 4)
        self.assertAlmostEqual(float(loss), 0.5, places=6)

    def test_the_gradient_reaches_what_was_mapped_and_not_the_target(self):
        target = torch.randn(2, 6, 4, requires_grad=True)
        mapped = torch.randn(2, 2, 4, requires_grad=True)
        mask = torch.tensor([[0, 1], [2, 3]])
        loss, _ = canonical.canonical_encoder_loss([[mapped]], [target.detach()], [[mask]], 4)
        loss.backward()
        self.assertGreater(float(mapped.grad.abs().sum()), 0.0)
        self.assertIsNone(target.grad)


def _models(canonical_head):
    torch.manual_seed(0)
    encoder = MultiSeqWrapper(vit.vit_tiny(img_size=32, num_frames=8, tubelet_size=2, use_rope=True))
    predictor = vit_pred.vit_predictor(
        img_size=32,
        num_frames=8,
        tubelet_size=2,
        embed_dim=192,
        predictor_embed_dim=96,
        depth=4,
        num_heads=4,
        use_rope=True,
        use_mask_tokens=True,
        num_mask_tokens=1,
    )
    return encoder, PredictorMultiSeqWrapper(predictor, canonical_dim=192 if canonical_head else None)


class TestHeadInTheModel(unittest.TestCase):
    def _forward(self, canonical_head):
        encoder, predictor = _models(canonical_head)
        clip, _ = _clip_and_extra()
        visible = [torch.arange(0, 8)[None].repeat(2, 1)]
        hidden = [torch.arange(8, 16)[None].repeat(2, 1)]
        z = encoder([clip], [visible], training_mode=True)
        return z, predictor(z, [visible], [hidden]), predictor

    def test_without_a_head_the_predictor_returns_what_2_1_s_returns(self):
        _, out, predictor = self._forward(False)
        self.assertEqual(len(out), 2)
        self.assertFalse(any("canonical" in name for name, _ in predictor.named_parameters()))

    def test_with_a_head_it_also_maps_the_encoder_s_final_level(self):
        z, out, predictor = self._forward(True)
        self.assertEqual(len(out), 3)
        mapped = out[2]
        self.assertEqual(tuple(mapped[0][0].shape), (2, 8, 192))
        self.assertTrue(torch.equal(mapped[0][0], z[0][0][:, :, -192:]))  # the identity, at the start
        with torch.no_grad():
            predictor.canonical_head.weight.mul_(2.0)
            predictor.canonical_head.bias.add_(1.0)
        again = predictor(z, [[torch.arange(0, 8)[None].repeat(2, 1)]], [[torch.arange(8, 16)[None].repeat(2, 1)]])
        self.assertTrue(torch.allclose(again[2][0][0], 2.0 * z[0][0][:, :, -192:] + 1.0, atol=1e-6))

    def test_the_head_is_not_decayed_and_every_parameter_is_in_one_group(self):
        encoder, predictor = _models(True)
        optimizer, *_ = init_opt(
            is_anneal=False,
            encoder=encoder,
            predictor=predictor,
            iterations_per_epoch=3,
            start_lr=1e-4,
            ref_lr=1e-3,
            warmup=1,
            num_epochs=2,
            wd=0.04,
            final_wd=0.04,
            final_lr=1e-4,
            mixed_precision=False,
        )
        head = {id(p) for p in predictor.canonical_head.parameters()}
        self.assertEqual(len(head), 2)
        holding = [g for g in optimizer.param_groups if any(id(p) in head for p in g["params"])]
        self.assertEqual(len(holding), 1)
        self.assertEqual({id(p) for p in holding[0]["params"]}, head)
        self.assertEqual(holding[0]["weight_decay"], 0)
        self.assertTrue(holding[0]["WD_exclude"])
        grouped = [id(p) for g in optimizer.param_groups for p in g["params"]]
        total = len(list(encoder.parameters())) + len(list(predictor.parameters()))
        self.assertEqual(len(grouped), total)
        self.assertEqual(len(set(grouped)), total)


if __name__ == "__main__":
    unittest.main()
