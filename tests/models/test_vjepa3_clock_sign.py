# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""The model reads the sign of the clock by every route it has (rotary time
positions, the interval embedding; encoder and predictor).

Added after the independent review of 2026-12-13 of signed spacing
(`data.interval_p_reverse`): no test failed when the model took the
absolute value of an interval, a spacing or a position."""
import unittest

import torch

from app.vjepa_3.models.utils import timing
from tests.models.test_vjepa3_timing import UNIT, _encoder, _predictor, _wake

# pair 3 frames, token 8 frames, 24 fps: a clip shown backward, and the same
# frames under a clock that increases (conditions C and B of clocksign.py)
BACKWARD = -torch.tensor([[0, 3, 8, 11, 16, 19, 24, 27]], dtype=torch.float32).repeat(2, 1) / 24.0


class TestTheSignOfTheClock(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.clip = torch.randn(2, 3, 8, 32, 32)

    def test_token_timing_keeps_the_sign(self):
        mid, interval = timing.token_timing(BACKWARD, 2)
        self.assertTrue(torch.allclose(interval, torch.full((2, 4), -0.125)))
        self.assertTrue(torch.allclose(mid[0], -torch.tensor([1.5, 9.5, 17.5, 25.5]) / 24.0))
        self.assertTrue(torch.allclose(timing.token_spacing(mid), torch.full((2, 4), -1.0 / 3.0)))
        self.assertTrue(torch.allclose(timing.time_positions(mid, UNIT)[0], -torch.arange(4.0) * (2.0 / 3.0)))

    def test_the_embedding_s_features_keep_the_sign_and_zero_stays_apart(self):
        embedding = timing.IntervalEmbedding(16, 0.25, UNIT)
        features = embedding._features(torch.tensor([-0.5, 0.0, 0.5]))
        self.assertTrue(bool(torch.isfinite(features).all()))
        self.assertEqual(features[:, 0].tolist(), [-0.5, 0.0, 0.5])  # the ratio itself
        self.assertEqual(features[:, 1].tolist(), [0.0, 1.0, 0.0])  # "is zero": not for a negative interval
        n = (features.shape[1] - 2) // 2
        self.assertTrue(torch.allclose(features[0, 2 : 2 + n], -features[2, 2 : 2 + n]))  # sines: odd
        self.assertTrue(torch.allclose(features[0, 2 + n :], features[2, 2 + n :]))  # cosines: even
        _wake(embedding)
        interval, spacing = torch.tensor([[0.125, 0.125]]), torch.tensor([[1 / 3, 1 / 3]])
        base = embedding(interval, spacing)
        for other in ((-interval, spacing), (interval, -spacing), (-interval, -spacing)):
            self.assertGreater(float((embedding(*other) - base).abs().max()), 0.1)

    def test_the_encoder_reads_the_sign_by_each_route(self):
        """Same frames, the clock decreasing or increasing: the output differs
        through the rotary positions alone and through the embedding alone."""
        for flags, wake in (({"time_positions": True}, False), ({"interval_embedding": True}, True)):
            with self.subTest(flags=flags):
                model = _encoder(**flags)
                if wake:
                    _wake(model.interval_embed)
                with torch.no_grad():
                    c, b = model(self.clip, frame_times=BACKWARD), model(self.clip, frame_times=-BACKWARD)
                self.assertTrue(bool(torch.isfinite(c).all()))
                self.assertGreater(float((c - b).abs().max()), 1e-4)

    def test_the_embedding_route_reads_the_interval_and_the_spacing_apart(self):
        """Tokens swapped inside only, or the order of the tokens only."""
        model = _encoder(interval_embedding=True)
        _wake(model.interval_embed)
        forward = -BACKWARD
        inside = forward.reshape(2, 4, 2).flip(2).reshape(2, 8)  # interval negative, spacing positive
        with torch.no_grad():
            out = [model(self.clip, frame_times=t) for t in (forward, inside, BACKWARD)]
        self.assertGreater(float((out[0] - out[1]).abs().max()), 1e-3)
        self.assertGreater(float((out[1] - out[2]).abs().max()), 1e-3)

    def test_zero_and_negative_intervals_in_one_batch_are_finite(self):
        model = _encoder(time_positions=True, interval_embedding=True)
        _wake(model.interval_embed)
        times = torch.tensor([[0, 0, -8, -8, -16, -16, -24, -24], [0, -3, -8, -11, -16, -19, -24, -27]]) / 24.0
        out = model(self.clip, frame_times=times)
        out.pow(2).mean().backward()
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))

    def test_the_predictor_reads_the_sign_by_each_route(self):
        torch.manual_seed(2)
        order = torch.stack([torch.randperm(16) for _ in range(2)])
        masks_x, masks_y = order[:, :6].sort(dim=1).values, order[:, 6:11].sort(dim=1).values
        context = torch.randn(2, 6, 4 * 192)
        for flags, wake in (({"time_positions": True}, False), ({"interval_embedding": True}, True)):
            with self.subTest(flags=flags):
                model = _predictor(**flags)
                if wake:
                    _wake(model.interval_embed)
                with torch.no_grad():
                    c = model(context, masks_x, masks_y, frame_times=BACKWARD)[0]
                    b = model(context, masks_x, masks_y, frame_times=-BACKWARD)[0]
                self.assertGreater(float((c - b).abs().max()), 1e-4)
