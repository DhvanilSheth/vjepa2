# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where a thing will be, from where it was (evals/input_format_study/foresee.py), against the long way round and on
things whose way of moving is known."""

import unittest

import numpy as np

from evals.input_format_study import foresee

BEFORE, AFTER = (-1.0, -2.0, -4.0), (1.0, 2.0, 4.0, 6.0)


def things(n, last, size, off, seed):
    """n things whose velocity (`size` px a frame) lasts `last` frames, found with errors: (places found before
    [n, 3, 2], places after [n, 4, 2]), relative to where they are."""
    rng, steps = np.random.default_rng(seed), 20  # of a frame
    v, x, at = size * rng.normal(size=(n, 2)), np.zeros((n, 2)), {-4.0: np.zeros((n, 2))}
    keep = np.exp(-1.0 / steps / last)
    for i in range(1, 10 * steps + 1):
        x = x + v / steps
        v = keep * v + size * np.sqrt(1 - keep**2) * rng.normal(size=(n, 2))
        at[-4.0 + i / steps] = x
    near = {round(time, 6): place for time, place in at.items()}
    found = np.stack([near[t] - near[0.0] for t in BEFORE], axis=1) + off * rng.normal(size=(n, 3, 2))
    return found, np.stack([near[t] - near[0.0] for t in AFTER], axis=1)


def times(n, of=BEFORE):
    return np.tile(np.array(of), (n, 1))


class Foreseen(unittest.TestCase):
    def test_the_covariance_is_that_of_velocities_added_up(self):
        at, last, step = np.array([-4.0, -1.0, 2.0, 6.0]), 3.0, 0.01
        u = np.arange(-4, 6, step) + step / 2
        inside = np.stack([np.where(t > 0, (u > 0) & (u < t), -1.0 * ((u < 0) & (u > t))) for t in at])
        alike = np.exp(-np.abs(u[:, None] - u[None]) / last)
        np.testing.assert_allclose(foresee.moves_together(at, last), inside @ alike @ inside.T * step**2, rtol=1e-3)

    def test_it_is_the_mean_given_the_places_worked_out_the_long_way(self):
        rng, n = np.random.default_rng(0), 60
        places, error = 5 * rng.normal(size=(n, 3, 2)), rng.choice([2.0, 6.0, np.inf], (n, 3))
        weights, ahead = rng.dirichlet(np.ones(len(foresee.GRID))), rng.choice([1.0, 4.0, 24.0], n)
        for now in (0.0, 3.0):
            got = foresee.foretell(weights, places, times(n), error, ahead, now)
            for r in range(n):
                there = np.isfinite(error[r])
                if not there.any():
                    np.testing.assert_array_equal(got[r], 0.0)
                    continue
                x, k, logs, means = places[r][there], there.sum(), [], []
                for (s, last, poor), weight in zip(foresee.GRID, weights):
                    every = np.r_[times(1)[0][there], ahead[r]]
                    cover = s**2 * foresee.moves_together(every, last) + (poor * now) ** 2
                    cover[:k, :k] += np.diag((poor * error[r][there]) ** 2)
                    back = np.linalg.inv(cover[:k, :k])
                    means.append(cover[k, :k] @ back @ x)
                    logs.append(np.log(weight) - 0.5 * np.trace(x.T @ back @ x) - np.linalg.slogdet(cover[:k, :k])[1])
                share = np.exp(np.array(logs) - max(logs))
                np.testing.assert_allclose(got[r], share @ np.array(means) / share.sum(), atol=1e-9)

    def test_a_place_marked_by_a_person_is_never_said_to_be_poor(self):
        places, error = np.array([[[3.0, 1.0], [5.0, -2.0]]]), np.array([[2.0, 0.5]])
        got = foresee.explains(places, np.array([[-2.0, 4.0]]), error, marked=[False, True])[0]
        for (s, last, poor), value in zip(foresee.GRID, got):
            cover = s**2 * foresee.moves_together(np.array([-2.0, 4.0]), last) + np.diag([(poor * 2.0) ** 2, 0.25])
            each = -0.5 * np.trace(places[0].T @ np.linalg.inv(cover) @ places[0]) - np.linalg.slogdet(cover)[1]
            self.assertAlmostEqual(value, each - 2 * np.log(2 * np.pi), places=9)

    def test_how_things_move_is_learned(self):
        """Half that stand still and half that go 4 px a frame and keep to it for 10 frames; matches off by 2 px."""
        n = 3000
        found, after = things(n, 10.0, 4.0, 2.0, 0)
        found[::2], after[::2] = 2.0 * np.random.default_rng(1).normal(size=(n // 2, 3, 2)), 0.0
        after = after + 0.5 * np.random.default_rng(2).normal(size=after.shape)
        error = np.tile([2.0] * 3 + [0.5] * 4, (n, 1))
        logs = foresee.explains(np.concatenate([found, after], axis=1), times(n, BEFORE + AFTER), error,
                                marked=[False] * 3 + [True] * 4)  # fmt: skip
        weights = foresee.fit(logs, np.arange(n) % 10)
        self.assertAlmostEqual(weights.sum(), 1.0, places=9)
        by = dict(zip(foresee.GRID, weights))
        self.assertAlmostEqual(sum(w for (s, _, _), w in by.items() if s == 0), 0.5, delta=0.06)
        self.assertGreater(by[4.0, 10.0, 1.0], 0.3)
        self.assertLess(sum(w for (_, _, poor), w in by.items() if poor > 1), 0.08)

        # and used on others: still ones are left where they are, the rest foreseen better than by a plain velocity
        found, true = things(2000, 10.0, 4.0, 2.0, 5)
        quiet = 2.0 * np.random.default_rng(6).normal(size=(2000, 3, 2))
        error = np.full((2000, 3), 2.0)
        for j, h in enumerate(AFTER):
            goes = foresee.foretell(weights, found, times(2000), error, np.full(2000, h))

            def off(place):
                return np.sqrt(((place - true[:, j]) ** 2).sum(axis=1).mean())

            self.assertLess(off(goes), 0.97 * min(off(-found[:, 1] * h / 2), off(-found[:, 2] * h / 4), off(0.0)))
            stays = foresee.foretell(weights, quiet, times(2000), error, np.full(2000, h))
            plain = np.linalg.norm(quiet[:, 2] * h / 4, axis=1).mean()
            self.assertLess(np.linalg.norm(stays, axis=1).mean(), 0.6 * plain)

    def test_a_velocity_is_trusted_less_the_further_ahead_and_the_shorter_it_lasts(self):
        steady = np.tile([[-4.0, 0.0], [-8.0, 0.0], [-16.0, 0.0]], (1, 1, 1))
        goes = {}
        for last in foresee.LASTS:
            weights = np.array([float(one == (4.0, last, 1.0)) for one in foresee.GRID])
            for h in (1.0, 6.0, 24.0):
                it = foresee.foretell(weights, steady, times(1), np.full((1, 3), 0.5), np.array([h]))
                goes[last, h] = it[0, 0] / h
        self.assertGreater(goes[100.0, 1.0], 3.8)  # of 4 px a frame
        for last in foresee.LASTS:
            self.assertTrue(goes[last, 1.0] > goes[last, 6.0] > goes[last, 24.0] > 0)
        for h in (6.0, 24.0):
            self.assertTrue(all(goes[a, h] < goes[b, h] for a, b in zip(foresee.LASTS, foresee.LASTS[1:])))

    def test_a_video_left_out_teaches_nothing_and_each_counts_the_same(self):
        logs = np.log(np.full((40, len(foresee.GRID)), 1e-6))
        video = np.repeat([0, 1, 2], [30, 5, 5])
        for v in range(3):
            logs[video == v, v] = 0.0  # each is explained by one of the grid alone
        np.testing.assert_allclose(foresee.fit(logs, video)[:3], 1 / 3, atol=1e-3)
        np.testing.assert_allclose(foresee.fit(logs, video, leave=0)[:3], [0, 0.5, 0.5], atol=1e-3)
        with self.assertRaises(ValueError):
            foresee.fit(logs[:30], video[:30], leave=0)
