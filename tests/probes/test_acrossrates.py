# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Test the mixed-frame-rate task (evals/input_format_study/acrossrates.py)
on hand-made rows whose answers are known, and its command on stand-ins."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from evals.input_format_study import acrossrates, pointtrack, probes, run
from tests.probes import test_pointtrack as standins

PAIRS = np.array(pointtrack.PAIR_FRAMES, dtype=np.float64)
STILL_M = -2.0  # what a token says of a point at rest: far under any moving one at 6 frames


def _world(code, n_videos=20, points=12, shared=4, noise=0.05, look=0.0, seed=0, centre=(2.0, 5.0)):
    """Rows of moving and still labels whose tokens are known.

    A video has `points` points, each with three rows.  The first `shared`
    points move in two of their rows and rest in one; of the others half only
    move and half only rest.  Token at a pair: [m, cos, sin, look].  m of a
    moving row is log2 of the length the encoder reports (the displacement
    shown for code "displacement", the displacement in 6 frames for "speed";
    of a still row STILL_M; for "noise" nothing of the motion is in it).  look is a cue of the point,
    the same in every row of it: +look where the point only moves, -look
    where it only rests, 0 where it does both.  The token of the first frame
    shown twice is [STILL_M, 0, 0, look].  centre: the range of the videos'
    typical log2 length.  Returns (rows, fold)."""
    rng = np.random.default_rng(seed)
    video, point, still, cue = [], [], [], []
    for v in range(n_videos):
        for j in range(points):
            if j < shared:
                kinds, mark = [False, False, True], 0.0
            elif (j - shared) % 2 == 0:
                kinds, mark = [False, False, False], look
            else:
                kinds, mark = [True, True, True], -look
            for kind in kinds:
                video.append(v), point.append(j), still.append(kind), cue.append(mark)
    video, point, still, cue = np.array(video), np.array(point), np.array(still), np.array(cue)
    n = len(video)
    typical = rng.uniform(*centre, n_videos)[video]
    length = np.where(still, 0.2, 2.0 ** np.clip(typical + rng.normal(0, 0.7, n), centre[0] - 1.0, 5.9))
    angle = rng.uniform(-np.pi, np.pi, n)
    x = {}
    for pair in PAIRS:
        m = np.log2(length) + (np.log2(pair / 6.0) if code == "displacement" else 0.0)
        m = np.where(still, STILL_M, m)
        turn = np.where(still, 0.0, 1.0)
        if code == "noise":  # nothing of the motion in the token
            m, turn = np.zeros(n), np.zeros(n)
        m = m + noise * rng.normal(size=n)
        x[int(pair)] = np.stack([m, turn * np.cos(angle), turn * np.sin(angle), cue], axis=1).astype(np.float32)
    x[pointtrack.STATIC] = np.stack([np.full(n, STILL_M), np.zeros(n), np.zeros(n), cue], axis=1).astype(np.float32)
    rows = {
        "video": video.astype(np.int32),
        "point": point.astype(np.int32),
        "frame": np.zeros(n, dtype=np.int32),
        "dx": length * np.cos(angle),
        "dy": length * np.sin(angle),
        "still": still,
        "x": x,
    }
    return rows, video % pointtrack.N_FOLDS


def _copy(rows):
    return {**{key: np.array(value) for key, value in rows.items() if key != "x"}, "x": {k: v.copy() for k, v in rows["x"].items()}}


class NearestLabels(unittest.TestCase):
    def test_it_is_the_mean_label_of_the_rows_nearest_by_cosine(self):
        rng = np.random.default_rng(0)
        gallery, queries, labels = rng.normal(size=(200, 6)), rng.normal(size=(37, 6)), rng.normal(size=200)
        unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
        alike = unit(queries) @ unit(gallery).T
        expected = np.array([labels[np.argsort(-row)[:5]].mean() for row in alike])
        np.testing.assert_allclose(acrossrates.nearest_labels(queries, gallery, labels, 5), expected, atol=1e-6)
        # in parts, as a long list of queries is answered
        np.testing.assert_allclose(acrossrates.nearest_labels(queries, gallery, labels, 5, chunk=7), expected, atol=1e-6)
        # the length of a token does not count, its direction does
        np.testing.assert_allclose(acrossrates.nearest_labels(queries * 50, gallery, labels, 5), expected, atol=1e-6)
        one = acrossrates.nearest_labels(queries, gallery, labels, 1)
        np.testing.assert_allclose(one, labels[alike.argmax(axis=1)], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "cannot give"):
            acrossrates.nearest_labels(queries, gallery[:3], labels[:3], 5)


class BestCut(unittest.TestCase):
    def test_no_threshold_does_better_on_the_rows_given(self):
        def balanced(scores, moving, cut):
            return ((scores[moving] > cut).mean() + (scores[~moving] <= cut).mean()) / 2

        rng = np.random.default_rng(0)
        for trial in range(30):
            n = int(rng.integers(4, 60))
            moving = rng.random(n) < rng.uniform(0.2, 0.8)
            moving[:2] = [True, False]
            scores = np.round(rng.normal(size=n) + rng.uniform(0, 2) * moving, 1)  # with ties
            cut = acrossrates.best_cut(scores, moving)
            every = np.concatenate([[scores.min() - 1], (np.unique(scores)[1:] + np.unique(scores)[:-1]) / 2])
            best = max(balanced(scores, moving, c) for c in every)
            self.assertAlmostEqual(balanced(scores, moving, cut), best, places=12, msg=trial)
            self.assertNotIn(cut, scores.tolist() if len(np.unique(scores)) > 1 else [], msg=trial)
        # between the two kinds when they are apart, whichever kind is the more numerous
        self.assertAlmostEqual(acrossrates.best_cut([0.0, 0.1, 0.2, 5.0], [False, False, False, True]), 2.6)
        self.assertAlmostEqual(acrossrates.best_cut([0.0, 4.0, 4.5, 5.0], [False, True, True, True]), 2.0)
        # a higher score is the moving side: with the kinds the other way round no cut separates them
        self.assertLess(balanced(np.array([0.0, 1.0]), np.array([True, False]), acrossrates.best_cut([0.0, 1.0], [True, False])), 0.6)
        self.assertEqual(acrossrates.best_cut([3.0, 3.0, 3.0], [True, False, True]), 3.0)
        with self.assertRaisesRegex(ValueError, "both kinds"):
            acrossrates.best_cut([1.0, 2.0], [True, True])


class RetrievalAcrossPairs(unittest.TestCase):
    def test_a_speed_code_is_retrieved_at_any_pair_and_a_displacement_code_is_off_by_the_ratio(self):
        for code, share in (("speed", 0.0), ("displacement", None)):
            rows, fold = _world(code)
            report = acrossrates.retrieval(rows, fold, n_boot=200)
            for kind in acrossrates.KINDS:
                found = report["kinds"][kind]["fitted"]["6"]
                self.assertGreater(found["as scored"]["sensitivity"]["value"], 0.6, msg=(code, kind))
                if code == "speed":
                    self.assertAlmostEqual(found["as scored"]["share"]["value"], share, delta=0.15, msg=kind)
                else:
                    # under 1: an answer cannot leave the labels the gallery holds, so the slowest rows shown 1
                    # apart are answered with the slowest of the gallery and not with something slower
                    self.assertGreater(found["as scored"]["share"]["value"], 0.55, msg=kind)
                    self.assertLess(found["as scored"]["share"]["value"], 1.05, msg=kind)
                self.assertLess(found["as scored"]["error"]["6"]["value"], 0.45, msg=(code, kind))
                self.assertLess(found["as scored"]["error"]["6"]["value"], report["error_of_mean"]["value"] - 0.3)
                if code == "speed":
                    self.assertLess(found["as scored"]["error"]["1"]["value"], 0.45, msg=kind)
                else:
                    # shown 1 apart against a gallery 6 apart, the neighbours are points that move a sixth as far
                    self.assertGreater(found["as scored"]["error"]["1"]["value"], 1.2, msg=kind)
                    self.assertLess(
                        found["fitted offset"]["error"]["1"]["value"], found["as scored"]["error"]["1"]["value"] - 0.4
                    )

    def test_the_first_place_is_the_gallery_and_the_second_the_pair_shown(self):
        rows, fold = _world("displacement")
        answers, target, video, of = acrossrates.retrieval_answers(rows, fold, "token")
        self.assertEqual(answers.shape, (int((~rows["still"]).sum()), 4, 4))
        self.assertTrue(np.isfinite(answers).all())
        np.testing.assert_array_equal(video, rows["video"][~rows["still"]])
        np.testing.assert_array_equal(of, fold[~rows["still"]])
        np.testing.assert_allclose(target, np.log2(np.hypot(rows["dx"], rows["dy"]))[~rows["still"]])
        # shown 1 apart against the gallery 6 apart the answer is too low; the other way round too high
        self.assertLess(np.mean(answers[:, 3, 0] - target), -1.0)
        self.assertGreater(np.mean(answers[:, 0, 3] - target), 1.0)

    def test_a_row_is_answered_from_the_moving_rows_of_other_folds_only(self):
        rows, fold = _world("speed", noise=0.3)
        before, *_ = acrossrates.retrieval_answers(rows, fold, "token")
        moving = ~rows["still"]
        changed = _copy(rows)
        own = fold == 2
        changed["dx"][own] *= 1000.0  # the labels of one fold
        changed["dy"][own] *= 1000.0
        after, *_ = acrossrates.retrieval_answers(changed, fold, "token")
        np.testing.assert_array_equal(after[own[moving]], before[own[moving]])
        self.assertGreater(np.abs(after[~own[moving]] - before[~own[moving]]).max(), 1.0)
        # nor does it depend on the other rows of its own fold
        changed = _copy(rows)
        half = own & (rows["point"] % 2 == 0)
        for pair in changed["x"]:
            changed["x"][pair][half] = changed["x"][pair][half] * 3.0 + 1.0
        after, *_ = acrossrates.retrieval_answers(changed, fold, "token")
        rest = (own & ~half)[moving]
        np.testing.assert_array_equal(after[rest], before[rest])
        # the still rows are neither asked nor stored
        changed = _copy(rows)
        for pair in changed["x"]:
            changed["x"][pair][rows["still"]] += 7.0
        changed["dx"][rows["still"]] = 99.0
        after, *_ = acrossrates.retrieval_answers(changed, fold, "token")
        np.testing.assert_array_equal(after, before)

    def test_tokens_are_scaled_by_the_gallery_before_they_are_compared(self):
        rows, fold = _world("speed", noise=0.3)
        before, *_ = acrossrates.retrieval_answers(rows, fold, "token")
        changed = _copy(rows)
        for pair in changed["x"]:
            changed["x"][pair][:, 1] *= 1000.0  # one number of the token in other units
            changed["x"][pair][:, 0] += 50.0  # and one from another zero
        after, *_ = acrossrates.retrieval_answers(changed, fold, "token")
        np.testing.assert_allclose(after, before, atol=1e-6)

    def test_the_motion_part_is_the_token_less_its_first_frame_shown_twice(self):
        rows, fold = _world("speed", noise=0.3)
        rows["x"] = {pair: value.astype(np.float64) for pair, value in rows["x"].items()}  # so that adding is exact
        rng = np.random.default_rng(1)
        before, *_ = acrossrates.retrieval_answers(rows, fold, "motion")
        whole, *_ = acrossrates.retrieval_answers(rows, fold, "token")
        changed = _copy(rows)
        look = np.round(rng.normal(0, 30.0, changed["x"][6].shape))  # what a frame shows by itself
        for pair in changed["x"]:
            changed["x"][pair] += look
        after, *_ = acrossrates.retrieval_answers(changed, fold, "motion")
        np.testing.assert_allclose(after, before, atol=1e-9)
        other, *_ = acrossrates.retrieval_answers(changed, fold, "token")
        self.assertGreater(np.abs(other - whole).mean(), 0.2)
        for pair in pointtrack.PAIR_FRAMES:
            np.testing.assert_allclose(
                acrossrates.features(rows, "motion")[pair], rows["x"][pair].astype(np.float64) - rows["x"][pointtrack.STATIC]
            )
        del changed["x"][pointtrack.STATIC]
        with self.assertRaisesRegex(ValueError, "first frame shown twice"):
            acrossrates.features(changed, "motion")
        self.assertEqual(list(acrossrates.retrieval(changed, fold, n_boot=50)["kinds"]), ["token"])
        with self.assertRaisesRegex(ValueError, "one of"):
            acrossrates.features(rows, "other")

    def test_the_report_is_the_tests_own_scoring_of_the_answers(self):
        rows, fold = _world("displacement", noise=0.3, look=1.0)
        few = ~((rows["video"] % 3 == 0) & (rows["point"] > 5))  # videos with different numbers of rows
        rows = {**{key: value[few] for key, value in rows.items() if key != "x"}, "x": {k: v[few] for k, v in rows["x"].items()}}
        fold = fold[few]
        kept = {}
        report = acrossrates.retrieval(rows, fold, neighbours=5, n_boot=100, seed=3, keep=kept)
        self.assertEqual(report["neighbours"], 5)
        self.assertEqual(sorted(kept), ["motion", "token"])
        for kind in acrossrates.KINDS:
            answers, target, video, of = acrossrates.retrieval_answers(rows, fold, kind, 5)
            np.testing.assert_allclose(kept[kind], answers, atol=1e-5)
            direct = pointtrack.told_at_the_readout(answers, target, video, of, n_boot=100, seed=3)
            self.assertEqual(report["kinds"][kind], direct)
        ten, *_ = acrossrates.retrieval_answers(rows, fold, "token")
        self.assertGreater(np.abs(ten - kept["token"]).max(), 0.01)
        # answering with the mean label of the other folds
        moving = ~rows["still"]
        target, of, video = np.log2(np.hypot(rows["dx"], rows["dy"]))[moving], fold[moving], rows["video"][moving]
        off = np.array([abs(target[i] - target[of != of[i]].mean()) for i in range(len(target))])
        by_video = np.mean([off[video == v].mean() for v in np.unique(video)])
        self.assertAlmostEqual(report["error_of_mean"]["value"], by_video, places=6)
        self.assertGreater(abs(by_video - off.mean()), 1e-3)  # a mean over videos, which is not the mean over rows
        self.assertGreater(np.abs(kept["token"] - kept["motion"]).mean(), 0.01)  # each kind is scored as itself
        text = acrossrates.format_retrieval(report)
        self.assertIn("the gallery is shown at that pair", text)
        self.assertIn("retrieval, the token less its first frame shown twice", text)


def _value(report, name, measure, shown):
    return report["readout"][name][measure][report["shown"].index(str(shown))]["value"]


class MovingOrStill(unittest.TestCase):
    def test_fitted_at_one_rate_a_speed_code_carries_over_and_a_displacement_code_does_not(self):
        rows, fold = _world("speed")
        report = acrossrates.moving_or_still(rows, fold, n_boot=100)
        for name in acrossrates.READOUTS:
            for shown in (1, 2, 4, 6):
                for measure in acrossrates.MEASURES:
                    self.assertGreater(_value(report, name, measure, shown), 0.97, msg=(name, measure, shown))
        # slow points: shown 1 apart many of them show less than the classifier fitted 6 apart calls moving
        rows, fold = _world("displacement", centre=(1.0, 3.0))
        report = acrossrates.moving_or_still(rows, fold, n_boot=100)
        as_it_is = _value(report, acrossrates.AT_LABEL, "balanced", 1)
        self.assertGreater(_value(report, acrossrates.AT_LABEL, "balanced", 6), 0.97)
        self.assertLess(as_it_is, 0.88)
        # labels at the pair shown, the pair told, or a map to 6 frames fitted with no label mend it
        for name in (acrossrates.OWN, acrossrates.TOLD, acrossrates.TRANSLATED):
            self.assertGreater(_value(report, name, "balanced", 1), as_it_is + 0.08, msg=name)
        # and so does moving the threshold: with labels, or with none
        entry = report["readout"][acrossrates.AT_LABEL]
        self.assertGreater(entry["balanced_rechosen"][0]["value"], as_it_is + 0.08)
        self.assertGreater(entry["balanced_matched"][0]["value"], as_it_is + 0.05)
        self.assertLess(entry["balanced_matched"][0]["value"], entry["balanced_rechosen"][0]["value"] - 0.01)
        found = acrossrates.moving_or_still_scores(rows, fold)
        for name, key, cuts in (
            (acrossrates.AT_LABEL, "balanced_matched", found["matched"][acrossrates.AT_LABEL]),
            (acrossrates.TRANSLATED, "balanced_matched", found["matched"][acrossrates.TRANSLATED]),
            (acrossrates.AT_LABEL, "balanced_rechosen", found["rechosen"]),
            (acrossrates.TRANSLATED, "balanced", found["threshold"][acrossrates.TRANSLATED]),
        ):
            per = acrossrates._by_video(found["score"][name][:, 0], cuts[:, 0], rows["video"], ~rows["still"], rows["point"])
            self.assertAlmostEqual(report["readout"][name][key][0]["value"], np.nanmean(per["balanced"]), msg=(name, key))
        self.assertAlmostEqual(entry["balanced_rechosen"][3]["value"], _value(report, acrossrates.AT_LABEL, "balanced", 6))
        self.assertAlmostEqual(entry["balanced_matched"][3]["value"], _value(report, acrossrates.AT_LABEL, "balanced", 6))
        # the order of the scores does not depend on any threshold
        self.assertAlmostEqual(
            _value(report, acrossrates.AT_LABEL, "ranked_above", 1), _value(report, acrossrates.OWN, "ranked_above", 1), delta=0.02
        )
        # what the told classifier is told: below 6 frames a moving point shows less, so the input adds
        found = acrossrates.moving_or_still_scores(rows, fold)
        self.assertTrue(all(chosen["coefficient"] < -0.05 for chosen in found["strength"].values()))
        still = acrossrates.moving_or_still_scores(*_world("speed"))
        self.assertTrue(all(abs(chosen["coefficient"]) < 0.02 for chosen in still["strength"].values()))

    def test_every_row_is_scored_by_classifiers_fitted_on_other_folds(self):
        rows, fold = _world("displacement", noise=0.3)
        before = acrossrates.moving_or_still_scores(rows, fold)
        own = fold == 1
        changed = _copy(rows)
        changed["still"][own] = ~changed["still"][own]  # the labels of one fold
        after = acrossrates.moving_or_still_scores(changed, fold)
        for name in acrossrates.READOUTS:
            np.testing.assert_array_equal(after["score"][name][own], before["score"][name][own], err_msg=name)
            np.testing.assert_array_equal(after["threshold"][name][own], before["threshold"][name][own], err_msg=name)
            self.assertGreater(np.nanmax(np.abs(after["score"][name][~own] - before["score"][name][~own])), 0.05, msg=name)
        np.testing.assert_array_equal(after["rechosen"][own], before["rechosen"][own])
        changed = _copy(rows)
        for pair in changed["x"]:
            changed["x"][pair][own] = 3.0  # and its tokens
        after = acrossrates.moving_or_still_scores(changed, fold)
        for name in acrossrates.READOUTS:
            np.testing.assert_array_equal(after["threshold"][name][own], before["threshold"][name][own], err_msg=name)

    def test_what_each_classifier_is_fitted_on_and_shown(self):
        rows, fold = _world("displacement", noise=0.3)
        found = acrossrates.moving_or_still_scores(rows, fold)
        self.assertEqual(found["shown"], [1, 2, 4, 6, pointtrack.STATIC])
        moving, y = ~rows["still"], (~rows["still"]).astype(np.float64)
        for test, validation, train in pointtrack._folds(fold, pointtrack.N_FOLDS):
            fit = train | validation
            at_six, _ = pointtrack._readout(rows["x"][6].astype(np.float64), y, train, validation)
            for p, shown in enumerate(found["shown"]):
                seen = rows["x"][shown].astype(np.float64)
                np.testing.assert_allclose(found["score"][acrossrates.AT_LABEL][test, p], at_six(seen[test])[:, 0])
                cut = acrossrates.best_cut(at_six(seen[fit])[:, 0], moving[fit])
                np.testing.assert_allclose(found["rechosen"][test, p], cut)
                if shown != pointtrack.STATIC:
                    six = at_six(rows["x"][6].astype(np.float64)[fit])[:, 0]
                    called = (six > acrossrates.best_cut(six, moving[fit])).mean()
                    moved = np.quantile(at_six(seen[fit])[:, 0], 1 - called)
                    np.testing.assert_allclose(found["matched"][acrossrates.AT_LABEL][test, p], moved)
                    # the same share of the rows fitted on is called moving at the pair shown as 6 apart
                    self.assertAlmostEqual((at_six(seen[fit])[:, 0] > moved).mean(), called, delta=2 / fit.sum())
                if shown == 6:
                    np.testing.assert_allclose(found["threshold"][acrossrates.AT_LABEL][test], cut)
                    np.testing.assert_allclose(found["threshold"][acrossrates.TRANSLATED][test, :4], cut)
                if shown == pointtrack.STATIC:
                    continue
                own, _ = pointtrack._readout(seen, y, train, validation)
                np.testing.assert_allclose(found["score"][acrossrates.OWN][test, p], own(seen[test])[:, 0])
                np.testing.assert_allclose(
                    found["threshold"][acrossrates.OWN][test, p], acrossrates.best_cut(own(seen[fit])[:, 0], moving[fit])
                )
        self.assertEqual(sorted(found["matched"]), sorted([acrossrates.AT_LABEL, acrossrates.TRANSLATED]))
        for name in found["matched"]:
            self.assertTrue(np.isfinite(found["matched"][name][:, :4]).all() and np.isnan(found["matched"][name][:, 4]).all())
        np.testing.assert_array_equal(found["matched"][acrossrates.TRANSLATED][:, 3], found["matched"][acrossrates.AT_LABEL][:, 3])
        self.assertGreater(
            np.abs(found["matched"][acrossrates.TRANSLATED][:, 0] - found["matched"][acrossrates.AT_LABEL][:, 0]).max(), 0.01
        )
        # the classifiers fitted on the four pairs together, against a direct fit
        pairs = [1, 2, 4, 6]
        log_pair = np.log2(np.array(pairs) / 6.0)
        for test, validation, train in pointtrack._folds(fold, pointtrack.N_FOLDS):
            k = str(int(fold[test][0]))

            def stack(mask):
                x = np.concatenate([rows["x"][pair].astype(np.float64)[mask] for pair in pairs])
                return x, np.tile(y[mask], 4), np.repeat(log_pair, int(mask.sum()))

            (xt, yt, ct), (xv, yv, cv) = stack(train), stack(validation)
            scaler = probes.fit_scaler(np.concatenate([xt, xv]))
            _, lam = probes.ridge_select(probes.scale(xt, scaler), yt, probes.scale(xv, scaler), yv)
            self.assertEqual(lam, found["strength"][k][acrossrates.NOT_TOLD])
            x_fit, y_fit, c_fit = probes.scale(np.concatenate([xt, xv]), scaler), np.concatenate([yt, yv]), np.concatenate([ct, cv])
            plain = probes.ridge_fit(x_fit, y_fit, lam)
            weights, coefficient, bias = pointtrack.ridge_with_free(x_fit, y_fit, c_fit, found["strength"][k][acrossrates.TOLD])
            self.assertAlmostEqual(coefficient, found["strength"][k]["coefficient"])
            for p, pair in enumerate(pairs):
                seen = probes.scale(rows["x"][pair].astype(np.float64)[test], scaler)
                np.testing.assert_allclose(found["score"][acrossrates.NOT_TOLD][test, p], probes.ridge_predict(seen, plain)[:, 0])
                np.testing.assert_allclose(
                    found["score"][acrossrates.TOLD][test, p], seen @ weights + coefficient * log_pair[p] + bias
                )
            np.testing.assert_allclose(
                found["threshold"][acrossrates.NOT_TOLD][test, :4],
                acrossrates.best_cut(probes.ridge_predict(x_fit, plain)[:, 0], y_fit > 0.5),
            )
            np.testing.assert_allclose(
                found["threshold"][acrossrates.TOLD][test, :4],
                acrossrates.best_cut(x_fit @ weights + coefficient * c_fit + bias, y_fit > 0.5),
            )
        # only the classifier fitted 6 apart scores the first frame shown twice
        for name in acrossrates.READOUTS:
            self.assertEqual(np.isfinite(found["score"][name][:, 4]).all(), name == acrossrates.AT_LABEL, msg=name)
            self.assertTrue(np.isfinite(found["score"][name][:, :4]).all(), msg=name)
        np.testing.assert_array_equal(
            found["score"][acrossrates.TRANSLATED][:, 3], found["score"][acrossrates.AT_LABEL][:, 3]
        )
        # the told classifier is told the pair it is shown: its scores differ from the untold one's by pair
        gap = found["score"][acrossrates.TOLD][:, :4] - found["score"][acrossrates.NOT_TOLD][:, :4]
        self.assertGreater(np.abs(gap[:, 0].mean() - gap[:, 3].mean()), 0.05)

    def test_the_translation_goes_from_the_pair_shown_to_six_frames_and_uses_no_label(self):
        """Tokens at the other pairs are a known linear change of the tokens 6
        apart: translated back, the classifier scores them as it scores those."""
        rows, fold = _world("speed", noise=0.3, look=0.5)
        rng = np.random.default_rng(2)
        for pair in (1, 2, 4):
            mix = np.eye(4) + 0.3 * rng.normal(size=(4, 4))
            rows["x"][pair] = (rows["x"][6].astype(np.float64) @ mix + pair).astype(np.float32)
        found = acrossrates.moving_or_still_scores(rows, fold)
        at_six = found["score"][acrossrates.AT_LABEL][:, 3]
        for p in range(3):
            np.testing.assert_allclose(found["score"][acrossrates.TRANSLATED][:, p], at_six, atol=0.05)
            self.assertGreater(np.abs(found["score"][acrossrates.AT_LABEL][:, p] - at_six).mean(), 0.1)
        # no label enters the map: with the labels of the rows fitted on shuffled inside each video, the tokens
        # translated are the same, which shows as the same scores from a classifier held fixed
        fixed = lambda x, y, train, validation: (  # noqa: E731
            (lambda seen: np.asarray(seen)[:, :1] * 1.0, 0.0) if np.ndim(y) == 1 else original(x, y, train, validation)
        )
        original = pointtrack._readout
        shuffled = _copy(rows)
        shuffled["still"] = np.roll(rows["still"], 1)
        with mock.patch.object(pointtrack, "_readout", fixed):
            a = acrossrates.moving_or_still_scores(rows, fold)["score"][acrossrates.TRANSLATED]
            b = acrossrates.moving_or_still_scores(shuffled, fold)["score"][acrossrates.TRANSLATED]
        np.testing.assert_array_equal(a, b)

    def test_inside_one_point_the_look_of_the_patch_cannot_help(self):
        rows, fold = _world("noise", noise=1.0, look=3.0)
        report = acrossrates.moving_or_still(rows, fold, n_boot=100)
        entry = report["readout"][acrossrates.AT_LABEL]
        self.assertEqual(report["shown"], ["1", "2", "4", "6", pointtrack.TWICE])
        for p in range(5):  # the pairs, and the first frame shown twice
            self.assertGreater(entry["ranked_above"][p]["value"], 0.75, msg=p)
            self.assertAlmostEqual(entry["same_point"][p]["value"], 0.5, delta=0.12, msg=p)
        self.assertEqual(report["counts"]["points_of_both_kinds"], 20 * 4)
        self.assertEqual(report["counts"]["videos"], 20)
        self.assertEqual(report["counts"]["moving_rows"] + report["counts"]["still_rows"], len(fold))
        for name in acrossrates.READOUTS:
            lengths = {len(report["readout"][name][measure]) for measure in acrossrates.MEASURES}
            self.assertEqual(lengths, {5 if name == acrossrates.AT_LABEL else 4}, msg=name)
        self.assertEqual(len(entry["balanced_rechosen"]), 5)
        self.assertEqual(len(entry["balanced_matched"]), 4)
        self.assertEqual(len(report["readout"][acrossrates.TRANSLATED]["balanced_matched"]), 4)
        self.assertNotIn("balanced_matched", report["readout"][acrossrates.OWN])
        text = acrossrates.format_moving_or_still(report)
        self.assertIn("the first frame shown twice: ranked above", text)
        self.assertIn("balanced accuracy, threshold chosen at the pair shown with labels", text)
        self.assertEqual(text.count("threshold moved to the pair shown with no label"), 2)
        self.assertEqual(text.count("moving ranked above still in a video"), len(acrossrates.READOUTS))

    def test_the_three_measures_of_one_video_by_hand(self):
        score = np.array([0.9, 0.8, 0.2, 0.6, 0.1, 0.7, np.nan, 0.3, 0.4])
        moving = np.array([True, True, True, False, False, False, True, True, False])
        point = np.array([0, 0, 1, 0, 1, 2, 2, 3, 3])
        video = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1])
        per = acrossrates._by_video(score, np.full(9, 0.5), video, moving, point)
        # video 0, the row with no score left out: moving .9 .8 .2 against still .6 .1 .7
        self.assertAlmostEqual(per["ranked_above"][0], (3 + 3 + 1) / 9)
        self.assertAlmostEqual(per["balanced"][0], (2 / 3 + 1 / 3) / 2)
        # points 0 (.9, .8 above .6) and 1 (.2 above .1); point 2 has no moving row with a score
        self.assertAlmostEqual(per["same_point"][0], 1.0)
        self.assertAlmostEqual(per["ranked_above"][1], 0.0)
        self.assertAlmostEqual(per["balanced"][1], 0.5)
        self.assertAlmostEqual(per["same_point"][1], 0.0)
        # a threshold per row is taken as given
        other = acrossrates._by_video(score, np.where(video == 0, 0.85, 0.5), video, moving, point)
        self.assertAlmostEqual(other["balanced"][0], (1 / 3 + 1.0) / 2)
        # a score at the threshold is not above it: the still row at .6 is called still
        level = acrossrates._by_video(score, np.full(9, 0.6), video, moving, point)
        self.assertAlmostEqual(level["balanced"][0], (2 / 3 + 2 / 3) / 2)
        # a video with one kind only has no number
        lone = acrossrates._by_video(score, np.full(9, 0.5), video, np.ones(9, dtype=bool), point)
        self.assertTrue(np.isnan(lone["ranked_above"]).all() and np.isnan(lone["balanced"]).all())

    def test_what_it_refuses(self):
        rows, fold = _world("speed")
        only = _copy(rows)
        only["still"][:] = False
        with self.assertRaisesRegex(ValueError, "both kinds"):
            acrossrates.moving_or_still_scores(only, fold)
        del only["still"]
        with self.assertRaisesRegex(ValueError, "both kinds"):
            acrossrates.moving_or_still_scores(only, fold)
        short = _copy(rows)
        del short["x"][6]
        with self.assertRaisesRegex(ValueError, "6 frames apart"):
            acrossrates.moving_or_still_scores(short, fold)


class Command(unittest.TestCase):
    def test_the_tokens_are_saved_only_when_asked_and_the_tasks_are_read_from_them_with_no_encoder(self):
        def arrays(path):
            with np.load(path, allow_pickle=False) as saved:
                return {key: saved[key] for key in saved.files}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pointtrack, "MIN_LABELS", 10):
            root = Path(tmp)
            with open(root / "tapvid.pkl", "wb") as handle:
                pickle.dump(standins._with_still_points(standins._moving_patch_file(n_frames=60)), handle)
            plain = standins.Command._still(self, root)
            self.assertFalse((root / "out" / "g0_pointtrack_run_latest_still_tokens.npz").exists())
            with open(root / "out" / "g0_pointtrack_run_latest_still.json") as handle:
                written = json.load(handle)
            before = arrays(root / "out" / "g0_pointtrack_run_latest_still_rows.npz")
            kept = {}
            collect = pointtrack.collect

            def watched(*a, **kw):
                kept["rows"] = collect(*a, **kw)
                return kept["rows"]

            with mock.patch.object(pointtrack, "collect", watched):
                asked = standins.Command._still(self, root, ["--save-tokens"])
            self.assertEqual(sorted(asked), sorted(plain))
            with open(root / "out" / "g0_pointtrack_run_latest_still.json") as handle:
                again = json.load(handle)
            for key in written:
                if key != "seconds":
                    self.assertEqual(again[key], written[key], msg=key)
            after = arrays(root / "out" / "g0_pointtrack_run_latest_still_rows.npz")
            for key in before:
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
            tokens = arrays(root / "out" / "g0_pointtrack_run_latest_still_tokens.npz")
            rows = kept["rows"]["alone"]
            self.assertEqual(sorted(k for k in tokens if k.startswith("x_")), ["x_0", "x_1", "x_2", "x_4", "x_6"])
            for pair, value in rows["x"].items():
                np.testing.assert_array_equal(tokens[f"x_{pair}"], np.asarray(value, dtype=np.float32), err_msg=str(pair))
                self.assertEqual(tokens[f"x_{pair}"].dtype, np.float32)
            for key in ("video", "point", "frame", "dx", "dy", "still", "fold"):
                np.testing.assert_array_equal(tokens[key], after[key], err_msg=key)

            path = str(root / "out" / "g0_pointtrack_run_latest_still_tokens.npz")
            with mock.patch.object(run, "load_encoder", side_effect=AssertionError("no encoder is to be loaded")):
                found = run.main(["pointtrack-tasks", path, "--neighbours", "3", "--seed", "5"])
            found = found[path]
            self.assertEqual(sorted(found), ["moving_or_still", "retrieval"])
            fold = tokens["fold"].astype(int)
            direct_rows = {"x": {p: tokens[f"x_{p}"] for p in (0, 1, 2, 4, 6)}, **{k: tokens[k] for k in ("video", "point", "dx", "dy")}}
            direct_rows["still"] = tokens["still"].astype(bool)
            direct = acrossrates.retrieval(direct_rows, fold, 3, seed=5)
            with open(root / "out" / "g0_pointtrack_run_latest_still_tasks.json") as handle:
                tasks = json.load(handle)
            self.assertEqual(tasks["seed"], 5)
            self.assertEqual(tasks["retrieval"]["neighbours"], 3)
            self.assertEqual(json.loads(json.dumps(run.without_nan(direct))), tasks["retrieval"])
            scores = acrossrates.moving_or_still_scores(direct_rows, fold)
            classed = acrossrates.moving_or_still(direct_rows, fold, scores, seed=5)
            for name in acrossrates.READOUTS:
                self.assertEqual(
                    json.loads(json.dumps(run.without_nan(classed["readout"][name]))),
                    tasks["moving_or_still"]["readout"][name],
                    msg=name,
                )
            self.assertEqual(tasks["moving_or_still"]["counts"], classed["counts"])
            saved = arrays(root / "out" / "g0_pointtrack_run_latest_still_tasks_rows.npz")
            self.assertEqual(list(saved["readouts"]), list(acrossrates.READOUTS))
            for i, name in enumerate(acrossrates.READOUTS):
                np.testing.assert_allclose(saved[f"score_{i}"], scores["score"][name], atol=1e-5, equal_nan=True)
                np.testing.assert_allclose(saved[f"threshold_{i}"], scores["threshold"][name], atol=1e-5, equal_nan=True)
            for i in (0, 1):
                np.testing.assert_allclose(
                    saved[f"matched_{i}"], scores["matched"][acrossrates.READOUTS[i]], atol=1e-5, equal_nan=True
                )
            np.testing.assert_allclose(saved["rechosen"], scores["rechosen"], atol=1e-5, equal_nan=True)
            self.assertEqual(saved["retrieval_token"].shape, (int((~direct_rows["still"]).sum()), 4, 4))
            with self.assertRaisesRegex(SystemExit, "expected the `_tokens.npz`"):
                run.main(["pointtrack-tasks", str(root / "out" / "g0_pointtrack_run_latest_still_rows.npz")])
            np.savez(root / "none_tokens.npz", fold=fold)
            with self.assertRaisesRegex(SystemExit, "no tokens of moving and still rows"):
                run.main(["pointtrack-tasks", str(root / "none_tokens.npz")])


if __name__ == "__main__":
    unittest.main()
