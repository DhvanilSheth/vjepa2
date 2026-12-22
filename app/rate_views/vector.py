# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The velocity VECTOR read from features, for V3_STRING/STATE_AND_STEP_DESIGN.md.

WHY A SECOND READING
--------------------
The point-track test reads the logarithm of how far a point moves with a
linear readout.  Features that are linear in the velocity change sign when
the motion does and the logarithm does not, so on a perfect velocity that
readout follows nothing (sensitivity 0).  Here the readout, linear too, is of
the move itself, (dx, dy) in pixels over 0.25 s.  It is fitted on scenes at
one gap between the frames and used on other scenes at every gap.

WHAT IS GIVEN, for the readout fitted at each pair of frames
------------------------------------------------------------
  gain         mean over scenes of (answer along the true way / true length),
               at every pair.  1 is right; a displacement code read at 1
               frame by a readout fitted at 6 gives 1/6.
  slope        least squares of log2(gain) on log2(pair / fitted pair).  Not
               given if the interval of any of the gains holds 0: there is no
               logarithm.
  degree       at the pair fitted at, the rows in `GROUPS` equal groups by
               length: the slope of log2(mean answer along the true way) on
               log2(mean length).  1 for a velocity, 1/2 for its square root.
  share        slope over degree, as the point-track test has it over the
               sensitivity: 0 for features that do not depend on the gap, 1
               for a displacement code.  THE SLOPE ALONE IS NOT THIS.  Tokens
               that hold the way and the logarithm of the displacement apart
               give a slope of 0, since the way does not change with the gap
               and is all a linear readout of the move can use; their degree
               is 0 too, and no share is given under a degree of `READABLE`.
  readable     gain and degree of `READABLE` or more AT THE PAIR FITTED AT.
               There is no such floor for the gain at the others: a low gain
               there is the failure to be seen.
  directions   of the 2 x 2 map from the true way to the answer, each over
               the true length: the weaker direction over the stronger.  1
               for a velocity, 0 for features with one direction only, which
               pass all of the above.

Two readings of what else the features hold:

  swapped      the same scenes with the same motion and another look
               (`world.other_look`): the part of the features' spread that
               changes.  0 if motion and place fix them, 1 if nothing of
               them stays.
  colour       R2 of a linear readout of the colour of what is on the patch,
               on scenes it was not fitted on.

Intervals are from resampling scenes.
"""

import numpy as np

from evals.input_format_study import pointtrack, probes

PAIRS = pointtrack.PAIR_FRAMES
READABLE = 0.25  # gain and degree at the pair fitted at, as the sensitivity line of the point-track test
GROUPS = 6  # by length, for the degree


def out_of_fold(x, y, fold, n_folds, at=None):
    """Answers [rows, *, K] of ridge readouts of y [rows, K] from x [rows, D],
    each row by the readout of a fold it was not in.  `at`: the features to
    answer from, a list; else x itself (and the second axis is left out)."""
    several = [x] if at is None else at
    out = np.full((len(y), len(several), y.shape[1]), np.nan)
    for test, validation, train in pointtrack._folds(fold, n_folds):
        predict, _ = pointtrack._readout(x, y, train, validation)
        for k, features in enumerate(several):
            out[test, k] = predict(features[test])
    return out[:, 0] if at is None else out


def _sums(values, scene):
    """Sums of values [rows, ...] over the rows of each scene, [scenes, ...]."""
    names, which = np.unique(scene, return_inverse=True)
    out = np.zeros((len(names),) + values.shape[1:])
    np.add.at(out, which, values)
    return out


def _resampled(n, n_boot, seed):
    """How often each of n scenes is in each resample, [n_boot, n]."""
    picks = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(p, minlength=n) for p in picks]).astype(np.float64)


def _line(x, y):
    """Least-squares slope of y [..., n] on x [..., n]."""
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    return (x * y).sum(axis=-1) / (x * x).sum(axis=-1)


def _log2(values):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(values > 0, np.log2(np.where(values > 0, values, 1.0)), np.nan)


def _weaker_over_stronger(xx, xy):
    """xx [..., 3, 3] and xy [..., 3, 2]: normal equations of the answer on (way, 1)."""
    size = np.linalg.svd(np.linalg.solve(xx, xy)[..., :2, :], compute_uv=False)
    return size[..., 1] / size[..., 0]


def read(rows, fold, n_folds=pointtrack.N_FOLDS, n_boot=500, seed=0):
    """rows: as `pointtrack.analyse` takes ("x" {pair: [rows, D]}, "video",
    "dx", "dy": pixels over 0.25 s), moving rows only.  Returns {fitted pair:
    {"gain": {pair: ...}, "slope", "degree", "share", "directions",
    "readable"}}, each number with an interval from resampling scenes
    ("video")."""
    move = np.stack([rows["dx"], rows["dy"]], axis=1).astype(np.float64)
    length = np.linalg.norm(move, axis=1)
    if not (length > 0).all():
        raise ValueError("a row that does not move has no way to go: give the moving rows only")
    way, scene = move / length[:, None], np.asarray(rows["video"])
    weights = _resampled(len(np.unique(scene)), n_boot, seed)
    n_in_scene = _sums(np.ones(len(scene)), scene)
    group = np.minimum((np.argsort(np.argsort(length, kind="stable")) * GROUPS) // len(length), GROUPS - 1)
    member = np.eye(GROUPS)[group]
    per_group, lengths = _sums(member, scene), _sums(member * length[:, None], scene)
    basis = np.concatenate([way, np.ones((len(way), 1))], axis=1)
    xx = _sums(basis[:, :, None] * basis[:, None, :], scene)
    interval, scenes = pointtrack._interval, len(n_in_scene)
    out = {}
    for f, fitted in enumerate(PAIRS):
        answer = out_of_fold(rows["x"][fitted], move, fold, n_folds, at=[rows["x"][pair] for pair in PAIRS])
        along = (answer * way[:, None]).sum(axis=2)  # [rows, pairs] px
        gain = _sums(along / length[:, None], scene) / n_in_scene[:, None]  # [scenes, pairs]
        value, draws = gain.mean(axis=0), weights @ gain / scenes
        gains = {str(pair): interval(value[k], draws[:, k], scenes) for k, pair in enumerate(PAIRS)}
        shift = np.log2(np.array(PAIRS) / fitted)
        slope, slopes = _line(shift, _log2(value)), _line(shift, _log2(draws))
        not_given = interval(float("nan"), np.array([]), scenes)
        lost = any(g["low"] <= 0 for g in gains.values())
        mine = _sums(member * along[:, [f]], scene)

        def degree(weight):
            with np.errstate(divide="ignore", invalid="ignore"):
                count = weight @ per_group
                return _line(_log2(weight @ lengths / count), _log2(weight @ mine / count))

        xy = _sums(basis[:, :, None] * (answer[:, f] / length[:, None])[:, None, :], scene)
        everyone = np.ones(scenes)
        of_degree, degrees = degree(everyone), degree(weights)
        held = bool(of_degree >= READABLE)  # False if it could not be read
        out[str(fitted)] = {
            "gain": gains,
            "slope": not_given if lost else interval(slope, slopes, scenes),
            "degree": interval(of_degree, degrees, scenes),
            "share": interval(slope / of_degree, slopes / degrees, scenes) if held and not lost else not_given,
            "directions": interval(
                _weaker_over_stronger(xx.sum(axis=0), xy.sum(axis=0)),
                _weaker_over_stronger(np.tensordot(weights, xx, 1), np.tensordot(weights, xy, 1)),
                scenes,
            ),
            "readable": bool(value[f] >= READABLE) and held,
        }
    return out


def swapped(one, other, scene, n_boot=500, seed=0):
    """The part of the spread of features that changes between two versions of
    the same rows, one [rows, D] and other [rows, D]: the mean squared
    distance between the two over twice the variance about the common mean."""
    one, other = np.asarray(one, dtype=np.float64), np.asarray(other, dtype=np.float64)
    apart = _sums(np.square(one - other).sum(axis=1), scene)
    size = _sums(np.square(one).sum(axis=1) + np.square(other).sum(axis=1), scene)
    total, rows = _sums(one + other, scene), _sums(np.ones(len(one)), scene)

    def part(weight):
        n = 2.0 * (weight @ rows)
        spread = weight @ size / n - np.square(weight @ total / n[..., None]).sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(spread > 0, weight @ apart / n / spread, np.nan)

    weights = _resampled(len(rows), n_boot, seed)
    return pointtrack._interval(float(part(np.ones((1, len(rows))))[0]), part(weights), len(rows))


def r2(x, y, fold, n_folds=pointtrack.N_FOLDS):
    """R2 of a linear readout of y [rows, K] from x, on folds it was not
    fitted on, the K numbers together."""
    y = np.asarray(y, dtype=np.float64)
    answer = out_of_fold(x, y, fold, n_folds)
    return float(1.0 - np.square(answer - y).sum() / np.square(y - y.mean(axis=0)).sum())


def format_read(report):
    """One line for each pair a readout was fitted at."""

    def number(entry):
        if not np.isfinite(entry["value"]):
            return "not given"
        return f"{entry['value']:+.2f} [{entry['low']:+.2f}, {entry['high']:+.2f}]"

    lines = []
    for fitted, entry in report.items():
        gains = " ".join(f"{entry['gain'][str(pair)]['value']:.2f}" for pair in PAIRS)
        lines.append(
            f"  vector, fitted at {fitted}: gain at {', '.join(map(str, PAIRS))} frames {gains}   share "
            f"{number(entry['share'])}   degree {number(entry['degree'])}   directions "
            f"{number(entry['directions'])}   readable: {'yes' if entry['readable'] else 'no'}"
        )
    return "\n".join(lines)
