# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Where will a thing be, from the places it was found at before, and how far is that to be trusted?

A velocity taken from two frames and gone on with at full strength is the plainest way to foresee and a poor one.
It takes the error of a match for a motion, h / g times over; and it goes on for ever, where things in real video
turn, stop and shake.  Here the velocity of a thing is a chance quantity that lasts a while:

    its velocity, in each direction, has a size s (pixels a frame) and is forgotten over a time T (frames):
    the covariance of the velocities at two times u apart is s^2 exp(-|u| / T);
    a place it was found at is off by an error of a known size, or of `POOR` times that.

What sizes and times there are, and how often, is learned from the tracks of OTHER videos (`fit`), as the weights of
a grid of (s, T, error); there is nothing else to set.  For one thing the grid is weighed again by how well each
explains the places it was found at, and the place foreseen is the mean over it (`foretell`).  So

  - what hardly moves is left where it is: its small steps are what errors alone give;
  - what goes steadily is carried on, and what shakes is not;
  - every velocity fades with the time ahead, by as much as such things forget theirs;
  - looks need not be evenly spaced, and a look without a match is left out.

It is a Kalman filter's answer with the filter's constants not known but weighed, written out for a few looks.
Times are in frames, places in pixels of the 256-pixel square and relative to the place at time 0."""

import numpy as np

SIZES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # s, pixels of 256 a frame
LASTS = (1.0, 3.0, 10.0, 30.0, 100.0)  # T, frames
POOR = (1.0, 4.0)  # times the error a match is said to have
HAND = 0.5  # px: the error of a place marked by a person, taken to be this
GRID = tuple((s, last, poor) for s in SIZES for last in (LASTS if s else LASTS[:1]) for poor in POOR)
STEPS = 60  # of the fit


def moves_together(times, last):
    """[n] times, none of them 0, before (-) or after (+) time 0 -> [n, n]: the covariance of the moves from time 0
    to each, for velocities of size 1 that are forgotten over `last`."""
    a, b = np.abs(times)[:, None], np.abs(times)[None, :]
    near, far = np.minimum(a, b), np.maximum(a, b)
    fades = np.exp(-near / last), np.exp(-far / last), np.exp(-(far - near) / last)
    same = last * (2 * near - last * (1 - fades[0]) - last * (fades[2] - fades[1]))
    across = -(last**2) * (1 - np.exp(-a / last)) * (1 - np.exp(-b / last))
    return np.where(np.sign(times)[:, None] == np.sign(times)[None, :], same, across)


def _alike(times, error):
    """The rows with the same times and errors, together: yields (rows, times [k], error [k], which [k]) of those
    places that there are (a finite error)."""
    both, code = np.unique(np.concatenate([times, error], axis=1), axis=0, return_inverse=True)
    n = times.shape[1]
    code = code.reshape(-1)
    order = np.argsort(code, kind="stable")
    ends = np.cumsum(np.bincount(code, minlength=len(both)))
    for one, begin, end in zip(both, np.r_[0, ends[:-1]], ends):
        which = np.flatnonzero(np.isfinite(one[n:]))
        yield order[begin:end], one[:n][which], one[n:][which], which


def _spread(times, error, s, last, poor, now):
    """The covariance of the places found, each relative to that of time 0, whose own error is `now`."""
    return s**2 * moves_together(times, last) + np.diag((poor * error) ** 2) + (poor * now) ** 2


def explains(places, times, error, now=0.0, marked=None):
    """How well each of `GRID` explains the places: log likelihoods [rows, grid].

    places [rows, k, 2], times [rows, k], error [rows, k]: infinite where there is no place.  marked [k]: which of
    them people marked, whose error is never `POOR`."""
    out = np.zeros((len(places), len(GRID)))
    for rows, at, off, which in _alike(times, error):
        if len(which) == 0:
            continue  # nothing to go by: as likely under each
        x = places[rows][:, which]
        by_hand = np.zeros(len(which), dtype=bool) if marked is None else np.asarray(marked)[which]
        for i, (s, last, poor) in enumerate(GRID):
            cover = _spread(at, np.where(by_hand, off / poor, off), s, last, poor, now)
            low = np.linalg.cholesky(cover)
            y = np.linalg.solve(low, x.transpose(1, 0, 2).reshape(len(which), -1))
            square = (y**2).sum(axis=0).reshape(len(rows), 2).sum(axis=1)
            out[rows, i] = -0.5 * square - 2 * np.log(np.diag(low)).sum() - len(which) * np.log(2 * np.pi)
    return out


def _shares(logs):
    logs = logs - logs.max(axis=1, keepdims=True)
    shares = np.exp(logs)
    return shares / shares.sum(axis=1, keepdims=True)


def fit(logs, video, leave=None):
    """The weights of `GRID` under which the rows (`explains`, of places found before and of places marked after) are
    likeliest, every video counting the same; the video `leave` is left out."""
    some = video != leave if leave is not None else np.ones(len(video), dtype=bool)
    if not some.any():
        raise ValueError("no video to learn from")
    _, code, count = np.unique(video[some], return_inverse=True, return_counts=True)
    share = 1.0 / count[code] / len(count)
    seen = logs[some] - logs[some].max(axis=1, keepdims=True)
    likely, weights = np.exp(seen), np.full(len(GRID), 1.0 / len(GRID))
    for _ in range(STEPS):
        each = likely * weights
        weights = share @ (each / each.sum(axis=1, keepdims=True))
    return weights


def foretell(weights, places, times, error, ahead, now=0.0):
    """The place foreseen `ahead` [rows] frames after time 0, relative to the place found at time 0: [rows, 2]."""
    with np.errstate(divide="ignore"):
        shares = _shares(explains(places, times, error, now) + np.log(weights))
    out = np.zeros((len(places), 2))
    for rows, at, off, which in _alike(times, error):
        if len(which) == 0:
            continue
        x = places[rows][:, which]
        soon, code = np.unique(ahead[rows], return_inverse=True)
        parts = np.zeros((len(soon), len(GRID), len(which)))  # of each place found, in the place foreseen
        for i, (s, last, poor) in enumerate(GRID):
            if s == 0 and now == 0:
                continue  # it stays
            # the move from time 0 to so far ahead, against that to each time before it
            fades = (1 - np.exp(-soon / last))[:, None] * (1 - np.exp(-np.abs(at) / last))[None]
            with_it = -(s**2) * last**2 * fades + (poor * now) ** 2
            parts[:, i] = np.linalg.solve(_spread(at, off, s, last, poor, now), with_it.T).T
        for j in range(len(soon)):
            mine = code.reshape(-1) == j
            out[rows[mine]] = np.einsum("nk,nkd->nd", shares[rows[mine]] @ parts[j], x[mine])
    return out
