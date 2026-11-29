# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Linear probes and their statistics for the input-format study.

Everything here is convex or closed-form, in float64, so a fit is the same on
every run.  Uncertainty is always by GROUP (a scene or a video): tokens of one
clip are not independent samples and are never resampled as if they were.
"""

import numpy as np
import torch

RIDGE_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
LOGISTIC_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_scaler(x):
    """Per-dimension mean and standard deviation of the TRAINING features."""
    x = np.asarray(x, dtype=np.float64)
    std = x.std(axis=0)
    return x.mean(axis=0), np.where(std > 1e-12, std, 1.0)


def scale(x, scaler):
    mean, std = scaler
    return (np.asarray(x, dtype=np.float64) - mean) / std


def ridge_fit(x, y, lam):
    """Least squares with an L2 penalty `lam * n` on the weights (not on the
    intercept).  x: [n, D] already scaled; y: [n, K].  Returns (W [D, K], b [K])."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_mean, y - y_mean
    gram = xc.T @ xc + lam * len(x) * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, xc.T @ yc)
    return weights, y_mean - x_mean @ weights


def ridge_predict(x, model):
    weights, bias = model
    return np.asarray(x, dtype=np.float64) @ weights + bias


def ridge_select(x_train, y_train, x_val, y_val, grid=RIDGE_GRID):
    """Fit on the training part for every strength in `grid`; keep the one
    with the smallest mean squared error on the validation part.
    Returns (model, chosen strength)."""
    best = None
    for lam in grid:
        model = ridge_fit(x_train, y_train, lam)
        error = float(np.mean((ridge_predict(x_val, model) - np.reshape(y_val, (len(y_val), -1))) ** 2))
        if best is None or error < best[0]:
            best = (error, model, lam)
    return best[1], best[2]


def logistic_fit(x, y, n_classes, l2, max_iter=200):
    """Multinomial logistic regression, cross-entropy + `l2` * ||W||^2, by
    L-BFGS.  x: [n, D] already scaled; y: [n] integer classes.
    Returns (W [D, K], b [K])."""
    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
    weights = torch.zeros(x_t.shape[1], n_classes, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [weights, bias], max_iter=max_iter, tolerance_grad=1e-8, line_search_fn="strong_wolfe"
    )

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(x_t @ weights + bias, y_t)
        loss = loss + l2 * (weights**2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return weights.detach().numpy(), bias.detach().numpy()


def logistic_scores(x, model):
    weights, bias = model
    return np.asarray(x, dtype=np.float64) @ weights + bias


def group_folds(groups, n_folds, seed=0):
    """Assign every GROUP (not every sample) to one of `n_folds` folds."""
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = {g: i % n_folds for i, g in zip(range(len(unique)), unique[order])}
    return np.array([fold_of[g] for g in groups])


def logistic_select(x, y, groups, n_classes, grid=LOGISTIC_GRID, n_folds=5, seed=0):
    """Choose `l2` by group-wise cross-validated accuracy, then fit on all of
    (x, y).  Returns (model, chosen l2, cross-validated accuracy)."""
    folds = group_folds(groups, n_folds, seed)
    best = None
    for l2 in grid:
        correct = 0
        for fold in range(n_folds):
            held = folds == fold
            if not held.any() or held.all():
                continue
            model = logistic_fit(x[~held], y[~held], n_classes, l2)
            correct += int((logistic_scores(x[held], model).argmax(axis=1) == y[held]).sum())
        accuracy = correct / len(y)
        if best is None or accuracy > best[0]:
            best = (accuracy, l2)
    return logistic_fit(x, y, n_classes, best[1]), best[1], best[0]


def angular_error_deg(predicted_xy, angle_rad):
    """Absolute angle, in degrees, between predicted direction vectors [n, 2]
    and the true angles [n].  90 is chance for a direction drawn at random."""
    predicted = np.arctan2(predicted_xy[:, 1], predicted_xy[:, 0])
    diff = np.abs(predicted - angle_rad) % (2 * np.pi)
    return np.degrees(np.minimum(diff, 2 * np.pi - diff))


def auc(scores, positive):
    """Area under the ROC curve: the probability that a positive sample
    scores above a negative one (ties count half)."""
    scores = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # average ranks over ties
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def group_bootstrap(statistic, groups, n_boot=1000, seed=0):
    """Point estimate and 95% interval of `statistic(sample_index)`, resampling
    GROUPS with replacement.

    `statistic` receives an integer index array into the samples (with
    repeats) and returns a float.  Returns {"value", "low", "high", "groups"}.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    value = float(statistic(np.arange(len(groups))))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        draw = statistic(np.concatenate([members[g] for g in chosen]))
        if np.isfinite(draw):
            draws.append(draw)
    if not draws:
        return {"value": value, "low": float("nan"), "high": float("nan"), "groups": len(unique)}
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"value": value, "low": float(low), "high": float(high), "groups": len(unique)}


def group_reduce(values, groups, reducer=np.median):
    """One number per group (default: the median of its samples), so a scene
    with many tokens does not outweigh the others.  Returns an array ordered
    by np.unique(groups)."""
    values, groups = np.asarray(values, dtype=np.float64), np.asarray(groups)
    return np.array([reducer(values[groups == g]) for g in np.unique(groups)])


def bootstrap_mean(per_group, n_boot=1000, seed=0):
    """Mean over groups of one number per group, with a 95% interval from
    resampling the groups.  Returns {"value", "low", "high", "groups"}."""
    per_group = np.asarray(per_group, dtype=np.float64)
    per_group = per_group[np.isfinite(per_group)]
    if len(per_group) == 0:
        return {"value": float("nan"), "low": float("nan"), "high": float("nan"), "groups": 0}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_group), size=(n_boot, len(per_group)))
    low, high = np.percentile(per_group[picks].mean(axis=1), [2.5, 97.5])
    return {
        "value": float(per_group.mean()),
        "low": float(low),
        "high": float(high),
        "groups": int(len(per_group)),
    }
