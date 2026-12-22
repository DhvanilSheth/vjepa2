"""Two uses of a lone token at a frame rate other than the one it was stored
or fitted at, with the interval told to nobody: the mixed-frame-rate task.

Both take the rows of `run pointtrack-still` (moving and still labels, the
token of each pair of the test fed alone, and the token of the first frame
shown twice) from a file that command saved with `--save-tokens`.  No encoder
is run here and nothing here is a benchmark of a downstream task: the labels
are the point tracks of the test itself.

Retrieval (`retrieval`).  Nothing is fitted.  A moving row shown at one pair
is answered by the mean label of the tokens nearest to it (cosine, features
scaled by the gallery) among the moving rows of the OTHER folds' videos shown
at another pair, the gallery.  The answers have the shape of the test's own
(`[rows, gallery pair, pair shown]`), so they are scored by
`pointtrack.told_at_the_readout`: as retrieved, with log2 of the ratio of the
two pairs taken off (someone who knows both intervals), with that times a
coefficient measured on other videos from no label, and with the gallery at
the pair shown.  Two kinds of feature: the token, and the token less the
token of its first frame shown twice (what the second frame adds), since the
nearest whole tokens may be alike in look and not in motion.

Moving or still (`moving_or_still`).  A linear classifier (ridge on 0 and 1,
strength chosen on a validation fold, as every readout of the test) is fitted
on the moving and the still rows of the other folds and scores the rows of a
fold.  Five ways of having one:
  fitted at 6               fitted on tokens 6 frames apart, used as it is at
                            every pair: nothing is told and nothing fitted at
                            the pair shown.
  translated to 6           the same classifier, on tokens first passed
                            through a linear map from the pair shown to 6
                            frames apart, fitted on the other folds' videos
                            with no label (the same rows shown both ways).
  all pairs, not told       one classifier fitted on the four pairs together.
  all pairs, told           the same with log2 of the pair as an input whose
                            coefficient is not penalised.
  fitted at the pair shown  labels at the rate met.
Scored for each pair shown: moving ranked above still inside a video (does
not depend on a threshold), the same inside one point that both moves and
rests (the look of the patch cannot help), and the balanced accuracy at the
threshold fitted with the classifier.  For "fitted at 6" and "translated to
6" also with the threshold moved to the pair shown with no label: the one
that calls moving the same share of the rows fitted on, shown at that pair,
as the fitted threshold calls at 6 frames (unlabelled video at both rates).
For "fitted at 6" also with the threshold chosen again at the pair shown
(needs labels there), and on the first frame shown twice (what the
classifier reads from one frame).
"""

import numpy as np

from evals.input_format_study import pointtrack, probes

KINDS = ("token", "motion")  # the token; the token less the token of its first frame shown twice
NEIGHBOURS = 10
AT_LABEL = "fitted at 6"
TRANSLATED = "translated to 6"
NOT_TOLD = "all pairs, not told"
TOLD = "all pairs, told"
OWN = "fitted at the pair shown"
READOUTS = (AT_LABEL, TRANSLATED, NOT_TOLD, TOLD, OWN)
MEASURES = ("ranked_above", "same_point", "balanced")


def _pairs(rows):
    return [pair for pair in pointtrack.PAIR_FRAMES if pair in rows["x"]]


def _moving(rows):
    n = len(rows["video"])
    return ~np.asarray(rows["still"], dtype=bool) if "still" in rows else np.ones(n, dtype=bool)


def features(rows, kind):
    """{pair: [rows, D]} of the kind named: "token", or "motion", the token
    less the token of its first frame shown twice."""
    pairs = _pairs(rows)
    if kind == "token":
        return {pair: np.asarray(rows["x"][pair]) for pair in pairs}
    if kind == "motion":
        if pointtrack.STATIC not in rows["x"]:
            raise ValueError("the motion part needs the token of the first frame shown twice")
        first = np.asarray(rows["x"][pointtrack.STATIC], dtype=np.float64)
        return {pair: np.asarray(rows["x"][pair], dtype=np.float64) - first for pair in pairs}
    raise ValueError(f"kind {kind!r}: one of {KINDS}")


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nearest_labels(queries, gallery, labels, neighbours=NEIGHBOURS, chunk=1024):
    """For each query row, the mean label of the `neighbours` gallery rows
    nearest to it by cosine.  queries [n, D], gallery [m, D], labels [m]."""
    if len(gallery) < neighbours:
        raise ValueError(f"a gallery of {len(gallery)} rows cannot give {neighbours} neighbours")
    stored = _unit(np.asarray(gallery, dtype=np.float64)).astype(np.float32)
    labels = np.asarray(labels, dtype=np.float64)
    out = np.empty(len(queries))
    for start in range(0, len(queries), chunk):
        asked = _unit(np.asarray(queries[start : start + chunk], dtype=np.float64)).astype(np.float32)
        alike = asked @ stored.T
        top = np.argpartition(-alike, neighbours - 1, axis=1)[:, :neighbours]
        out[start : start + chunk] = labels[top].mean(axis=1)
    return out


def retrieval_answers(rows, fold, kind, neighbours=NEIGHBOURS):
    """The answers of the retrieval on the moving rows.

    Returns (answers [moving rows, gallery pair, pair shown] of log2 px in
    0.25 s, the label, the video and the fold of those rows).  A row is
    answered from the moving rows of the folds its video is not in, shown at
    the gallery pair; both are scaled by the mean and spread of that gallery."""
    pairs = _pairs(rows)
    moving = _moving(rows)
    x = {pair: value[moving] for pair, value in features(rows, kind).items()}
    target = np.log2(np.hypot(np.asarray(rows["dx"])[moving], np.asarray(rows["dy"])[moving]))
    video, fold = np.asarray(rows["video"])[moving], np.asarray(fold)[moving]
    answers = np.full((len(target), len(pairs), len(pairs)), np.nan)
    for k in np.unique(fold):
        asked, stored = fold == k, fold != k
        if stored.sum() < neighbours:
            continue
        for g, kept in enumerate(pairs):
            scaler = probes.fit_scaler(x[kept][stored])
            gallery = probes.scale(x[kept][stored], scaler)
            for p, shown in enumerate(pairs):
                answers[asked, g, p] = nearest_labels(
                    probes.scale(x[shown][asked], scaler), gallery, target[stored], neighbours
                )
    return answers, target, video, fold


def retrieval(rows, fold, neighbours=NEIGHBOURS, n_boot=1000, seed=0, keep=None):
    """The retrieval across pairs, scored as the test's readouts are.

    Returns {"neighbours", "error_of_mean", "kinds": {kind: a report of
    `pointtrack.told_at_the_readout`, in which "fitted at" a pair is the
    gallery shown at that pair}}.  error_of_mean: the error of answering every
    row with the mean label of the other folds, what the retrieval must beat.
    With `keep`, a dict, the answers of each kind are put in it."""
    pairs = _pairs(rows)
    report = {"neighbours": neighbours, "pairs": pairs, "kinds": {}}
    for kind in KINDS:
        if kind == "motion" and pointtrack.STATIC not in rows["x"]:
            continue
        answers, target, video, of = retrieval_answers(rows, fold, kind, neighbours)
        report["kinds"][kind] = pointtrack.told_at_the_readout(answers, target, video, of, pairs, n_boot, seed)
        if keep is not None:
            keep[kind] = answers.astype(np.float32)
    of_mean = np.full(len(target), np.nan)
    for k in np.unique(of):
        if (of != k).any():
            of_mean[of == k] = np.abs(target[of == k] - target[of != k].mean())
    known = np.isfinite(of_mean)
    report["error_of_mean"] = pointtrack._video_mean(of_mean[known], video[known], n_boot, seed)
    return report


def format_retrieval(report):
    lines = [
        f"retrieval across pairs: each moving row answered by the mean label of the {report['neighbours']} nearest "
        "tokens of other folds' videos; below, \"fitted at\" a pair means the gallery is shown at that pair; "
        f"answering with the mean label of the other folds is off by {report['error_of_mean']['value']:.2f} octaves"
    ]
    for kind, found in report["kinds"].items():
        title = "the token" if kind == "token" else "the token less its first frame shown twice"
        lines.append(pointtrack.format_told(found, title=f"retrieval, {title}"))
    return "\n".join(lines)


def best_cut(scores, moving):
    """The threshold that separates the moving rows from the still rows it is
    given best: a row is called moving when its score is above it, and the
    mean of the two shares called rightly (the balanced accuracy) is the
    highest any threshold reaches on these rows.  It lies halfway between two
    neighbouring scores; of several that do as well, the lowest."""
    scores, moving = np.asarray(scores, dtype=np.float64), np.asarray(moving, dtype=bool)
    if not moving.any() or moving.all():
        raise ValueError("a threshold needs rows of both kinds")
    order = np.argsort(scores, kind="stable")
    ranked, kind = scores[order], moving[order]
    # a cut after place i calls the rows up to i still and the rest moving
    still_right = np.cumsum(~kind) / (~kind).sum()
    moving_right = 1.0 - np.cumsum(kind) / kind.sum()
    apart = np.flatnonzero(ranked[1:] > ranked[:-1])  # only between scores that differ
    if len(apart) == 0:
        return float(ranked[0])
    best = apart[np.argmax((still_right + moving_right)[apart])]
    return float((ranked[best] + ranked[best + 1]) / 2)


def moving_or_still_scores(rows, fold, n_folds=pointtrack.N_FOLDS, grid=probes.RIDGE_GRID):
    """The scores of the five classifiers on every row.

    rows: a layout "alone" with "still" [rows] bool and, in "x", every pair
    and the first frame shown twice.  Returns {"shown": the pairs and then
    the first frame twice, "score": {readout: [rows, shown]}, "threshold":
    {readout: [rows, shown]}, "matched": {readout: [rows, shown]} for the two
    classifiers fitted at 6, "rechosen": [rows, shown], "strength": {...}}.
    A row is scored by classifiers fitted on the folds its video is not in.
    A threshold is the one that best separates the two kinds on the rows the
    classifier was fitted on (`best_cut`), shown as they were when it was
    fitted.  Only "fitted at 6" scores the first frame twice.  "rechosen" is,
    for "fitted at 6", that threshold found again on the same rows shown at
    the pair shown: it uses labels at that pair.  "matched" uses none: the
    threshold above which the same share of those rows lies, shown at the
    pair shown, as lies above the fitted threshold at 6 frames."""
    pairs = _pairs(rows)
    if pointtrack.CANONICAL_FRAMES not in pairs:
        raise ValueError(f"no token {pointtrack.CANONICAL_FRAMES} frames apart to fit the classifier on")
    if "still" not in rows or not np.asarray(rows["still"]).any() or np.asarray(rows["still"]).all():
        raise ValueError("moving or still needs rows of both kinds")
    shown = pairs + ([pointtrack.STATIC] if pointtrack.STATIC in rows["x"] else [])
    x = {pair: np.asarray(rows["x"][pair], dtype=np.float64) for pair in shown}
    moving = _moving(rows)
    y = moving.astype(np.float64)
    fold = np.asarray(fold)
    label = pairs.index(pointtrack.CANONICAL_FRAMES)
    log_pair = np.log2(np.array(pairs, dtype=np.float64) / pointtrack.CANONICAL_FRAMES)
    empty = lambda: np.full((len(y), len(shown)), np.nan)  # noqa: E731
    score, threshold = {name: empty() for name in READOUTS}, {name: empty() for name in READOUTS}
    rechosen, matched = empty(), {AT_LABEL: empty(), TRANSLATED: empty()}
    strength = {}
    for test, validation, train in pointtrack._folds(fold, n_folds):
        k = int(fold[test][0])
        fit = train | validation
        chosen = {}
        # fitted 6 frames apart, used as it is; and through a map from the pair shown, fitted with no label
        at_label, chosen[AT_LABEL] = pointtrack._readout(x[pairs[label]], y, train, validation)
        on_fit = at_label(x[pairs[label]][fit])[:, 0]
        cut = best_cut(on_fit, moving[fit])
        called = float((on_fit > cut).mean())  # the share of the rows fitted on that it calls moving

        def moved_to(scores):
            """The threshold that calls the same share of these scores moving: no label."""
            return float(np.quantile(scores, 1.0 - called))

        chosen[TRANSLATED] = {}
        for p, pair in enumerate(shown):
            score[AT_LABEL][test, p] = at_label(x[pair][test])[:, 0]
            threshold[AT_LABEL][test, p] = cut
            shown_fit = at_label(x[pair][fit])[:, 0]
            rechosen[test, p] = best_cut(shown_fit, moving[fit])
            if pair == pointtrack.STATIC:
                continue
            matched[AT_LABEL][test, p] = moved_to(shown_fit)
            if p == label:
                score[TRANSLATED][test, p] = score[AT_LABEL][test, p]
                matched[TRANSLATED][test, p] = matched[AT_LABEL][test, p]
            else:
                across, chosen[TRANSLATED][str(pair)] = pointtrack._readout(x[pair], x[pairs[label]], train, validation)
                score[TRANSLATED][test, p] = at_label(across(x[pair][test]))[:, 0]
                matched[TRANSLATED][test, p] = moved_to(at_label(across(x[pair][fit]))[:, 0])
            threshold[TRANSLATED][test, p] = cut
            # labels at the pair shown
            own, _ = pointtrack._readout(x[pair], y, train, validation)
            score[OWN][test, p] = own(x[pair][test])[:, 0]
            threshold[OWN][test, p] = best_cut(own(x[pair][fit])[:, 0], moving[fit])

        # one classifier for the four pairs, not told the pair and told it
        def stacked(mask):
            return (
                np.concatenate([x[pair][mask] for pair in pairs]),
                np.tile(y[mask], len(pairs)),
                np.repeat(log_pair, int(mask.sum())),
            )

        x_train, y_train, c_train = stacked(train)
        x_val, y_val, c_val = stacked(validation)
        scaler = probes.fit_scaler(np.concatenate([x_train, x_val]))
        x_train, x_val = probes.scale(x_train, scaler), probes.scale(x_val, scaler)
        best = {}
        for lam in grid:
            weights, bias = probes.ridge_fit(x_train, y_train, lam)
            error = float(np.mean((x_val @ weights[:, 0] + bias[0] - y_val) ** 2))
            if NOT_TOLD not in best or error < best[NOT_TOLD][0]:
                best[NOT_TOLD] = (error, lam)
            weights, coefficient, bias = pointtrack.ridge_with_free(x_train, y_train, c_train, lam)
            error = float(np.mean((x_val @ weights + coefficient * c_val + bias - y_val) ** 2))
            if TOLD not in best or error < best[TOLD][0]:
                best[TOLD] = (error, lam)
        x_fit = np.concatenate([x_train, x_val])
        y_fit, c_fit = np.concatenate([y_train, y_val]), np.concatenate([c_train, c_val])
        del x_train, x_val
        plain, plain_bias = probes.ridge_fit(x_fit, y_fit, best[NOT_TOLD][1])
        weights, coefficient, bias = pointtrack.ridge_with_free(x_fit, y_fit, c_fit, best[TOLD][1])
        cuts = {
            NOT_TOLD: best_cut(x_fit @ plain[:, 0] + plain_bias[0], y_fit > 0.5),
            TOLD: best_cut(x_fit @ weights + coefficient * c_fit + bias, y_fit > 0.5),
        }
        del x_fit
        for p, pair in enumerate(pairs):
            seen = probes.scale(x[pair][test], scaler)
            score[NOT_TOLD][test, p] = seen @ plain[:, 0] + plain_bias[0]
            score[TOLD][test, p] = seen @ weights + coefficient * log_pair[p] + bias
            threshold[NOT_TOLD][test, p], threshold[TOLD][test, p] = cuts[NOT_TOLD], cuts[TOLD]
        chosen[NOT_TOLD], chosen[TOLD] = best[NOT_TOLD][1], best[TOLD][1]
        chosen["coefficient"] = float(coefficient)
        strength[str(k)] = chosen
    return {
        "shown": shown,
        "score": score,
        "threshold": threshold,
        "matched": matched,
        "rechosen": rechosen,
        "strength": strength,
    }


def _by_video(score, cut, video, moving, point):
    """One number per video for each measure, from one column of scores."""
    names = np.unique(video)
    out = {name: np.full(len(names), np.nan) for name in MEASURES}
    for i, v in enumerate(names):
        of = (video == v) & np.isfinite(score)
        if not (of & moving).any() or not (of & ~moving).any():
            continue
        out["ranked_above"][i] = probes.auc(score[of], moving[of])
        said = score > cut
        out["balanced"][i] = (said[of & moving].mean() + (~said)[of & ~moving].mean()) / 2
        both = np.intersect1d(point[of & moving], point[of & ~moving])
        if len(both):
            out["same_point"][i] = np.mean(
                [probes.auc(score[of & (point == j)], moving[of & (point == j)]) for j in both]
            )
    return out


def moving_or_still(rows, fold, found=None, n_boot=1000, seed=0):
    """Moving against still for the five classifiers, per pair shown.

    found: what `moving_or_still_scores` returned (run here if None).
    Returns {"shown", "counts", "readout": {name: {measure: [an entry per pair
    shown]}}}; "fitted at 6" and "translated to 6" also hold
    "balanced_matched", and "fitted at 6" "balanced_rechosen" and, as the
    last entry of each list but the matched one, the first frame shown twice.  Every entry is a mean
    over videos with an interval from resampling videos."""
    found = moving_or_still_scores(rows, fold) if found is None else found
    video, point, moving = np.asarray(rows["video"]), np.asarray(rows["point"]), _moving(rows)
    shown = found["shown"]
    names = {pointtrack.STATIC: pointtrack.TWICE}
    report = {
        "shown": [names.get(pair, str(pair)) for pair in shown],
        "counts": {
            "moving_rows": int(moving.sum()),
            "still_rows": int((~moving).sum()),
            "videos": int(len(np.unique(video))),
            "points_of_both_kinds": int(
                sum(len(np.intersect1d(point[(video == v) & moving], point[(video == v) & ~moving])) for v in np.unique(video))
            ),
        },
        "readout": {},
    }
    for name in READOUTS:
        entry = {measure: [] for measure in MEASURES}
        if name in found["matched"]:
            entry["balanced_matched"] = []
        if name == AT_LABEL:
            entry["balanced_rechosen"] = []
        for p in range(len(shown)):
            column = found["score"][name][:, p]
            if not np.isfinite(column).any():
                continue
            per = _by_video(column, found["threshold"][name][:, p], video, moving, point)
            for measure in MEASURES:
                entry[measure].append(probes.bootstrap_mean(per[measure], n_boot, seed))
            if name in found["matched"] and shown[p] != pointtrack.STATIC:
                moved = _by_video(column, found["matched"][name][:, p], video, moving, point)
                entry["balanced_matched"].append(probes.bootstrap_mean(moved["balanced"], n_boot, seed))
            if name == AT_LABEL:
                again = _by_video(column, found["rechosen"][:, p], video, moving, point)
                entry["balanced_rechosen"].append(probes.bootstrap_mean(again["balanced"], n_boot, seed))
        report["readout"][name] = entry
    return report


def format_moving_or_still(report):
    counts = report["counts"]

    def cells(entries, n):
        return " | ".join(f"{e['value']:.2f} [{e['low']:.2f}, {e['high']:.2f}]" for e in entries[:n])

    pairs = [name for name in report["shown"] if name.isdigit()]
    lines = [
        f"moving or still, a classifier per way of fitting it: {counts['moving_rows']} moving and "
        f"{counts['still_rows']} still rows in {counts['videos']} videos, {counts['points_of_both_kinds']} points "
        f"with rows of both kinds; shown {', '.join(pairs)} frames apart"
    ]
    titles = {
        "ranked_above": "moving ranked above still in a video",
        "same_point": "the same inside one point",
        "balanced": "balanced accuracy at the fitted threshold",
        "balanced_matched": "balanced accuracy, threshold moved to the pair shown with no label",
        "balanced_rechosen": "balanced accuracy, threshold chosen at the pair shown with labels",
    }
    for name, entry in report["readout"].items():
        lines.append(f"  {name}:")
        for measure, title in titles.items():
            if measure in entry:
                lines.append(f"      {title}: {cells(entry[measure], len(pairs))}")
        if name == AT_LABEL and len(entry["ranked_above"]) > len(pairs):
            lines.append(
                "      the first frame shown twice: ranked above "
                f"{cells(entry['ranked_above'][len(pairs):], 1)}; inside one point "
                f"{cells(entry['same_point'][len(pairs):], 1)}"
            )
    return "\n".join(lines)
