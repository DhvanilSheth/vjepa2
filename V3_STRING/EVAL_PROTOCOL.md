# τ-JEPA evaluation protocol

Status: **signed off 2026-12-11** ("proceed with this build out"). Nothing in
sections 4 to 7 has been run. The predictions and pass lines below are frozen;
every later change is in section 11 with its reason and the date. Where
section 11 differs from the text of sections 3 to 5, section 11 holds.
R1 and R2 are built (`evals/input_format_study/realvideo.py`, tests in
`tests/probes/test_realvideo.py`) and reviewed; not yet run.

Background: `PROGRESS.md` §3 (results so far), §5.2 (`w14`),
`CANONICAL_TARGETS_DESIGN.md` (the method).

## 1. The claim, and what would make it wrong

Claim: the `w14` encoder expresses motion in units of time (speed), using the
time it is given, on real video, without losing per-frame features.

| # | Way the claim could be wrong | Evidence today | Test here |
|---|---|---|---|
| W1 | The model follows natural motion statistics, not the clock it is given | none on real video | R2 |
| W2 | It holds only for rendered translation | none | R1, R3, B |
| W3 | It holds only where it was trained: pairs up to 0.25 s, stretched up to 0.25 s | none | B |
| W4 | The readout we fit does the work, not the encoder | the readout is fitted at one interval, so it cannot combine "displacement" and "interval" itself | R1, R2 (no readout) |
| W5 | The test agrees with the method because both use the teacher | none | R3 (human labels) |
| W6 | One run | two seed runs queued | section 8 |
| W7 | Pass lines chosen after seeing numbers | – | this file |
| W8 | A speed code is of no use | none | U (exploratory) |

## 2. A correction to the earlier plan: no separate "time dial" on rendered clips

For a translating image, the frames at speed v and interval δ are the frames at
speed v/c and interval cδ (Proposition 1). Telling the model "c times further
apart" on rendered clips is therefore the same input as a truthful, slower clip
at a longer interval: it is a cell of the cross-interval test we already run,
with a shifted speed range. It adds no evidence and is not part of this
protocol. The clock test only means something where the content has its own
time scale, that is, on real video (R2).

## 3. Models and data

Every test is run, by the same code, on:

| Model | Role |
|---|---|
| Meta ViT-B (released) | displacement code, untimed |
| `w12` | same targets as `w14`, untimed: must behave like Meta |
| `w9` | timed, no fixed-interval target: must fall between |
| `w14` (all seeds) | the method |

Real video: DAVIS 2017, 480p, 24 fps, 90 videos (60 train, 30 val). None was
used in training (training used SA-V). Fitting and testing never share a
video. The split is fixed by sorted video name: R1 and R2 fit on the 60 train
videos and test on the 30 val videos; R3 uses 5 folds over the 30 val videos.

Model input: 256 px, 8 tokens of 2 frames, as in training.

## 4. R1: conversion on real video, no labels, no speed readout

Question: on real video, does the feature of a pair δ apart (with its time)
describe the motion over 0.25 s?

- Student clip: 8 tokens; token i is the pair (frame at τ_i, frame at τ_i + δ),
  δ in {1/24, 1/12, 1/6, 1/4} s, token starts 1/6 s apart, true times.
- Candidates: the frozen teacher's feature of the pair (τ_i, τ_i + Δ) fed
  alone, for Δ in {1, 2, 3, 4, 6, 8, 12}/24 s.
- Map: one ridge map M per model from its feature to the teacher's feature of
  the 0.25 s pair, fitted on the fit videos **at δ = 1/4 s only** (where
  student and teacher see the same pair, so M carries no conversion).
- Reading: for each test token, Δ̂ = the candidate nearest to M·feature.
  Only tokens that move are scored: those whose teacher features at 1/24 s and
  1/2 s differ by more than the median over all test tokens.
- Number: slope of log2 Δ̂ against log2 δ, with a 95% interval by bootstrap
  over videos.

| | Prediction | Pass line |
|---|---|---|
| Speed code | Δ̂ stays at 0.25 s: slope 0 | `w14` slope ≤ 0.20, and median Δ̂ = 0.25 s at every δ |
| Displacement code | Δ̂ follows δ: slope 1 | Meta and `w12` slope ≥ 0.60 |
| `w9` | between | reported |

## 5. R2: the clock test on real video

Question: when the clock is wrong, does the model follow the clock or the
content?

A model told its frames are c times further apart should describe a video c
times slower. Its 0.25 s is then 0.25/c s of the real video, and those frames
exist. Same clips, map M and candidates as R1; the only change is that every
time given to the model is multiplied by c.

- Settings: every (δ, c) with c in {0.5, 0.75, 1, 1.5, 2, 3, 6}, the claimed
  interval cδ inside the trained range [1/24, 1/4] s, and 0.25/c among the
  candidates.
- Number: slope of log2 Δ̂ against −log2 c, 95% interval over videos.
- Untimed models cannot be told a time; for them the code must return the
  c = 1 result unchanged (a check of the harness, not evidence).

| | Prediction | Pass line |
|---|---|---|
| Follows the clock | Δ̂ = 0.25/c: slope 1 | `w14` slope in [0.80, 1.20] |
| Follows the content | Δ̂ does not move: slope 0 | – |
| `w9` | smaller than `w14` | reported; expected near 1 − (its cross-interval slope) ≈ 0.68 |

## 6. R3: real motion against human labels (TAP-Vid-DAVIS)

Question: does the speed code hold against ground truth that neither we nor the
teacher produced?

- Labels: hand-annotated point tracks on the 30 DAVIS val videos. For a point
  visible at τ and τ + 0.25 s, the label is its displacement over that 0.25 s
  (log2 length in pixels at model resolution, and direction).
- Feature: the token that contains the point at τ, from a clip at interval δ
  with true times.
- Readout: ridge, fitted at one δ on four folds of videos, tested at every δ on
  the fifth. Same analysis code as the rendered test.
- Number: slope of the signed error against log2(δ / δ fitted); error at the
  fitted interval; both with 95% intervals over videos.

| | Pass line |
|---|---|
| `w14` | slope ≤ 0.20 for every fitted interval |
| Meta, `w12` | slope ≥ 0.60 |
| `w14` against Meta | error at the fitted interval no more than 0.05 octaves worse |

Open before this can be built: the file format of the TAP-Vid-DAVIS download
has to be read, and the pass lines assume the labels give enough moving points
per fold (to be counted before the first run, without looking at any model).

## 7. B: where it stops working (rendered)

No pass lines: the purpose is to find the boundary and report it.

| Condition | What it tests | Expectation, stated in advance |
|---|---|---|
| Pairs 1/3 s and 1/2 s apart | shrinking a long interval to 0.25 s; never trained | may fail |
| Rotation and zoom, readout fitted on translation, label = local speed of each token | whether the code is local | slope ≤ 0.2 if it is |
| Object and background moving in opposite directions | per-token speed under clutter | slope ≤ 0.2 |
| Motion blur at a fixed exposure fraction | a speed cue in the frames themselves | unknown; Meta's slope may fall |
| Speeds below 6 and above 192 px/s | outside the tested range | error grows at both ends |

A different background between fitting and testing is already part of the
standing test: the readout is fitted on 80 scenes and tested on 40 others.

## 8. Replication and scale

| Item | Runs | Note |
|---|---|---|
| `w14` | 3 seeds (239 done; 1239, 2239) | the method |
| `w12` | 3 seeds | the control that must fail |
| `w9` | 3 seeds | time without the target |
| ViT-L, `w14` recipe | 1 seed | only after ViT-B is closed; memory to be checked by a preflight first |

Every table gives the three seeds' values, not only a mean: three runs do not
support a standard deviation. Intervals within a run are bootstrap intervals
over scenes or videos.

## 9. N: no harm

DAVIS tracking, formats F0, F3, F5. Pass line: the mean over seeds is within
1.0 J&F of Meta on each format. (F2 is not used: G0 showed its loss is caused
by the format.)

## 10. U: usefulness (exploratory, no pass line)

No test here shows a task improving. The candidate is recognition across frame
rates on Something-Something v2: a probe trained on features at 12 fps, tested
at 6 and 4 fps with true times (its videos are 12 fps, so only slower rates
exist). The size of the effect is unknown: most classes depend on direction
and manner, not speed. Decide after R1 to R3.

## 11. Changes after sign-off

### 2026-12-11, while building R1 and R2, before any run

No pass line was moved. Items 1 to 4 keep the test inside what training
showed; 5 to 7 make a pass harder or more checkable, never easier.

1. **Token starts are 1/4 s apart, not 1/6 s** (§4). Training drew the token
   spacing from [pair interval, 0.5 s] (`app/vjepa_3/intervals.py`), so a
   1/4 s pair with tokens 1/6 s apart is a clip no model saw.
2. **Dials are c in {0.5, 0.75, 1, 1.5, 2}** (§5), not up to 6: with tokens
   1/4 s apart, c > 2 claims a token spacing above the 0.5 s training drew.
   This leaves 15 (δ, c) cells.
3. **R2 is judged on the 11 cells whose claimed times are whole frames.**
   Training times were whole frames of 24 fps video. Four cells claim half
   frames, (δ, c) = (1/24, 1.5), (1/12, 0.75), (1/6, 0.75), (1/4, 0.75),
   which the interval embedding never saw (found by the independent review).
   They are run and reported, and a second slope over all 15 cells is
   reported beside the judged one. Decided before any number exists.
4. **R2's slope is taken within a pair interval**: reading and dial relative
   to their means over the cells of that δ. The cells are unbalanced (δ =
   1/4 s only has c ≤ 1, δ = 1/24 s only c ≥ 1), so a pooled regression
   would count the effect of δ as an effect of the clock.
5. **Validity gate, for every model.** At the cell the map was fitted on
   (δ = 1/4 s, c = 1) at least 50% of moving test tokens must read 0.25 s
   (chance: 1 in 7). Below that the instrument does not resolve this model's
   feature and its R1 and R2 are void: neither a pass nor a fail. Reason:
   noisy readings pull both slopes toward 0, which is the pass direction
   for R1.
6. **R1 counts only together with** the gate (5), Meta's slope ≥ 0.60 on
   the same instrument, and R2. A flat R1 alone can come from a map that
   drifts toward the mean 0.25 s feature, because M is fitted at 0.25 s
   only.
7. **Kept for reanalysis**: per token the reading in every cell, its margin
   (1 − nearest / second-nearest squared distance), its video and its motion
   measure, in `g0_realvideo_<model>_tokens.npz` beside the JSON. The JSON
   also holds, per cell, the histogram of readings and the median margin, and
   the moving tokens per video.
8. **Videos shorter than 49 frames are skipped** (a clip of 8 tokens 1/4 s
   apart with a 1/4 s pair spans 49 frames) and named in the JSON. By the
   published lengths this leaves 24 of the 30 val videos (out: car-shadow,
   judo, lab-coat, motocross-jump, scooter-black, shooting); the log of the
   first run confirms the number. Several of the six are fast-motion videos,
   so the sample leans slightly toward slower video.
9. **Untimed models are not run with a dial.** They are given no times at
   all (`test_an_untimed_student_is_given_no_times`), so the c = 1 result is
   their only result by construction.
10. **Details the text left open:** clips start every 12 frames (they
    overlap; the bootstrap resamples whole videos); "nearest" is squared
    Euclidean distance in the teacher's feature space; a token moves when its
    measure is strictly above the median; the ridge strength is chosen from
    {1e-4 … 1} × mean feature variance on every fifth fit video, then M is
    refitted on all fit videos; 1000 bootstrap draws; the model is the EMA
    encoder (`target_encoder`), as in every other test here.
11. **Cost corrected**: R1 and R2 take minutes per model, not 2 h (about 60
    test clips, 15 student passes each).

Known limits of this instrument, recorded before the run:

- At c = 0.5 the expected reading (0.5 s) is the largest candidate, so
  errors can only read low; this pulls R2 down, against `w14`.
- On the fastest tokens the teacher's features of the 1/3 s and 1/2 s pairs
  may be nearly equal (large displacement, occlusion). Signature: readings at
  c = 0.5 split between 8 and 12 frames with low margins.
- `w12` was trained on fixed-interval targets without time and may have
  learned what 0.25 s of motion usually looks like. Its control line
  (≥ 0.60) stays; if it fails, that is a finding about `w12`, and Meta
  remains the control of the instrument.
- A timed model could move its reading with the clock without using the
  content (a prior over "0.25 s of motion" indexed by the claimed interval).
  Signature: R2 passes while the share at the expected reading stays low.
  R3 is the guard.

## 12. Order and cost

| Step | GPU time | Needs |
|---|---|---|
| R1 and R2 | minutes per model (§11) | nothing new: DAVIS and the saved models |
| R3 | about 1 h per model | one download (TAP-Vid-DAVIS) |
| B | about 1 h per model and condition | new renderers |
| Seeds for `w12`, `w9` | about 17 h and 10 h, plus scoring | – |
| ViT-L | unknown until the preflight | – |
