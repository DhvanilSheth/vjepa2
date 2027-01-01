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

*Note of 2026-12-13: scoring by place in the clip (§11a) showed that most
of what R1 measures is the next token's frame, not a conversion. R1 is
read as "the feature uses the scale of time"; the paper calls its slope
the interval slope.*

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

### 2026-12-11, after the first R1/R2 result, before the continuation runs

Two runs, both resumed from `w14`'s epoch 30 and trained to epoch 60:
`w14-…-e60` (nothing changed: what training time gives) and `w15-…-e60`
(`w14` plus clock rescaling, `README.md` §9.15). Reason and evidence:
`PROGRESS.md` §5.3. Both are scored with R1 and R2 at epochs 40, 50 and 60,
and with tracking (test N) and the rendered velocity test at epoch 60.

1. **For `w15`, R2 is no longer an intervention outside training.** Its
   sampler draws every (δ, c) cell of R2, the four half-frame cells
   included. For `w15`, R2 measures whether the trained rule carries over to
   unseen videos (trained on SA-V, tested on DAVIS). It is judged on all 15
   cells against the same line [0.80, 1.20]. The slopes over the 11
   whole-frame cells and over the 4 half-frame cells are both reported: a
   gap between them would mean the model treats whole-frame times, which
   true clocks always give, differently. The continued `w14` stays judged on
   the 11 cells.
2. **What stays independent for `w15`:** R1, R3, the rendered velocity
   test, tracking, and R2x.
3. **R2x, a clock outside the trained range (new).** Clip: 8 tokens 1/6 s
   apart, pairs of 1/24 s, map M as in R1. With c = 3 the model is told a
   pair of 1/8 s and a spacing of 0.5 s, both inside what training reports,
   while c itself is outside the trained [0.5, 2]. Expected reading:
   1/12 s at c = 3, 0.25 s at c = 1. Number: (mean log2 reading at c = 1
   minus at c = 3) / log2 3, on moving tokens. Pass: `w15` ≥ 0.60 and at
   least 0.20 above the continued `w14`. Built before epoch 60 is scored.
4. **Predictions.** Continued `w14` at epoch 60: R1 0.15 to 0.20, R2 0.55
   to 0.60 (each ten epochs gained a third of the ten before). `w15`: R2
   ≥ 0.80 and R1 no higher than the continued `w14`'s.
5. **Stop rule.** If at epoch 40 the continued `w14` has neither R1 below
   0.24 nor R2 above 0.52, it is stopped.
6. **Scored model.** The EMA encoder trails the trained one by about 1,300
   updates, so the epoch-40 reading still carries about 13% of the weights
   from before epoch 30.

Limits of the rule known before the run (independent review):

- The pair reported must stay within [1/24, 1/4] s, so a 1/24 s pair is
  only ever called longer and a 1/4 s pair only shorter. Real and reported
  pair stay correlated (0.88 in the logarithm, from 1.0).
- 43% of the free clips end up rescaled (c = 1 is among the draws), and 61%
  of those report a pair that is not a whole number of frames.
- The 0.5 s target is rare (2% of the free clips) and is where the
  teacher's features are least distinct.

### 2026-12-11, later: `w15` withdrawn before any run

The clock-rescaling arm is not run. Objection (project owner): it trains on
pairings of content and clock that never occur, and teaches the model to
discard what the content says about time. Consequences:

- Only the continuation of `w14` to epoch 60 is planned, after the jobs now
  on the server finish. Items 4 (its prediction), 5 (stop rule) and 6 above
  still apply to it; items 1 to 3 (how `w15` is judged, R2x) are void.
- R2's line stays on record as failed for `w14` at epoch 30. R2 is kept as
  a diagnostic of whether the time input is used (0.52, against 0.07 for
  `w9`). A wrong clock does not occur in use; what use needs is R1 and R3,
  under the true clock.
- The claim to be tested from here on is the narrower one: under true
  timestamps the feature expresses motion per fixed interval (R1, R3), and
  the time input is causally used (R2 > 0, `w12` and `w9` as controls).
- The code stays in the tree, off by default (`data.interval_p_clock: 0`).

### 2026-12-12, before the continuation runs: compression control, reversal, and the sign of the clock

Source: Bader et al., "Video and World Models Should Understand the Arrow
of Time, but Can Secretly Cheat with Compression Artifacts Instead" (arXiv
2612.17284). Its result: video compression leaves traces that differ along
a video; features keep them (V-JEPA 2.1 included); probes for
forward-against-backward read them. On irreversible events stored without
video compression a V-JEPA 2 probe scores 0.58 (linear) and 0.54
(attention), against 0.97 with the traces; people score 1.00.

Why it belongs here. A clock is t = t0 + c·n (n the frame number). R1 and
R2 concern the size of c. This entry concerns its sign. Proposition 1 at
c = −1: a clip of velocity v played backward has the frames of a forward
clip of velocity −v. So

- from motion alone the sign of c cannot be read, as its size cannot;
- a correct code must report −v for a backward clip given a forward clock,
  and v for a backward clip given its true, decreasing clock;
- telling forward from backward without a clock needs what d = v·δ leaves
  out (things break, spill and slow down). The method does not train it.

Our position on compression: training reads SA-V (compressed video); every
test so far reads frames with no video compression (rendered clips, DAVIS
image files). Tests are therefore free of the shortcut; training is not.

#### Harness change shared by everything below

- **Candidates, 14 instead of 7.** Anchor a = the frame a token shows
  first. Forward set: the teacher's feature of (a, the frame Δ later in the
  video as filmed); backward set: (a, the frame Δ earlier); Δ on the grid
  of R1. A clip needs 12 frames on both sides of every token.
- Map M (fitted on forward clips at δ = 1/4 s) and the moving-token rule
  (from the forward set) are unchanged.
- **Direction share** = share of moving tokens whose nearest candidate is
  in the forward set. Chance 0.5.
- Conditions: **A** frames forward, true clock (R1 with 14 candidates);
  **B** frames backward, clock increasing (an ordinary video that happens
  to be DAVIS backward); **C** frames backward, true decreasing clock. The
  encoder already accepts C: the interval is last time minus first time,
  signed (`timing.py`). No trained model has seen a negative interval.
- Check of the harness: R1 restricted to the forward set must give the
  values on record (0.86, 0.71, 0.81, 0.24) within 0.03 (the clip set
  shrinks a little for the 12 frames at the start).
- Not run: frames forward under a decreasing clock (the c = −1 cell of
  R2). It is a false clock, and C answers the same question honestly.

#### Agreed: two controls (minutes per model, no training)

Added 2026-12-14, before C0 was scored: `w14` at epoch 90 is scored on
the copies as well (R1 0.09 and R2 0.69 on the image files), with the
same prediction, within 0.05 on each copy.

**C0. Compression control.** Three copies of DAVIS: the image files; the
video encoded forward and decoded; the video reversed, encoded, decoded
and put back in order (the paper's manipulation). Encoder: H.264 at
24 fps, settings read from one SA-V file with `ffprobe` and written here
before the run. R1 for the four models, R2 for the timed ones, on each.

| | Prediction | Reading |
|---|---|---|
| Each model's R1 on an encoded copy | within 0.05 of its R1 on images | no effect: compression plays no part in R1 |
| `w14` or `w12` lower by > 0.05 on the encoded copies | not predicted | the model reads frame spacing from the traces; part of the R1 shortfall on images is the missing trace |
| Forward-encoded against backward-encoded | within 0.05 | a gap would be a trace that depends on direction |

Reason for the prediction: student and teacher see the same frames, so a
trace changes both sides of the match; and nothing yet shows the spacing
is readable from traces. A control, not a line for the method. If an
effect appears, R1 is reported on both kinds of copy from then on.

**V0. Reversal (condition B).** For any model B is just another video.

| | Prediction |
|---|---|
| R1 slope on B, each model | within 0.05 of its slope on A |
| Share reading the backward set on B | within 0.05 of the direction share on A |

A larger gap for `w14` than for Meta would mean it leans on something that
differs between the two directions of real video.

#### Agreed in principle, design to be signed off: the sign tier (no training)

**S1. Direction of motion in the code (condition A).** Number: direction
share at every δ. Prediction: ≥ 0.80 at δ = 1/4 s for all four models; no
order between models predicted (a displacement code carries direction
too). Gate for S2: ≥ 0.70 at δ = 1/4 s, or the 14-candidate reading cannot
carry a statement about sign.

**S2. The true clock run backward (condition C), timed models.** The sign
counterpart of R1. Expected of a code that uses the signed clock: the
forward candidate at 0.25 s at every δ (the scene did move that way).
Expected of a code that uses only the size of the clock: the backward set.
Numbers: direction share at every δ; slope among forward readings.
Untimed models must reproduce B (check of the harness).

| | Prediction | Line |
|---|---|---|
| `w14`, `w9` as trained | direction share ≤ 0.30: the size of the clock is used, its sign is not (never trained) | none: reported |
| A model trained on signed spacing (S4) | – | direction share ≥ 0.80 at every δ, slope ≤ 0.20 |

**S3. Forward against backward, with and without compression (the
paper's test on our models).** Data: AoT-CF (100 irreversible events,
10 fps, image files, with H.264 forward and reversed copies) and
COCOCHAOS (100 clips of random motion with no direction for people). Both
public on Hugging Face, CC BY-NC 4.0, about 0.8 and 3.6 GB; file layout
to be read before the loader is written. Probe: logistic regression on
the mean feature of a 16-frame clip, forward against backward; one probe
trained on compressed video (SA-V videos outside the training list if
there are any, otherwise stated), one on DAVIS train (image files). Timed
models get the true times.

| | Prediction |
|---|---|
| AoT-CF without compression, every model | ≤ 0.65 (paper: 0.58 for V-JEPA 2) |
| `w14` against Meta, same test | within 0.05: the method does not teach direction |
| Probe trained on compressed video: forward-encoded minus reversed-encoded | ≥ 0.20 for every model |
| COCOCHAOS without compression | 0.50 ± 0.10 for every model |

With 100 videos the 95% interval is about ± 0.10: differences between
models below that are not resolved. This test bounds the claim; it has no
line for the method.

#### Proposed, not agreed, not built: `w16`, signed spacing (S4)

With some probability a free clip is shown in reverse order with its true
times, which then decrease. Targets do not change: the frozen teacher's
feature of the pair 0.25 s on in the video as filmed, anchored at the
frame the token shows first. Every (frame, time) the model receives is
true; this is not `w15`. Run as a second continuation of `w14` from epoch
30 beside the unchanged one (about 5 h). Lines: S2 as above; R1 no more
than 0.03 above the unchanged continuation; tracking within 1 point of it.
What it would show: the feature is a function of the motion in the scene
for a clock of either sign. What it is not expected to do: lower R1.
Decision after S2 is read.

### 2026-12-12, while building C0, V0 and S1 to S3, before any run

Built: `evals/input_format_study/clocksign.py` (V0, S1, S2), `arrow.py`
(S3), `scripts/encode_frame_copies.py` (C0), `scripts/unpack_frame_parquet.py`.
Two independent reviews of the build found a flaw in the design signed off
above, limits of its repair, and faults in the code. Nothing has been run
on a real model. What changes, and what stays:

**1. The direction share does not isolate direction. S1 and S2 are
restated.** The forward candidate (a, a+Δ) and the backward candidate
(a, a−Δ) hold different frames. A token's own two frames are one of the
candidates, so a code that cannot tell (a, b) from (b, a) still lands in
the "right" set. Shown on a stand-in encoder blind to the order of its two
frames: direction share 1.00 in A
(`test_a_code_blind_to_order_passes_on_content_and_fails_on_order`). As
signed off, S1 could not fail for that reason, and the level predicted for
S2 (direction share ≤ 0.30 in C) was helped by it.

Two things repair it.

- **B and C show the same frames.** Whatever differs between them, the
  clock did. S2 is therefore read on differences C minus B over the same
  tokens, never on a level.
- **Order share and order coordinate** (new). For a moving token that
  shows (a, a+δ): is its feature nearer the teacher's feature of those two
  frames in the order shown than of the same two frames in the other
  order? The share is the fraction of tokens for which it is (chance 0.5).
  The coordinate is where the feature lies on the line through the two:
  +1 at the order shown, −1 at the other. The coordinate moves when part
  of a feature turns round; the share moves only when most of it does.

What the order readings do and do not show (second review):

- They read the order of a token's two frames through any part of the
  feature that depends on it. That includes the change between the frames
  and also the picture of each frame, if the encoder weights its first
  and second frame differently. They do not separate the two.
- They are judged through M, fitted on filmed order. A pass says student
  and teacher together tell the two orders apart. A failure says the
  order is not readable through M; it does not say the encoder is blind
  to order (a stand-in that reads order through separate channels for
  each direction fails when M saw almost only one direction).

**S1, restated: the gate.** Number: order share in **B** at δ = 1/4 s.
Why B: in A a code that only knows the usual direction of motion passes;
in B the scene runs the other way. Prediction: ≥ 0.80 for all four
models. Gate for S2: ≥ 0.70 (thresholds as signed off; the number they
apply to has changed). S1 is no longer a statement that "the feature
carries the direction of motion"; it is the check that S2 has something
to read. The direction share in A is still reported.

**S2, restated.** Numbers, each C minus B on the same tokens with an
interval over videos: order share; order coordinate (median over tokens);
direction share; and the mean distance to each order under each clock.

| C against B | Reading |
|---|---|
| all differences within ±0.05 (coordinate ±0.10) | the sign of the clock changes nothing. Predicted for `w14` and `w9`: never trained |
| order coordinate falls towards −1 | the feature turns round with the clock: wholly (share near 0) or in part |
| direction share rises | the feature moves to a pair that runs as filmed from the token's first frame |
| coordinate falls towards 0 and the distance to both orders grows | a negative interval breaks the feature; nothing about sign follows |

The level signed off (direction share ≤ 0.30 in C) stays on record and is
reported; it no longer carries the claim. The line for a model trained on
signed spacing (`w16`) is fixed when `w16` is defined: its target, the
pair 0.25 s on as filmed from the token's first frame, is row 3 of this
table (direction share ≥ 0.80 in C, as signed off), not row 2. "Untimed
models must reproduce B" is dropped: an untimed model cannot be given a
clock, so it is not run in C.

**2. V0 is the whole of R1 applied to the video backward, compared in
pairs.** B's clips cover the frames A's clips cover (before, B started
from the other end of the video). The moving-token rule in B and C is
R1's rule on the video as shown (the frames after a token's first frame
as shown; the text signed off said "from the forward set", which chose
B's tokens by motion in frames they do not show and moved V0's slope by
+0.14 on a stand-in that treats both directions alike). Reported with
intervals from one resampling of videos for both: slope (ahead) of A
minus B; direction share of A minus (1 − B's), per δ. Predictions as
signed off (within 0.05). Limit: a video and its reverse are different
videos (things start, then stop); what is left of that in the difference
is real and is not the instrument.

**3. Harness check.** "R1 restricted to the forward set" is the slope
`ahead` of condition A. Its token set is R1's less the tokens within 12
frames of the start of a video.

**4. C0 as built.**

- A third copy is added: every frame coded alone at a fixed quantiser
  (`--gop 1 --qp N`). Its forward and backward copies are the same pixels
  (checked). It separates "quality was lost" from "a trace depends on
  position". `--gop 1` with `--crf` does not do this: the rate control
  still looks across frames (checked: the copies differ).
- Colour: conversion to the codec's 4:2:0 format and back with accurate
  rounding and interpolated colour planes. On a strongly coloured
  synthetic picture ffmpeg's fast default changed a lossless round trip
  by 6 grey levels on average (0.9 with the accurate one) and darkened it
  by 0.3; real frames are less coloured, so less is expected there.
- Before copying, the script tests itself: frames that show their own
  number go through the same encode and decode at the shortest and the
  longest video length. A number in the wrong place stops the run. (A
  check on the real frames was tried first and dropped: it gave false
  alarms on slow fades and missed small objects.)
- A result on a copy, or on any frames that are not `.jpg` as DAVIS's
  are, must be given `--tag`, and records the copy's settings: it cannot
  replace or pass for the result on the image files.
- Encoder settings, fixed 2026-12-12 before any run. One SA-V training
  file was read with `ffprobe` (the first of `train_paths.csv`): H.264
  High, yuv420p, 1080 x 1920, 24 fps, 8.2 Mbit/s; up to 3 two-sided
  frames in a row; frames stored whole 15, 28, 12, 4, 4, 4 and 4 frames
  apart (placed by the encoder where the picture changes, never more than
  about 1 s apart). The server has ffmpeg 6.1.1.
  - Structure, for every copy but the frame-alone one: libx264, yuv420p,
    24 fps, `--bframes 3 --gop 30`, preset medium, x264's own placement
    of whole frames. This is what the file shows.
  - Quality cannot be read from the file: the bit rate of a 1080 x 1920
    video says little about a 854 x 480 one, and the model sees both at
    256 px, where the SA-V traces are shrunk 4.2 times and DAVIS's 1.9
    times. So two qualities that bracket it: `--crf 23` (x264's default;
    the copy named in the predictions above) and `--crf 35` (traces
    plain to the eye at 256 px), each coded forward and backward.
  - Frame-alone copy: `--gop 1 --qp 35`, the partner of the strong copy.
  - Five copies in all. The predictions of C0 (within 0.05) apply to each
    of them; the strong copies are where an effect, if there is one,
    should be largest. One file is a thin basis for "what SA-V looks
    like"; the bracket is the answer to that, not a second probe.
- `pyarrow` is not installed on the server; needed for S3 only.
- The tests run from a second checkout (`git worktree`), so the training
  run in the first one keeps its code: training starts its data workers
  afresh each epoch and they import the code on disk.

**5. S3 as built.**

- Label "forward" is the order stored. A timed model is told the same
  increasing times for both ways of playing. For evenly spaced frames
  these are the true times. For unevenly sampled frames the true gaps of
  the backward play are the forward gaps in reverse order, which a timed
  model could read (a stand-in scored 1.0 on still clips that way); both
  plays are then told the mean of the two, each gap off by at most half
  the difference between two gaps. The largest adjustment is reported per
  test set.
- Probe training clips: 16 frames, 2 and 3 frames apart at 24 fps (1/12 s
  and 1/8 s, on either side of AoT-CF's 1/10 s), a clip every 8 frames
  (DAVIS) or 2 clips per file (video files). Penalty chosen on every fifth
  training video, then refit on all.
- AoT-CF: 10 fps (from the paper). That its `h264_reversed` frames are
  stored in filmed order is an assumption; the tool compares every coded
  set with `raw` frame by frame and says so if the order is opposite.
- **COCOCHAOS without compression: prediction withdrawn.** Its 200 rows
  are 100 clips, each once in each direction. The two score 1 minus each
  other, so the accuracy is 0.50 for any probe (exactly, when the 16
  frames are sampled symmetrically): the prediction "0.50 ± 0.10" could
  not fail. Replaced by our own H.264 copies of the 72-frame version,
  coded forward and coded backward (same settings as C0). Prediction,
  probe trained on compressed video: forward-coded minus backward-coded
  ≥ 0.20 for every model. The content cancels by the dataset's design, so
  this difference is the codec alone.
- COCOCHAOS states no frame rate. Nominal rate for the encoder and for
  the times: 48 fps, which puts the 16 sampled frames 0.08 to 0.10 s
  apart, the spacing the probe is trained at. Random motion has no speed
  of its own; the rate is a label.
- AoT-CF predictions: unchanged.

**6. Verification.** `realvideo.py` after the refactor gives bit-identical
arrays and reports to commit `3ac5419` on five stand-in students in two
worlds, and byte-identical files on a DAVIS-layout folder apart from the
added settings keys (reviewers' checks). 84 single-line faults were put
into the final code, one at a time: the tests catch 81; the other three
change nothing a test could see (a clip count in a log line; thumbnails
reversed on both sides of a comparison; the moment a missing tag is
refused). Tested on CPU with stand-in
encoders, with real ffmpeg round trips on synthetic frames, and end to
end with the real timed encoder class at random weights under a
decreasing clock. Not tested: any trained model, real DAVIS, the two
datasets' files, ffmpeg 4.x.

**7. Not built, noted for later.** A control that would separate "order
read from the change between frames" from "order read from each frame's
picture": the order share on tokens whose two frames have nothing to do
with each other (two videos, or 2 s apart). Worth building only if S2
shows an effect whose source matters.

### 2026-12-13, before the continuation from epoch 60 to epoch 90

`w14-warm-canonical-instant-e90`: the epoch-60 run resumed, nothing
changed, trained to epoch 90; R1 and R2 at epochs 70, 80, 90; tracking and
the rendered velocity test at epoch 90. Question: does the curve flatten
(project owner's guess: near epoch 90)? The learning rate is constant
after warm-up in this recipe (`lr` = `final_lr`), so a slowing gain is the
model's, not the schedule's.

Written before the run:

- R1 gained −0.05, −0.03, −0.02 per ten epochs (each about two thirds of
  the one before). Prediction at epoch 90: **R1 0.10 to 0.12**.
- R2 gained +0.05, +0.03, +0.04: no clear slowing. Prediction at epoch 90:
  **R2 0.70 to 0.76**. Below 0.70 is read as flattening; above 0.76 as no
  slowing at all.
- Neither line is predicted to pass at epoch 90: R2 stays under 0.80, and
  the median reading stays at 0.167 s for at least one δ.
- Stop rule: if at epoch 70 R1 is not below 0.14 and R2 is not above 0.64,
  the run is stopped.
- Tracking at epoch 90: within 1 point of Meta in every format (F3 is the
  closest to the line, at −0.9).

The run also serves as the unchanged arm against which `w16`, if agreed,
is compared from the same epoch-60 weights.

Added 2026-12-13 after the run finished and before any of it was scored
(the tests did not exist when the run started):

- By place at epochs 70, 80, 90: see §11a, by place (last token R1 0.46
  to 0.50 and R2 0.24 to 0.28; middle tokens R1 0.07 to 0.09 and R2 0.69
  to 0.74 at epoch 90).
- Each token fed alone, epoch 90: **R1 0.44 to 0.50, R2 0.22 to 0.27**.
  It fell by 0.08 from epoch 30 to 60; less than that is expected again.
  Above 0.50 means rescaling stopped improving; below 0.44 that it is
  not slowing.
- Rendered speed test at epoch 90, 16 frames: slopes inside −0.16 to
  0.10 on both families, as at epochs 30 and 60.

### 2026-12-13, `w16` (signed spacing): agreed and built, before any run

Agreed by the project owner on 2026-12-13 ("proceed with that too"), after
S2 showed that `w14` stops converting under a decreasing clock (§11a).
The design is the one proposed on 2026-12-12 above; what was left open is
fixed here, before any run.

- **What changes.** `data.interval_p_reverse: 0.5`: half of the free
  clips (25% of all clips) are shown backward with their true times.
  Reference clips and static pairs are not reversed. The target is
  unchanged in meaning: the frozen teacher's feature of the pair (frame
  the token shows first, the frame 0.25 s after it as filmed). Every
  (frame, time) the model receives is true. Code: `app/vjepa_3/intervals.py`;
  `README.md` §9.17.
- **Run.** `w16-warm-canonical-signed-e90`: the epoch-60 weights of `w14`
  continued to epoch 90 with the change, beside the unchanged
  continuation to epoch 90 (above), which is its control. Scored at
  epochs 70, 80, 90 with `clocksign` and `realvideo`; tracking and the
  rendered velocity test at epoch 90. 0.5 is not tuned.
- **Lines (as signed off on 2026-12-12 and restated in the build
  amendment).** In condition C: direction share ≥ 0.80 at every δ, and
  slope among the readings that run as filmed (`among_forward`) ≤ 0.20.
  R1 no more than 0.03 above the unchanged continuation at the same
  epoch. Tracking within 1 point of the unchanged continuation in every
  format.
- **Also reported.** S2's four differences C minus B; the share of
  tokens in C that read the pair 0.25 s on as filmed (the training
  target; `w14` at epoch 30: 0.6 to 2.0%); condition B, which must stay
  like A (V0, within 0.05); R2.
- **Prediction, written before the run.** The sign is learned in part
  within 30 epochs: the direction share in C rises from under 13% to
  above 50% at every δ, and the share reading the 0.25 s pair as filmed
  rises above 10% at every δ. The line for C (≥ 0.80 at every δ with
  slope ≤ 0.20) is **not** predicted to be met at epoch 90: the reversed
  clips are 25% of the clips for 30 epochs, about the exposure the
  forward conversion had at epoch 15 of `w14`, when its slope was between
  0.39 and 0.80. R1: 0.12 to 0.15, that is 0.02 to 0.04 above the
  unchanged run, because forward free clips fall from 50% to 25% of the
  clips; the R1 line may fail narrowly. Tracking: unchanged.
- **Stop rule.** If at epoch 70 the direction share in C is below 20% at
  every δ, nothing is being learned and the run is stopped.
- **What a pass would show.** The feature is a function of the motion in
  the scene for a clock of either sign. **What it would not show.** That
  the conversion is more complete: R1 and R2 are not expected to improve.
- **Verification (independent review, returned 2026-12-13).** No defect
  found in the sampler, `canonical.py` or `train.py`:
  - 694,702 reversed draws over 10 frame rates, 7 clip shapes and video
    lengths from 1 to 1,000 frames: every one is a valid free clip read
    from its end, its times are the true ones, and no canonical frame
    lies past the video's end (the latest is exactly the last frame).
  - With the option off, 345,600 draws are identical to those of commit
    `3ac5419`'s sampler, random stream included.
  - 54 deliberate one-line breakages: 40 caught by the tests as built, 1
    equivalent, **13 not caught**. The 13 were all of one kind: no test
    looked at what the models receive (the student fed absolute times,
    reversed tokens treated as instant, the teacher shown the token's
    own second frame, log columns swapped, the model taking the absolute
    value of an interval, a spacing or a position). The code was right;
    the tests could not have said so. Nine tests were added
    (`tests/train/test_vjepa3_signed_loop.py`,
    `tests/models/test_vjepa3_clock_sign.py`) and each of the 13 now
    fails at least one.
  - **The launch recipe was wrong** (README §9.17 as first written). It
    appended `interval_p_reverse: 0.5` with `sed` to a copy of the `w14`
    config. A config written by this code already holds
    `interval_p_reverse: 0.0` further down, and the later key wins when
    the file is read: the run would have trained with no reversed clip
    under the name `w16`. The `epochs` substitution also matched
    nothing. Replaced by the config generator (`--local ... --epochs 90`),
    whose `w16` file differs from its `w14` file in that one key and the
    folder (checked).
  - Fixed as well: the option is now refused, not ignored, without
    interval sampling; `timing_r0.csv` gains the share of reversed clips
    and the mean sizes of interval and spacing in such a run (the signed
    means cancel); `scripts/check_timed_loader.py` now checks the
    canonical frames of clips shown backward, which it compared none of
    (three wrong placements that leave forward clips right are each
    reported; a test).
  - Not checked by the review: real decoding (no decoder on that
    machine), the GPU, and any training.
- **Before the run counts (added 2026-12-13).** The line "interval
  sampling:" of the training log must show `'p_reverse': 0.5`,
  `canonical_r0.csv` must have the column `encoder_reversed`, and
  `timing_r0.csv` a `share_reversed` near 0.25. A run without these is
  not `w16`.
- **A limit of the design, found by the same review.** In every clip the
  sampler draws, the sign of the interval inside a token equals the sign
  of the spacing between tokens. The model can therefore learn the
  direction from the spacing alone; for the rotary route a reversed clip
  is the forward clip with the two frames of each token swapped (measured
  on the model class: equal to 7e-7). Condition C flips both signs
  together and cannot tell which the model reads. So a pass in C shows
  that the code follows the direction of the clock across the clip, not
  that it reads the sign of the interval inside a token. Two conditions
  would separate them, both with true times and neither built: frames
  swapped inside tokens only (interval negative, spacing positive), and a
  lone backward pair. Neither kind of clip is in training.
- **The two loss columns are not like for like.** A forward token's own
  frames lie inside its target interval; a reversed token shows the pair
  before its first frame and must describe the 0.25 s after it, which it
  never shows. Under acceleration its error is larger (by 1.4 times at a
  one-frame pair, without bound at a 0.25 s pair). `encoder_reversed`
  will stay above `encoder_free` even for a model that reads the sign
  perfectly, and the C line (slope ≤ 0.20 among forward readings) is
  harder than the same line in A. This does not change the lines; it is
  how a near miss is to be read.


### 2026-12-13, before launching `w16`, after its control was scored

Launched overnight on 2026-12-13, after the unchanged continuation was
scored (§11a: R1 0.09, R2 0.69, each token alone 0.47 and 0.25, tracking
68.5 / 68.7 / 68.7). Nothing in the design or the lines above changes.
Added, before the run:

- **Scored as well:** each token fed alone at epoch 90, and R1 and R2 by
  place at epochs 70, 80, 90. Prediction: alone R1 0.47 to 0.53 and R2
  0.22 to 0.27, that is no better than the control, because forward free
  clips fall from 50% to 25% of the clips.
- **Stop rule.** The run is unattended and the GPU would otherwise be
  idle, so the rule is not applied during the night: the run goes to
  epoch 90. The direction share in C at epoch 70 is reported, and if it
  is below 20% at every δ the run is described as having met its stop
  rule.
- The R1 prediction (0.12 to 0.15) was written when the control was
  expected at 0.10 to 0.12; the control is 0.09. The prediction stands
  as written.

### 2026-12-14, before a batch that completes the tests at the last checkpoints

Three things already built, on models already trained; minutes of GPU
each. Written before any of it was run.

- **Tokens fed alone, the two other seeds of `w14` at epoch 30.** The
  "about half" rests on one run (R1 0.58, R2 0.23). Prediction: both
  seeds R1 0.55 to 0.61 and R2 0.21 to 0.25, gate passes. A seed outside
  0.50 to 0.66 would mean the lone-token number is not stable across
  runs and is reported as a range.
- **Tokens 1/3 s apart at epoch 90, control and `w16`** (16 videos). At
  epoch 60 the control read 0.17 (0.14 with the frame present). Prediction:
  control R1 0.10 to 0.14 and R2 0.55 to 0.62; `w16` R1 0.09 to 0.14 and
  R2 0.56 to 0.64. Above 0.20 for either would mean the exact frame
  matters more late in training than it did at epoch 60.
- **Rendered speed test on two frames at epoch 90, control and `w16`.**
  Prediction: control inside −0.17 to 0.10 on both families, as at epochs
  30 and 60. `w16`: inside −0.12 to 0.15; its lone-token readings on real
  video are worse than the control's, and if that carries over, its
  slopes are above the control's by more than 0.05 at most fitted
  intervals.

### 2026-12-14, R3 as built, before any model is run

Agreed with the user on 2026-12-14. `evals/input_format_study/pointtrack.py`,
`run pointtrack`, `tests/probes/test_pointtrack.py`. §6 stands except
where this entry says otherwise; each change is forced by the file as
read (§11a) or by what R1 found since §6 was written.

**Input.** The encoder takes `[B, 3, T, 256, 256]`; its first layer is a
3D convolution with kernel and stride (2, 16, 16), so two frames give
16 x 16 = 256 tokens. Frames come from the point-track file itself (the
frames the points were annotated on), prepared as in R1: short side to
256 px with bicubic resizing (854 x 480 becomes 455 x 256), then the
centre 256 x 256 (columns 99 to 354 of the 455).

**Label.** A point at frame s whose position is annotated as visible,
and lies inside the square, in each of the frames s, s+1, s+2, s+4 and
s+6: every frame an encoder is shown for that token at any pair, and the
far end of the label. (§6 asked for s and s+6 only; the stricter rule
gives every pair the same labels and an input that shows the point in
both frames.) The label is the displacement from s to s+6 in pixels of
the square; the readout's target is log2 of its length. Labels shorter
than 2 px are dropped. Which of a point's two stored numbers is x is
decided on the pixels before anything else (the patch around a tracked
point must match its new place better than its old one), and the run
stops if neither reading stands out. Fewer than 5,000 labels: no encoder
is run.

**Feature.** The token whose patch holds the point at frame s (row
floor(y / 16), column floor(x / 16), numbered rows first, as the patch
embedding numbers them; tested against the embedding itself), when the
token's two frames are (s, s + pair), pair 1, 2, 4 or 6 frames, with
their true times.

**Two layouts.** §6 said "a clip at interval δ". A 16-frame clip sampled
1/4 s apart needs 91 frames and three videos have them. So, as in R1:
- *clip*: 8 tokens whose first frames are 6 frames apart, pair varied
  inside each token; every frame that leaves room starts a clip (R1
  starts one every 12 frames; that would use a sixth of the labels).
  A label is scored at each place of a clip it can take. Needs 49
  frames: 24 videos.
- *alone*: the token's two frames as a clip of T = 2. All 30 videos.

**Readout.** Videos in 5 folds, dealt in turn by sorted name (fixed over
the 30, the same in both layouts). For each fold: ridge on features
scaled by the fitted rows' mean and spread; strength chosen on the next
fold; refitted on the four; scored on the fifth. Fitted at ONE pair,
used at all four. Slope: least squares of the signed error on
log2(pair / fitted pair), pooled over rows as in the rendered test.
Error: mean absolute error of log2 length, mean over videos. Intervals:
1,000 resamples of videos. Also reported: the error of answering the
fitted videos' mean; a readout of direction fitted at 6 frames; the
slopes by place in the clip (first, middle, last token).

**Appearance control (new).** The first frame shown twice (a timed
encoder is told the two are 0.25 s apart, its input for "nothing
moved"). A readout fitted on those features can use only what the
picture looks like. Reported: its error, the error of the readout on a
pair 0.25 s apart, and the difference.

**When the test says nothing.** The lines of §6 are judged in the clip
layout, and only if all three hold for Meta's model: its slope is at
least 0.60 at every fitted pair (the line of §6); its error at the
fitted pair is below the error of answering the mean; and the second
frame lowers its error (interval of the difference above 0). If one
fails, the readout cannot separate the two codes and the result is
reported as inconclusive, not as a pass. The ratio of `w14`'s slope to
Meta's is then reported without a line.

**Models.** Meta, `w12`, `w9`, `w14` at epoch 30 (first seed) and at
epoch 90, `w16` at epoch 90.

**Predictions.**

| | Clip | Alone |
|---|---|---|
| Meta, slope at each fitted pair | 0.45 to 0.80 | 0.45 to 0.80 |
| `w12` | within 0.15 of Meta | within 0.15 of Meta |
| `w9` | within 0.15 of Meta | within 0.15 of Meta |
| `w14`, epoch 30 | 0.05 to 0.30 | 0.15 to 0.50 |
| `w14`, epoch 90 | at most 0.15 | 0.10 to 0.45 |
| `w16`, epoch 90 | at most 0.15 | 0.10 to 0.50 |
| `w14` epoch 90, last token against middle tokens | higher by at least 0.10 | – |
| Error of answering the mean | 0.9 to 1.3 octaves | same |
| Meta, error at the fitted pair | 0.5 to 0.9 octaves | same |
| `w14` epoch 90, error at the fitted pair | within 0.05 of Meta | within 0.10 of Meta |

- The lower end of Meta's range is under the 0.60 line: an inconclusive
  outcome is a real possibility, because a ridge readout shrinks its
  answers and real motion carries cues that do not change with the pair
  (blur, what the object is).
- The alone column is the open one. R1 puts a lone token at about half
  of Meta's reading (0.47 against 1.00); the rendered test puts it at a
  speed code (−0.11 to 0.11). If the lone-token slope here is under a
  quarter of Meta's, the half in R1 is about parts of the feature other
  than the length of the motion; if it is near half, it is about the
  length too.

### 2026-12-14, R3 after an independent review of the code, before any model is run

A reviewer who was given the code and §6, and not our expectations,
found no error in which frames, tokens, coordinates and folds are used
(checked with an encoder whose tokens report what they were shown: 0
mismatches over 3,856 clip rows and 2,041 lone-token rows). It found
three weaknesses of the measure, and tests that did not cover the
indexing. Changes, all before any model was run; the additions to the
measure were agreed by the user on 2026-12-14.

**1. The slope alone cannot be read.** Write the feature's motion code
as c = ℓ + α log2(pair / 6) + noise, with ℓ the label, α = 1 for a
displacement code and 0 for a speed code. A ridge readout answers
w c + b, and noise makes w smaller than 1. The slope of the signed error
is then α w, not α. Measured on a stand-in displacement code: slope
0.94, 0.82, 0.61 as the noise grows; a feature of noise has slope 0.00.
"`w14` slope ≤ 0.20" would be met by any encoder whose readout knows
little, and "Meta ≥ 0.60" fails for a pure displacement code read with
noise. Added:
- *sensitivity*: least-squares slope of the readout's answer on the
  label, at the fitted pair, on held-out videos, within folds (each fold
  is answered by its own readout, and pooling folds biases it down by 2
  to 5%). In the model above it is w.
- *share* = slope / sensitivity = α. On the stand-in it is 1.00 to 1.03
  at every noise level, and 0.00 for a speed code.
- A share is read only if the sensitivity is at least 0.25 with its
  interval above 0. Otherwise the result for that model is "not
  readable".
- The lines of §6 stay on the slope, with one condition added: a slope
  under 0.20 counts for `w14` only if its readout is readable. The share
  is reported beside it with the predictions below.

**2. What the readout takes from the picture.** The token's first frame
is the same at every pair, so a cue in it (what the object is, blur)
adds to the sensitivity and not to the slope, and lowers the share of a
displacement code below 1. Added, for tokens fed alone: the readouts are
also fitted on the feature minus the feature of the first frame shown
twice (`alone_motion`). On a stand-in with a strong cue the share of a
displacement code is 0.5 before and 1.0 after. This assumes the two
parts add in the feature, which an encoder need not satisfy.

**3. By place in the clip.** A readout fitted on all places is mostly
fitted on the middle ones; on a stand-in whose last token alone codes
displacement it gave the last token 0.46 where 1.00 is right. Each place
now has readouts fitted and scored on its own rows. The places do not
hold the same labels (the first token of a clip is early in its video,
the last one late).

**4. Smaller.** Labels of 12 px or more are also scored apart (a 2 px
label shows 0.33 px at a pair of 1 frame, which could lower a
displacement code's slope for a reason outside its code). The ridge
strength chosen is recorded. The encoder's output is refused unless it
has exactly 256 tokens per time-step. Points, visibility and frames of a
video must have the same number of frames. If the pixels cannot say
which number is x, the run stops unless the order is given by hand, and
an order the pixels contradict is refused.

**5. Tests.** 24 of 37 deliberate breaks of the code passed the first
20 tests (all motion was along x and a feature depended on the row
only). Rewritten: an encoder whose tokens report frame, video, patch,
times and time-step; hand-made rows with motion in every direction; the
command run on videos of one moving blob, stored both ways. 37 tests.
Of 49 deliberate breaks, 48 now fail a test; the one left swaps x and y
in the direction of the label and in its scoring alike, which gives the
same error by symmetry. Full suite: 792 passed, 4 skipped.

**Predictions for the added numbers** (the slope predictions of the
entry above stand).

| | Clip | Alone | Alone, first-frame feature subtracted |
|---|---|---|---|
| Meta, sensitivity | 0.30 to 0.70 | 0.30 to 0.70 | 0.25 to 0.65 |
| Meta, share | 0.60 to 1.00 | 0.60 to 1.00 | 0.80 to 1.10 |
| `w12`, `w9`, share | within 0.15 of Meta | within 0.15 of Meta | within 0.15 of Meta |
| `w14` epoch 90, sensitivity | within 0.15 of Meta | within 0.15 of Meta | within 0.15 of Meta |
| `w14` epoch 90, share | at most 0.25 | 0.20 to 0.60 | 0.20 to 0.70 |
| `w16` epoch 90, share | at most 0.25 | 0.20 to 0.65 | 0.20 to 0.75 |

- A readout that is not readable for Meta in a layout (sensitivity
  under 0.25) makes that layout inconclusive, whatever the others give.
  I put the chance of that at about one in three: a few hundred
  independent tracks stand against 768 dimensions.

### 2026-12-14, R3: references read off the annotations, before they are run

Agreed with the user on 2026-12-14, after Meta's model was scored and
while the five other models were running (their code is not changed by
this). `pointtrack.reference_rows`, `run reference`; no encoder, no GPU.

Why. On real video a perfect code of displacement need not score 1, and
the best a lone token could do toward speed need not score 0: the move
between two frames 1 apart is not a sixth of the move between two frames
6 apart when motion is unsteady, and an annotation error of a fraction
of a pixel lengthens the short moves. Meta's share falls from 1.03 to
0.84 with the fitted pair and is above 1 at short pairs once the
first-frame feature is subtracted; without a reference that cannot be
told from a property of the model.

Two encoders that do not exist, in the lone-token layout, with the same
labels, folds, readout and statistics as every model:
- *displacement*: the feature is [log2 of how far the annotated point
  moves between the two frames shown, cos and sin of that move's
  direction].
- *rescaled*: the same with the length multiplied by 6 / pair: the move
  the pair shows, scaled to 0.25 s by its times. The best code of speed
  that uses only the token's own two frames and their clock.
- A move under 0.25 px counts as 0.25 px; the share of rows at that
  floor is reported per pair. Also reported, before any readout: the
  mean of the code minus the label at each pair (for steady motion and
  exact annotations: log2(pair / 6) and 0).

Predictions.

| | Fitted at 1 frame | Fitted at 6 frames |
|---|---|---|
| Displacement reference, share | 1.00 to 1.30 | 0.80 to 0.95 |
| Displacement reference, sensitivity | 0.55 to 0.85 | 0.97 to 1.00 |
| Rescaled reference, slope | −0.30 to −0.05 | −0.20 to −0.05 |
| Mean of the displacement code minus the label at 1 frame | −2.4 to −2.0 octaves (−2.58 if steady) | |
| Rows at the floor at 1 frame | 2 to 10% | |

- If the displacement reference falls with the fitted pair as Meta's
  share does, that fall is in the labels and not in the model.
- How a model is then read: where its share lies between the rescaled
  reference (the most a lone token can do) and the displacement
  reference (no conversion), at the same fitted pair.

### 2026-12-15, R3 with a false clock on lone tokens, before any model is run

**Why.** R3 shows that the answer read from a lone token of `w14` does
not move with the pair of frames shown. It does not show that the clock
is the cause. The method's claim is that the encoder converts by the
times it is given. A test that changes only the times settles it.

**What is fed.** The same lone tokens as in R3 (frames s and s + p, p in
1, 2, 4, 6), fed again with the time of the second frame multiplied by a
dial c: the encoder is told the frames are c x p frames apart. Pixels,
labels, rows and folds do not change. Dials are those of R2 (0.5, 0.75,
1.5, 2) for which c x p is a whole number of frames from 1 to 6, the
range training drew:

| Pair shown | Dials | Frames told |
|---|---|---|
| 1 | 2 | 2 |
| 2 | 0.5, 1.5, 2 | 1, 3, 4 |
| 4 | 0.5, 0.75, 1.5 | 2, 3, 6 |
| 6 | 0.5 | 3 |

Only encoders that take times can be run: `w14`, `w16`, `w9`. Clips are
not fed. Command: `run pointtrack --false-clock`; files
`g0_pointtrack_<run>_<checkpoint>_clock.json`.

**What is measured.** For each pair p, the readout fitted at p under the
true clock (per fold, as in R3) answers the dialled features of the rows
of its test fold.
- **Clock slope**: least squares of the signed error of the answer on
  −log2(c), over c = 1 and the dials of that pair.
- **Clock share** = clock slope / sensitivity, the sensitivity being
  that of the same readout in R3. Intervals from 1,000 resamples of
  videos. Not read where the readout is not readable (sensitivity under
  0.25).
- The mean move of the answer at each dial is reported, to see that it
  is proportional to −log2(c).

An encoder that converts by its clock, told a clock c times slower,
describes a video c times slower, where the point moves 1/c as far in
0.25 s: clock share 1. One that ignores its clock: 0.

**How it joins the pair test.** Write the code of a lone token as
a·log2(move shown) − b·log2(frames told) + g(p), g being whatever else
moves with the pair. Then pair share = 1 − b/a + g′/a and clock share =
b/a, so **pair share + clock share − 1 = g′/a**: the part of the
conversion that does not come from the clock. It is 0 if the clock does
all of it.

**Checks on the code.** 13 new tests (54 in the file; 41 of 42 deliberate breaks of the new code caught, the other one changes nothing): the cells; that a
dial changes the time told and neither the frames nor the first-frame
feature; hand-made rows that follow the clock fully, by half, not at
all, with noise, with either code under the true clock; from pixels to
report, an encoder that stretches the move it sees by the time it is
told (clock share 0.98 at the pair of 6 frames, pair share 0.00) and one
that reports the move it sees (0 exactly, pair share 0.98).

**Predictions, clock share at each of the four pairs.**
- `w14` at epoch 30 and 90: **0.60 to 1.10.** Reasons: on rendered
  frames, which have no blur, a lone token is a speed code, and only the
  clock can tell it the gap (says about 1); on real video the
  teacher-based tests give a clock slope that is 0.5 to 0.76 of the
  conversion (R2 over 1 − R1: 0.23 over 0.47 alone, 0.69 over 0.91 in a
  clip), which with a conversion of 1.15 to 1.34 here says 0.6 to 1.0.
- `w16`: 0.50 to 1.10.
- `w9`: 0.00 to 0.30 (R2 gave it 0.06 to 0.07; its pair share is 0.1 to
  0.2 under Meta's).
- Pair share + clock share − 1 for `w14`: −0.65 to −0.05, i.e. I expect
  part of the conversion not to come from the clock.
- Moves of the answer proportional to −log2(c) within 0.05 octaves.
- Under the true clock the numbers of the run of 2026-12-14 come out
  again within 0.01.

**How it will be read.**
- Clock share at least 0.85 at every pair: a lone token converts by its
  clock. The overshoot of R3 is then pair share + clock share − 1; if
  that is within 0.1 of 0, the encoder converts too far by its clock and
  nothing else is involved.
- 0.30 to 0.85: by its clock in part. The rest of the invariance to the
  pair comes from the frames (motion blur gives speed without a clock,
  and is the first candidate). The paper says so.
- Under 0.30: the invariance of R3 is not the clock's doing on real
  video, and the paper may not say a lone token converts by its times.

**Limits.** A clock that contradicts the frames is an input training
never gave. The readout is linear and follows 0.43 to 0.62 of the label.
One dataset. The split b/a against g′/a holds for a code of that form
and for steady motion.

### 2026-12-15, R3 false clock: every time from 1 to 6 frames, before it is run

**Why.** The first false-clock run (§11a, 2026-12-15) left two things
open. (1) The response to the clock is about exact from 1 to 2 frames
told and 2.45 times exact from 4 to 6; 5 frames was never told, so a
jump at 0.25 s and a steep rise are not told apart. (2) That the frames
act as a displacement code and the clock does the rest was a
calculation after the run, from rounded means, with one step borrowed
between readouts.

**What is fed.** Each lone token (pair p of 1, 2, 4, 6 frames) is told
every whole number of frames from 1 to 6 but its own: 20 cells where
the first run had 8, which are among them. Nothing else changes.
Command as before (`run pointtrack --false-clock`); files
`g0_pointtrack_<run>_<checkpoint>_clockgrid.json`, so the first run's
files stay.

**What is measured, for the readout of each pair q.**
- **Move** of the mean answer at each time told.
- **Response** between two neighbouring times (1 to 2, 2 to 3, 3 to 4,
  4 to 5, 5 to 6): the move of the answer per octave of the time told,
  over the sensitivity. 1 is exact. Intervals from 1,000 resamples of
  videos.
- **Clock share** over three sets of times: those of the first run (to
  have its number again), 1, 2, 4, 6 frames, and all six.
- **Frame share**, the clock held and the frames changed: the answer to
  pair p under its true clock, minus the answer to the readout's own
  pair q told p frames, against log2(p / q), over the sensitivity. Both
  inputs are told the same time; only the frames differ. 1 if the
  frames are read as a displacement code at a given time told.
- **Identity** (checked in the tests to 9 places): slope of the pair
  test = frame slope − clock slope over 1, 2, 4, 6 frames. The pair
  test changes frames and clock together; this splits it with no
  assumption about the shape of the response.

What the two shares say together:

| Encoder | Frame share | Clock share | Pair share |
|---|---|---|---|
| Rescales what it sees by its clock | 1 | 1 | 0 |
| Speed from the frames, no clock (blur) | 0 | 0 | 0 |
| Displacement, whatever it is told | 1 | 0 | 1 |

**Checks on the code.** 57 tests in the file (16 on the false clock; all 55 deliberate breaks of the new code caught):
the three encoders of the table on hand-made rows; the identity; a
clock followed exactly up to 5 frames and one octave too far at 6,
which shows in the step from 5 to 6 only; from pixels to report with a
stand-in that follows its clock and one that does not.

**What training drew** (from `intervals.py` and `w9`'s config; `w14`'s
config is on the server and was not read here). A quarter of the clips
are V-JEPA 2.1's own choice of frames, 4 per second: at 24 fps the two
frames of a token are 6 frames, 0.25 s, apart. A quarter show a frame
twice. Half draw the pair log-uniformly from 1 to 6 frames: 36%, 21%,
15%, 12%, 9%, 8% of those for 1 to 6. So about 29% of all clips have a
pair of 0.25 s, and under 5% a pair of 5 frames. 0.25 s is also the
interval of the target. This is a candidate for the steepening, not a
finding.

**How the clock reaches a lone token** (read in `timing.py` and
`vision_transformer.py`). Time enters in two places: as the rotary
position of a token along time (seconds over `time_unit_s`, in place of
the token's index), and as an embedding added to the token, a small
learned network over the interval inside the token and the spacing to
its neighbour (each as a ratio, with sines and cosines of the ratio at
six frequencies). A token fed alone has no other time-step, so its
rotary position says nothing: **the clock reaches it through the added
embedding only.** Its spacing input is 0, which training never gave
together with a real pair. The interval enters as a ratio to 0.267 s on
a linear scale, where the conversion asked is a logarithm. Both are
candidates for the uneven response, not findings.

**Predictions.**
- Frame share, `w14` (all runs), `w16`, `w9`, every fitted pair:
  **0.85 to 1.20.** (The calculation after the first run gives 0.98 to
  1.15 for `w14`, 0.90 to 1.03 for `w9`.)
- Response of `w14` at epoch 90: 1 to 2 frames 0.90 to 1.05; 2 to 3
  0.95 to 1.20; 3 to 4 1.20 to 1.50 (these three were measured);
  **4 to 5: 1.4 to 2.2; 5 to 6: 2.6 to 4.0**, the second larger than
  the first. I expect a rise that keeps steepening, not a single jump.
- The readouts of two pairs give the same response for the same step
  within 0.15.
- Clock share over the times of the first run: the numbers of
  2026-12-15 within 0.01.
- Seeds 1239 and 2239 (not run with a false clock before), over the
  times of the first run: 0.75 to 1.10 at pairs of 1 and 2 frames, 1.45
  to 2.10 at 4 and 6.
- `w9`: response under 0.25 up to 4 frames told, 0.3 to 0.9 from 4 to
  6.

**How it will be read.**
- Frame share 0.85 to 1.20 at every fitted pair: at a given time told
  the frames are read as a displacement code, and the pair test's
  result for `w14` is the clock's doing alone. Outside that range at a
  pair: something beside the clock moves with the frames there, and the
  paper's sentence on the rebuilt slopes is withdrawn for it.
- Steps: 4 to 5 at most 1.5 and 5 to 6 at least 3.5: a jump at 0.25 s.
  Both within 0.5 of 2.45: an even steep rise from 4 frames. Between:
  a rise that steepens. None of the three says why.

**Limits.** As for the first run. The cause of the steepening is not
tested by this; that needs a training run (for instance without the
reference clips), which is not planned before the tests on the existing
models are done.

### 2026-12-15, the grid after a list of its flaws and an outside review, before it is run

Asked for a list of the flaws of R3, the references and the two
false-clock tests, I gave one (in the conversation of this date), and
the user passed on a written review from outside. What changed, all
before any run. The cells fed are as in the entry above; the changes
are in what is computed from them and in how it is read.

**Added to the analysis.**
1. **The frame share a second way.** The entry above holds the clock,
   for each pair p, at p frames: answer to (shown p, told p) minus
   answer to (shown q, told p). The second holds it at the readout's
   own time for every pair: answer to (shown p, told q) minus answer to
   (shown q, told q). The two differ only if what the clock does
   depends on the frames shown. Given: both, their mean (the split that
   favours neither order), and their difference with its interval (the
   interaction). The outside review proposed the mean; the difference
   with an interval is what tests the assumption.
2. **Wider steps**: the response from 1 to 2, 2 to 4 and 4 to 6 frames
   told, beside the five neighbouring steps. The step from 5 to 6 is a
   quarter of an octave, and a move divided by it is noisy.
3. **Where the answer told 5 frames lies between those told 4 and 6**:
   0 at the first, 1 at the second, a ratio of two moves with an
   interval from resampling videos. A response even in the logarithm of
   the time gives 0.55; a jump at 6 frames gives less. This answers the
   question of the step from 5 to 6 without dividing by it.
4. **Direction, each pair with a direction readout of its own** (so far
   only the readout fitted at 6 frames was applied everywhere). `w16`
   was off by 87 and 78 degrees at 1 and 2 frames with the readout of 6
   frames; this says whether the direction is gone there or coded
   another way.
5. **Other partitions** (`--partitions 10`). The intervals resample
   videos and do not fit the readouts again. The analysis of the lone
   tokens is repeated with the videos dealt into five folds in 10 other
   orders, and the lowest and highest of every headline number are
   reported beside the one scored. This is not a full refit bootstrap;
   it shows how much a number owes to which videos were fitted on.

Checks: 68 tests in the file. 106 deliberate breaks of the false-clock
code are written down; each was caught when it was run, the first 55
before the later additions, so the whole list is run again after the
commit. The whole suite: 823 passed, 4 skipped.

**An independent reading of the code** (a second reader given the code
and its docstring, not the results; 2026-12-15). No wrong number found.
It refitted every fold's readout itself and matched every clock entry
to 4e-14 on rows with a response that is uneven and depends on the
pair, which also rules out a leak between folds; it derived the
identity (pair slope = frame slope − clock slope over 1, 2, 4, 6
frames) and matched it to 1e-16. What it found, and what was done:
- **Where 5 frames lies between 4 and 6 is noise when the clock is
  ignored**, and nothing said so (+1.18 [−4.51, +8.89] in its example).
  Now the move from 4 to 6 frames is given with its interval, and the
  ratio is read only if that interval leaves out 0; otherwise the table
  says it is not read and the partitions get no number.
- A negative `--partitions` crashed after the encoder had run. Now
  refused before the encoder is loaded, and a failure in the repeat of
  the analysis no longer loses the run.
- The answers under the false clocks were not saved row by row. Now in
  the `_rows.npz` (`told`, `other`), so any clock number can be had
  again without the encoder.
- `collect` took any time told. Now only whole frames from 1 to 6.
- Keys of another kind or order in hand-made rows changed the names in
  the report. Now made whole numbers in rising order.
- The partitions gave no range for the clock share over 1, 2, 4, 6
  frames. Added.
- Eight things no test would have caught (the interval of the ratio,
  rows never scored, which rows the partitions analyse, the lowest and
  highest of a partition, two numbers printed under each other's name,
  and others). Each has a test now.
- Measured by it on rows of the real size: one analysis 14 s, the whole
  command with 10 partitions about 5 minutes after the encoder, 3 GB.
- Not checked by it: the real encoder and file, the intervals of the
  entries that come from `_transfer`.

**Reading rules corrected.**
- The first run's rule (clock share at least 0.85) had no upper end: 2.00,
  a conversion twice too far, passed it. From here a response is
  **exact from 0.85 to 1.15**, too weak under, too strong over, step by
  step. No single clock share is a pass mark.
- The four clock shares of the first run are not of one kind: the pair
  of 1 frame was told 2 frames only and the pair of 6 frames 3 only.
  They are kept as measured and not compared with one another.

**Predictions added** (`w14` at epoch 90 unless said).
- Frame share the second way: 0.85 to 1.20. Difference of the two
  ways: within 0.15 of 0 at every fitted pair, for every model. (Two
  readouts with their own frames gave the same response for the same
  step within 0.11 in the first run.)
- Wider steps: 1 to 2, 0.90 to 1.05; 2 to 4, 1.05 to 1.25; 4 to 6, 2.2
  to 2.7.
- The move from 4 to 6 frames told leaves out 0 for `w14`, `w16` and
  `w9` at every pair, so the ratio below is read for all of them.
- The answer told 5 frames, between 4 and 6: **0.30 to 0.50.** Read:
  under 0.25 a jump at 0.25 s; 0.45 to 0.65 even between 4 and 6
  frames; between, a rise that steepens. This replaces the reading of
  the two narrow steps in the entry above, whose predictions stand.
- Direction with its own readout: `w14` within 6 degrees of the number
  with the readout of 6 frames at every pair; `w16` at 1 and 2 frames
  **35 to 55 degrees** (there, coded another way), not near 90.
- Partitions: for `w14` the pair share stays under −0.05 in all 10 at
  every fitted pair; the range of any share is at most 0.15 wide; the
  range of a narrow step may be wider.

**The outside review, point by point.**
- Both orders of the split and their mean: taken (item 1), with the
  difference added. Its first formula for the clock's part along the
  first order has the sign turned; its symmetric formula is right.
- Wider steps and the whole curve in place of the step from 5 to 6:
  taken (items 2, 3); the narrow steps are still printed, with their
  intervals.
- Frame rate: the paper already takes 24 frames per second from the
  DAVIS-2016 paper and says the other sequences are undocumented. A
  search of 2026-12-15 found 24 in a survey and 25 in a table of the
  TAP-Vid paper as summarised by the search; not settled at the source.
  A rate off by a constant multiplies every time told by one factor;
  the pair test and the false clock compare times by ratio and do not
  change. Stated in the paper.
- **A clip with a real spacing between tokens: not built yet.** As
  proposed (the labelled token inside a clip whose tokens are one pair
  apart) the clip contains the frame 0.25 s after the token's first
  frame for pairs of 1 and 2 frames, which is the lookup found on
  2026-12-13. A version without it puts the labelled token last, with
  the seven tokens before it one pair apart. It needs 42 frames before
  the label at the pair of 6 frames, which leaves a part of the labels
  of the 24 longer videos (count not known here), and a second set of
  rows, tests and predictions. To be agreed before it is built. Until
  then the limit stands: a lone token has no neighbour, and its spacing
  input is 0.
- Its account of why earlier work did not find this, the figure of 3.4
  for a change of input norm, and the papers it names are not ours and
  were not checked. None of it went into the paper.
- "Watertight": no. One dataset of 30 videos, the same footage as R1
  and R2, a linear readout, lone tokens, one run past epoch 30.

### 2026-12-15, after the grid: a second outside review, and three checks before any is run

The user passed on a second written review from outside, of the summary
of the grid's findings, and then said to build what follows. Results of
the grid are in §11a; nothing below has been run on a model.

**The review, point by point.**
- "The fixed target, not the time input, is the causal mechanism", which
  it took from my summary: said too firmly there. It rests on one run of
  `w9` (time, no fixed target) and one of `w12` (fixed target, no time)
  against `w14`. It is a comparison of single runs.
- Its account of the excess of the response (long pairs told long
  times lie "at the edge of the trained distribution", where one part
  of the network "saturates" and attention "takes over"): not measured
  by anything here, and a pair of 6 frames told 6 frames is the most
  frequent training clip (about 29%), not an edge. One part of it can
  be tested and is check 1: a readout that follows small and large
  moves unequally would make one sensitivity per readout misleading.
- Its account of the clip layout (the later tokens hold the answer):
  right, and already in §11a (2026-12-14) and in the paper.
- What it says two papers state. Both PDFs are in `papers/` and were
  read on this date by a second reader, with the quotes below checked
  by me against the extracted text.
  - V-JEPA-LM (Kim, Kim, Choi; arXiv 2611.17831v1, 13 Nov 2026), said
    to note "that re-timing and speed changes require counterfactual
    pairs because standard video encoders do not naturally normalize
    temporal scale": **no such sentence, and none equivalent.** The
    paper trains a language model on a frozen V-JEPA 2.1 and places
    the missing piece in the language model ("The information reaches
    the language model, but captions and questions do not require it,
    and the answer does not use it", p. 5); for speed it uses no pairs
    ("the speed sources have no explicit pairs", p. 5). What it does
    say, and what bears on us: "In V-JEPA, reversing, mirroring or
    re-timing a clip moves its tokens along a change component that
    points the same way across videos" (p. 1), and a linear probe reads
    a speed ratio from the frozen features at 86.7% (p. 5). That is a
    measurement that the released encoder's features change with the
    playback rate, as R3 finds for Meta's model. Cited in the paper's
    related work for that, and for nothing else. It also says of
    V-JEPA's pretraining that "the frame stride is random" (p. 13),
    which the V-JEPA 2.1 paper does not say; not used.
  - V-JEPA 2.1, said to highlight "temporal dynamics and variable
    intervals as open bottlenecks": **no such statement.** It has no
    limitations section; its future work is scale, world models and
    robotics (p. 24). It states 16 frames at 4 frames per second
    (p. 33, Table 12), as the paper already says.
  - "DepState-JEPA (Oct 2026)": not in `papers/`, not read, not used.
- "Low-cost" for its three checks and "eliminates the critique
  completely" for a second dataset: neither. Costs are below, and a
  second dataset can fail.

**Check 1, built: the response to the clock by how far the point moves
(`run pointtrack-rows`, no encoder).** The grid found that the response
depends on the pair shown. Told the same time, the inputs of two pairs
differ in the picture alone, mostly in how far things move between the
two frames; but each pair also has a readout of its own. Inside one
pair the readout is one. So the rows of each pair (as saved by the
grid, `_clockgrid_rows.npz`) are split into thirds by the label, the
length of the move in 0.25 s, and for each third are given: the clock
slope over all six times and over 1 to 2, 2 to 4, 4 to 6 frames, its
own sensitivity, and the response (the slope over the sensitivity of
the readout on all its rows). The number read is **fastest less
slowest**, the difference of the responses of the fastest and the
slowest third, with an interval from resampling videos.
- That difference is taken inside each fold and averaged over the
  folds. Each fold is answered by a readout of its own and the fast
  rows are not spread evenly over the folds, so the plain difference is
  not 0 for an encoder whose rows all follow the clock alike (0.03 on a
  noisy stand-in); taken inside folds it is 0 to four places. Found
  while testing, before any real row was read.
- Limits, known before the run. The label is the move over 0.25 s, not
  between the two frames shown (in proportion only if the speed is
  even). The thirds differ in videos and in what moves, not in speed
  alone. Three parts, fixed here; `--bins` exists and is not to be
  tuned.
- Cost: no GPU; minutes per file.

Predictions for check 1 (`w14` at epoch 90 unless said; I hold them at
about 60%, not more):
- Fastest less slowest over all six times: **above 0 at the pairs of 1
  and 6 frames, interval leaving out 0, between +0.10 and +0.60 at
  every pair.** (From the grid: one readout's answer moves more with
  the clock on the frames of longer pairs.)
- From 4 to 6 frames told: above 0 at every pair; at least +0.3 at the
  pair of 6 frames.
- From 1 to 2 frames told: within 0.3 of 0 at every pair; I do not
  predict its sign.
- The three other runs of `w14`: the same signs as epoch 90 over all
  six times at every pair.
- `w9`: within 0.15 of 0 everywhere.
- If the move shown alone set the response, the slowest third of the
  pair of 6 frames and the fastest third of the pair of 1 frame, whose
  moves between the two frames shown are of one size, would respond
  alike from 4 to 6 frames. **I predict they do not: the pair of 6
  frames higher by more than 0.3** (55%).

How check 1 will be read:
- Interval leaving out 0, same sign, at three of four pairs in all
  four runs of `w14`: the response depends on how far the point moves.
- Every interval holding 0 and every value within 0.10 of 0: the
  dependence on the pair does not go through the size of the move; it
  lies between the pairs (their readouts, or something else in the
  frames).
- Anything between: said as found, no reading.

**Check 2, built: a clip that ends at the token (`run pointtrack
--layouts past`).** The "clip" layout cannot be read: the frame 0.25 s
after the token is in it, and its tokens are 0.25 s apart at every
pair. Its last token has no later frame, and was scored by place on
2026-12-14 (Meta 0.34 to 0.45, not readable at 1 frame), but the
tokens before it are still 0.25 s apart whatever the pair, so the move
from the token before spans the label's interval at every pair. The new
layout removes both: the labelled token is last, and the tokens before
it are spaced in proportion to the pair. With 4 tokens 2 pairs apart
the clip is 8 frames, each one pair after the last: a video at 24 / k
frames per second (24, 12, 6, 4) that ends with the token's own two
frames. Nothing in it is later than the token's second frame. Times
told are the true ones. It needs 36 frames before the label at the pair
of 6 frames, and the same labels are used at every pair.
- Why 4 tokens: 8 tokens at an even rate need 84 frames before the
  label, which almost no DAVIS video has. A spacing of 2 pairs is the
  layout Meta's model was trained on (evenly sampled frames) and is
  inside what training drew for ours (one pair to 12 frames).
- **Said now, not after:** if an encoder refuses a clip of 8 frames,
  the fallback is 8 tokens one pair apart (`--past-tokens 8
  --past-stride 1`: 16 frames, each inner frame shown twice, 42 frames
  before the label). It is not to be run otherwise.
- Limits: a clip of 8 frames is a length no model here was trained on
  (16, and for the lone token 2). Fewer labels, all from the later part
  of their videos. Same 30 videos.
- Cost: about 5 minutes of GPU per model; seven models (Meta and `w12`
  can be run: no clock is falsified).

Predictions for check 2 (share fitted at 1, 2, 4, 6 frames):
- Rows: 6,000 to 11,000, in 22 to 30 videos (not known here).
- Meta: readable at 2, 4 and 6 frames, **share 0.60 to 1.10** there.
- `w12`: 0.50 to 1.10. `w9`: 0.40 to 1.00.
- `w14` at epoch 90 and its three other runs, and `w16`: **−0.40 to
  +0.30** at every fitted pair that is readable.
- The lowest lower end of Meta, `w12`, `w9` is above the highest upper
  end of `w14` and `w16`.

How check 2 will be read:
- Meta at 0.60 or more and `w14` at 0.30 or less: the conversion holds
  for a token in a clip with real spacing between tokens and no later
  frame to look up.
- Meta under 0.50: the layout does not separate a displacement code
  from a speed code, as "clip" did not, and is not read for any model.
- `w14` over 0.50 with Meta over 0.60: in a clip at an even frame rate
  the token of `w14` is not converted. The paper's claim then holds for
  lone tokens only, and says so.

**Check 3, not built: the lone-token test on a second set of point
tracks.** Read on this date from the TAP-Vid pages of the tapnet
repository (README and `tapnet/tapvid/README.md`):
- RoboTAP: 265 real robot videos with hand annotation, one download
  (`robotap.zip`), pickles in the format of the DAVIS file (a table by
  video name of frames, points, occlusions), annotations and videos
  under CC BY. Evaluation only.
- TAP-Vid-Kinetics: about 1,000 videos, but the download holds labels
  only; the clips are to be fetched from Kinetics-700-2020 validation
  and put through the repository's own script. Heavier, and the videos
  have their own licences.
- TAP-Vid-RGB-Stacking: 50 synthetic videos; not real video.
- **The frame rate is stated for none of them**, DAVIS included, on
  those pages. For RoboTAP it has to be found before a clock is told;
  a rate off by a constant leaves the pair test's ratios as they are,
  but the times told would lie elsewhere in the range training drew.
- Order: the user downloads RoboTAP into a folder of its own; the file
  is read with the restricted loader and described (as for DAVIS on
  2026-12-14: videos, frames, sizes, how far points move in 6 frames);
  then the frame rate, the labels it gives and the predictions are
  written down; then it is run. The loader takes one file; whether the
  download is one file or several is not known until it is listed.
  Robot videos have a still camera and slow, smooth moves: fewer
  labels of 2 px or more per video are to be expected.

**Not built, decided after these: a frozen probe on SSv2 at several
frame spacings.** Already listed in `PROGRESS.md` as due. The runs
were fine-tuned on SSv2 train, so it would test use, not transfer.
Real frames cannot be played slower than they were shot, so it would
be spacings of 1, 2 and 3 frames of the 12 per second. Hours per
model.

**Checks on the code.** 82 tests in the file (14 new: what the past
clip feeds, clip by clip; its refusals; from pixels to report with a
stand-in that stretches by its clock and one that does not; `by_motion`
on rows whose response is the same everywhere, depends on the label,
depends on the pair only, or is too strong at one step for fast rows
only; the difference inside folds against a rebuild from the rows; the
commands). The whole suite: 837 passed, 4 skipped. 67 deliberate breaks
of the new code (the frames of the past clip, which rows it takes, which
token is picked, the times told, the refusals, the file names; the
parts, the columns read, the difference and its folds, what the table
prints under which name): 64 caught at once; 3 survived (rows without
an answer let into the difference; the clock slope and the response
printed under each other's name), each has a test now and is caught.

### 2026-12-13, two assumptions of the real-video tests found unverified

Found by an independent check of every statement the paper attributes to
a source. Neither changes a number already recorded; both change what the
numbers may be said to show until checked.

**1. The frame rate of DAVIS.** Every interval of R1, R2, V0, S1 and S2
is a number of frames divided by 24 (`realvideo.FPS`, §3). The DAVIS-2017
paper states no frame rate. 24 fps is reported for DAVIS-2016, whose 50
sequences are 50 of the 90 used here (30 of the 60 fit videos, 20 of the
30 test videos before the length filter). The rate of the 40 sequences
added in 2017 is not documented. A sequence filmed at another rate is
given a clock wrong by a constant factor; `w14` follows a wrong clock in
part (R2), so its readings there would be biased. An untimed model is not
affected.

- Check, no GPU: `reanalyse` (new subcommand of `run.py`) recomputes R1
  and R2 from a run's saved `_tokens.npz` on the test videos named in a
  list and on the rest. The list is DAVIS's own `ImageSets/2016/val.txt`.
  The tokens counted are the ones the whole set counted for those videos.
  The map M is not refitted: it was fitted on all 54 fit videos, at the
  0.25 s pair, where student and teacher see the same frames whatever the
  true rate.
- Prediction, written before it is run: R1 of `w14` on the DAVIS-2016
  test videos within 0.05 of its value on all test videos, at epoch 30
  and at epoch 60; the same for Meta. A larger gap between the two
  subsets than that would mean the undocumented sequences differ in rate
  or in kind, and the claim is then stated on the DAVIS-2016 subset.
- A stronger check, proposed: R1 and R2 on video with a documented frame
  rate that is not DAVIS. Candidate: the GoPro set of Nah et al. (33
  sequences filmed at 240 fps, stored as PNG images, CC BY 4.0; 38 GB for
  all frames; rate and layout to be confirmed on the files). Every tenth
  frame is a 24 fps video with a known clock, and other steps give
  intervals training never used (for example every eighth frame, 30 fps).
  Not built: the layout of the download has to be read first.

**2. "Free of the compression shortcut".** The entry of 2026-12-12 says
the tests read frames with no video compression and are therefore free of
the shortcut. That holds for the rendered clips (one still image moved).
For DAVIS it is not established: the frames are images reduced to 480p
from camera footage whose compression at capture is not documented, and
Bader et al. report that traces survive decoding into frames. C0 (frames
passed through a codec on purpose) is unchanged and is still the control;
it bounds the effect of added compression, not of what the source footage
already carried.

Also on record from the same check: the released ViT-B scores 67.0 on
DAVIS tracking in the V-JEPA 2.1 paper and 68.9 here; the propagation
settings differ. V-JEPA 2 and 2.1 sampled their training clips at a fixed
4 frames per second, so the two frames of a token were always 0.25 s
apart: the canonical interval is the released model's own.

### 2026-12-13, conversion or lookup: scoring by place in the clip

Raised by an independent hostile review of the paper. The canonical
target of a token is the teacher's feature of (its first frame, the frame
0.25 s later). In the R1 clip tokens start 0.25 s apart, so that later
frame is the first frame of the next token for tokens 1 to 7 of 8. A timed
model can meet the target by rescaling what its own pair shows
(conversion), or by finding that frame among its neighbours with the help
of the times (lookup). `w11`'s loss of tracking showed that a timed model
does assemble features from neighbouring frames (PROGRESS §5.1). Both
routes need the scale of time; only the first is what the paper calls a
conversion. R1 as scored cannot tell them apart.

- Test, no GPU: the last token of a clip has no later token, so for a
  pair shorter than 0.25 s the frame it needs is not in the clip.
  `reanalyse` now also scores R1 and R2 on the first token, the middle
  tokens (2 to 7) and the last token of every clip. A run from now on
  saves each row's place; for the files already on disk `--davis` rebuilds
  it from the frame counts (refused if the row counts do not fit). The
  moving-token rule is that of the whole set.
- The first token is the control for being at the edge of a clip: it has
  less context, like the last, but its later neighbour exists. Meta is the
  control for the instrument: it cannot look anything up by time.
- Prediction, written before it is run. Meta: R1 of the three places
  within 0.03 of each other. `w14` at epochs 30 and 60: the last token's
  R1 is above the middle tokens' by 0.03 to 0.15, and the first token's is
  within 0.03 of the middle: some lookup, not most of it. Reason for not
  expecting more: where a conversion is needed only 17 to 29% of tokens
  read 0.25 s, and a working lookup would put seven tokens of eight there.
- What each outcome means. Last minus middle below 0.05 (after
  subtracting Meta's own gap): lookup is not the route in this test, and
  the limitation is closed. Above 0.15: lookup is a large part, the word
  "conversion" is withdrawn for R1, and the claim becomes "the feature
  uses the scale of time". In between: reported as measured, with the
  last-token slope as the bound on conversion proper.
- Limits. The last token is scored only in clips where its 0.5 s
  candidate exists, so it has fewer tokens. A token can also look
  backward (the previous token's frames), which this does not test; a
  clip of one token, or tokens 1/3 s apart, would, and needs the GPU.

### 2026-12-13, after the result by place: tests with the frame taken away

Built the same day, after the result by place (§11a) and before any of
them was run. Checked by tests only (19 new: 12 in
`tests/probes/test_realvideo.py`, 7 in
`tests/scripts/test_count_frames_in_clip.py`; full suite 742 passed, 4
skipped). 20 deliberate breaks of the new code: 16 caught at first, the
other 4 after tests were added. No independent review yet.

**T1. Tokens fed alone (`realvideo --alone`).** The tokens of the default
run, each fed by itself: two frames and their two times, the second being
the claimed pair. Same tokens, same candidates, same cells, same
moving-token rule; M is fitted on tokens fed alone. Nothing else is in the
input, so what moves the reading away from the pair shown is rescaling,
or a guess from content.

- Instrument check: Meta fed alone is the teacher's own computation, so
  it must read the pair shown exactly (R1 1.00, 100% at the pair shown).
  Anything else is a defect.
- Stand-ins (in the tests): a student that only looks the frame up by its
  time reads R1 0 in the clip (1 on the last token) and 1 alone; a
  student that rescales reads 0 in every layout.
- Prediction (mine, written before the run). `w14` at epochs 30 and 60:
  R1 between 0.45 and 0.75, the same at both epochs within 0.05, and the
  same at the three places within 0.05. R2 between 0.10 and 0.30. The
  gate passes. `w12` and `w9`: R1 between 0.85 and 1.00. Reason: the last
  token, which still has earlier tokens, is at 0.48 to 0.52; alone can
  only be the same or worse, and a clip of two frames is shorter than
  anything the student was trained on.
- What each outcome means. R1 of `w14` alone at most 0.30: the encoder
  rescales what a token shows, and the by-place gap came from something
  else about the last place; the claim "units of time" stands on this
  test. Between 0.30 and 0.80: partial rescaling, reported with this
  number as its measure. Above 0.80, or gate failed: no rescaling is
  shown on real video; the real-video claim is "finds frames by their
  time" only.
- Limit: a two-frame clip is out of the student's training distribution
  in length. A failure here may be that, not the absence of rescaling;
  the gate and `w12`/`w9` (which should stay near 1 either way) bound it.

**T2. Tokens 1/3 s apart (`realvideo --stride 8`).** No frame shown lies
0.25 s after a token's first frame for the pairs below 0.25 s, but the
token's own second frame lies before it and the next token's first frame
two frames after it. Cells: dial 2 is dropped (spacing 16 frames, never
drawn); dial 0.75 on a pair of 4 becomes an on-grid cell. Needs videos of
63 frames: 16 of the 30 val videos, so a different sample.

- Prediction: `w14` at epoch 60, R1 between 0.20 and 0.40 (between the
  middle tokens' 0.10 and the last token's 0.48); Meta within 0.05 of
  0.86.
- Meaning: below 0.20, the model interpolates a frame by its time about
  as well as it finds one; above 0.40, it needs the exact frame.
- Limit: under a dial the frame wanted moves; at dial 0.75 it is the
  next token's first frame again, at dial 0.5 another token's second
  frame for a pair of 4. R2 in this layout is not free of lookup.

**T3. The rendered speed test on two frames (`velocity --frames 2`).**
The rendered clips are sampled at one interval, so there too the frame
0.25 s after a token's first frame is in the clip (at 1/24 s it is the
first frame of the token three on; at 1/12 s the second frame of the
next). The headline of the rendered test has therefore the same open
question. With `--frames 2` a clip is one token in time; the readout is
fitted and tested on such clips.

- Prediction: Meta's slope between 0.70 and 1.00 on both families. `w14`
  between 0.20 and 0.60 (in a 16-frame clip: −0.16 to 0.10).
- Meaning: `w14` at most 0.15 on both families: on rendered translation
  the encoder rescales what one token shows; the rendered claim stands
  without other frames. Above 0.50: the rendered claim also rests on the
  other frames of the clip. Between: partial.

**T4. Places inside the same clips (`reanalyse`, no GPU).** The last
token is scored in 48 of 63 clips. The first and the middle tokens are
now also scored inside those 48.

- Prediction: for every model the middle tokens inside those clips are
  within 0.03 of the middle tokens over all clips (R1 and R2).

**T5. How often training offered the frame
(`scripts/count_frames_in_clip.py`, run locally, no video read).** `w14`'s
sampler, 50,000 clips, 24 fps, a 300-frame video (the same within 0.5
point for a second seed and a 150-frame video). Tokens whose own pair is
not 0.25 s and not one frame:

| Clips | Tokens | Canonical frame is another frame of the clip | Not shown, a frame within 2 frames on each side | Neither |
|---|---|---|---|---|
| free (half of all clips) | 184,248 | 32.7% | 10.5% | 56.9% |
| by pair of 1, 2, 3, 4, 5 frames | | 40%, 45%, 26%, 12%, 13% | 6%, 9%, 24%, 17%, 0% | 53%, 46%, 50%, 71%, 87% |
| reference (a quarter) | 37,809 | 0% | 0% | 100% |

- No prediction was written; this is a count.
- The test clip offers the frame to 7 tokens of 8; training offered it
  to a third. For more than half of the tokens training could only be
  met by rescaling (or by a forecast), and what the model does there is
  what the last token shows: about halfway. So the shortfall is not that
  training let the model off; taking the frame out of training clips
  (proposed above as an arm) would remove a third of the cases and is
  less likely to help than thought. Reading, not tested.
- In reference clips 3 tokens of 8 show 7 frames, not 6 (2.1 spreads 16
  frames over 96), and so count as needing another frame.
- Limits: masking is not modelled; real video lengths and frame rates
  vary.

### 2026-12-13, what the two independent reviews found in the records

An audit of every number in the paper (about 367) against this file and
PROGRESS found no mistranscribed number and ten wrong statements built on
correct numbers; a hostile review recommended rejection. Corrections made
to this file as a result:

- The interval of the slope `ahead` in C for `w14` (S2 table) is 0.86
  [0.83, 0.88], from the run log; the table had no interval.
- The R2 values at epochs 10 and 20 of the first run (0.12 [0.11, 0.13]
  and 0.42 [0.40, 0.44]) were in PROGRESS §5.3 only; added to the table.
- Not corrected, on record as limits of what was run: the 15-cell R2 is
  recorded here and was missing from the paper (now reported); the S2
  result is one run at epoch 30; W3 (pairs above 0.25 s) is untested; the
  guard against a prior indexed by the claimed interval (§5) is R3, which
  is not built.

### 2026-12-15, later: RoboTAP downloaded; the loader refused it, and what was changed

- The download is one zip of 13 GB holding a README (612 bytes, not yet
  read) and five pickles, `robotap_split0.pkl` to `robotap_split4.pkl`,
  of 6.2 to 8.6 GB each (38 GB in all).
- `tapvid.load` refused all five: each asks for `mediapy._VideoArray`,
  the class of its video arrays (a numpy array with a note attached, from
  a library the loader does not import). Nothing was opened another way.
- Change: for that one name the loader hands the file numpy's own array
  class (`STAND_INS`); the library is never imported and every other
  name is still refused. Tests: a file written with such a class reads
  back as a plain array with no `mediapy` module loaded; another name of
  the same library is refused; three deliberate breaks of the change
  (no stand-in, the whole library let through, the class imported) are
  each caught. `describe` now also prints the least, median and most
  frames per video.
- Still not known: the frame rate, the frame size, the number of frames,
  how far points move in 6 frames. The loader of `run pointtrack` takes
  one file; five files of this size need it to take several, or one at a
  time. No prediction is written until the files are described.

### 2026-12-15, later: RoboTAP described; check 3 designed, with what is written before its first step

**What the five files hold** (read with the loader after commit
`578b89d`; only the first four videos of each file were printed, the
last lines were cut off by the paste filter I gave):
- 265 videos, 53 in each file, each with `points` (shares of the frame
  in [0, 1], as in the DAVIS file), `occluded` and `video`.
- Frames per video among the 20 printed: 194 to 1,337. Points per video:
  13 to 54. Frame sizes seen: 222 x 296 and 600 x 960 (the paper names
  222 x 292, 480 x 640 and 768 x 1,024 as the main ones). The small ones
  are enlarged to reach a short side of 256, which DAVIS never was.
- Most points do not move. In 11 of the 20 videos the median move over 6
  frames is 0.0000 and 2 to 31% of the labels move more than one pixel
  of the square; in wrist-camera videos 59 to 74% do.
- **Frame rate: not stated** in the download's README (licence only), on
  the tapnet pages, or in the RoboTAP paper (arXiv 2308.15975, read
  through a subagent on this date). The paper gives 10 Hz for the
  authors' own robot and says some videos are "longer than 1000 frames
  (e.g. 40 seconds)", which would be 25 a second by my division. The
  videos come from three collections (Sketchy, S3K, NIST) and may not
  share a rate.
- So the test is run **in frames, at a nominal 24 a second**: a pair k
  frames apart is told k/24 s and the label is the move over 6 frames.
  The times told are then inside the range training drew, as on DAVIS,
  and the test is the same test whatever the true rate. What is not
  known is how the motion compares with video at 24 a second; if the
  true rate is lower, the same number of frames holds more motion.

**Built (no model needed).**
- `tapvid.py --unpack FOLDER files...` writes every video as plain
  arrays (no pickle in them), one file in memory at a time; `load` of
  the folder gives the same table with the frames left on disk until
  used. So the 38 GB are never in memory at once and the run commands
  need no other change. A name in two files, a folder that is not empty,
  an unfinished folder, an array of objects and a list of names that is
  not one are refused.
- `--every N` on `run pointtrack` and `run reference`: only labels that
  start at a multiple of N frames. A label spans 6 frames, so labels at
  every frame overlap; on 265 videos this is what bounds the encoder's
  work. Default 1 (DAVIS as before). The file written carries
  `_every{N}`.
- Tests: 26 in `test_tapvid.py`, 86 in `test_pointtrack.py`. 20
  deliberate breaks of the new code, all caught.

**Order of check 3.** (1) Unpack. (2) `run reference` with `--every 12`
and with `--every 6`: counts the labels and scores the two references
that no model enters. (3) Predictions for the models, written after (2)
and before (4). (4) `run pointtrack --layouts alone past` on the eight
models; the false clock on the timed ones after that.

**Predictions for step (2), written before it.**
- The order of a point's two numbers is (x, y), as in the DAVIS file.
- Labels moving at least 2 px at every 12th frame: 8,000 to 60,000, in
  150 to 265 videos (a guess: the description gives no count).
- Displacement reference: share 0.90 to 1.20 at every fitted pair.
  Rescaled reference: −0.10 to +0.10. With `--every 6` both within 0.05
  of `--every 12`.
- More moves fall under the floor of 0.25 px at 1 frame than on DAVIS
  (slow robot motion, small frames).

**How step (2) will be read.**
- Displacement reference within 0.80 to 1.30 and rescaled within ±0.20:
  the labels carry the test; the models are run with the stride that
  gives 15,000 labels or more (12 if it does, else 6).
- Either outside: the test as built does not read these labels (motion
  too slow or too unsteady for a 6-frame label), and no model is scored
  on RoboTAP until that is understood.
- Fewer than 5,000 labels at both strides: the same.

### 2026-12-15, later: check 3, step (2) scored (no model), and what is written before the models are run

`run reference` on the unpacked RoboTAP folder (36 GB), commit
`44c7ca8`; log `r3-robotap-ref.log`; files
`$L/pointtrack_robotap/g0_pointtrack_reference_every12.json` and
`_every6.json`.

| | Labels | Videos | Displacement reference, share at 1, 2, 4, 6 | Its sensitivity | Rescaled reference |
|---|---|---|---|---|---|
| every 12th frame | 39,903 | 265 | 1.35 [1.30, 1.41], 1.14, 1.01, 1.05 | 0.33, 0.47, 0.74, 1.00 | 0.06, 0.05, 0.04, 0.05 |
| every 6th frame | 78,048 | 265 | 1.39, 1.18, 1.03, 1.05 | 0.33, 0.45, 0.70, 1.00 | 0.06, 0.05, 0.05, 0.05 |
| DAVIS, every frame | 18,184 | 30 | 1.17, 1.10, 1.01, 0.98 | 0.60, 0.69, 0.88, 1.00 | −0.03, −0.03, −0.02, −0.02 |

Mean of the displacement code minus the label at 1, 2, 4 frames: −2.71,
−1.70, −0.64 octaves (steady motion: −2.58, −1.58, −0.58; DAVIS −2.52,
−1.54, −0.56). Moves under the 0.25 px floor: 11.2% at 1 frame, 5.6% at
2 (DAVIS 1.9%, 0.4%). 22,666 of the 39,903 labels move 12 px or more in
6 frames. The order of a point's two numbers is (x, y): following the
point beats staying in 0.90 of 3,994 labels (0.31 the other way).

**Against the predictions.** Order (x, y): **holds.** 8,000 to 60,000
labels in 150 to 265 videos: **holds** (39,903 in 265). Displacement
reference 0.90 to 1.20: **holds at 2, 4, 6 frames, fails at 1** (1.35).
Rescaled within ±0.10: **holds.** The two strides within 0.05:
**holds.** More moves under the floor than on DAVIS: **holds.**

**By the rule written before.** The rule put the displacement reference
inside 0.80 to 1.30; at 1 frame it is outside, by 0.05 at this stride.
At 2, 4 and 6 frames both references are inside. What is understood of
the pair of 1 frame: the same thing as on DAVIS, stronger. The move
over one frame says less about the move over six on these videos (the
reference readout fitted there follows 0.33 of the label, 0.60 on
DAVIS; a ninth of the moves are under the floor), so a share fitted at
1 frame is stretched for any code. I assumed slow motion; more than
half the moving labels are fast, which a true rate under 24 a second
would give. **Decided now, before any model: on RoboTAP the models are
read at 2, 4 and 6 frames. The pair of 1 frame is reported, as its
place between the two references ((share − rescaled) / (displacement −
rescaled), as on DAVIS on 2026-12-14), and is not counted for or
against any line.** Stride: 12 (39,903 labels, over the 15,000 asked).
A reference run with the floor at 0.05 px goes with the model runs, to
see how much of the 1.35 the floor makes; no prediction is attached to
it.

**Step (4): `run pointtrack --layouts alone past --every 12
--partitions 3`** on Meta, `w14` at epoch 90, `w9`, `w12`, `w16`, then
`w14` at epoch 30 and its two other seeds; files in
`$L/pointtrack_robotap`. Three other partitions, not ten: the intervals
here resample 265 videos. The false clock is not in this step.

**Predictions for step (4), lone token, readout fitted at 2, 4, 6
frames.**
- Readable (sensitivity at least 0.25) for every model at 2, 4, 6;
  sensitivity 0.30 to 0.70.
- Meta: share 0.70 to 1.20. `w12` and `w9`: 0.55 to 1.10, each at or
  below Meta by up to 0.25.
- `w14` at epoch 90: **−0.50 to +0.20** at all three. I put 70% on
  that and 85% on at most +0.40: robot video is further from the
  training video than DAVIS, and the small frames are enlarged.
  The three other runs of `w14` within 0.10 of it; `w16` −0.50 to
  +0.25.
- At each of 2, 4, 6 frames the lowest lower end of Meta, `w12`, `w9`
  is above the highest upper end of `w14` and `w16`.
- Direction, each pair with its own readout: `w16` 70 degrees or more
  at 1 and 2 frames alone, and under 50 in the clip; every other model
  under 55 everywhere.

**Predictions for step (4), the token last in a clip.**
- Rows: 30,000 to 39,903 in 250 to 265 videos.
- Meta 0.50 to 1.10; `w14` and `w16` −0.60 to +0.20; `w12` 0.20 to
  0.80; `w9` 0.00 to 0.70, both between Meta and `w14`.

**How step (4) will be read (lone token, 2, 4, 6 frames).**
- Meta at 0.60 or more at all three, and `w14` at epoch 90 at 0.30 or
  less at all three with its intervals apart from Meta's: the result on
  DAVIS holds on a second set of videos from other sources.
- Meta under 0.50 at two of the three: the readout does not read these
  videos for the released model, and no model is read on them.
- `w14` over 0.50 at two of the three with Meta at 0.60 or more: the
  conversion does not carry over to these videos. The paper's claim is
  then for DAVIS only, and says so.
- Anything else: said as found.
- The clip is read by the same three lines with Meta at 0.50 or more.

### 2026-12-16: a figure of the point-track test, and how its frame is chosen

The user asked for the annotated frames and a dense picture of the test
on both datasets, one sample drawn at random in each. Built:
`run pointtrack-figure`.
- **The frame is drawn, not picked.** With a seed (0), a video is drawn
  among those that have a frame at which at least 5 moving labels start,
  then one such frame of it. The draw depends on the labels only, so
  every model is shown the same frame. If the frame drawn is poor to look
  at, it stays, or the seed is changed and the caption says which seed.
- **The dense picture is the test's own readout.** The lone-token test
  is run in full; the readouts that score the drawn video in the test
  (fitted on the folds its fold is not in) then answer every one of the
  256 tokens of the drawn frame, at pairs of 1, 2, 4 and 6 frames. At
  the labelled tokens these are the answers the test scored (tested to
  1e-4 against the saved rows).
- **Limit, to go in the caption:** the readouts were fitted on labelled
  points that move 2 px or more, so their answers on patches that do
  not move, or hold no annotated surface, are outside what they were
  fitted on.
- Tests: 3 new (87 in `test_pointtrack.py`; suite 855 passed, 4
  skipped); 19 deliberate breaks, 18 caught at once and one after a
  test was tightened (answers taken from another video's readouts).

### 2026-12-16, later: the frames drawn for the figure, and what the figure shows

`run pointtrack-figure --seed 0` (commit `7233bfc`) on Meta and on
`w14` at epoch 90, DAVIS and RoboTAP (`--every 12`); files in
`$L/pointtrack_figure`, copied by the user to `paper/fig/data/` (not
in the repository). The seed was not changed and no frame was drawn
twice.
- **DAVIS:** `parkour`, frame 58; 10 moving points, label 55 to 97 px
  in 6 frames (median 72; the mean label of the videos fitted on is 14
  px, so this frame is fast). Readouts fitted on 14,827 rows of other
  videos.
- **RoboTAP:** `shoe_black-sawyer_camera2_rgb_img`, frame 180; 18
  moving points, label 7 to 17 px (median 15). Readouts fitted on
  32,744 rows.
- Readout fitted at 6 frames, median answer at the labelled points when
  the token is shown 1, 2, 4, 6 frames apart. DAVIS: Meta 12, 23, 42,
  37 px; `w14` 63, 83, 76, 47. RoboTAP: Meta 5, 6, 11, 13; `w14` 16,
  14, 16, 13. Over all 256 patches (most of them outside what the
  readouts were fitted on): DAVIS Meta 14, 23, 34, 43 and `w14` 66, 72,
  70, 48; RoboTAP Meta 4.5, 5.0, 5.7, 6.6 and `w14` 6.7, 6.2, 6.3, 6.6.
- What it shows: Meta's answer falls about threefold from 6 frames to
  1; `w14`'s does not fall. On the DAVIS frame `w14` answers more at
  the shorter pairs than at 6 frames (63 to 83 against 47), the
  overshoot below zero of the share. Both readouts answer under the
  label on this fast DAVIS frame (37 and 47 against 72), as a readout
  that follows 0.6 of the label must. **One frame per dataset: an
  illustration, not a result.**
- Figure: `paper/fig/make_fig_tracks.py` writes `tracks.pdf`; in the
  paper as Figure `fig:tracks`. Redrawn the same day after the user
  found four maps of the answer hard to tell apart: the map now shows
  the comparison itself, the answer from the pair 1 apart over the
  answer from the pair 6 apart (grey the same, blue smaller, orange
  larger), beside the two inputs as overlaid frames. Median ratio at
  the labelled points: DAVIS Meta 0.31, `w14` 1.35; RoboTAP Meta 0.34,
  `w14` 1.09. Over all patches: DAVIS 0.33 and 1.41; RoboTAP 0.76 and
  1.05. Same frames, same data, no redraw of the sample.
- **Read off the same four files afterwards, at the user's question
  of what else the frames show (post hoc, one frame each, no result):**
  the RoboTAP frame has 15 annotated points that move under 1 px in 6
  frames (11 patches with no moving label). The readout fitted at 6
  frames answers 2.6 to 3.0 px there for both models at every pair (it
  was fitted on moves of 2 px and more and cannot answer zero). Answer
  at the moving patches over answer at the still ones, shown 1, 2, 4, 6
  frames apart: Meta 2.1, 2.6, 3.8, 4.6 times; `w14` 5.3, 4.8, 5.6, 4.8
  times. So on this frame `w14` separates moving from still by the same
  factor at every interval, and Meta's separation halves from 6 frames
  to 1. Rank agreement over the 256 patches between the map from 1
  apart and the map from 6 apart: RoboTAP Meta 0.65, `w14` 0.84; DAVIS
  0.20 and 0.34 (the camera moves, so the whole frame moves and the map
  has little to rank). The DAVIS frame has no still annotated point.
  Not tested over the datasets: the saved rows hold moving labels only.

### 2026-12-16, last: R3 on an encoder trained without a teacher (LeVJEPA), with predictions before any run

**Why.** The paper says the released V-JEPA 2.1 encoder states how far
a point moves between the frames shown, not how fast. A growing line of
work trains one encoder with a regulariser and no teacher (LeJEPA,
LeVJEPA; PROGRESS §8.4). If the question is to matter there, the same
test has to be put to such a model. LeVJEPA's released ViT-L is on the
server; nothing is trained.

**What the model is, as far as the test goes** (paper and code read
2026-12-16). One token per 16 x 16 patch of every FRAME (no tubelet). A
frame attends to itself and to earlier frames. It is given no time; its
position along time is the index of the frame. Trained on 16 frames at
about 7.5 a second (0.13 s, 3.2 of our frames) at 224 px; the loss is on
one summary token, the patch tokens have none of their own.

**Which token is read.** The test reads one token per patch of a PAIR
of frames. This model gives two at a patch, one per frame. **The later
frame's is read, at the patch that holds the point in the first frame**
(`pointtrack.later_frame_tokens`). The first frame's token cannot hold
what moved if it does not see the second frame, and the command
measures that on two frames before it runs
(`change_with_the_later_frame`, written into the report). The patch is
the one the V-JEPA token covers, so labels, rows and folds are the
test's own. In a clip the same rule gives the token of every second
frame, and the last one has seen the whole clip.
- **Not done, and why it may matter:** the token at the patch where the
  point ARRIVES in the later frame. A token of one frame may describe
  what is at its patch in that frame, and after a long move the point
  is no longer there. It is the first thing to try if the reading
  below cannot be made.

**Code.** `run pointtrack`, `pointtrack-still` and `pointtrack-figure`
take `--levjepa FOLDER` (they refused any encoder whose tokens are not
of two frames). One helper builds what they feed (`run._pair_student`);
an encoder with tokens of two frames is fed and read exactly as before
(the three commands write the same files for a stand-in with a token
per frame as for its two-frame twin: tested). Times reach an encoder
with a token per frame that takes them, though none exists yet. Tests:
5 new (97 in `test_pointtrack.py`); 20 deliberate breaks, 19 caught and
one that changes nothing (the check run on the two frames in the other
order); the full suite passes.

**What is run** (lone tokens, and the clip of 8 frames that ends at the
token, each frame k after the one before: a video at 24 / k frames a
second, the nearest thing here to what this model was trained on; k = 3
would be its own rate):
- LeVJEPA ViT-L, and Meta's V-JEPA 2.1 ViT-L as a model of the same
  size (every number so far is for ViT-B);
- RoboTAP at every 12th frame and DAVIS at every frame, 256 px;
- then `pointtrack-still` on both.

**Predictions, written before the run and pushed before the command is
given.** I have no earlier number for this model in this test; the
ranges are wide and the second is a guess.
1. **The first frame does not see the second:** its tokens move by
   under 0.001 of their size when the later frame is replaced, the
   later frame's by over 0.01.
2. **It can be read** (the least sure line): sensitivity of 0.25 or
   more on RoboTAP at 2, 4 and 6 frames for the lone token, below the
   released ViT-B's 0.35 to 0.61. Patch tokens with no loss of their
   own, fed two frames where training fed sixteen, may not hold the
   amount of motion linearly.
3. **If read, it is a displacement code:** share of 0.6 to 1.2 at 2, 4
   and 6 frames on RoboTAP and at all four pairs on DAVIS, for the lone
   token. Nothing tells it the interval and its loss has no term in it.
4. **At the end of a clip:** share of 0.5 to 1.2. An even clip carries
   its frame rate only through what is usual for the content.
5. **Meta's ViT-L:** share of 0.7 to 1.2 for the lone token on RoboTAP
   (ViT-B: 0.81 to 0.98), sensitivity of 0.35 or more.
6. **Moving against still, RoboTAP, readout fitted at 6:** change of the
   separation from 6 frames apart to 1 of −0.5 to −1.8 for LeVJEPA and
   −0.8 to −1.8 for Meta's ViT-L; separation with the first frame twice
   under 0.5 octaves for both; separation shown 6 apart of 1 octave or
   more for Meta's ViT-L and 0.5 or more for LeVJEPA.

**What will be claimed, and when not.** "A released encoder trained
without a teacher is a displacement code by this test" is claimed for a
set of videos if, for the lone token and at the end of a clip, the
sensitivity is 0.25 or more and the share is 0.5 or more with its
interval above 0.3 at every pair read (2, 4, 6 on RoboTAP; all four on
DAVIS). If only one of the two layouts can be read, it is claimed for
that layout and the other is said to be unread. **If the share is under
0.3 with the sensitivity met,** this model's readout does not follow
the frame interval: that is said as found, the sentence of the related
work ("removing the teacher does not answer the question") is taken
back, and the first frame shown twice is read before anything is made
of it (an answer that does not change with the pair shown is also what
a code of the look of the patch gives). **If neither layout can be
read,** nothing is claimed either way and the token where the point
arrives is tried.

**What this run cannot show.** One model, one size, at 256 px where it
was trained at 224; a larger model than every model of ours (hence
Meta's ViT-L beside it); the patch of the first frame read on a token
of the later frame; a linear readout. It says what a released model
holds, not what the objective must give.

### 2026-12-16, later still: check 4, moving against still, with predictions before any run

**Where it comes from.** The RoboTAP frame of the figure (one frame of
one of 265 videos, read post hoc above): the readout fitted at 6 frames
put the moving points 4.6 times above the still ones for Meta when the
token is shown 6 frames apart and 2.1 times when shown 1 apart; for
`w14` 4.8 and 5.3 times. If that holds over the videos it is a use the
paper can name: a map of what moves that does not depend on the frame
rate. Built: `run pointtrack-still`.

**What is run.** Lone tokens only, the labels of the test (DAVIS at
every frame, RoboTAP at every 12th).
- **Still label:** a label whose point stays within 0.5 px (of the 256
  px square) of its place at frame s in each of the frames s + 1, s + 2,
  s + 4 and s + 6; that starts at a frame at which a moving label of the
  video starts, so the encoder is shown nothing it is not shown in the
  test and its work is the same; and whose patch holds at that frame no
  label of a point that is not still. Labels between 0.5 and 2 px are in
  neither group.
  At most 400 still labels are kept per video, spread evenly over
  them in the order of the labels (by frame, then by point): a robot
  video has many times more still labels than moving ones, each row
  holds five feature vectors in memory, and the numbers are means per
  video.
- **Readouts:** the test's own, fitted on the moving labels only (the
  moving rows get the answers the test gave them: tested to 1e-4). Every
  row is answered by the readouts fitted on the folds its video is not
  in. Each token is also answered with its first frame shown twice.
- **Numbers,** for the readout fitted at 6 frames, each a mean over
  videos of one number per video with an interval from resampling
  videos. *Separation:* the video's mean answer on its moving rows less
  that on its still rows, in octaves, at each pair shown. *Change:* the
  separation shown 1 frame apart less the separation shown 6 apart.
  *Same point:* the same inside points that have rows of both kinds at
  other frames (an object that sits and is then moved), where what the
  surface looks like is the same on both sides. *Ranked above:* the
  share of (moving row, still row) of a video in which the moving row is
  answered higher. *First frame twice:* the separation when neither
  kind of token is shown any motion, which is what the look of the
  patches alone gives.
- **Why two controls for appearance.** Moving labels sit on objects and
  grippers, still ones mostly on background. A separation that does not
  change with the interval is what a code per unit of time gives, and
  also what a code of "this looks like a thing that moves" gives. The
  change with the interval is free of this (appearance is the same at
  every interval); the level is not. The same-point number and the
  first frame twice are the checks of the level.
- **Models:** Meta, `w12`, `w9`, `w14` at epoch 90, and `w14` seed 1239
  at epoch 30 (another training run). About 6 minutes a model and
  dataset by the time of the figure export, an hour in all, not timed.
- Tests: 5 new (92 in `test_pointtrack.py`); 33 deliberate breaks, 33
  caught.

**Predictions (RoboTAP, readout fitted at 6 frames), written before the
run and pushed before the command is given.** The ranges lean on the
one frame above and on the shares of check 3.
1. **Still rows do not answer to the interval:** their answer shown 1
   apart is within 0.4 octaves of their answer shown 6 apart, for every
   model (frame: Meta −0.12, `w14` +0.23).
2. **Separation shown 6 apart:** at least 1 octave for every model
   (frame: 2.2 for both).
3. **Change of the separation, 6 apart to 1:** Meta −0.8 to −1.8
   (frame −1.13). `w12` and `w9` −0.5 to −1.8 (no frame; their shares
   are 0.67 to 0.90). `w14` at epoch 90 and seed 1239 within ±0.4
   (frame +0.15).
4. **Same point:** where 10 videos or more have such points, its change
   has the sign of 3 and lies within 0.5 octaves of it, for each model.
5. **Ranked above, shown 1 apart:** `w14` higher than Meta by 0.03 or
   more. Shown 6 apart: within 0.05 of each other.
6. **First frame twice.** Meta answers its moving rows at least 1
   octave lower than shown 6 apart (a displacement code shown no
   displacement). `w14` at least 0.5 lower: the least sure line here,
   there is no earlier number for it. The separation with the first
   frame twice is under 0.5 octaves for both.

**What will be claimed, and when not.** "On these videos `w14` puts
moving points above still ones by an amount that does not depend on the
frame interval, and the released model does not" is claimed for a
dataset if all four hold: Meta's change is below −0.5 with its interval
below 0; the change of `w14` at epoch 90 is within ±0.5; the two
intervals do not overlap; and `w14`'s separation with the first frame
twice is under half its separation shown 6 apart. If the last fails,
`w14`'s separation is read as mostly the look of the patch and the
claim is not made, whatever the change. Seed 1239 is reported beside
it; if it falls outside ±0.5 that is said and the claim is limited to
the run at epoch 90. **DAVIS** is read by the same rule only if 10
videos or more have still rows (the camera moves in many of them);
otherwise its numbers are given and not read. No number is predicted
for DAVIS.

### 2026-12-15, later: a third outside review (the form of the paper), weighed against the source

The review read a compiled PDF of the paper (16 pages) and asked for an
8-page paper with equations and tables in place of prose. Checked
against the source, point by point:
- **Length: right.** The source was about 15,700 words for a venue that
  allows 8 pages; the real-video section alone was 7,600, and the
  limitations were 14 paragraphs. The point-track test, the clip that
  ends at the token, the sign test and the codec check had no table.
- **"Unresolved citations": not a fault of the source.** Every key
  cited is in `main.bib` (31 entries, none twice, braces balanced). A
  `[?]` in the PDF means BibTeX was not run in that build.
- **"Broken alignment" in Tables 1 and 3, and "T-JEPA": not faults of
  the source.** Both tables have their column separators; the merged
  digits and the lost minus signs come from reading text out of the PDF,
  as does `T` or `7` for the τ of the name.
- **Tubelet equation: taken, with its sign corrected.** The split of the
  first layer into a sum and a difference of the two frames is exact.
  The review's first-order term has the wrong sign: for
  x'(p) = x(p − vδ), x' − x ≈ −δ (v·∇)x. It is said to hold to first
  order only.
- **One definition of the slopes: taken.** A scalar a(δ, δ̃) read from
  tokens shown δ and told δ̃; interval slope ∂a(δ,δ)/∂log2 δ; clock
  slope −∂a/∂log2 δ̃; sensitivity and shares. The same definition serves
  the speed readout, the reading against the teacher and the point-track
  readout.
- **The split of the pair test as one identity: taken, not as the
  review words it.** The identity is exact for either path and their
  mean is the Shapley split. It does not "resolve" the dependence on the
  order: the two paths differ (−0.37 to −0.34 at 1 frame, +0.14 to
  +0.20 at 6), and that difference is a finding, so both are reported.
- **Proposition 2 as the review restates it: not taken.** Its condition
  ("scale-invariant, or the constant absorbed into the frequency
  weights") is looser than the one in the paper and not true of a fixed
  network. The paper's statement stays; the sentence that the fixed
  target breaks the invariance is kept beside the target.
- **Targets as one two-line equation, sampling as a mixture: taken.**
  Both equation labels are kept, since Table 1 has a row with the first
  line on every token.
- **A table for the sign test and the codec check: not made.** They are
  one paragraph in the short version; a table there is an option if a
  compile shows room.
- **Moving the missed predictions out of the main text: taken in part.**
  The main text states once that lines and predictions were written
  before each run and says where they failed; the list is in the
  supplement.

**Done the same day.** The long text was moved verbatim into
`paper/supp/` (related, time, real, limits; its labels carry the prefix
`x:`) and is input after the references as a supplement. The main paper
was written again from it: about 6,800 words a reader sees, three
figures, three tables (the rendered test; the reading against the
teacher in a clip, for the last token and for a token alone; the
point-track test alone, at the end of a clip and under a false clock).
Every number in the new text was checked by script to occur in the old
text, but three derived or newly tabulated ones (1.02 and 1.22, the
clock share at epoch 90 from §11a; 6.4, the tracking loss 68.9 − 62.5).
**Not done: a compile.** Whether it is 8 pages is not known.

### 2026-12-17: stage A of the design without a teacher, pilots, what was changed after them, and predictions before any reported run

**What.** `TEACHER_FREE_DESIGN.md` (G2) replaces the frozen teacher by
three terms on one network: the same moment at the drawn gap and at a
reference gap agree (rate term), a later single frame is predicted over
a horizon in seconds by a predictor not told the gap (prediction term),
and SIGReg across frames and inside a frame. Stage A tries the argument
on rendered motion on a laptop before any server time: `app/rate_views/`
(world, terms, two small encoders, seven arms, a reading that hands
rendered rows to `pointtrack.analyse` unchanged), tests in
`tests/rate_views/`. The arms and their predicted ranges were written
in the design file before anything ran and are copied below unchanged.

**Pilots (seed 100; none is an arm, none is reported as one).**

| Pilot | Begins from | Updates | Sensitivity at the end | Share | Clock share | Losses at the end (rate, prediction) |
|---|---|---|---|---|---|---|
| 1: A1, token per frame | random weights | 3,000 | −0.01 | not readable | not readable | 0.002, 0.24 |
| 2: A1, after the changes below | random weights | 2,000 | 0.00 (0.01 to 0.06 at update 500) | not readable | not readable | 0.006, 0.34 |
| 3: A1 | a small displacement code (share 0.94 to 1.24, sensitivity 0.80 to 0.94) | 1,500 | 0.58 to 0.81 | 0.14 to 0.20 | 0.52 to 0.86 | 0.057, 0.44, both still falling |

Pilot 3 on the way: share 0.31 to 0.39 at update 375, 0.22 to 0.30 at
750, 0.16 to 0.22 at 1,125; sensitivity 0.57 to 0.81 throughout.

**What the pilots led to, in order. All of it was decided on seed 100
and by A1 alone; no other arm has been run in any form.**

1. *The small encoder with a token per frame could not learn motion
   even from labels.* Fitted directly to speed, its loss stayed at 0.69
   to 0.75 for 1,400 updates; the encoder with tokens of two frames
   reached 0.04 in 600. With attention that starts with a trained
   preference for nearby patches (strength 3 per squared patch; 0.5
   was not enough) it reached 0.07 in 600. That preference is now part
   of the encoder with a token per frame.
2. *The world.* Textures now hold nothing coarser than 32 px a cycle
   (before: down to the whole canvas), the spread of a texture's colour
   is 0.25 (0.5), horizons are 1/16 to 1 s (1/48 to 1/2 s), and the
   terms act on 32 numbers a token (64). Made between pilots 1 and 2 on
   the guess that a later frame was being predicted without the motion.
   Pilot 2 says they were not what was missing; they are kept because
   pilot 3 was run with them.
3. *What pilot 2's encoder holds.* Its tokens are about their patch:
   the same scene a second later, the ground having moved 8 to 96 px,
   gives tokens as far apart as two unrelated scenes once the frame's
   mean is taken off (0.93 of that distance; 0.51 with the mean left
   in). So the encoder kept the look of each patch, predicted the
   frame's look, and never took up motion: nothing rewards its first
   trace while the predictor cannot use it. Design file, failure F10.
4. **An arm now begins from a small displacement code, not from random
   weights** (`start.py`, `train.py --start`). The encoder, given no
   times, is fitted with labels for 800 updates so that a linear map of
   the token gives how far its patch moved between the two frames
   shown. This is what the released encoders are by R3 and what stages
   C and D begin from. An arm sees no label and no teacher.

**What stage A can and cannot say after this change.** It asks what the
three terms do to a displacement code: whether it becomes a speed code,
by the clock, with motion kept. It no longer asks whether the terms
make motion appear from random weights, and in this world, in 2,000 to
3,000 updates, with A1, they did not. Whether prediction alone would
(no rate term) is not known; one arm below is there to say.

**Settings, fixed now.** Start: 800 updates of 128 scenes, learning
rate 1e-3, the arm's own seed. Arm: 2,500 updates of 128 scenes,
learning rate 5e-4 with 5% warm-up and a cosine to a tenth, the rate
term brought in over the first 10%, AdamW with weight decay 0.05,
encoder of width 128 and 4 blocks. 2,500 is a budget (about 20 minutes
an arm), not a point of convergence: pilot 3 was still moving at 1,500.

**Runs.** Token per frame: starts on seeds 0 and 1; A1 and A3 on both;
A2, A4, A5, A6, A7 on seed 0; A1 and A5 on seed 0 from random weights
(`A1r`, `A5r`). Tokens of two frames: a start on seed 0, then A1 and A5.

**How a line is scored.** The reading fits a readout at each of the
pairs 1, 2, 4, 6 frames apart and uses it at the others, so each run
has four values of share, sensitivity and clock share. "At all four"
means every one of them. "Mean" is the mean of the four. A share is
counted where the readout's sensitivity is 0.25 or more (the test's own
floor); under it the run is "not readable".

**Predictions.** The first seven are the design file's, word for word
in their ranges; what is added today is marked.

| Run | Predicted | Note |
|---|---|---|
| each start | share 0.8 to 1.3 and sensitivity 0.5 or more at all four | added; if a start misses, its arms are not run and that is reported |
| A1, both seeds | share −0.2 to 0.3, sensitivity 0.5 or more, clock share 0.7 to 1.3, at all four | pilot 3 at 1,500 updates had clock share from 0.52; the range is kept as written |
| A2 (no clock) | share 0.5 or more at all four, or sensitivity under 0.25 at all four | |
| A3 (no prediction term), both seeds | mean sensitivity under half of A1's on the same seed | the least sure line, as before |
| A4 (no rate term) | mean share at least 0.3 above A1's | |
| A5 (baseline) | share 0.7 or more at all four | added: and sensitivity 0.5 or more, or the line would be met by a code that has lost motion |
| A6 (targets detached) | mean share and mean sensitivity each within 0.15 of A1's | "as A1" given a number today |
| A7 (regulariser on frame means only) | object against ground at least 0.05 below A1's, or the spread inside a frame under half of A1's | "position read worse" given a number today; from a start whose tokens are already about their patch I am less sure of it |
| `A1r` | sensitivity under 0.25 at all four | added; as both pilots |
| `A5r` | none | added; read for whether sensitivity reaches 0.25 |
| A1, A5 with tokens of two frames | the ranges of A1 and A5 above | |

**What may be said.** "In a rendered world, the three terms turn a
small displacement code into a speed code with no teacher, and it is
the clock that does it" if A1 meets its line on both seeds, A2 meets
its line, and A5 meets its line. If A1 meets share and sensitivity on
both seeds and misses the clock share, the sentence is said without its
last clause and the number is given. If A1 misses share or sensitivity
on either seed, the design is not carried to stage B until it is
understood. A3, A4, A6, A7 decide which terms later stages keep, as the
design file's table says. Nothing here is a claim about real video, and
nothing is said about motion from random weights beyond what `A1r` and
`A5r` show.

**Checks on the code before any reported run.** 44 tests of the
package (the world's exact moves and labels, each term and its
gradients, the encoders' causality and time path, what each arm shows
and weighs, the rows handed to the test, a stand-in displacement code
reading 1 and a stand-in speed code reading 0, the start and its
loading). 50 planted faults, one at a time: all 50 make a test fail
(6 of the first 37 did not until tests were added for them). The rest
of the repository's suite is unchanged: 865 passed, 4 skipped.

**Limits.** One world, one size of encoder, two seeds at most. The
start is made with labels, a stand-in for a released encoder that was
trained otherwise. The attention preference, the world and the horizon
were set after seeing pilots of A1. The predictions were written for
arms from random weights and are applied to arms from a start.

### 2026-12-17, later: stage B, three gates on the released LeVJEPA before anything is trained on it, with predictions before any run

**Why now.** Stage A's arms are still running on the laptop (6 of 13
done). The rule above lets the design go to stage B if A1 meets share
and sensitivity on both seeds, and it does, read from the two finished
reports: share 0.03 to 0.11 and 0.09 to 0.13, sensitivity 0.58 to 0.82
and 0.65 to 0.86 (clock share 0.65 to 0.80 and 0.58 to 0.72, short of
its range; A5's lowest share is 0.695 against a line of 0.7). The full
scoring of stage A goes into §11a when the last arm ends; nothing in
this entry depends on the seven arms still running. Stage B trains
nothing. Order agreed with the user: LeVJEPA first, the other encoders
after.

**B1: the point-track test with pairs that END at the label
(`--anchor last`).** The run of 2026-12-17 read LeVJEPA's later-frame
token at the patch that held the point in the FIRST frame, with pairs
(s, s + k). Term 1 of the design, for a causal encoder, compares views
that end on one frame, (τ − Δ_in, τ) and (τ − Δ_ref, τ), and acts on
the token of that frame. So the reading that matches it is: pairs
(s − k, s), the label the move from s − 6 to s, the token of frame s at
the patch that holds the point at s. It is also the reading the earlier
entry named as not done ("the token at the patch where the point
arrives"). Built into `labels_of`, `collect` (lone token and the clip
that ends at the token; "clip" is refused) and `still_labels`; the
default leaves every earlier command as it was. The first frame shown
twice becomes frame s shown twice.

**B2: how far a token moves when only the pair changes
(`pointtrack.between_pairs`, written by `pointtrack-still`).** No
readout. For every two inputs among the anchor frame twice and the
pairs 1, 2, 4, 6: the squared distance between the tokens of one label,
as a share of the squared distance between tokens of different videos,
a mean over videos with an interval, for moving rows, for still rows,
and the first less the second. It is the value term 1 starts from. On
still rows there is no motion of the patch to convert, so what is left
there is the term's floor.

**B3: what one update costs (`app/rate_views/preflight.py`).** One
update as section 5 of the design has it for this kind of encoder: two
views of each moment that end on one frame, the single frame a horizon
later, the linear map, the predictor told the horizon, the three terms
of `terms.py` with gradients through everything, one optimiser step at
learning rate 0 (the cost of a real one; the encoder leaves unchanged).
Per batch size: seconds per update, peak memory, each term's value, the
norm of each term's gradient on the encoder, and how many of the
encoder's weight tensors no term reaches. A batch that does not fit is
recorded and ends the list. The time path of stage D is not in it (one
added vector per token).

**What is run.** LeVJEPA ViT-L throughout; RoboTAP at every 12th frame
and DAVIS at every frame at 256 px for B1 and B2 (as the earlier run,
so the two readings can be set side by side); 224 px, its training
size, with frames of RoboTAP for B3.
- B1: `pointtrack --anchor last --layouts alone past --partitions 3` on
  both sets; `pointtrack-still --anchor last` on RoboTAP.
- B2: read off that still run; and `pointtrack-still` with the pairs
  starting at the label for LeVJEPA and for Meta's released ViT-B (the
  start of stage C), for the same measure.
- B3: `preflight --batch 4 8 16 32`, autocast to 16-bit floats.

**Predictions, written before any of it is run.**

*B1, LeVJEPA, pairs ending at the label.*
1. **Readable alone on RoboTAP:** sensitivity 0.25 or more at 2, 4 and
   6 frames, and 0.70 or more at 6 (pairs starting at the label: 0.56,
   0.73, 0.82).
2. **A displacement code alone:** share 0.7 to 1.2 at 2, 4, 6 on
   RoboTAP and 0.7 to 1.4 at all four pairs on DAVIS (before: 0.91 to
   1.05, and 0.99 to 1.15 with intervals up to 1.36).
3. **At the end of a clip:** share 0.6 to 1.25 at the pairs read, both
   sets (before: 0.94 to 1.10 and 1.00 to 1.17).
4. **Read no worse at its own patch** (the least sure): sensitivity at
   4 and 6 frames on RoboTAP alone not more than 0.05 under the earlier
   reading, so 0.68 and 0.77 or more. The token is now of one frame at
   the point's own patch; the earlier reading may have gained from what
   the point left behind at its old patch.
5. **Moving against still, RoboTAP, fitted at 6:** separation shown 6
   apart of 1 octave or more; change of the separation from 6 apart to
   1 of −0.5 to −1.8; separation with the last frame twice under 0.5 in
   size.

*B2, LeVJEPA, pairs ending at the label, RoboTAP.*
6. **The difference between pairs is about motion:** for each of the
   six pairs of real inputs, moving less still has an interval above 0.
7. **It grows with the ratio of the gaps, on moving rows:** 1 against 6
   more than 2 against 6 more than 4 against 6; and 1 against 6 more
   than 1 against 4 more than 1 against 2.
8. **The floor is under half** (the gate's number): on still rows the
   distance between the tokens at 2 and at 4 frames (either side of
   this model's own step of 3.2 frames) is under half of that on moving
   rows.
Not predicted, described: the sizes against the distance between
videos; the distances to the frame shown twice; the two runs with pairs
starting at the label.

*B3.*
9. **Every part of the encoder is reached:** each term's gradient on
   the encoder is a number above 0, and at most 10 of its weight
   tensors are reached by no term (those only the summary token's path
   uses).
10. **A day is enough** (a guess, no earlier number for a ViT-L here):
    a batch of 16 moments (80 frames) fits in the card's 48 GB and
    takes 9.6 s or less an update, which is 9,000 updates in 24 hours.

**What each gate decides.**
- **B1.** If, alone on RoboTAP at 2, 4 and 6 frames, the sensitivity is
  0.25 or more and the share 0.5 or more with its interval above 0.3,
  stage D is built on pairs that end at a shared frame and begins from
  a displacement code on the token term 1 acts on, as stage A's arms
  did. If the sensitivity is under 0.25, the later frame's token at its
  own patch does not hold the move linearly: stage D is not built on
  this alignment, section 5 of the design is corrected, and the reading
  of 2026-12-17 (pairs starting at the label) is the one that stands.
  If it is readable with a share under 0.3, this token does not follow
  the pair under this reading: said as found, the frame shown twice is
  read first, and stage D's question is looked at again before
  anything is built.
- **B2.** If prediction 8 holds, term 1 is put on every patch token as
  designed. If the floor is half or more of the moving rows' distance,
  most of what term 1 starts from is not the motion of the patch: the
  number is given and term 1 is looked at again before stage D is
  built.
- **B3.** Stage D is planned at the largest batch that fits and gives
  9,000 updates in a day. If a batch of 8 does not, stage D as designed
  (every weight trained) does not fit one day on this card, and what to
  cut is agreed before it is built.

**Checks on the code before any run.** 25 new tests: 11 in
`test_pointtrack.py` (108 there now) and 14 in
`tests/rate_views/test_preflight.py`. For the pairs that end at the
label: the labels are those of the video played backwards with the
moves reversed; by hand, which frames a hidden point and a point that
jumps once take out; the frames a stand-in encoder is fed for the lone
token, under a false clock and in the clip that ends at the token; from
pixels to report, an encoder that reports the move it sees reads share
1 and one that rescales by its clock reads 0; a stand-in with a token
per frame writes the same files as its two-frame twin; the earlier
run's files are left untouched. For `between_pairs`: rows whose
distances are known, a mean over videos and not over rows, the videos
with no still rows left out of the difference. For the timing step:
the frames of each view, the terms equal to `terms.py` on the later
frame's tokens, gradients through both target sides, the fallback for
an encoder that refuses one frame, the learning rate of 0 leaving the
encoder as it came, a batch that does not fit ending the list. **61
planted faults, one at a time: 60 made a test fail at once; the 61st
(the fallback reading the second of two equal frames) did not until the
stand-in's tokens were made to know their frame's place.** The whole
suite: 934 passed, 4 skipped (909 before these 25).

**Limits.** One model, one run of each command. B1 and B2 at 256 px
and two or eight frames, where the model was trained on 16 frames at
224 px. `between_pairs` is on the encoder's tokens, not on the linear
map the term will act on, and its scale is the distance between videos
at the pair of 6 frames. Still rows are points that do not move in a
scene where other things do: their tokens may still change with what
the rest of the frame does. B3 times a step at learning rate 0 with a
head of fresh weights, so its gradient sizes are those of the first
update only.

### 2026-12-18: gate B3's first run, a defect in its gradient reading, and what is run again

Stage B was started on the server at commit `25766c2`. B3 ended first
(`preflight_LeVJEPA-1.5-Large_224px_real.json`, frames of 20 RoboTAP
videos, autocast to 16-bit floats). **Another program was on the GPU the
whole time** (not ours: 12.5 GB, 99% use, started 09:37), so the times
are upper bounds and less memory was free than the card has.

| Batch | Seconds an update | Peak memory | 9,000 updates | Gradient on the encoder: rate, prediction, regulariser |
|---|---|---|---|---|
| 4 | 0.66 | 7.8 GB | 1.6 h | 0.0764, 0.466, 0.0936 |
| 8 | 1.02 | 11.6 GB | 2.5 h | 0.0189, 0.455, 0.203 |
| 16 | 1.54 | 19.0 GB | 3.9 h | 0.00114, 0.463, 0.382 |
| 32 | out of memory with about 36 GB free | | | |

Terms: rate 0.007 to 0.010, prediction 0.65, regulariser 0.40, 0.79,
1.58 (its weight is per frame of the batch). One of 293 weight tensors
is reached by no term. One frame fed alone is accepted.

**The defect.** The rate term's gradient falls 67 times from a batch of
4 to 16 while the term itself does not change. `gradient_sizes` took
each term's gradient by an unscaled backward pass under 16-bit
autocast; small gradients round to zero there, more of them the larger
the batch (a mean over more tokens). Shown here on a small network: the
same quantity reads 0.0 unscaled in 16-bit floats and its 32-bit value
when scaled. The update that is timed uses a GradScaler and is not
affected; the times and the memory stand. **The rate term's gradient
sizes above are not to be used, and the one weight tensor "not reached"
may be the same rounding.**

**The fix** (`preflight.scaled_gradients`): each term's gradient is
taken of the term times 65,536, what a GradScaler begins with, halved
while a gradient is not finite, and divided again; the scale used and
the names of the weights no term reaches are written into the report.
3 tests added (the 16-bit reading within 5% of the 32-bit one where the
unscaled reading is off by more than 20% or is zero; the halving; the
names), 6 planted faults all caught; `tests/rate_views`: 60 passed.

**Against the predictions, for now (prediction 9 is scored in §11a on
the second run: met).** Prediction 10 (a batch of 16 fits
in 48 GB at 9.6 s an update or less): met with the GPU shared, so met
(1.54 s, 19.0 GB). Prediction 9 (every term's gradient above 0, at most
10 weight tensors not reached): met by its letter, on numbers I do not
trust; it is scored on the second run. **Run again:** the preflight
alone, after B1 and B2 have ended, with batches of 4, 8, 16, 24, 32;
its times count as the gate's only if nothing else is on the GPU, and
otherwise the first run's are kept as upper bounds.

### 2026-12-18, later: a term on the difference of two frames (MotionJEPA), in the rendered world, with predictions before any run

**Why.** Failure F10: from random weights the three terms put no motion
into the tokens (`A1r`, sensitivity 0.00 after 2,500 updates). Nothing
in the design opposes it; every later stage begins from weights that
already hold motion. MotionJEPA (arXiv 2609.23881, read 2026-12-18)
names the same failure for losses of this family and adds a term
against it, DISReg: a second encoder embeds the difference of two
frames, a predictor given the two frames' embeddings predicts that
embedding, and SIGReg is put on both. It is given no time between the
frames. Asked by the user: should we have it? This entry asks it in
the one place where F10 was measured.

**The two forms, built as arms of stage A** (`app/rate_views/arms.py`,
`toy.DifferenceEncoder`; the earlier arms are unchanged).
- **A8, the timed form: A1 plus the term.** A second small encoder
  (2 blocks, never told a time) is shown the frame a horizon after the
  moment less the frame of the moment, and gives a token per patch. A
  second predictor, from the moment's tokens at the drawn gap and told
  the horizon in seconds (never the gap), predicts those tokens. To the
  loss of A1 are added the squared error (weight 1.0, the prediction
  term's) and SIGReg on the difference tokens, across frames and inside
  a frame (weight 0.1 per frame, the tokens'). No stop-gradient
  anywhere. The move the difference shows is speed times horizon, so a
  token that is to predict it for any horizon has to hold the speed.
- **A9, the published form on the baseline: A5 plus the term.** The
  difference is of the two frames shown; the predictor is given the
  tokens of both and told nothing. A5 has no clock and no rate term, so
  nothing in A9 knows the time between frames.
What is ours and not theirs: the network, the rendered world, a token
per patch where they have a vector per frame, and the weights (theirs:
0.25 on the embeddings, 2 on the differences, 0.5 on the error). A9 is
their term's form, not their method.

**What is run** (`python -m app.rate_views.several --set difference`,
on the server; token per frame; seeds 0 and 1; the settings of stage A:
2,500 updates of 128 scenes, learning rate 5e-4). Two starts. From the
start: A1, A8. From random weights (`r`): A1, A5, A8, A9. Fourteen
runs. A1, `A1r` and `A5r` were run on the laptop; they are run again so
that every comparison is between runs on one machine. An arm from a
start is run only if the start meets its line (share 0.8 to 1.3,
sensitivity 0.5 or more).

**Predictions, written before any of it is run.** "Readable" is
sensitivity 0.25 or more at the readouts fitted at 2, 4 and 6 frames.
1. **The laptop's result holds on the server.** A1 from the start, both
   seeds: share under 0.3 and sensitivity 0.5 or more at all four pairs
   (laptop: 0.03 to 0.13 and 0.58 to 0.86). `A1r`, both seeds: not
   readable (laptop: 0.00).
2. **The timed form lets motion in (the least sure; I put it near even
   odds).** `A8r` is readable on both seeds.
3. **And as a speed code.** Where `A8r` is readable, its share is −0.2
   to 0.5 at 2, 4 and 6 frames.
4. **The published form lets more motion in than its baseline, as a
   displacement code.** `A9r` has a higher sensitivity at 6 frames than
   `A5r` on both seeds and is readable on at least one; where it is
   readable its share is 0.7 or more. (`A5r` on the laptop: 0.19 at
   most.)
5. **From a displacement code the term does no harm.** A8 from the
   start, both seeds: share under 0.3 and sensitivity 0.5 or more.
Not predicted, described: the clock share of A8 and `A8r` (A1 missed
its range); whether the term's own loss falls; the position reading.

**The rule for what is said.**
- 2 and 3 hold: "in the rendered world a timed term on the difference
  of frames removes F10: motion enters from random weights, as a speed
  code, with no teacher and no label." A difference arm is then added
  to stage D, with its own predictions first.
- 2 holds and 3 does not: motion enters and is not converted; said so,
  and the term is not taken to stage D until that is understood.
- 2 fails: F10 stands with this term at this size. Nothing is said
  about MotionJEPA's own result, which is in another setting. The term
  is not added to stage D.
- 4 holds: said beside 3, as the paper's point about losses that are
  not given the time, applied to this term, with "their form, our
  weights and network". 4 fails on sensitivity: we did not reproduce
  the term's effect here; nothing is said of the kind of code.
- 1 fails: the laptop's stage A is not reproduced on another machine.
  That is reported first and nothing above is claimed until it is
  understood.

**Checks on the code before any run.** 20 tests
(`tests/rate_views/test_difference.py`): the difference is the second
frame less the first and what both frames share does not reach it;
which two frames each arm shows it, for both kinds of encoder; the
predictor of A8 is given the moment's tokens and the horizon and never
the gap, that of A9 both frames' tokens and no time; the term trains
the encoder, the map and its own two modules and not the other
predictor; the target is not detached; a collapsed difference encoder
is caught by its regulariser; arms without the term compute what they
did (the 44 tests of stage A pass with two lines changed for the two
new rows of the table). **28 planted faults: 27 made a test fail at
once, the 28th (the difference taken the other way round) after a test
was added.** The one command for the set (`several.py`): 8 tests, 19
planted faults all caught; its first real run found a defect (a number
a report could not give broke the table), fixed.

**Limits.** One rendered world, one small network, two seeds, one
weight for the term and none tuned. The difference encoder is a second
set of weights that sees pixels; it is trained with everything else and
is not a teacher (no target comes from a frozen or averaged copy), but
the count of "one network" becomes "one encoder and a small encoder of
differences". 2,500 updates: an arm that would let motion in later
reads as not readable.

### 2026-12-18, later: stage D as built (LeVJEPA ViT-L, no teacher, on video), with predictions before any run

**Standing of this entry, changed 2026-12-18 after stage B was scored
(§11a): gate B1 passed and gate B2 did not. By the sentence in bold
below nothing of stage D is trained until term 1 has been looked at
again and this entry revised. The entry is left as written.**

Stage B's gates B1 and B2 are running on
the server and are not scored. Stage D is built here for the case that
both pass (pairs that end at a shared frame; term 1 on every patch
token). **If either gate does not pass, this entry is revised before
anything is trained.** B3 has given the batch: 16 moments, 1.54 s an
update with the GPU shared.

**What is trained** (`app/rate_views/stage_d.py`, `timed.py`,
`video.py`). One network. No second network, no moving average, no
stop-gradient.
- **Frames of an example.** From one video, at its own frame rate: an
  anchor frame s; the frame k before it, k the nearest whole number of
  frames to a gap drawn log-uniform over 1/24 to 1/4 s; the frame r
  before it, r the nearest whole number of frames to 1/7.5 s (3 at 24
  frames a second, the step gate B2 took as this model's own); the
  frame h after it, h from a horizon drawn log-uniform over 1/12 to
  1/2 s, independently of the gap. Every time told is the true one,
  frames over the video's frame rate. One crop (scale 0.5 to 1) and
  one flip for the four frames, 224 px.
- **One update.** The encoder is fed (s − k, s) and (s − r, s), each
  told the seconds between its two frames, and the frame s + h alone.
  The tokens of the moment are those of frame s. A linear map to 256
  numbers, given no time, sits on them. Rate term: the two views
  agree. Prediction term: a predictor (2 blocks) told the horizon in
  seconds, never the gap, gives the later frame's tokens from the
  drawn view's. SIGReg across frames and inside a frame, weight 0.1
  per frame. Weights 1, 1 and that; the rate term is brought in over
  the first 1,000 updates.
- **How the time enters.** To the patch embedding of the later frame
  of a view a vector is added for the seconds since the frame before
  (the gap embedding of stage A; its last layer starts at zero, so
  before training the encoder computes exactly what the released one
  computes: checked on every run before the first update, and the run
  refuses to start otherwise).
- **Recipe, that of `w14` where it has a setting:** batch 16, 9,000
  updates, learning rate 2e-4 for the new parts and a tenth of it for
  the released weights, which are not trained for the first 900
  updates; 5% warm-up, cosine to a tenth; AdamW, weight decay 0.05;
  gradient norm clipped at 1; 16-bit autocast with a GradScaler.
  Nothing is tuned on a result.
- **Videos:** the list `w14` was trained on, so that this run and the
  run with a teacher differ in the loss and not in the data. (Its path
  is in the server's local config and is put into the command there.)

**Arms.**
- **D1**, the design.
- **D5**, the baseline (A5 of stage A): no clock, no rate term, the
  later frame a whole number (1 to 4) of the drawn view's own gaps on,
  the predictor told that count. It gets the same updates on the same
  videos, so what D1 does beyond D5 is not "more training".
- **D8**, failure F8: the rate term and SIGReg on the summary token
  only, no prediction term. It is the form of LeVJEPA's own loss
  (views agree on a summary) with views that differ by frame rate.

**Three places where what is built differs from the design, said now.**
1. The design named two ways for the time to enter (the rotary
   position along time in seconds, or an added embedding). Only the
   embedding is built. LeVJEPA's code takes the rotary position from
   the integer index of the frame inside every attention layer;
   seconds there would mean replacing that function in each layer.
   The embedding is also the way stage A tried.
2. The design has R3 sensitivity and tracking read every 500 updates.
   Sensitivity is: every 500 updates the point-track test's own
   command is run on the saved weights (`--anchor last --layouts
   alone`, the first 40 RoboTAP videos at every 12th frame, 256 px),
   and once before the first update. Tracking is read after the run on
   the weights kept (updates 0, 1,500, 3,000, …, 9,000), not during.
3. LeVJEPA's projector was not released, so D8 uses a new linear map.

**The stop rule (the design's, against F1 and F9).** If the mean
sensitivity over the readouts fitted at 2, 4 and 6 frames falls 0.15
or more under the reading before the first update, the run stops and
its weights at that update are kept.

**What is scored at the end**, on the weights at update 9,000 (or at
the stop), by the commands that scored the released model at gate B1:
`pointtrack --anchor last --layouts alone past --partitions 3
--false-clock` on RoboTAP and DAVIS, `pointtrack-still --anchor last`
on RoboTAP, and DAVIS tracking, each also on the released model where
B1 has not already given it.

**Predictions, written before any run.** Numbers of "the released
model" are gate B1's on the same command. Pairs counted: 2, 4, 6
frames, lone token, RoboTAP, unless said.
1. **D1 keeps the motion.** The run is not stopped by the rule, and at
   the end the sensitivity is 0.25 or more at each pair and not more
   than 0.15 under the released model's at 6 frames.
2. **D1 is no longer a displacement code.** Share −0.3 to 0.5 at each
   pair, the upper end of each interval under 0.7. On DAVIS: share
   under 0.6 at each pair (its intervals are wide).
3. **By its clock (the line stage A missed).** D1's clock share is 0.4
   to 1.3 at each pair.
4. **Moving against still.** The released model loses its separation
   of moving from still when the frames are 1 apart (gate B1 gives the
   number). D1 loses less than half as much.
5. **The baseline stays a displacement code.** D5's share is 0.6 or
   more at each pair and at least 0.3 above D1's.
6. **A loss on the summary token does not do it (F8; the least
   sure).** D8's share falls less than half as far from the released
   model's as D1's does, at each pair.
7. **Tracking.** D1's DAVIS tracking is not more than 3 points under
   the released model's, read the same way.
8. **The reading on the way is a fair one.** The reading before the
   first update (40 videos) is within 0.10 of gate B1's sensitivity at
   each pair.

**The rule for what is said.**
- 1, 2 and 5 hold: "on real video, with no teacher from start to end,
  the three terms turn the released LeVJEPA's displacement code into a
  code at a fixed interval, and the same updates without the clock and
  the rate term do not." The paper's sentence that this was not tried
  on video is replaced by that, with one seed and one model said.
- "It converts by its clock" is added only if 3 holds.
- 1 fails: motion was lost on real video without a teacher (F1 or
  F9); said with the readings on the way; the teacher stays required
  in the paper.
- 1 holds and 2 fails: the terms do not convert at this scale in 9,000
  updates; said with the numbers; no change of the recipe is run
  before it is written here.
- 2 holds and 5 fails: the change cannot be put down to the clock and
  the rate term; said so, and the claim is not made.
- 6: if D8 does as D1, term 2 and the patch-token terms are not needed
  for the readout on this model, and the claim is made for the simpler
  loss, with D1 beside it. If it does not, F8 is on record as found.
- 7 fails with 1 and 2 held: the code changes and tracking pays for
  it; both are reported together.

**Order on the server, cheapest first.** (a) A run of 20 updates on
the real list with two readings, to time one update with the videos
decoded and one reading; the hours of a whole run are quoted from
that, not from B3. (b) D1. (c) D5. (d) D8. One seed each.

**Checks on the code before any run.** 51 tests
(`tests/rate_views/test_stage_d.py`), on a small model laid out as the
released one (a summary token in front, causal over frames, patches
that never see the summary). The time: before training the output is
the released model's exactly; what is added, and to which frames; the
first frame is told nothing; only differences of times count; a clip
with no times, times that run backwards and a patch embedding of
another shape are refused; nothing is left over for the next call,
also after a failure. The frames: the arithmetic at 12, 24 and 30
frames a second, the time told being that of the frames picked; the
horizon independent of the gap; videos too short; one crop for the
four frames; a list of videos; an unreadable video giving way to
another. One update: the three terms equal `terms.py` on the anchor
frame's tokens; what the encoder is fed and told per arm; the
predictor told the horizon and never the gap; gradients into both
views and into the later frame; D8 on the summary only and its
predictor untouched; the weights and the ramp. The run: the learning
rates; the released weights given no gradient during the wait and
trained after it; what is saved, read, kept and removed; the stop
rule at its boundary; a term that is not a number ending the run; a
run through a loader on a list of videos. The reading: the command it
builds is accepted by the point-track test's own parser; a command
that failed, wrote nothing or wrote two files is not read. The way
back: saved weights give the trained encoder back exactly through
`--levjepa-weights`, a file missing a weight is refused, and the
result's name carries the run and the update. **77 planted faults: 68
made a test fail at once; the other 9 after 4 tests were added and 4
were made stricter** (rendered frames in the baseline's steps, the
released weights getting gradients during the wait, the stop rule at
its exact boundary and for a rise, a failed command that left a file,
the start check being switched off, the arm's horizon not reaching
the frames, the regulariser's seed not moving).

**Limits known now.** One model, one seed an arm, one list of videos.
The views are of two frames at 224 px; the model was trained on 16
frames. The rotary position does not know the time, so in a clip of
more than two frames the only word about time is the added vector per
frame. A gap drawn equal to the reference (3 frames at 24 a second)
gives two equal views and no rate term for that example. The reading
on the way is on 40 videos of one set and decides the stop. The
recipe is `w14`'s and may not suit a loss with no teacher; it is not
tuned. Weights that start from the released LeVJEPA carry its licence
(CC BY-NC 4.0).

### 2026-12-19: the two other combinations of the difference term, with predictions before the run

**Why.** The runs scored in §11a (2026-12-19) cannot say whether it is
the form of the difference term or what it is added to that lets
motion in: `A8r` (the design, the term over a horizon) and `A9r` (the
baseline, the term over the two frames shown) differ in both. The two
other cells of that square are run.

| From random weights | The term over the later frame, from the moment's tokens | The term over the two frames shown, from both frames' tokens |
|---|---|---|
| The design (clock, rate term, horizon in seconds) | `A8r`: speed code, both seeds | **`A10r`** |
| The baseline (no clock, no rate term, horizon a count of its gaps) | **`A11r`** | `A9r`: no motion, both seeds |

- **A10 = A1 plus the term as published:** the two frames shown, the
  predictor given the tokens of both and told nothing.
- **A11 = A5 plus the term over its own horizon:** the frame a whole
  number (1 to 4) of the input's gaps after the moment less the frame
  of the moment; the predictor has the moment's tokens and is told
  that count, never the gap or the seconds. The move it has to find is
  the count times the displacement shown.

**What is run** (`python -m app.rate_views.several --set attribution`,
server): `A10r` and `A11r`, seeds 0 and 1, the settings of the other
arms. Four runs. The command now also prints every run pair by pair.

**Predictions, written before the run.** Readable: sensitivity 0.25 or
more at 2, 4 and 6 frames.
1. **The published form does not let motion in on the design either.**
   `A10r` is not readable on either seed. (I put this near two to
   one.)
2. **The term over the later frame lets motion in on the baseline
   too.** `A11r` is readable on both seeds. (Near six to four.)
3. **And there it is a displacement code.** Where `A11r` is readable
   its share is 0.7 or more at 2, 4 and 6 frames.

**The rule for what is said.**
- 1 and 2 hold: what lets motion in is that the difference of a later
  frame is predicted from the tokens of one moment; given both frames'
  tokens the predictor does not need a token to hold the motion. That
  is said for this world.
- 3 holds as well: the term brings motion in, and the clock with the
  rate term decides which code it becomes (`A8r` against `A11r`). This
  is the paper's point made on a loss with no teacher and from random
  weights, in the rendered world.
- 1 fails (`A10r` readable): the published form does bring motion in
  when added to the three terms; then `A9r`'s failure belongs to the
  baseline, and the sentence about the form of the term is not made.
  Its share is then reported: under 0.5 would say the design converts
  whatever lets the motion in.
- 2 fails: the term over the later frame needs the design around it
  (the clock, the rate term or seconds); said so, with no reason given
  unless a further run shows one.
- 3 fails with 2 held: reported as found; a baseline that holds a
  speed code with no clock would contradict arm A2 and is checked
  before anything is said.

**Checks on the code before the run.** Two tests for the new arms (A10
computes A1's own terms unchanged and shows its difference encoder the
two frames the encoder saw; A11's predictor is told the count and the
frames are the anchor and the one a count of gaps later), the table of
arms, the set and the pair-by-pair lines of the command. 14 planted
faults: 13 made a test fail; the 14th (pairs sorted as text) changes
nothing for pairs of one digit. `tests/rate_views`: 142 passed.

**Limits.** As the entry of 2026-12-18: one world, one network, two
seeds, 2,500 updates. A11 differs from A8 in three things at once (no
clock, no rate term, a horizon in counts), as the baseline does from
the design throughout.

### 2026-12-19, later: what the floor of gate B2 is made of, with predictions before the run

**Why.** Gate B2 did not pass (§11a): on the released LeVJEPA, when
only the earlier frame changes, the token of a still point moves as far
as that of a moving point. The rule says term 1 is looked at again
before anything of stage D is trained. What is not known is whether
that change is something every token of a frame shares or something of
each patch. This measures it. Nothing is trained.

**The measure** (`pointtrack.frame_mean_parts`, written by `run
pointtrack-still --frame-means`). When the input changes, the token at
a patch moves by d. With m the mean of d over all the patches of the
frame, d = m + (d − m), and over the patches of a frame the mean of
|d|² is |m|² plus the mean of |d − m|². Term 1 on every patch token is
that sum, so the two parts say how its value divides. The command keeps,
for every row and input, the mean of the tokens of every patch of the
frame read, and gives the B2 table twice more: for the frame's mean,
and for the token less the frame's mean, both on the scale of the
whole table (the distance between tokens of different videos), and the
share of the whole that is in the frame's mean. The labelled rows are
not every patch, so the two parts need not add up exactly.

**What is run.** LeVJEPA ViT-L, RoboTAP at every 12th frame, 256 px,
pairs that end at the label: the still run of stage B with
`--frame-means`. The whole table must come out as in §11a (0.136 and
0.164 at 2 against 4): if it does not, the run is not the same and is
not read.

**Predictions, written before the run.** "The six pairs" are the pairs
of real inputs (1, 2, 4, 6 frames apart, two at a time).
1. **Most of the floor is shared by the frame.** On still rows, 2
   against 4 frames, the frame's mean holds half or more of the whole
   distance, and 0.4 or more at each of the six pairs. (Near 55 in
   100.)
2. **What is left follows the motion.** In the token less the frame's
   mean, moving less still has an interval above 0 at each of the six
   pairs. (Near 55 in 100.)
3. **But the gate's line is still not met by what is left.** In the
   token less the frame's mean, 2 against 4 frames, the still rows'
   distance is half or more of the moving rows'. (Near 65 in 100.)

**What is said, and what it decides.**
- 1 holds: on this model the patch tokens carry a code of the pair of
  frames that the whole frame shares; it is what term 1 mostly starts
  from. It goes into the paper's supplement with the number. Arm D8
  (the terms on the summary token) is then the arm aimed at that part.
- 1 fails with the frame's mean under a quarter: the floor is of each
  patch and is not explained.
- 3 fails (the line is met by what is left): prediction 6 and the
  gate's line hold once the shared part is set aside; said so.
- **For stage D, in every case:** term 1 stays on every patch token,
  unsplit. The reason: a code at a fixed interval may not depend on
  the gap in anything it holds, on moving or on still patches, shared
  or not, and the regulariser already holds both parts at one scale,
  so there is no weight to choose between them. What changes is what
  is read: every stage D run now reports the rate term in the same two
  parts (`stage_d.rate_in_two_parts`; they add up to the term), so a
  run in which only the shared part falls can be told from one in
  which the per-patch part falls. The stage D entry is revised with
  the numbers of this run, the batch from gate B3, and a difference
  arm by the rule of the rendered runs, before anything is trained.

**Checks on the code before the run.** The collector: on a stand-in
whose token holds its frames, its video, its own number among the
patches and the times told, the mean kept is that of the frame read
for that row and input, the tokens are as without the option, and
nothing is kept unless asked. The measure: on rows built by hand with a
shift the whole frame shares on top of a move only moving rows make,
the shift is all in the frame's mean and equal on moving and still
rows, the rest is what the rows held before, the parts add up, and the
share is their ratio; what is refused; the text. The command: its
whole table equals that of the run without the option, the file has a
name of its own, a stand-in with a token per frame gives the same
numbers as its two-frame twin. Stage D: the two parts add up to the
rate term in every arm, change no total and carry no gradient.
**27 planted faults in the measure and the command: 24 made a test
fail at once, one (the text printing the frame's mean under the title
of the rest) after a test was made stricter, and 2 change nothing that
is written.** `tests/rate_views` and `tests/probes`: 558 passed, 1
skipped.

**Limits.** One model, one set of videos, one run. The mean is over
the 256 patches of the frame at 256 px. A part "shared by the frame"
may still be about motion (of the camera, or of the scene as a whole);
this run does not say what it encodes.

### 2026-12-19, last: stage D revised after gate B2 (term 1, the batch, a fourth arm), with predictions before any run

**Standing.** This entry revises the entry "stage D as built" of
2026-12-18 where the two differ. What is trained, the frames, how the
time enters, the recipe apart from the batch, arms D1, D5 and D8, the
stop rule, what is scored at the end, predictions 1 to 8 and their
rule all stand as written there.

**1. Term 1, looked at again as gate B2's rule asks.** It stays on
every patch token, unsplit; the reason is in the entry before this
one and was written before the frame-mean run. Every run now reports
the rate term in two parts that add up to it (what the tokens of a
frame share, and the rest). **Added when the frame-mean run was
scored (§11a): the part the frame shares is 0.18 of the still rows'
distance at 2 against 4 frames (0.11 to 0.27 over the six pairs), so
the floor is of each patch.** Nothing in this entry was changed after
that result: predictions 9 to 12 were written before it was read.

**2. The batch: 32.** Gate B3's rule is the largest batch that fits
and gives 9,000 updates in a day. The entry of 2026-12-18 named 16
from a run with the GPU shared; with it empty a batch of 32 fits
(33.8 GB of 48, 1.80 s an update, 4.5 hours for 9,000: §11a). This
leaves `w14`'s batch of 16; the learning rates are not changed and
nothing is tuned. All arms use one batch. If step (a) below does not
fit at 32 with a reading alongside, the batch is 24, and if not that,
16: decided by that step and by nothing else.

**3. A fourth arm, D9: D1 and the timed difference term.** The rule
of the rendered runs (§11a, 2026-12-19) puts a difference arm into
stage D. D9 is arm A8 on video: a second small encoder (patches of
the model's own size, 2 blocks, 384 wide) is given the pixels of
frame s + h less those of frame s and nothing else of either, and
makes a token per patch of 256 numbers; a second predictor (2 blocks),
from the moment's tokens of the drawn view and told the horizon in
seconds, never the gap, gives those tokens; SIGReg on them, weight
0.1 per frame; the term's weight is 1, not ramped. The second encoder
and predictor are new parts, trained at the full rate from the first
update, saved with the head and used by no test. The other three
combinations of the rendered square are not run on video: none of
them held motion there.
What D9 is for here is not what A8 was for. The released encoder
already holds motion, so there is nothing to let in; D9 is the guard
against failure F1, the rate term being met by dropping the motion,
which gate B2 makes more likely than it looked when prediction 1 was
written.

**Predictions 1 to 8 stand as written on 2026-12-18.** Said now, with
no change to them: they were written before gate B2 was scored, and I
now hold 1 and 4 with less confidence than then.

**New predictions, written before any run.** Pairs: 2, 4, 6 frames,
lone token, RoboTAP.
9. **D9 keeps the motion at least as well as D1.** D9 is not stopped
   by the rule, and at the end its sensitivity is not more than 0.05
   under D1's at any pair. (Near 7 in 10.)
10. **D9 is a code at a fixed interval, as prediction 2 says of D1.**
   Share −0.3 to 0.5 at each pair, the upper end of each interval
   under 0.7. (Near 6 in 10.)
11. **In D1 both parts of the rate term fall.** Mean over the last
   500 updates against mean over updates 500 to 900 (the released
   weights not yet trained): the rate term is under half, and so is
   each of its two parts. (Near 6 in 10.)
12. **In D5 it does not.** D5 is not trained on the rate term and is
   given no clock: by the same comparison its rate term is not under
   three quarters. (Near 7 in 10.)

**The rule for what is said, added to that of 2026-12-18.**
- Predictions 1 and 2 hold for D1 and for D9, and 5 holds: the claim
  is made for the three terms. D9 is a row beside it, and the
  difference term is said to be not needed when the start is a
  released encoder.
- 1 fails for D1, and 1 and 2 hold for D9 with 5: the claim is made
  for four terms, the three and the difference term, with D1's loss
  of motion and its readings on the way beside it. The paper's method
  on video then has four terms and says so.
- 9 fails: on video the term costs motion; said with the numbers.
- 11 fails with 2 held: the code changed without the rate term
  falling by half; "by the rate term" is not said of the change.
  11 fails in one part only: said which part fell.
- 12 fails: the rate term falls without being trained or told the
  time, so its fall in D1 is not put down to the term.

**Order on the server.** (a) 20 updates of D9, the largest arm, at a
batch of 32 on the real list with readings at updates 0, 10 and 20:
whether it fits with a reading alongside, the seconds of an update
with the videos decoded, and the minutes of a reading. The hours of
a whole run are quoted from that. (b) D1. (c) D5. (d) D9. (e) D8. One
seed each. Then the scoring of the entry of 2026-12-18 on each, and
DAVIS tracking of the released model as the reference for
prediction 7.

**Checks on the code before any run.** D9: its settings are D1's and
the term; the head of each arm; the second encoder is fed the anchor
frame and the frame a horizon later and the same picture added to
both changes nothing; its predictor is given the drawn view's tokens
of the moment and the horizon in seconds, not the gap; the term and
its regulariser equal `terms.py` on those; the three other terms of
D9 equal D1's to the last digit; gradients reach the encoder, the
map and the two new parts, and not term 2's predictor; the weights
of the total, with no ramp on the new term; a whole run of D9 trains
and saves both new parts and no other arm has them; what the log
prints under each name. `tests/rate_views/test_stage_d.py`: 57 tests.
**32 planted faults in the new code: 31 made a test fail at once, the
other (the log printing one part of the rate term under the other's
name) after a test was added.** `tests/rate_views`: 148 passed.

**Limits added.** The second encoder sees the difference of two
normalised frames at 224 px, in which the camera's motion and a
change of light are also a difference. One weight for the term, that
of the rendered runs. A batch of 32 is not `w14`'s. Four arms, one
seed each.

### 2026-12-21: the tokens read after the linear map the terms act on, with predictions before the run

**Where stage D stands (nothing here is a score).** The 20-update
check of D9 passed on the server (commit `2e9b63e`): a batch of 32
fits with a reading alongside, the encoder starts 0.00e+00 from the
released one, and the reading before the first update is within 0.04
of gate B1's sensitivity at each pair. The four runs then ended
(2026-12-20 and 21, same commit, exit 0). Readings on the way (the
first 40 RoboTAP videos, lone token, no interval read), sensitivity
as the mean over 2, 4 and 6 frames and share at 2, 4, 6:

| arm | ended | sensitivity | share |
|---|---|---|---|
| before the first update | | 0.73 | 0.96, 0.85, 0.79 |
| D5 | ran 9,000 | 0.73 | 0.96, 0.80, 0.77 |
| D1 | stopped by the rule at 2,000 | 0.55 | 0.44, 0.34, 0.27 |
| D9 | ran 9,000 | 0.70 | 0.40, 0.36, 0.33 |
| D8 | stopped by the rule at 3,000 | 0.57 | 0.63, 0.55, 0.53 |

D9's share by update: 0.74, 0.68, 0.65 at 500 (released weights
still frozen); 0.42, 0.33, 0.27 at 1,000 (released weights trained
for 100 updates of their warm-up); 0.40, 0.36, 0.33 at 9,000. Nearly
all of the change came before the released weights were trained, and
8,000 more updates moved nothing. D9's rate term over its last 50
updates is 0.0085; D5's, which is not trained on it, is 0.35. The
scoring of §11 (2026-12-18) is running on the four runs' weights and
is recorded in §11a when read.

**Two corrections to what was written.** (1) The scoring of the entry
of 2026-12-18 is two point-track commands and not one: `--false-clock`
feeds lone tokens only and is refused with `--layouts`. It is run as
`--anchor last --layouts alone past --partitions 3` and, for the arms
with a clock, `--anchor last --false-clock`. (2) A run of 9,000
updates took 12.6 hours (D5), not the 6.6 quoted from the 20-update
check: an update is 1.85 s of computing and about 2.5 s of waiting
for frames with 8 workers on 96 cores, and the check did not wait
because its readings gave the workers time to get ahead.

**Why this reading.** The terms act on a linear map of the tokens
(1,024 to 256, `preflight.Head.map`), and the test reads the tokens.
A map of that shape reads 256 directions of 1,024. The rate term can
be met by a map that does not read the directions in which the two
views of a moment differ, with the tokens left as they were; once it
is met there is no gradient left to change them. That would give what
is seen: the term near zero, and a share that stops near 0.35. The
other explanations not ruled out: the released weights are trained at
a tenth of the rate, and the clock is one vector added to every patch.

**What is built** (`evals/input_format_study/run.py`,
`evals/video_tracking_frozen/external.py`; no training).
`run pointtrack --through-map saved`, with `--levjepa-weights`: every
token is passed through the linear map saved in that file before the
test reads it, and the test is otherwise the same (the encoder under
the map is still told the times). `--through-map random`: a map of
the same shape that no loss trained, its rows drawn by `--seed` and
made orthonormal, no bias; the control for what a token of 256
numbers does by itself. Both write under their own names (`_map`,
`_randommap`) and record the singular values of the map used, its
effective rank (exp of the entropy of the singular values' shares)
and how many are under a hundredth of the largest. Features are
standardised before a readout is fitted, so the scale of a map does
not enter. Any readout of the tokens after a map is a linear readout
of the tokens themselves.

**What is run.** Lone token, pairs that end at the label, RoboTAP at
every 12th frame, 256 px (`--anchor last --layouts alone --every 12`),
on four: D9 at update 9,000 through its map; D9 through the random
map; D5 at 9,000 through its map; D1 at 2,000 through its map. First
on the first 40 videos, the videos of the readings on the way, to be
set beside them and not scored; then on all the videos, scored. The
tokens' own numbers are the scoring of §11 on the same weights, the
same command without the option. D8's map was trained on the summary
token and is not read.

**Predictions, written after the readings on the way above were seen
and before any reading through a map.** Pairs 2, 4, 6 frames, all
videos.
13. **After its map D9 is a speed code.** Sensitivity 0.25 or more at
   each pair and share −0.2 to 0.2 at each pair. (Near 7 in 10.)
14. **A map no loss trained does not do it.** D9 through the random
   map: share within 0.15 of the tokens' own at each pair. (Near 8 in
   10.)
15. **Nor does a map trained without the rate term.** D5 through its
   map: share 0.5 or more at every pair whose sensitivity is 0.25 or
   more; not scored if no pair is. (Near 6 in 10: that map may not
   keep the motion.)
16. **Where D1's loss looks, the motion went.** D1 at update 2,000
   through its map: sensitivity, mean over the three pairs, at least
   0.10 under D9's through its map. (Near 6 in 10.)

**The rule for what is said.**
- 13, 14 and 15 hold: "the terms were met at the map. After the map
  D9's tokens are a speed code; the tokens themselves hold that code
  in the 256 directions the map reads, beside what is left of the
  displacement code." Both readings are given wherever D9 is. The
  next arm has the terms on the tokens themselves with no map
  between; it is written here, with predictions, before it is run.
  Not said: that the encoder's tokens are a speed code.
- 13 fails on the share: the map is not where the change stopped.
  The false-clock scores are read before anything is changed.
- 13 fails on the sensitivity: the map does not keep the motion, and
  the rate term is low in D9 because the motion is left out of what
  it compares; said so.
- 14 fails: a token of 256 numbers changes the share by itself, and
  13 is not put down to the map the loss trained.
- 15 fails: a map trained without the rate term gives the same, and
  13 is not put down to the rate term.
- 16: said either way, beside D1's readings on the way.
- The singular values are reported and nothing is concluded from
  them alone: they say how evenly a map reads its 256 rows, not which
  directions of the tokens it leaves out.

**Checks on the code before any run.** The map read from a file is
the head's, bias included, and a file without one is refused; the
random map has the saved one's shape, orthonormal rows, no bias, is
set by its seed and takes nothing else from the saved one; every
token goes through the map and the times reach the encoder under it,
for an encoder with a clock and one without; the spectrum on three
matrices worked by hand; the command whole on a stand-in for each
map (what the test is fed equals the map of the encoder's tokens,
the map and its spectrum are on record, each has its own file) and
without the option (the tokens, their own file, no map on record);
the false clock through the map; what is refused. 6 tests in
`tests/rate_views/test_stage_d.py` (64 in the file). **24 planted
faults in the new code: every one made a test fail at once.** `tests/rate_views`
and `tests/probes`: 569 passed, 1 skipped.

**Limits.** The map is a trained part, and a readout is fitted on
labels after it: "a speed code after the map" is a statement about a
linear function of the tokens that the loss chose, not about the
tokens a user of the encoder is given. The first 40 videos are the
ones the stop rule read. One seed. The readings on the way that the
predictions were written after are of the tokens only.

### 2026-12-21, later: the interval told to the readout and not to the encoder (objection 7), with predictions before any run

**Why.** Objection 7 of the hostile review, and the first gap an
outside review of 2026-12-21 named: someone who has the released
encoder and knows the frame interval can correct for it after the
encoder, with no training. The paper says this was not compared.
Until it is, a share near 0 for `w14` against 0.8 to 1.0 for the
released encoder does not show that training was needed.

**What is compared.** Lone token, the point-track test of §11 as it
was run, RoboTAP first. Four things a consumer of a released encoder
can do, from the least they need to know to the most:

| Name | What it does | What it needs beyond the test's one readout |
|---|---|---|
| offset | takes log2(pair / fitted pair) off the answer | the interval |
| fitted offset | takes that logarithm times one coefficient off | the interval, and video at several intervals with no labels |
| told | one readout fitted on the four pairs together with log2 of the pair as an input that is not penalised | the interval, and labels at every interval |
| own | a readout fitted at each pair | labels at every interval |

and one that is told nothing: **not told**, one readout fitted on the
four pairs together on the tokens alone. `w14` is given the same five.

- **offset.** A perfect displacement readout is off by exactly that
  logarithm, so this is the correction with nothing fitted. The slope
  falls by exactly 1 and the sensitivity is unchanged, so the share
  falls by 1 / sensitivity.
- **fitted offset.** The coefficient used on a fold is how far the
  answers of the other folds' readouts move per octave of the pair on
  their own held-out rows. No label enters it: a row has one label at
  every pair, so the slope of the answers is the slope of the errors.
- **told.** Ridge on the stacked rows (every label four times, once
  with the token of each pair), strength chosen on the validation fold
  as in the test, the coefficient of log2(pair / 6) and the intercept
  free (`pointtrack.ridge_with_free`).
- **Moving against still.** A number taken off that depends only on
  the pair moves the answers on moving and on still points alike, so
  the offset and the fitted offset cannot change the separation of
  check 4 or the ranking. What someone who knows the pair can do there
  is use the readout fitted at the pair shown, or the joint readouts;
  those are given.

**What cannot be a finding, found while building.** The fitted
offset's slope over all folds is 0 by arithmetic when the folds hold
the same number of rows (each fold's own slope is taken off once by
the others together), and the told readout's coefficient is fitted to
leave no slope on the rows it is fitted on. So "share near 0" for
either is reported and not counted. What is measured for them: what
one coefficient leaves in a fold it was not measured on
(`left_in_fold`), the error in octaves at each pair, and moving
against still.

**Code.** `run pointtrack-told <_rows.npz ...>`: no encoder, no fit,
from the answers every `pointtrack` run has saved since 2026-12-14
(`{layout}_prediction`) and every `pointtrack-still` run (`answers`);
gives as scored, offset, fitted offset and own for each layout in the
file, and from a still file the separation for the readout fitted at 6
frames and for the one fitted at the pair shown
(`pointtrack.told_at_the_readout`, `separation_by_readout`). `run
pointtrack-still --joint`: an encoder pass, then the two joint
readouts on the moving and the still rows
(`pointtrack.joint_answers`, `joint_report`); writes under its own
name and changes nothing else in the report.

**What is run.**
- No GPU: `pointtrack-told` on the saved rows of the lone-token runs
  on RoboTAP and DAVIS and of the still runs on RoboTAP, for Meta's
  ViT-B, `w12`, `w9`, `w14` at epoch 90 and its seeds, Meta's ViT-L
  and LeVJEPA's ViT-L. "As scored" must give back the scored slope,
  sensitivity and share of each file: the check that the right file
  was read.
- GPU, after the two chains now running end: `pointtrack-still
  --joint` on RoboTAP at every 12th frame for Meta's ViT-B and `w14`
  at epoch 90, as check 4 was run. Its duration is not measured.

**What is already known, and seen before these were written.** On
RoboTAP the sensitivity at 1, 2, 4, 6 frames is 0.38, 0.49, 0.68, 0.79
for Meta and 0.42, 0.54, 0.71, 0.80 for `w14` at epoch 90; the share
0.91, 0.98, 0.84, 0.81 and −0.19, −0.17, −0.10, +0.10. On DAVIS the
6-frame readout at 1 frame is off by 1.41 octaves for Meta and 0.76
for `w14`, and the readout fitted at 1 frame by 0.84 and 0.73. On
RoboTAP the separation shown 1 apart with the 6-frame readout is 0.56
for Meta and 1.60 for `w14`, and from 6 apart to 1 the separation of
the readout fitted at 1 frame changes by −0.76 for Meta and +0.15 for
`w14`; its level was never printed. So two lines below are arithmetic
and are checks, not predictions: with the 6-frame readout the offset
puts Meta's share at 0.81 − 1 / 0.79 = −0.46 and `w14`'s at
0.10 − 1 / 0.80 = −1.15.

**Predictions, written before `pointtrack-told` or `--joint` was run
on any encoder's rows.** RoboTAP, lone token, Meta's ViT-B against
`w14` at epoch 90; errors are means over videos, in octaves.
17. **One coefficient carries over between videos.** Meta, 6-frame
   readout: what the coefficient leaves in a fold is within ±0.08 in
   each of the five. (Near 8 in 10. The coefficient itself is the
   scored slope, 0.81 × 0.79 = 0.64 over all rows, and is not a
   prediction.)
18. **Nothing fitted is not enough.** Meta, 6-frame readout at 1
   frame: the error after the offset is at least 0.10 above the error
   after the fitted offset. (Near 7 in 10.)
19. **The fitted offset does about as well as labels at that pair.**
   Meta, 6-frame readout at 1 frame: the error after the fitted offset
   is within 0.15 of the error of the readout fitted at 1 frame.
   (Near 6 in 10.)
20. **And not as well as `w14` with nothing taken off.** At 1 frame
   with the 6-frame readout, Meta after the fitted offset is off by at
   least 0.05 more than `w14` as scored. (Near 6 in 10. The least
   sure of these: on DAVIS the two own readouts are 0.11 apart.)
21. **On still points knowing the pair helps less.** Meta, shown 1
   apart, the readout fitted at 1 frame: separation 0.7 to 1.4
   octaves, at least 0.2 under `w14`'s with the 6-frame readout
   (1.60), and moving ranked above still at least 0.03 under `w14`'s
   (0.88). (Near 6 in 10.)
22. **Not told, the tokens decide.** The joint readout not told the
   pair: share 0.5 or more for Meta and within ±0.3 for `w14`; at 1
   frame Meta's error is at least 0.2 above its told readout's and
   `w14`'s within 0.1 of its told readout's. (Near 8 in 10.)
23. **Told, the released encoder is read at every pair.** The joint
   readout told the pair: Meta's error at each pair within 0.10 of
   the readout fitted at that pair; its coefficient −0.9 to −0.4 in
   every fold and `w14`'s −0.25 to +0.25. (Near 6 in 10.)
24. **Told, still not level on still points.** Shown 1 apart, the
   told readout: Meta's separation at least 0.2 under `w14`'s. (Near
   5 in 10: a readout fitted on all four pairs is free to weigh what
   holds across them, and I do not know what that does to Meta.)

**The rule for what the paper says, fixed now.**
- The baseline goes into the point-track table as rows for Meta and
  for `w14` whatever it shows, and "the readout baseline was not
  compared" leaves the limitations.
- Meta after the fitted offset, or told, is within 0.05 of `w14` as
  scored on the error at every pair, **and** within 0.2 of `w14` on
  the separation shown 1 apart with the best of its readouts: the
  paper says that on this test a readout told the interval does on
  the released encoder what training did, and the claim for `w14` is
  cut to what is left: one readout fitted at one interval, used at
  the others with the interval told to nobody and no labels there.
  The abstract and the point-track paragraph are changed to say so.
- It ties on the error and not on the separation: both are given.
  "Told the interval, a readout on the released encoder matches `w14`
  on points that move; it does not tell moving from still at a short
  interval as `w14` does."
- It ties on neither: the baseline is given as weaker, with its
  numbers, and nothing else in the paper changes.
- 17 fails (a fold is left with more than ±0.08): the fitted offset
  is given per fold and is not called a correction a consumer could
  make from other videos.
- Not said in any case: that the released encoder "encodes time" once
  told; that `w14` is better because its share is lower than a
  baseline's whose share is 0 by construction.

**Checks on the code before any run.** `as scored` gives back
`analyse`'s slope, sensitivity, share, their intervals and every
error, and `own` its diagonal; the offset takes exactly 1 off the
slope and nothing off the sensitivity; a displacement code is put
right by the fitted offset and overshot by the offset, a speed code is
left alone by the first and put wrong by the second; the coefficient
of a fold comes from the other folds pooled row by row and from no
label, with a fold made different from the rest (its own slope left
at −0.6 while the slope over all folds is 0); rows no readout answered
are left out, other shapes refused, a lone fold given nothing;
`ridge_with_free` against a direct solve of the whole system at three
strengths; the joint readouts on a displacement and a speed code;
that they are fitted on the moving rows of the other folds and on
nothing of the fold answered (its labels, its tokens, the still rows'
tokens and labels changed in turn); that the told readout is told the
pair shown; moving against still equal to `still_report` on the same
answers; the sensitivity read at 6 frames; both commands whole on
stand-ins (no encoder loaded by `pointtrack-told`; `--joint` adds one
key and one array and changes no other number or file). 14 tests in
`tests/probes/test_pointtrack.py`. **53 planted faults: 51 made a
test fail at once; 2 did not (the sensitivity of a joint readout read
at the wrong pair; still rows that move a little counted as rows of
the test) and did after a test was added for each; all 53 fail a test
on the code as committed.** `tests/rate_views` and `tests/probes`:
583 passed, 1 skipped.

**Limits.** Every readout is linear. The interval told is the true
one, in frames, at RoboTAP's nominal 24 a second. One coefficient
serves every row; a correction that depends on the answer was not
tried. The fitted offset needs the same video at several intervals,
which a consumer can make by dropping frames, not by adding them. The
joint readouts are from one encoder pass on one set of videos and one
seed of the folds. Nothing here is a task.

### 2026-12-22: the false clock on RoboTAP for `w14` (the clock was falsified on one set of videos only), with predictions before the run

The paper says a lone token of `w14` follows a false clock, and says
it of the 30 DAVIS videos only; the limitations name this. The same
command on RoboTAP is built and was run there for stage D only. No
code changes.

**What is run.** `run pointtrack --false-clock --tapvid <RoboTAP>
--every 12 --tag robotap`, pairs that start at the label as in every
score of `w14`, on `w14` at epoch 90, on `w14` seed 1239 at epoch 30,
and on the timed control `w9`. `w12` and the released encoders take
no time. Each file is written under a name with `clockgrid` in it, in
a folder of its own, and replaces nothing.

**What is already known.** On DAVIS the clock share over all six
times told, readouts fitted at 1, 2, 4, 6 frames: `w14` at epoch 90
1.02, 1.21, 1.22, 1.14; seed 1239 1.03, 1.22, 1.25, 1.18; `w9` 0.22,
0.20, 0.18, 0.16. On RoboTAP the interval share of `w14` is nearer 0
than on DAVIS (−0.17 to +0.10 against −0.34 to −0.18 at epoch 90),
and the interval share is the frame share less the clock share, so a
clock share nearer 1 than on DAVIS is the likelier outcome. On
RoboTAP the frame rate is nominal (24 a second told) and at 1 frame a
tenth of the moving points do not move; as for every model there, the
pairs counted are 2, 4, 6 and the pair of 1 frame is given.

**Predictions, written before the run.** Clock share over all six
times told, lone token, RoboTAP, at each of 2, 4, 6 frames.
25. **`w14` follows its clock on RoboTAP.** Epoch 90: 0.75 to 1.25 at
   each pair, sensitivity 0.25 or more. (Near 7 in 10.)
26. **Less far over 1 than on DAVIS.** Epoch 90: under its DAVIS
   value at each of the three pairs (1.21, 1.22, 1.14). (Near 6 in
   10.)
27. **The timed control does not.** `w9`: 0.05 to 0.35 at each pair.
   (Near 8 in 10.)
28. **The other seed agrees.** Seed 1239 is within 0.10 of epoch 90
   at each pair. (Near 7 in 10; on DAVIS they are within 0.04.)

**The rule for what the paper says, fixed now.**
- The clock shares on RoboTAP go into the point-track table for
  `w14` and `w9` whatever they are, and "we told no false clock on
  these videos" and "the clock was falsified on the first only" leave
  the paper.
- 25 and 27 hold: "it follows a false clock on both sets", with both
  ranges.
- `w14` is at 0.5 to 0.75 at any counted pair, or above 1.25: the
  paper says the conversion by the clock is partial (or overshoots)
  on RoboTAP, with the numbers, and the abstract gives the RoboTAP
  range beside the DAVIS one.
- `w14` is under 0.5 at any counted pair: the paper says that on
  RoboTAP a lone token does not follow its clock as on DAVIS, that
  the low interval share there is then not shown to be the clock's
  doing, and the abstract's sentence on the clock is cut to DAVIS.
- 27 fails upward: said, with the gap to `w14` that is left.
- 28 fails: both runs are given and no single range is quoted.
- A sensitivity under 0.25 at a pair: that pair is not read.

**Limits.** One set of videos whose frame rate is not known; two runs
of `w14` and one control; linear readouts; pairs that start at the
label, so nothing here is compared with the stage D clock shares,
whose pairs end at it. Duration: not measured for these models (a
RoboTAP false clock took 82 to 83 minutes for the LeVJEPA ViT-L with
the other alignment of the pairs, which is not this job).

### 2026-12-22, later: the mixed-frame-rate task (objection 7, its second half: no task gains), with predictions before any run

What the readout baseline left for `w14` is that nothing has to be
told or fitted at a new frame rate. This asks whether that is worth
anything in two uses of a token at a rate other than the one
something was stored or fitted at, with the interval told to nobody.
The server holds no labelled video set but the point tracks (DAVIS,
RoboTAP, SA-V without labels), so both uses are on the test's own
point tracks: **a probe, not a benchmark of a downstream task**, and
the paper may not call it one.

**Design.** Rows: those of `pointtrack-still` on RoboTAP at every
12th frame, moving labels and still ones, the lone token of each pair
(1, 2, 4, 6 frames) and of the first frame shown twice; folds by
video as in the test.

*Retrieval across pairs* (`acrossrates.retrieval`). Nothing is
fitted. A moving row shown at one pair is answered by the mean label
of its 10 nearest tokens (cosine, scaled by the gallery) among the
moving rows of the other folds' videos shown at another pair. The
answers have the shape of the test's own, so they are scored by
`told_at_the_readout` unchanged: as retrieved; with log2 of the ratio
of the pairs taken off; with that times a coefficient measured on
other videos from no label; and with the gallery at the pair shown.
Two kinds of feature: the token, and the token less the token of its
first frame shown twice.

*Moving or still* (`acrossrates.moving_or_still`). A linear
classifier (ridge on 0 and 1, strength chosen on a validation fold)
is fitted on the moving and the still rows of the other folds. Five
ways of having one:

| Way | What it needs at the rate shown |
|---|---|
| fitted at 6 frames, used as it is | nothing |
| the same, threshold moved so that the same share of the rows fitted on is called moving | unlabelled video at both rates |
| the same on tokens passed through a linear map from the pair shown to 6 frames (and with the threshold moved) | unlabelled video at both rates |
| fitted on the four pairs, not told the pair; told it | labels at every rate (and the interval) |
| fitted at the pair shown; or fitted at 6 with the threshold chosen again | labels at that rate |

Measures, a mean over videos each: moving ranked above still inside a
video (no threshold); the same inside one point that both moves and
rests, where the look of the patch cannot help; balanced accuracy at
the threshold. The threshold of a classifier is the one that best
separates the two kinds on the rows it was fitted on. The classifier
fitted at 6 frames also scores the first frame shown twice: what it
reads from one frame.

**Why these baselines.** Each is something a consumer of the
released encoder could do, and the two that need no label (the
threshold moved, the tokens translated) are the ones `w14` has to
beat for anything to be said: they need only what `w14` needed,
video at both rates.

**Code.** `evals/input_format_study/acrossrates.py`; `run
pointtrack-still --save-tokens` writes the tokens (float32) beside
the rows and changes no number; `run pointtrack-tasks <tokens>` runs
both uses with no encoder and writes `..._tasks.json` and
`..._tasks_rows.npz`.

**Found while building, before any encoder's tokens were read.**
- A retrieved answer cannot leave the labels the gallery holds, so a
  perfect displacement code on hand-made rows reads a share of 0.74,
  not 1. The retrieval share understates a displacement code.
- The first threshold rule (halfway between the two kinds' mean
  scores) was replaced by the best-separating one, which is fairer to
  every classifier; and the threshold moved with no label was added
  after the hand-made rows showed that a translated token can keep
  the order of the scores and lose the threshold (balanced accuracy
  0.50 with the ranking unchanged).

**What is run.** An encoder pass with `--save-tokens` for Meta's
ViT-B, `w14` at epoch 90, `w14` seed 1239, and the controls `w12` and
`w9`; then `pointtrack-tasks` on the five files, no GPU. Durations:
not measured.

**Predictions, written before any run.** RoboTAP; Meta is the
released ViT-B and `w14` is epoch 90. Retrieval: the gallery 6 frames
apart and the motion part unless said. Classifier: shown 1 frame
apart unless said.
29. **The retrieval reads motion.** Gallery and row both 6 apart: the
   error is at least 0.15 octaves under that of answering with the
   mean label, and the sensitivity 0.25 or more, for both encoders.
   (Near 6 in 10: I do not know how much of the nearness of two
   tokens is their look.)
30. **Less so from the whole token.** For both encoders the error of
   the token at 6 against 6 is above that of the motion part. (Near 7
   in 10.)
31. **The retrieval tells the two codes apart.** Share: Meta 0.4 or
   more; `w14` −0.3 to 0.35 and at least 0.3 under Meta. (Near 6 in
   10.)
32. **Nothing told, `w14` is retrieved better across rates.** Shown 1
   apart: `w14`'s error is at least 0.10 octaves under Meta's. (Near
   6 in 10.)
33. **Told, they tie.** Meta after the fitted offset is within 0.10
   of `w14` as retrieved, or better. (Near 5 in 10; on the readout it
   tied.)
34. **The classifier fitted at 6 frames ranks better on `w14`.**
   Inside one point `w14` is at least 0.05 above Meta, and inside a
   video at least 0.03. (Near 6 in 10; the readout fitted on moving
   points alone ranked 0.88 against 0.75 inside a video.)
35. **And calls better at its own threshold.** Balanced accuracy:
   `w14` at least 0.05 above Meta. (Near 7 in 10.)
36. **No label-free way closes it.** The best balanced accuracy Meta
   reaches with no label (as fitted, threshold moved, translated,
   translated with the threshold moved) stays at least 0.03 under
   `w14`'s as fitted. (Near 5 in 10: this is the line the claim rests
   on and I do not know which side it falls.)
37. **With labels at the rate there is nothing between them.**
   Fitted at the pair shown, inside one point: the two encoders
   within 0.03 at each of the four pairs. (Near 7 in 10.)
38. **One frame gives the look and not the motion.** The first frame
   shown twice: inside one point 0.45 to 0.60 for both encoders,
   inside a video 0.60 or more. (Near 6 in 10; a moving point can be
   blurred in one frame, which would lift the first.)
39. **`w14` loses less from 6 apart to 1.** Fitted at 6, inside one
   point: `w14` falls by 0.10 or less and Meta by 0.12 or more. (Near
   6 in 10.)

**The rule for what the paper says, fixed now.**
- Both uses go into the supplement as a table whatever they show,
  and the limitation "no task is shown to benefit" says what was
  measured and that it is a probe on the test's own point tracks.
- A gain is said in the main text only if both hold. (i) Moving or
  still, shown 1 apart: `w14` fitted at 6 is at least 0.03 above the
  best of Meta's four label-free ways on balanced accuracy and on the
  ranking inside one point, with neither model's interval holding the
  other's value. (ii) Retrieval: 32 holds, and `w14` as retrieved is
  not more than 0.05 behind Meta after the fitted offset. The
  sentence then names what the released encoder needs to match it
  (labels at the rate, or the interval).
- (i) holds against Meta as fitted and a label-free way ties: the
  paper says which way, and that what is left is that nothing has to
  be fitted.
- Meta as fitted ties `w14`: the paper says no gain was found on
  this use.
- 29 fails for an encoder: its retrieval is given as not reading
  motion and its share is not read; the classifier alone decides.
- 38 fails upward inside one point: the measure is not free of what
  one frame shows; said, with the number beside every ranking.
- 37 fails: labels at the rate do not level the encoders; given, and
  the larger one named.
- Not said in any case: that this is a downstream benchmark; that a
  share from the retrieval equals a share from the readout.
- **No new training arm (the missing controls and seeds) is launched
  before this is read.** If (i) does not hold even against Meta as
  fitted, the arms are not run for this submission and the paper is
  written as a test and a partial method.

**Checks on the code before any run.** Nearest labels against a
direct ranking, in parts, and whatever the length of a token; a speed
and a displacement code retrieved (share near 0; off by the ratio and
put mostly right by the fitted offset); which place of the answers is
the gallery and which the pair shown; a row answered from the moving
rows of other folds only, and not from other rows of its own fold or
from still rows; tokens scaled by the gallery; the motion part; the
report equal to the test's own scoring of the answers; the error of
the mean by hand. The best threshold against every threshold on 30
random cases with ties. On a displacement code with slow points the
classifier fitted at 6 fails shown 1 apart and each of the other ways
mends it; a speed code needs none of them; every row scored by
classifiers fitted on other folds; each classifier against a direct
fit, with its thresholds; the translation from the pair shown to 6
frames on tokens that are a known linear change of each other, and no
label in it; the told classifier told the pair shown; inside one
point a classifier that reads only the look is at 0.5; the three
measures of one video by hand; what is refused. The command whole on
stand-ins: tokens saved only when asked, no other file or number
changed, the task read from them with no encoder loaded. 16 tests in
`tests/probes/test_acrossrates.py`. 57 planted faults (in
`acrossrates.py` and in the two commands): 52 caught at once, 5 after a
test was added for each; all 57 caught on the code as committed.
`tests/rate_views` and `tests/probes`: 599 passed, 1 skipped. On
made-up tokens of the real width on the laptop both uses of 6,000
rows take 13 seconds; the server job is not measured.

**Limits.** One set of videos whose frame rate is nominal; linear
classifiers and a nearest-neighbour rule with one number of
neighbours; the labels are those of the test, so a model that does
well on the test is likely to do well here and this is not
independent evidence; the points that both move and rest are 2,098
of some 96,000 rows; the translation is linear.

**Correction to the wording, 2026-12-22, with the run going and none of
its results seen.** The entry says the interval is told to nobody. That
is true of a classifier or a gallery used as it is. It is not true of the
two ways that need no label: a threshold moved to the rate shown, and
tokens translated from the rate shown to 6 frames, are fitted once per
rate, so whoever uses them has to know **which rate a clip is at** and to
have seen unlabelled video at that rate. They need not know it in
seconds. So of Meta's four label-free ways only one, as fitted, is open
to someone who has a clip and not its rate.
- The predictions and the rule stand as written. The bar (the best of
  the four) is higher than the claim needs, and it is kept.
- What a tie means is said more exactly: if a label-free way ties, the
  paper says that way needs the rate of each clip to be known and video
  at that rate, and that `w14` was given the interval of each clip by its
  own clock input. **`w14` is told the interval too: the encoder is.**
  What is compared is where the interval has to be known, at the encoder
  or by whoever uses its features, and not whether it is known.


### 2026-12-22, later still: does unsteady motion explain the uneven response to the clock? (tracks alone, no encoder), with predictions before the run

An outside review of the theory says that the target of a fixed 0.25 s
is not a speed at an instant, that the move over a short pair scaled by
its time is not the move over 0.25 s when motion is not steady, and that
this explains (a) how far a lone token falls short and (b) why the
response of `w14` to its clock depends on how far the point moves
between the two frames shown (§11a, 2026-12-15, check 1: 0.64 at 1 px,
0.96 to 1.03 at 2 px, 1.23 to 1.39 from 4 to 11 px, 0.84 at 34 px),
which the paper says we cannot explain.

**(a) is already measured** (§11a, 2026-12-14, `run reference`): on
DAVIS the annotated move over 1 frame times 6 is off by 0.61 octaves
under the 6-frame readout, where `w14` is off by 0.76 and the released
model by 1.41. The review did not have it because the paper gives the
shares of that reference and not its errors. The share of a perfect
rescaling is −0.03 to −0.02, so unsteady motion does not make the share
of `w14` (−0.26 at 1 frame).

**(b) is tested here.** An encoder that does not exist reads the move
between its two frames off the annotations, with no error of its own,
and converts it to 0.25 s by the time it is told
(`pointtrack.convert`), in three ways:

| Way | The conversion |
|---|---|
| steady | the move times 6 / (frames told) |
| moving points | the mean label of the rows of other folds' videos that show such a move over that many frames; moving labels only, what the readouts are fitted on |
| all points | the same from every label, still ones too, as a training video shows an encoder both |

The two learned ways are the best answer there is, given the move and
the time, for the motion on these videos. If an encoder trained on real
motion responds unevenly because real motion is unsteady, these respond
unevenly in the same way. They go through the analysis `w14` went
through: the same 18,184 labels, folds, readouts, false clocks and
thirds.

**What is read.** For each pair, the response of the fastest third less
that of the slowest, inside folds, over all six times told. For `w14` at
epoch 90 at the pairs of 1, 2, 4, 6 frames: +0.73, +0.41, −0.12, −0.48.
Inside a pair the readout and its sensitivity are one, so the number
does not depend on how much a readout shrinks its answers; between pairs
the level of the response does, and it is not compared.
- Some answers are taken at a move no row shows at the time told (a fast
  point of the pair of 6 frames told 1 frame). There the correction is
  held at that of the nearest move that is shown (50 rows of 5 videos
  within a quarter octave), and the share of such answers is given for
  every third. **A third with more than half is not read.** Training
  never showed `w14` such inputs either.

**Predictions, written before the run.** DAVIS, every frame.
40. **A check, arithmetic from the record.** Steady: a response of
   1.17, 1.10, 1.01 and 0.98 at the four pairs (the shares of the
   displacement reference), within 0.05, and the same in every third
   within 0.05.
41. **Learned from moving points, the sign is wrong at the short
   pairs.** Fastest less slowest is below 0 at all four pairs. (Near 7
   in 10: a long move over 1 frame does not go on for 6, a short one is
   often the start of a longer one.)
42. **Learned from all points, a little of the rise appears.** At the
   pair of 1 frame it is between 0 and +0.36, that is above 0 and under
   half of `w14`'s. (Near 5 in 10.)
43. **The fall at long moves is there.** At the pair of 6 frames, −0.50
   to −0.10 in both learned ways. (Near 6 in 10.)
44. **So unsteady motion does not explain the curve.** Neither learned
   way reaches half of `w14`'s number at both the pairs of 1 and 2
   frames (+0.37 and +0.20). (Near 6 or 7 in 10.)
45. **Learning the conversion helps little.** The error of the 6-frame
   readout at 1 frame, learned from moving points: 0.50 to 0.60, where
   steady gives 0.61. (Near 6 in 10.)
46. **The curve of `w14` is found again on videos it was not drawn
   from.** The twelve cells on DAVIS were put in order after they were
   seen. On RoboTAP, from the rows of the false-clock run that is
   queued (`run pointtrack-rows`), `w14` at epoch 90: fastest less
   slowest above 0 at the pairs of 1 and 2 frames and below 0 at 6.
   (Near 6 in 10.) The same reference is run on RoboTAP and read by
   the same rule; no numbers are predicted for it.

**The rule, fixed now.**
- **Explained**: one learned way has the sign of `w14` at all four pairs
  and at least half its size at the pairs of 1, 2 and 6. The paper says
  the uneven response is what real motion asks for, and drops "we do not
  know its cause".
- **Half explained**: that holds at 6 frames and not at 1 and 2 (or the
  other way round). The paper says which end is what motion asks for and
  that the other is not explained.
- **Not explained**: neither. The paper says unsteady motion was tested
  and is not the cause, with the numbers.
- 46 fails: the paper says the curve was found on DAVIS and not on the
  second set.
- If the pair of 1 or of 6 frames has an end third that is not read, no
  conclusion is drawn on that end.
- **Whatever comes**: the error of the perfect steady conversion goes
  beside the error of `w14` in the paper, on both sets, and is called
  what it is: what the annotated move allows. It is not a floor for an
  encoder, which sees the pixels and not an annotation good to a
  fraction of one.

**Code.** `run reference --clock` (no GPU, no encoder); without the
option the command and its file are as they were. Eight tests on
stand-ins: on steady motion every way gives a response of 1; motion made
by a law whose response is known at every move gives that response and a
steady conversion does not show it; a row is converted by other folds
only; still points change only the way that reads them; the curve, the
table and the share without support by hand; the command whole.
37 planted faults, 35 caught at once and 2 after a test was
added for each. Duration: not measured.

**Limits.** Thirty videos; annotations, whose error over one frame is
part of what is learned; the videos `w14` was trained on are others
(SA-V), so "what motion asks for" is that of the test videos; the
encoder reads a move and not a feature, so this can say that motion
suffices to make such a curve or does not, and not what `w14` does
inside.

### 2026-12-22, last: a state split into look and motion, and a step in seconds, on rendered motion (design only), with predictions before any code

Design, formulas and traps: `STATE_AND_STEP_DESIGN.md`. Built since, the
same day: the flicker, the new start, gate W and the vector readings
(step 1), and the arms with the readings of m and a (step 2). Not built:
the step test. When this was written nothing was run but gate W (§11a; the
arms are scored there too since 2026-12-23) and
three short tries named under the gates. The third showed the vector
share as first written to be wrong; it, 49 and 50 were changed then,
before any arm exists.
It serves the end goal (a JEPA that can move its state forward by any
length of time) and not the present paper, which is not changed by it.
Revised the same day after a review, before any code and before any of it
was pushed: the still view, the step, the spread and gate W changed, arms
S4 and S5 and predictions 62 to 64 are new, 49, 52, 53, 54 and 61 were
reworded or their odds moved, and the rule asks for more (design, section 11).

**Why.** An outside review asked for look and motion to be split in the
loss, and for the case where the features feed a model that steps through
time. I first set the split aside as a new method. That was wrong: gate
B2 and stage D (§11a) already pointed to it. On LeVJEPA still points
change with the gap as much as moving ones, and the rate term fell to
near 0 in D9 while the share stopped at 0.28 to 0.38.

**What is compared.** In a rendered world to which a flicker without
velocity is added, two seeds: A1 and A8 (the loss on the whole token), S1
(split), S2 (S1 with the horizon told apart from the motion), S3 (S1
without the still view), S4 (S1 with a two-step term), S5 (S1 with a plain
repeated frame as the still view), and A8r and S1r from random weights. Then the
step test on the frozen encoders.

**New readings.**
- *Vector share*, on m: a linear readout of the velocity vector fitted
  at one gap; the slope of log2(gain) against log2(gap), **over the
  degree** (next). The present test reads log2 of length and gives
  sensitivity 0.000 on a perfect linear velocity code (simulated), so it
  cannot be used on m alone. Readable: a gain and a degree of 0.25 or
  more at the gap fitted at. No floor for the gain at the other gaps; if
  its interval there holds 0 the share is not given. A share not given
  counts as missed.
  **As first written it was the slope alone, which is wrong.** The new
  start, a displacement code by the present test (share 0.94 to 1.87),
  gave slopes of -0.10 to -0.13. Its tokens hold the way and the
  logarithm of the displacement apart, the way does not change with the
  gap, and a linear readout of the move can use nothing else. Simulated:
  such a code gives slope 0.00 and degree 0.00, so now no share; the
  square root of a displacement gives slope 0.50, degree 0.50, share 1.
- *Degree*: the slope of log2(mean answer along the true way) on
  log2(mean speed) over six equal groups by speed, at the gap fitted at.
  1 for a velocity, 0.50 for its square root (simulated).
- *Both directions*: of the 2 × 2 map from the true velocity to the one
  read from m, the weaker direction over the stronger. A state that holds
  one direction only gives 0.00 here and passes the vector share, the
  gain (0.50) and the degree (0.95) (simulated).
- *Look swap*: the part of m's spread at moving patches that changes when
  the scene is drawn again with the same motion and another look. Texture
  in m gives 0.74 here and a colour R² of 0.00 (simulated).
- *Speed of the predicted world* c, and its slope in log2 against
  log2(gap).
- *Skill*: 0 for a predictor with no tokens, 1 for one given the true
  velocity.

**Gates, not predictions.** W: on the new start, still patches change
by 0.8 to 1.4 of what moving ones do, at each of the six pairs of gaps
(LeVJEPA: 1.03 to 1.27). T:
on the start, trained and used at 6 frames, c is 0.8 to 1.25 and skill
0.3 or more. Settings are fixed on seed 100, which is not reported.

**How the setting for W is chosen** (`python -m app.rate_views.gate`).
Nine starts on seed 100, flicker strength 0.5: weight on holding the other
frame's flicker 2, 4, 8, each with a memory of 0.25, 0.125 and 0.0625 s;
and one start in the world without a flicker, for comparison. A setting
passes if all six ratios are inside 0.8 to 1.4 **and** the start meets the
line of prediction 47. Each start has 2,000 updates and not the 800 of the
old one, being asked for more. Taken is the first that passes, by the smallest
weight and then the longest memory. If none passes, W has failed. Seeds 0
and 1 are then made with that setting and each has to pass W; if one does
not, W has failed, and no other setting is tried.
- **Seen before this rule was final:** three tries on seed 100 at 300
  updates, strength 0.5, memory 0.125 s. Weight 1 gave ratios of 0.49 to
  0.78, which does not pass; weight 4 gave 0.87 to 1.00 and, by the
  command itself, 0.84 to 0.99, which does. So that some setting passes
  the ratios is expected and is no finding. The last was also read for
  prediction 47 and **misses it**: share 0.94 to 1.87, sensitivity 0.47 to
  0.77. The number of updates was set to 2,000 after that. Whether it is
  enough is not known.
- W is made and not found: the start is told to hold the flicker, and
  with enough weight any token would pass. It says that this world holds
  the problem and nothing about released models.

**Predictions.** Each holds only if it holds on both seeds. The odds are
my own and rest on no earlier run of this kind.

47. **The new start is still a displacement code.** Tokens, present test:
    share 0.7 to 1.3 and sensitivity 0.5 or more at all four gaps. (Near
    8 in 10.)
48. **The failure of stage D appears here.** A1 loses 0.15 or more of the
    start's mean sensitivity, or A8's share is 0.2 or more at two gaps or
    more. (Near 5 in 10, the one the rest hangs on.)
49. **S1's motion part is free of the gap.** Vector share of m within ±0.2 at
    all four gaps, readable, and both directions 0.5 or more. And where
    the present test can be read on m (sensitivity 0.25 or more), its
    share is within ±0.2 too, so that no displacement is left in m
    beside the velocity. (Near 4 in 10; it was 5 before the second half
    was added.)
50. **The split does better than the lump.** S1's mean share on its
    tokens, **present test**, is under A8's by 0.1 or more in size, with
    S1's mean sensitivity not more than 0.05 lower. (Near 5 in 10. The
    first text had the vector share, which cannot be read on tokens that
    hold the way and the logarithm apart, as this start's do.)
51. **S1 keeps motion.** Mean sensitivity of its tokens, present test,
    within 0.10 of the start's. (Near 6 in 10.)
52. **The parts hold what they are named for.** Colour of the patch from
    m: R² 0.2 or less; from a: 0.6 or more. Look swap: 0.3 or less of m
    changes. Log speed from a: sensitivity under 0.25. And the velocity
    vector from a: gain under 0.25 at every gap, read where it is fitted.
    (Near 3 in 10; it was 4 before the last was added, 2026-12-22, before
    any arm had run. The look swap is the least sure.)
53. **Still points are at zero, flicker and all.** In scenes where
    something moves, the median size of m at still patches is under 0.3
    of that at moving ones, at every gap. (Near 5 in 10.)
54. **The product leans m towards a velocity.** S2's vector share of m is
    within 0.15 of S1's, its degree is further from 1 than S1's by 0.1 or
    more, and its error of two steps of h/2 against one of h, over the
    size of the step, is 1.5 times S1's or more. (Near 3 in 10 for all
    three.)
55. **The still view does the splitting.** In S3 the colour is read from
    m with R² higher than in S1 by 0.2 or more, and still patches fail
    53. (Near 6 in 10.)
56. **From random weights, S1r is readable** at all four gaps with a
    vector share within ±0.3. (Near 5 in 10.)
57. **The start's predicted world runs at the wrong speed.** Trained at 6
    frames: slope of c 0.7 to 1.3. (Near 8 in 10.)
58. **S1's does not.** Slope within ±0.2, and skill at 1 frame within
    0.15 of its skill at 6. (Near 6 in 10.)
59. **Told the gap, the start ties with S1 on one step.** Slope within
    ±0.2 and skill within 0.1 of S1's at every gap. (Near 7 in 10. This
    is against our interest and is what the readout test found.)
60. **Not told, all gaps is not enough.** The start's skill at 1 frame is
    0.15 or more under S1's. (Near 6 in 10.)
61. **S1 can be stepped.** Four steps of h/4 keep 0.7 or more of the
    skill of one step of h. (Near 3 in 10: it is trained on one step.)
62. **A plain repeated frame is not enough.** In S5 the size of m at
    still patches over that at moving ones is 1.5 times S1's or more.
    (Near 7 in 10.)
63. **Two steps in the loss help.** S4 meets the line of 61, and its kept
    share of skill is above S1's by 0.1 or more. (Near 5 in 10.)
64. **m is linear in speed.** S1's degree is 0.8 to 1.2 at all four gaps.
    (Near 5 in 10: a square root is already read as a move with R² 0.90
    through the product, so the loss leans on this only lightly.)

**The rule, fixed now.**
- **Gate W or T fails:** no arm is run or read for what that gate
  guards. It is reported and the design goes back to review.
- **48 fails:** the lump does not fail here, so nothing here shows that a
  split is needed, whatever S1 does. S1 may still go to LeVJEPA, where
  the failure is real, only after a new decision.
- **49, 51, 52, 53 and 64 hold:** "in a rendered world the state splits
  into look and a velocity, with no teacher and no label". With 48 and 50
  as well: "and a loss on the whole token does not do it". S1 is then run
  in the world whose flicker has a rate, and after that built for
  LeVJEPA, each with its predictions first.
- **49 holds and 64 fails:** m is free of the gap and not linear in
  speed. It is not called a velocity.
- **49 holds and 52 or 53 fails:** m holds more than motion. It is not
  called a split.
- **62 fails:** the plain repeated frame does as well, and is used, as
  the simpler one.
- **59 holds:** it is said, in one sentence with 58, that a user who
  knows the gap at every step gets the same from the released kind of
  encoder. What S1 then adds is that no one has to carry the gap along.
- **61 and the first half of 63 fail:** nothing is said about running on
  a stream. If only S4 can be stepped, S4 is the design from then on.
- Nothing from here enters the present paper without a new decision.

**Settled when the arms were built, before any of them has run.** The
predictions and the rule stand as written, but for 52, which asks for more.
Reasons and measurements: design, section 3 and the third round of
section 11.
- **One term more in S1, S2 and S4:** m of the partly still view agrees
  with m of the drawn view outside the block, over V. Without it an encoder
  that only knows an edited frame can give m = 0 all over it and pay
  nothing. S3 and S5 do not have it, S3 for want of a still view and S5 for
  want of an outside. **So S5 differs from S1 in this term as well as in
  the view**, and 62 compares the two ways of showing rest as a whole.
- **The still part is the block in half of the scenes and all but the block
  in the others.** Otherwise a rule of place meets the term above.
- **G is linear in a**, so that a velocity hidden in a is of no use to it.
- **S4 has the step and the two-step term at a half each**, so that it steps
  as much as S1.
- **52 asks that no velocity is read from a** as a vector. The logarithm,
  which it asked for alone, gives 0 on a velocity held as such.
- "Mean" in 54 is over h = 1/8, 1/4, 1/2 and 1 s, from the state at 4 frames;
  the error is the root mean square distance, a and m each over its own
  spread and with an equal say, over that of the step of h.
- A span with a gap that gives no number is not given and its line is
  missed. Where the present test can be read on m at no gap, the second
  half of 49 has nothing to ask and is met.
- Tried on seed 100 only: 20 updates of S4 and 4 of S1 from random weights,
  and 4 of S1 and of S4 from a start of 5 updates, to see that they run.
  Nothing can be read from them.

**Limits.** Steady rigid motion, one small network, two seeds. The flicker
is not a model of what moves LeVJEPA's still tokens: fitted on three pairs
of gaps it misses the other three (0.197 for 0.109 at 4 against 6).

### 2026-12-22, evening: is the clock followed less on small moves when the move is exact? (rendered pairs), with predictions before the run

On real video `w14` answers a false clock too weakly where a point moves
by 1 to 2 px (0.64 at 1 px on DAVIS, 0.38 on RoboTAP) and unsteady motion
does not ask for that (§11a). An outside review proposed the same question
on rendered motion, where the move is exact and steady and every size is
shown on the same pictures. Two things were changed.

**No clock is false here.** A rendered pair has no time of its own: D px
told t frames is a speed of D / t. So a code of speed answers (D, t) as it
answers (D k / t, k), whatever the shape of its answer. The review's test
divides by how much the readout follows the move over all sizes, as the
real test does; a readout that hardly tells a slow move from a slower one
then looks like a weak clock. So the response is given over two divisors:

| Number | The clock's effect at one size, over |
|---|---|
| response | the readout's sensitivity over all sizes (what the real test gives) |
| same change | what the readout answers when the MOVE changes by as much and the time told is held; 1 for any code of speed |

**What is run.** `run clockcurve` (`clockcurve.py`): still images from the
DAVIS training videos moved by 1/16 to 64 px in half octaves and 8
directions, fed alone, told 1 to 6 frames; 240 scenes, a third of them (other
videos) for scoring; one ridge readout per time k = 1, 2, 4, 6, fitted on 0.5
to 32 px. Families as before (the picture moves; an object moves). On `w14`
at epoch 90, seed 1239 at epoch 30, and `w9`. Read at 0.5, 1, 2, 4, 8, 16 px;
the main reading is the moving picture under the readout of k = 1, where the
real test found 0.64 and 0.38 at 1 px. "Rise": the mean response at 4 and 8
px less that at 1 px; on real video +0.73 and +0.58 between the end thirds.

**Already on record** (two-frame rendered test, §11a, 2026-12-13 and 14).
Averaged over 6 to 192 px/s the interval slope is −0.10 to +0.05 for `w14`
at epoch 90 on moving pictures and 0.58 to 0.74 for `w9`. Since the clock
here is another speed, the mean response is about 1 for the first and 0.2 to
0.4 for the second. **Only how it splits by size is new.** The saved files
hold no answers by size.

**Predictions.**
65. A check from the record: the mean response over the six sizes is 0.75 to
   1.30 for both runs of `w14` and 0.10 to 0.50 for `w9`, every readout,
   moving pictures.
66. Sensitivity at least 0.6 at every readout of every model. (8 in 10.)
67. The rise is there: at least 0.3 for `w14` at epoch 90. (5 in 10.)
68. The same change at 1 px is 0.8 to 1.25 for `w14` at epoch 90: a small
   move is followed as little as the time told. (6 in 10.)
69. Seed 1239 gives the same reading as epoch 90. (6 in 10.)
70. On a still pair the clock moves the answer by under 0.15 octaves per
   octave at every readout, both runs of `w14`. (6 in 10.)
71. The rise on moving objects has the sign of that on moving pictures,
   epoch 90. (7 in 10.)

**The rule, fixed now** (`clockcurve.reading`; moving pictures, k = 1). An
interval that holds a line decides nothing.
- **Rise under 0.3 in both runs of `w14`:** exact, steady motion does not
  show the weak response. The paper says it comes with something real video
  has and rendered motion has not, and that we do not know what.
- **Rise over 0.3 and the same change in 0.8 to 1.25, both runs:** small
  moves are answered weakly however they come about. The paper says the
  weak response is the readout of slow motion and not the clock.
- **Rise over 0.3 and the same change under 0.8, both runs:** the clock
  itself is followed less on small moves, and the paper says so as a
  limitation of the method.
- **Over 1.25, the two runs differ, or not decided:** given as found, and
  "we do not know its cause" stays.
- A sensitivity under 0.25: that readout is not read.
- Whatever comes, the main claims are not touched and no training follows.

**Limits.** Pictures that move as a whole without blur, noise or codec; the
level is not compared with real video (the sizes fitted on differ), only the
shape; one linear readout per time; two runs of `w14` that share their first
weights. A pair of 16 px told k = 6 has no same change, since 96 px was not
rendered.

**Code.** 29 tests: codes whose answer is known (speed, displacement, a
code flat at slow speeds, a clock ignored on small moves), every number of
one readout by hand, real renders, the command whole; 58 planted faults, 53 caught at once and 5 after two tests
were added, all 58 caught. Tried whole on an untrained tiny encoder of the
real class; not on any trained one. Duration on the server: not measured.

### 2026-12-22, night: the rule of the rendered check changed, before any output of it was read

An outside review of `clockcurve.py` raised two points. Both were tried on
the code with made-up encoders whose cause is known; no number of a trained
encoder had been seen. **This replaces the rule above where the two differ.**

**1. An interval that was too narrow.** Where the readout follows a move by
under 0.1, "same change" has no value, and bootstrap draws that fell there
were dropped. Those are the draws with the largest values: on made-up draws
the upper end is 1.43 without them and 2.47 with them. Now "same change" is
given only where the whole interval of `followed` is at 0.1 or over, and
there no draw over 0 is dropped (dropping those under 0.1 gave 1.64 for 1.82
on draws that just pass). (The
review also feared an empty interval read as a verdict; `_interval` never
returns one with a value, and `reading` now refuses it all the same.)

**2. One readout cannot tell the clock from the move.** At 1 px, k = 1
compares with moves of 1/6 to 1 px, below the 0.5 px fitted on. If those
cannot be seen, the move is followed less, the ratio goes up, and a clock
that fails passes for "the move". The review proposed k = 4 and 6, whose
moves (0.67 to 4 and 1 to 6 px) were all fitted on. They fail the other way:
the comparison reaches moves where the clock is followed again.

| Made-up encoder, same change at 1 px | k = 1 | 2 | 4 | 6 | true cause |
|---|---|---|---|---|---|
| hardly tells slow speeds apart | 1.01 | 1.00 | 1.05 | 1.01 | the move |
| the same, moves under 0.3 px unseen | 1.40 | 1.13 | 1.09 | 1.04 | the move |
| small moves look partly still | 0.90 | 0.55 | 0.49 | 0.48 | the clock |
| the same, a still pair answered less far off | 1.33 | 0.79 | 0.64 | 0.58 | the clock |
| clock followed by 0.4 up to 2 px | 0.41 | 0.40 | 0.71 | 0.94 | the clock |
| clock followed by 0.4 up to 1 px | 0.41 | 0.51 | 0.97 | 1.38 | the clock |

Both effects raise the ratio and none known lowers it. So
(`clockcurve.verdict`; moving pictures decide, moving objects are given
beside them):
- the **rise** is read under k = 1 and there alone, since the real test
  found the weakness there; under 0.3 is "not here". (A second review found
  the first version of this rule asking it of the other readouts too.) The
  rest asks only for the same change at 1 px, whatever their own rise;
- **"the clock"** if it is under 0.8 under any of the four readouts,
  interval clear of the line;
- **"the move"** only if it is in 0.8 to 1.25 under k = 4 and under k = 6
  and under 0.8 nowhere; k = 1 or 2 over 1.25 does not stand against it;
- a readout with a sensitivity under 0.25 speaks for neither;
- anything else is given as found, readout by readout.

What the paper writes for each outcome, and that both runs of `w14` must
agree, stay as above. Predictions 65 to 71 stay as written (68 is k = 1; 69
is now the verdict). One is added:
72. The same change at 1 px is 0.8 to 1.25 under k = 4 and under k = 6,
   `w14` at epoch 90. (5 in 10.)

The encoder's part of the run is unchanged: a run started on the first
version keeps its answers per scene, and the verdict can be read from them
without a GPU. The report also prints `followed`.

**Tried.** That each row above gets its true cause is a test (0.2 octaves of
noise per token; the numbers are one draw).
With 1 octave of noise and 20 test scenes, 20 draws each: the clock is named
20 times in 20, "not here" 20 in 20, and the move 2 in 20 with the other 18
undecided or given as found. No wrong cause was named; the rule is slow to
say "the move". The run has 80 test scenes. 37 tests, 80 planted faults, all
caught.

### 2026-12-23: the split repaired, and a test of where the step learns the motion, with predictions before any run

The 18 arms of the split gave no split (§11a, 2026-12-23). Their reports
were then read further (server, the same runs): **m uses 1.00 to 1.02 of its
8 directions in every arm**. It is one number, mostly "it moves" and how
fast. An outside review had said that one spread for all of m allows this,
and it does. Design, sections 13 and 14.

**1. The leak test** (`python -m app.rate_views.whichway`), on the saved
models, nothing trained. A scene has three twins that are the same picture at
the anchor frame, flicker and all, and move otherwise: every velocity
*reversed*, every velocity *turned* by 90 degrees, every *speed* s made
8 x 96 / s. The step gets the look of one and the motion part of the other,
and what it says will be seen is held against what is seen in both. *From the
look* is 1 if the motion is taken from a and 0 if from m. *Could* is what the
model's own look of the later moment gives, the most a step can reach;
*reaches* is the share of that which the step gives when both parts agree.
*From the look* is given only where the step follows the true difference with
an interval above 0 and reaches 0.05 of what it could. Over the horizons 1/16,
1/8 and 1/4 s together, 600 scenes, from 4 frames between the two shown. On
states made by hand it reads 1.00, 0.00 and 0.50 for a way held in a, in m and
half in each; 0, 0 and 1 for the three twins when m holds the way and a the
speed; and gives nothing for a step that knows no motion.

**2. The repair, S8** (`split.py`; from the starts of gate W, seeds 0 and 1).
S3 with these changes:
- *back:* a view of the same anchor frame with the frame a gap after it in the
  place of the one before, told as the drawn view is. All motion is then the
  other way at the same picture: m has to change sign and a has to stay.
- *clock:* the drawn view's two frames told a gap c times theirs. They are the
  frames of a scene c times slower at that gap: m has to become m / c and a has
  to stay.
- *each:* m has two numbers, weighed by the mean square C of the part of m
  that does change sign, and that part is held to a spread of 1 in each number
  and to no correlation between the two, by (trace C - 2 - log det C) / 2.
- *alone:* the look of the state is that of the anchor frame shown by itself,
  so it holds no motion whatever the weights, and the step aims at the look of
  the later frame by itself.
- There is no still view: rest follows from the change of sign.

S7 is S8 without *alone*. It is built and not run: on the bench its look keeps
the speed (R² 0.89 on its logarithm).

**Seen before this was written.** Tokens made by hand that hold the look, the
way and the logarithm of the speed, a small network for the encoder, no
pictures, the loss of the arms but for the difference term (design, section
14). S1's loss fails there as on the server. S8's: 2.00, 1.99 and 1.99
directions on three seeds at 2,500 updates, velocity read from m with R² 0.98,
degree 1.07 to 1.08, m at still patches 0.02 to 0.03 of moving ones. An earlier
S8 without *clock*, and with a plain covariance for C, held 2.00 directions on
one seed and stayed at one direction and a "moving" flag on another; and where
it did not, m held the way and hardly how fast (degree 0.06 to 0.45). These
runs held the spread by (sqrt C - 1)^2, which has a bound. With it and a floor
under C of 0.01 in place of 0.0001 m fell to one number on both seeds; with the
log det it does not (1.99 and 2.00, 156 updates), so that is what is run. S8 as it
is run, on the bench with a LayerNorm at the end of the encoder: 2.00
directions and a degree of 1.05 and 1.07 on two seeds at 1,500 updates, and the
later look guessed badly there (1.28 and 1.13, where 1.40 is what one gets by
saying that nothing changes). **The
later look is guessed no better than with S1's loss** (0.90 to 0.95 against
0.84 at 1,500). The first text of this entry was reviewed twice, before any
run, and the arms, the test and the rule were changed after it; a third review
gave the log det.

**Predictions.** On both seeds, or not met. The odds are my own.

73. **The leak, on the trained models.** S1 from the start, twin *reversed*,
    horizons together: the interval of *from the look* lies above 0.75. (Near
    5 in 10; that the step reaches too little for it to be given is a real
    chance.)
74. **m has two directions.** Rank of m (participation ratio, moving patches,
    4 frames) 1.6 or more of 2. (Near 7 in 10. A check that training did what
    the loss asks, and no more.)
75. **m is free of the gap and says which way.** The line of 49: vector share
    within ±0.2 at all four gaps, readable, both directions 0.5 or more, and
    where the present test can be read on m its share within ±0.2 too. (Near
    5 in 10.)
76. **m holds no look.** Colour R² 0.2 or less, look swap 0.3 or less at every
    gap. (Near 7 in 10.)
77. **The step uses it.** For the twin *reversed*, *from the look* is given and
    *reaches* is half or more of S1's. (Near 5 in 10: the step is the weak part on
    the bench. That the motion then comes from m is so by construction and is
    no finding.)
78. **Still points are at zero without a still view.** The line of 53, under
    0.3 at every gap. (Near 7 in 10; S3 failed it.)
79. **Motion is kept.** Mean sensitivity of the tokens, present test, within
    0.10 of the start's (the line of 51); **or** m meets 75 and 80. The present
    test cannot see a velocity held as such, so a token that gave up the
    logarithm of the speed for the velocity itself would fail the first half
    for doing what is asked. (Near 7 in 10.)
80. **m is linear in speed.** Degree 0.8 to 1.2 at all four gaps, the line of
    64. (Near 5 in 10.)

**A stop, so that no time is wasted.** The log gives `odd_least`, the deviation
of the part of m that changes sign in its weakest direction, asked to be 1. On
the laptop, with pictures and flicker, it began at 0.06 from random weights, 0.02
from a start of 5 updates and 0.14 from one of 300, and was 0.77 or more after 60
updates in all of them. If it is under 0.5 on either seed, as the log gives it for the
updates 401 to 500, both runs are stopped, nothing of them is read, and the
design goes back to review.

**The rule, fixed now.**
- **73:** interval above 0.75, "the step of the trained S1 takes the way from
  the look"; below 0.25, "from the motion part"; else "both are used". Not
  given: the cause named in the design, section 12, is not shown. In every
  case the repair is judged by its own lines.
- **74 to 76, 78 and 79 hold:** "in a rendered world the state splits into a
  look and a motion that says which way, with no teacher and no label". With
  80 as well "and how fast", and it is called a velocity. It is said each time
  that the look holds no motion by construction.
- **74 or 75 fails on either seed:** no split is claimed, the step test is
  not built on it, and the design goes back to review.
- **76 or 78 fails:** m holds more than motion. It is not called a split.
- **77 fails and the rest hold:** the state is split and the step does not use
  it. That is said, and the step is mended before the step test.
- **79 fails:** nothing goes further, whatever else holds: what is kept
  apart has to be kept first.
- **Nothing goes to LeVJEPA** from here without a new decision, and not
  before a reading says why the share of D9 stops at 0.3 (the rendered world
  does not show that). Nothing enters the present paper.

**Also read, and not judged.** The leak test on S8 with both parts taken from
the one token that saw two frames (`whichway_one_token.json`): whether a stream
could do without a pass over each frame alone. The step was not trained on that
look. And what the terms on views cannot tell from a velocity, a velocity
turned or scaled by what is on the patch, or its angle bent: look swap, gain
and directions of m (75, 76) are where it would show.

**Where each is read.** `whichway.json`: 73 `reversed.all.from_look`, 77
`reversed.all.reaches`. `report.json`: 74 `state_headline.rank_m`, 75
`vector_share`, `vector_readable`, `directions`, `present_share`, 76 `colour_m`
and `look_swap`, 78 `still`, 80 `degree`, all of `state_headline`; 79 the mean
of `reading.readout.*.sensitivity.value` against the same of the start.

**Limits.** Steady rigid motion, one small network, two seeds. The back view
takes motion to be steady over a gap on either side of the anchor; here it is
exact, on video it is not. S8's flicker is drawn at six times a scene and not
five, so its scenes are not those of S1 to S5, draw for draw. The readings of a
(`state.py`) are of the look read from the token of two frames, which is not
the look S8's step uses; they are given and not judged. How long S8 and the
leak test take on the server is not measured.

**Built and not run: which part of S3's loss keeps motion.** From random weights
S1 holds more motion than A8 (0.57 and 0.57 against 0.35 and 0.32). S6 is S3
without the terms on m itself, S9 is S6 with a later view of one frame, A12 is
A8 with a later view of two (`several.py`, sets `reference` and `keeps`). No
decision above rests on them. Their predictions are written if it is decided
to run them, and S3 from random weights comes first: if it does not hold more
than A8 there is nothing to ask.

### 2026-12-23, night: motion as a way and the logarithm of the speed (S10), with predictions before any run

S8 held which way and lost how fast (§11a). S10 is S8 with m made of a way (two
numbers, as S8's) and a pace (one), and with the velocity made from them,
way x 2^pace; that times h is what the step is told. The logarithm of the length
of the velocity, *its speed*, is asked to be the same at the drawn and the
reference gap, the same with the motion the other way, less by log2 c where the
same two frames are told a gap c times longer, and foretold by the step; all
four only where the way says that something moves, and at a weight of 0.07. The
way is asked what S8's m was, but that the told gap leaves it as it is. Design,
section 16; `several.py --set pace`; from the starts of gate W, seeds 0 and 1.

**The reading had to change first.** A review before the run read the local
models below with the project's own reading and found that 75 and 80, which S8
failed, could not have been met at 4 and 6 frames by any speed: which way a patch
went is hardly in the tokens once it moved further than a patch, 8 pixels, and
for the fastest at 6 frames it points backwards. The true speed along the way m
gives has no degree and no share there either. So the lines of a velocity are
read on the patches that move by a patch at most between the two frames of the
widest gap, **up to 32 pixels a second** (59 of 100 of the moving ones), where the
true speed gives a degree of 0.81 to 1.01 and a share of 0.00 to 0.01. All speeds
are read beside them with that ceiling. S8's verdict stands as it was
given; read again it fails on the near ones too (locally: degree -0.64 to 0.38).
**The claim is narrower by as much, and says so each time it is made.**

**Seen before this was written.** With the encoder and the pictures of the
server's run, on its schedule, on the laptop: 400 updates of batch 48 from a
start of 300 (sensitivity 0.52 to 0.84). *With distance* and *with told gap* are
the powers with which the velocity goes with the one while the other is held, at
4 frames (a velocity has 1 and -1); *near* is the reading above, over the four
gaps.

| after 400 updates | with distance | with told gap | still over moving at 1, 4, 6 frames | near: degree | near: share |
|---|---|---|---|---|---|
| S8 | -0.14 | -0.39 | 0.40, 0.40, 0.49 | -0.64 to 0.38 | not given |
| S10, first form: the pace held to it | 0.34 | -0.75 | not read | not read | not read |
| S10, the velocity held to it, weight 1 | 0.68 | -0.78 | 0.86, 0.57, 0.48 | not read | not read |
| weight 0.2 | 0.79 | -0.85 | 0.64, 0.36, 0.31 | not read | not read |
| **weight 0.07, as it is run**, seed 0 | 0.82 | -0.78 | 0.38, 0.22, 0.18 | 0.62 to 1.02 | 0.08 to 0.13 |
| the same, seed 1 | 0.72 | -0.81 | 0.30, 0.18, 0.15 | 0.53 to 0.94 | -0.03 to -0.02 |
| the same, seed 2, read once and after every choice was made | 0.76 | -0.80 | 0.40, 0.25, 0.21 | 0.59 to 0.94 | 0.02 to 0.03 |

S8 fails there as it did on the server. The weight was chosen on seed 0, so **its
row is no test**; seed 2 is the only row that nothing hung on, and all three are
from one start. Not mended: over all speeds S10 has no degree and no share
either; where a patch moves further than its size its own speed is hardly read
(sensitivity 0.02 at 6 frames), for such patches count for little in the four
terms; and the step has hardly begun by then (*reversed* reaches 0.03, and 0.01
in S8 here, which came to 0.16 on the server; *speed* 0.05, S1 0.26).

**Predictions.** On both seeds, or not met. The odds are my own.

84. **m is linear in speed, near.** Degree 0.8 to 1.2 at all four gaps. (Near 4
    in 10.)
85. **m is free of the gap and says which way, near.** Vector share within ±0.2
    at all four gaps, readable, both directions 0.5 or more. (Near 7 in 10.)
86. **The reading tells them apart.** S8's two saved models, read again, miss the
    line of 85 on both seeds. (Near 8 in 10.)
87. **The step is told how fast.** Leak test, twin *speed*: *reaches* is half or
    more of S1's (0.262 and 0.268), where S8's was 0. (Near 4 in 10.)
88. **What S8 had is kept.** *Reversed* reaches half or more of S1's (0.321 and
    0.278); colour R² of m 0.2 or less; look swap, near, 0.3 or less at every gap.
    (Near 4 in 10: 77 was met by 0.001, and the look swap is at 0.30 and 0.31 here.)
89. **Still points are at zero.** The line of 53 and 78, on the velocity: under 0.3
    at every gap. (Near 5 in 10.)
90. **Motion is kept.** Mean sensitivity of the tokens within 0.10 of the start's,
    or m meets 84 and 85. (Near 6 in 10.)

**The stop** is that of S8: `odd_least` under 0.5 on either seed for the updates
401 to 500.

**The rule, fixed now.** Each sentence is said if its condition holds, and where
more than one does the first next step in this order is taken.
1. **90 fails:** nothing goes further, whatever else holds.
2. **85 fails:** S10 is no advance on S8 in what was asked of it. No third form is
   tried in this world before an outside review of the whole approach.
3. **89 fails, or the colour or the look swap of 88:** m holds more than motion. No
   split is claimed, and that is mended before anything else.
4. **84 fails:** m is free of the gap and says which way, and does not go in
   proportion to the speed. It is not called a velocity. The design goes back to
   review.
5. **87 fails, or *reversed* of 88:** the step does not use what m holds. The step
   is mended before the step test.
6. **84, 85 and 87 to 90 all hold:** "in a rendered world, for moves of up to a
   patch between the frames shown, the state splits into a look and a velocity,
   with no teacher and no label"; that the look holds no motion by construction is
   said each time. The step test is then built on S10.
- **86 fails:** the new reading does not tell a failure from a success, and none of
  84 and 85 is claimed on it.
- Nothing goes to LeVJEPA and nothing enters the paper without a new decision.

**Where each is read.** `report.json`, `state_headline`: 84 `near_degree`; 85
`near_share`, `near_readable`, `near_directions`; 88 `colour_m`,
`near_look_swap`; 89 `still`. 86 `state_again.json` of S8 (`python -m
app.rate_views.state --arm S8`). 87 and 88 `whichway.json`, `speed` and
`reversed`, `all.reaches`. 90 as 79. Read and not judged: all speeds and their
ceiling, `speed_sensitivity` and `speed_share`, `two_steps`, which for S10 is over
the way and the pace and not to be held against S8's.

**Limits.** Those of S8's entry. The terms on m do not forbid an angle bent, a
length that hangs on what is on the patch, or every fast patch called still; only
the step and the difference term do, and 85, 88 and the readings over all speeds
are where they would show. S10 took more trials than S8 before its run, all
listed in the design, section 16.

### 2026-12-24: four questions on S10 (a step that carries, time by a formula, the reversed view at short gaps, random weights), with predictions before any code

Design, section 17. S10 with one thing changed at a time, in the same world, 2,500
updates, seeds 0 and 1: **S11**, **S12** and **S13** from the starts of gate W, **S10r**
from random weights. S11, S12 and S13 have to pass a screen on the laptop first
(section 17); one that does not is not run, and that is its result.

**Seen before this was written.** S10's own scores (§11a) and its readings by pixels
and outside the range trained on. A step without fault with a velocity as unsure as
S10's is at each distance moved would reach 0.57 for *reversed* and 0.52 for *speed*
(made-up errors on scenes of a ground alone, the review's estimate; no model; 0.63 to
0.77 stood here, from the errors of near moves for all). On states made by hand, one seed, the step of S11
came to an error of 0.45 and F to 0.62.

**Changed on 2026-12-24 after the arms were built, screened and reviewed, before any
has run on the server.** Said where it is: the odds of 91; 93 hangs on 91; 98 asks
what S10's claim asked; 100 asks for more than appearance, names its command and its
frame; the rule has a stop, an answer where 91 fails, and one for S13. S11's W is
set while the terms on views come in (design, section 17). What was seen by then:
the screen (design, section 17), in which on seeds read once **S11 and S12 passed and
S13 did not, so S13 is not run**.

**S11 is put off (the same day, before any run).** A second review found two faults in
its step: it adds what lands on a patch to what is there and cannot put it in its
place, and it carries the pace, a logarithm, as if two of them could be added, which is
likely why its two half steps are so far from one. And what its run would show can be
read in minutes on the trained S10, frozen, by training steps alone with the truth put
in the place of one part at a time; that reading comes first. 91 to 93 stand as written
for if S11 is run as it is. **S12 and S10r are run now**: neither hangs on the step's
make. The number one could reach is not 1 but 0.87: some of what is seen later comes
from outside the picture or from behind the object (counted on rendered scenes, the true
velocity, no model).

**Predictions.** On both seeds, or not met. The odds are my own. *The split's lines*
are 84, 85, 89 and the colour and near look swap of 88, as S10 met them.

*S11*
91. **It uses what m holds.** *Reversed* and *speed* reach 0.40 or more (S10: 0.25 and
    0.26; 0.26 and 0.25). (Near 2 in 10; it was 4. The review trained S11's step on
    looks held fixed: 0.53 with the true velocity, 0.24 with errors like S10's. So a
    miss would more likely be the state's than the step's.)
92. **The split survives it.** The split's lines. (Near 6 in 10: the step now pulls on m
    harder than anything did.)
93. **Two half steps are nearly one.** Read only if 91 holds, since a step that does
    nothing meets it: `two_steps` 0.30 or less (S10: 0.47 and 0.44), a and m given
    apart. (Near 1 in 10: 0.71 and 0.79 in the screen.)

*S12*
94. **The split is as good.** The split's lines. (Near 7 in 10.)
95. **It goes on at gaps never trained on.** Moves under a patch at gaps of 1/3 s and
    1/64 s: median error of the speed 0.30 of an octave or less at both (S10: 0.47 to
    0.65). (Near 8 in 10.)
96. **Its step is no worse.** *Reversed* and *speed* reach 0.9 or more of what S10's of
    the same seed do. (Near 7 in 10.)

*S13*
97. **The long reversed views are not needed.** The split's lines. (Near 6 in 10.)

*S10r*
98. **It needs no start.** The split's lines, and 99. (Near 1 in 10.)
99. **It learns which way.** Near: both directions 0.5 or more at all four gaps, and
    *reversed* reaches 0.05 or more (S1r: 0.02 and 0.01). (Near 2 in 10.)

**The stop**, for every arm: `odd_least` under 0.5 on either seed for the updates 401
to 500. Then that arm's two runs are stopped and nothing of them is read.

**The rule, fixed now.**
- **91 and 92 hold:** S11's step is the step from there on, and the step test is built
  on it. 93 is said with it either way: if it fails, nothing is said about running on
  a stream.
- **91 holds and 92 fails:** the step is better and spoils what it stands on. It is
  tried once more with no pull from the step on m, with its own predictions.
- **91 fails:** what it reached is given. If S11 still reaches more than S10 of the same
  seed on both twins and both seeds, and 92 holds, its step is kept as the better one
  and the step test is built on it; otherwise the step test waits. Either way, before
  another step is designed, S11's step is trained and read with the true velocity in
  the place of m, everything else as it was, which says whether the step or the state
  is short.
- **94, 95 and 96 hold:** the formula takes the place of the learned clock in every
  state read from two frames, being simpler, and it is said that the learned clock
  was not needed there. **94 or 96 fails:** S10 stays, and what the formula loses is
  named. **94 and 96 hold and 95 fails:** no claim beyond the range; the reason is
  looked for first.
- **97 holds:** the short reversed view is the one taken to video. **Fails, or S13 does
  not pass the screen:** S10 stays. It is said that S10's reversed view takes motion to
  be steady over up to half a second and that this form of doing without lost the speed
  at the longest gap; not that nothing else would do.
- **98 holds:** "no label" is said of the whole. **98 fails and 99 holds:** it learns
  which way and not a velocity without the start. **99 fails:** "from an encoder that
  holds displacement" stays in the claim, and no arm from random weights is run again
  in this world without a new reason.
- Whatever holds is **not** put together unseen: S10 with all that held is an arm of its
  own, with predictions of its own.
- Nothing goes to LeVJEPA and nothing enters the paper without a new decision.

**The released LeVJEPA, read and not trained** (RoboTAP, as §11a's point tracks; no
arm hangs on it).
100. **It holds the way past a patch.** The two frames are shown as the point-track
    test shows them, 1, 2, 4 and 6 frames apart, all four together. For points that
    moved 1 to 2 of the model's patches between them, a linear readout of the token
    gives the way with a mean cosine of 0.5 or more on videos it was not fitted on,
    **and** by more than a readout of one frame shown twice does, with an interval over
    videos above 0: which way things tend to go can be guessed from what they are. The
    token is that of the pair's last frame, at the patch the point is on then
    (`pointtrack-reach --levjepa ... --anchor last --every 12`). (Near 6 in 10.) **If it fails**, S10 has the same wall there and is not taken to LeVJEPA
    at gaps where points move further than that.

**Where each is read.** 91, 96 `whichway.json`, `all.reaches`; 92, 94, 97, 98
`state_headline` as for 84 to 89; 93 `two_steps`; 99
`near_directions` and `whichway.json`, both in the folder `random`. 95 `limits.json`,
`outside`, the first two, `off`; 100 `g0_pointtrack_reach_*.json`, `reach.by_move`, from
1 to 2, `way` and `over`.

**Limits.** Those of S10's entries. S13 cannot show a gain, only that nothing is lost.
Two seeds. S10 is the yardstick and was itself chosen in this world. How long S11 takes
is not measured; its step cost twice F's on states made by hand on the laptop. A pair of
S10 took 1,471 s.

### 2026-12-24, evening: where S10's step loses what its state knows (`leaks.py`), with predictions before the run

Design, section 17. The two saved S10 are frozen. A new small step is trained alone on
what they give, with the truth put in the place of one part at a time: the velocity
(the model's own; true where a patch moved past a patch; true), what the step is given
(the 32 numbers of the look; those and the pixels), and the step's make (`network`,
S10's; `carry`, S11's). 2,500 updates at a rate of 2e-3; the network with its own
velocity also at the arms' 5e-4, as the control; three cases again for 10,000. Read by
*reversed* and *speed* of `whichway.py`. A reading with labels, and not a method.

**Seen before this was written.** On the laptop's S10 of 400 updates, whose velocity is
worse than the server's, steps of 1,000 updates (*reversed* / *speed*; the review's
runs, at 5e-4):

| step, given | own velocity | true past a patch | true |
|---|---|---|---|
| carry, look | 0.14 / 0.09 | 0.24 / 0.27 | 0.50 / 0.49 |
| carry, picture | 0.22 / 0.12 | 0.35 / 0.35 | 0.73 / 0.68 |
| network, look | 0.15 / 0.15 | | 0.25 / 0.27 |
| network, picture | | | 0.28 / 0.25 |

The command itself, on the same model with 6,000 scenes and 1,000 updates at 2e-3: carry,
look 0.18 / 0.10, 0.28 / 0.31 and 0.57 / 0.56; carry, picture 0.23 / 0.13 with its own
and 0.76 / 0.72 with the true velocity; network, look 0.18 / 0.16 and 0.30 / 0.32. Half as
many updates again add 0.02 at most. So **there neither part helps by itself**: with its
own velocity the new step is no better than the old, and with the old step the true
velocity adds 0.13. Both together add 0.39. About 0.87 of the difference can be known at
all. That model's velocity says 0.75 of the true one's square within a patch and 0.04
past it. How it is on the server's S10, whose velocity is better, is the question.

**Predictions.** On both seeds and for *reversed*, or not met. The odds are my own.
101. **The control holds.** Network, look, own at 5e-4 is within 0.05 of what the model's
     own step reaches (0.25, 0.26). (Near 7 in 10.) If not, nothing below is read until
     it is known why.
102. **With a true velocity the step's make is what matters.** Carry over network, both
     with the look: 0.15 or more. (Near 8 in 10.)
103. **With S10's own velocity it still matters.** The same with its own: 0.05 or more.
     (Near 4 in 10: on the laptop there was nothing.)
104. **The velocity costs, and mostly past a patch.** Carry, look: true over own 0.15 or
     more, and half of that or more is there with the truth past a patch alone. (Near 6
     in 10.)
105. **The 32 numbers are not what to mend first.** Carry, own velocity: the pixels add
     less than 0.10. (Near 7 in 10.)
106. **It is not a matter of time.** Network, look, own: 10,000 updates add less than
     0.05. (Near 7 in 10.)

**The rule, fixed now.**
- **102 and 103 hold:** the step that moves content is the step from here on, with the
  velocity carried as a velocity and not as a logarithm; S11 so changed is run.
- **102 holds and 103 fails:** neither part is worth mending alone, and this start cannot
  give the velocity past a patch. S11 is not run in this world. The step that moves
  content goes to the encoder that has the way further out, on real video, with its own
  design and predictions.
- **102 fails:** S11's make is dropped, and what the network lacks is looked at before
  any other step is made.
- **105 fails:** the look is made wider in whatever is built next.
- **106 fails:** S10 was trained too short; it is trained longer before any other claim
  is made about its step.

### 2026-12-24, later: the trained LeVJEPA (D9) at the end of clips of 4 and 6 frames; nothing trained, no claim

**Why.** Alone, on two frames, D9's token has a share of 0.38, 0.31, 0.28 at 2, 4 and 6
frames (RoboTAP). Last in a clip of 8 frames it has 0.68, 0.80, 0.80. A model on a
stream sees the second case. An outside review took the cause to be the length of the
clips it was trained on. That much is so: stage D shows the encoder two frames or one and
never more (`video.pick`), where `w14`, which holds its share in a clip, was trained on
16. That it is the cause is not shown.

**Known already.** The 0.68 to 0.80 come from readouts fitted at the end of such clips and
not from those of the lone token. So it is not that the speed is still there and only
turned round. Nor is it told times outside those it was trained on: each frame is told
the seconds since the one before it, whatever the length.

**What is run.** `run pointtrack --anchor last --layouts past --past-tokens 2` and `3` (4 and
6 frames at an even rate), on D9 at 9,000 updates, RoboTAP, every 12th frame. A shorter
clip leaves room for more labels, so the rows are not quite those of the 8 frames.

**What I expect, and what follows.** Written before the run; not pushed before it.
- *Most of the loss is there at 4 frames* (share 0.55 or more at 4 and 6 frames apart;
  near 6 in 10): any earlier frame it was not trained with is enough. Then the next
  training of LeVJEPA has to show it clips of several lengths that end at the same
  frame and ask for the same token.
- *It grows with the length* (under 0.45 at 4 frames, between at 6): the earlier motion is
  mixed in. The same change, with the long clips weighing most.
- Either way no training is begun on this alone: it is one run of one model, and that
  design gets its own predictions.

### 2026-12-24, last: following things through real video by their look (`follow.py`), with predictions before any run

Design, sections 19 to 22. In the rendered world the look of a thing goes with it, a
velocity found by matching serves the step nearly as well as the true one, and a thing
that turns is lost by a memory that is not kept up to date. That world is kind to all
three. This asks whether they hold on real video. **Nothing is trained and no readout is
fitted**; the people's tracks of RoboTAP say what is right. `run pointtrack-follow`, 265
videos, frames alone, 256 pixels.

**Models.** The released V-JEPA 2.1 (ViT-B) and the released LeVJEPA (ViT-L) carry the
predictions. D9 and `w14` at epoch 90 are read beside them.

**Seen before this was written.** Sections 19 to 22 (laptop, rendered). For the released
LeVJEPA, from two frames and with a readout fitted on labels: way 0.92 at 1 to 2 patches
and 0.80 at 2 to 4 (§11a). DAVIS tracking 68.9 for V-JEPA 2.1 ViT-B and 57.7 for LeVJEPA,
which is matching of such tokens at a finer grid. Nothing of `follow.py` on real video.

**Predictions.** The odds are my own.
107. **The look goes with the thing.** Both models: for points that moved 1 to 2 patches,
     the look is more like it was where the point went than where it was in 0.70 or more
     of the rows (`closer`), its interval above 0.5. (Near 8 in 10.) A likeness has no one
     scale for two encoders and hangs on how the mean token of a place is taken off; this
     share does less, and `over` is given with that mean taken off and left in.
108. **Pixels find where it was.** Way 0.92 or more at 1 to 2 patches and 0.80 or more at
     2 to 4: as good, with no label, as the readout that had them. (Near 5 in 10.)
109. **Tokens find it when it went far.** V-JEPA 2.1, by its token: way 0.80 or more at 2
     to 4 patches. (Near 6 in 10. Near 0 of it is asked under half a patch, where a
     token is too coarse.)
110. **It can tell when it is wrong.** Pixels: going back tells a match off by more than 4
     pixels from the others with a chance of 0.80 or more. (Near 6 in 10.)
111. **A memory has to be kept up to date.** V-JEPA 2.1, where the point has moved and
     looks least as at first (`changed`): `views, foreseen` is still on it in 0.05 more of
     the frames than the better of `first, foreseen` and `fixed, foreseen`, the interval
     above 0, **and** by more than where it looks most as at first (`unchanged`). (Near 3
     in 10: it was 6 before the films below.)
112. **And has to keep what it knew.** The same over `latest, foreseen`: 0.02 or more, the
     interval above 0, and by more than on `unchanged`: a memory that is replaced drifts
     off a thing that never turns too, and that would not be forgetting. (Near 3 in 10.)
113. **And has to foresee.** `views, foreseen` over `views`, after the point was hidden:
     0.02 or more, the interval above 0. (Near 4 in 10.)

**The rule, fixed now.**
- **107 fails for both models:** the look does not go with the thing in these encoders. No
  step that moves tokens is built on them; that is the end of this road as it stands.
- **107 holds, 108 and 109 both fail:** it goes with the thing but cannot be found this
  way. Matching is to be learned on real video before any step is.
- **107 holds and 108 or 109 does:** the step that moves content is designed for real
  video on the encoder of the two with the larger `closer`, its velocity from whichever
  of pixels and tokens finds the way better, with predictions of its own and DINO-world's
  kind of step (time told, nothing moved) as what it has to beat.
- **110 fails:** nothing is written into a memory on the strength of going back; how sure a
  match is has to be learned.
- **111 holds:** the memory of a thing is part of that design. 112 and 113 say whether it
  keeps views and whether it foresees; a part whose line fails is left out. **111 fails:**
  the idea is not claimed on this evidence, and the simplest memory is used.
- None of it enters the present paper.

**Limits.** Robots on tables, mostly a camera that stands still, points marked by people
and mostly on things that do not turn far: 111 may fail for want of cases, so the number
of frames it is read on is given with it. The memory is of tokens of 16 pixels. One
square of 256 pixels; the tracking scores above were at 480. Several videos are of one
rig, so they are not as many as they seem and the intervals are too narrow by that.

**DAVIS beside RoboTAP, added 2026-12-24 at night, before any output of either was seen.** The
user's point: robots on a table and sliding textures are no fair test of the idea. The 30
DAVIS videos of TAP-Vid are filmed outdoors and in, with cars that turn, animals, people
and bicycles, and their point tracks are on the server. The same command, every frame a
start, the same lines 107 to 113 and the same rule. **Where the two sets differ, DAVIS is
the one that counts for things that turn (111 to 113)**; intervals there are wide, for 30
videos. The rendered world is evidence for nothing about real video and is not used as such.

**Changed before any run, after a review of the code** (the entry above is as changed).
As first built the match was called sure by a floor taken from the first look alone. That
stopped `first` and hardly ever the memories that change (on films made by hand, with a
stand-in encoder, they were sure in 0.91 and more of the frames in which they were off
the thing), and was worth to `views` as much as 111 asks. Every look now has the floor of
the frame it was taken from, and a first look that always answers stands beside. 107
asked for 0.10 of a likeness, 112 had no `unchanged` beside it and 113 was asked where a
velocity can hardly show.

`views` was changed too. A place was judged by the likest view alone, and each view, taken
a little off the thing, led the next one further off. It is now judged by its first look
and its likest view, by halves. Seen by then, on four films made by hand (a textured disc
over a robot's picture, ten points; DINOv3 ViT-L as a stand-in, no V-JEPA and no LeVJEPA
on the laptop), the share of frames still on the thing, foreseen, where it goes straight
/ where it turns a full circle: `first` 0.91 / 0.56, `fixed` 0.92 / 0.62, `latest` 0.48 /
0.41, `blended` 0.72 / 0.64, `views` 0.87 / 0.59. So with the tokens of a large released
encoder a first look that never changes was as good as any memory there, unlike the
memory by pixels of the design, section 22: such an encoder already knows much of a thing
from another side.

### 2026-12-24, night: what is foreseen by carrying (`pointtrack-ahead`), with predictions before any run

Design, section 23. Not built. By the rule of the entry above (107 and 109 hold on both
sets) the step that moves content is designed for real video. Before any step is trained
this asks, with **nothing trained and no readout fitted**, what moving alone is worth
there: is a thing where its velocity says it will be, and is its look there?

**What is read.** The released V-JEPA 2.1 (ViT-B), each frame alone, 256 pixels; `w14` at
epoch 90 beside it. The people's tracks say what is right and are used for nothing else.
For a point seen in the frames t - g, t and t + h (g of 2 and 4 frames; h of 1, 2, 4, 6,
12 and 24):
- **its velocity**, four ways. `true`: from the track, over the g frames before t.
  `tokens` and `pixels`: where it was g frames before, found as in the match of
  `follow.py`. `both`: the pixels' answer where going back comes within 4 px of where it
  set out, else the tokens' where going back comes within 16 px, else the point is
  taken to stay.
- **the place foreseen:** where it is at t and h times that velocity.
- `on`: the share of rows in which that place is within 16 px of where the point is at
  t + h; `off by`, the median in pixels.
- `carried`: how alike its look at t is to the look at t + h at the place foreseen;
  `watched`, at the place it was (nothing moved); `followed`, at the place it truly is.
  `gets`: `carried` less `watched` over `followed` less `watched`, of the sums.
- by how far the point goes from t to t + h, in patches, and by h. Intervals from
  resampling videos.

**Seen before this was written.** All of the entry above and its results (§11a). On
DAVIS, for points that went 1 to 2 patches, `followed` 0.73 and `watched` 0.47; a place
wrong by under half a patch costs the look next to nothing (`over` 0.01 at 0.25 to 0.5
of a patch). The match over one to six frames: by token, way 0.89 and 6.5 px off at 1
to 2 patches; by pixels 2.3 px off there and wrong in 0.46. Nothing of a place foreseen.

**Predictions**, V-JEPA 2.1, for points that go 1 to 2 patches from t to t + h, h of 6
frames at most, g of 4. The odds are my own.
114. **A thing keeps its velocity that long.** `true`: `on` 0.80 or more. (Near 7 in 10.)
115. **And the velocity can be measured.** `both`: `on` 0.60 or more. (Near 5 in 10.)
116. **And its look is there.** `both`: `gets` 0.50 or more. (Near 5 in 10.)
117. **A second ahead it is not enough.** `true`, h of 24, points that go 2 patches or
     more: `on` under 0.50. (Near 6 in 10.) No line of the rule hangs on it; it says how
     far ahead a step that learns is asked to be better than carrying.

**The rule, fixed now.** DAVIS decides, as for 111 to 113; RoboTAP is given beside it, and
a line that holds on one and misses on the other by 0.10 or more is said with the claim.
- **114 fails:** things in real video do not keep their velocity for a quarter of a
  second well enough to be carried by it. No step that carries by a velocity is built,
  and what is left to publish is the real-video part by itself.
- **114 holds, 115 or 116 fails:** carrying is right and the velocity is not found this
  way. Which of tokens, pixels and going back loses it is read off the same rows; no
  step is trained before that is known.
- **114 to 116 hold:** the trained step of the design, section 23, is built, with
  predictions of its own written before it is run. `carried` as scored here is the
  plain rival it has to beat, beside a step that is told the time and moves nothing.
- None of it enters the present paper.

**Built 2026-12-26** (`evals/input_format_study/ahead.py`, `run pointtrack-ahead`), and
settled then, before any run:
- A window without a pattern has no answer by pixels in `both`, though going back from it
  ends where it began; the tokens are asked instead.
- `stays`, a velocity of none, is read beside the four. **It is no rival in the rows of 114
  to 117**: they are chosen by how far the point went, so that among those of a patch or
  more `stays` is never within a patch and among the others always. An independent review
  made up a case in which 115 and 116 are met and moving is worse than staying over every
  point, since still points are sent off. So the rows are read over **every** point too,
  moved or not (`everywhere`), and there is a line for it (133).
- The lines and whether each is met are worked out in the code (`ASKED`) and printed, each
  for the encoder it was written of, at patches of 16 px of the 256-pixel square, and those
  on `both` only with the pixels in it.
- DAVIS is read at every frame (`--every 1`), as `pointtrack-follow` was; RoboTAP at every
  12th.
- **The released LeVJEPA is read too**, by the same command, and later D9 and D10: the user's
  rule of 2026-12-24, one test for every model. 114 and 117 are of the tracks alone and
  are the same for every encoder.
- **131.** LeVJEPA, `both`, the same rows as 116: `gets` 0.50 or more. (Near 4 in 10. Its
  look goes with a thing a little less than V-JEPA 2.1's: `closer` 0.86 against 0.90.)
- **132.** V-JEPA 2.1, `true`, the same rows: `gets` 0.70 or more. (Near 6 in 10.)
- **133.** Every encoder, over every point, moved or not, up to 6 frames ahead: `both` over
  `stays` in how alike the look is, the interval above 0. (V-JEPA 2.1 near 6 in 10,
  LeVJEPA near 5 in 10.) **Added to the rule: a step that carries is built only if this holds
  as well**, since a step moves every place.

*What the numbers do not say* (the same review, on made-up tracks):
- **`on` is "foreseen to within a token".** A velocity wrong by half has it for a point that
  goes one to two patches. The miss as a share of the way is printed beside it.
- **`true` is not the most there is.** It is a velocity from tracks, with the hand of who
  drew them: an error of 1 px at each end is 6 at 24 frames ahead with g of 4, which a
  velocity found by matching does not have. On perfectly steady motion with 2 px of it `on`
  is 0.32 at 24 frames, so that 117 can be met by the drawing. (On paper: errors of s px on
  each axis of every mark leave a miss of 13.1 s px, root mean square, at 24 ahead with g of
  4, and `on` of steady motion is 0.77 at 1 px and 0.48 at 1.5 px. Up to 6 ahead it is 0.97 or
  more at 2 px.) 117 is read beside `pixels` and `both`, and `true` at both g, before
  anything is said of how things move. (From memory and not looked up: TAP-Vid's tracks were
  drawn with the help of optical flow, which would make them smoother than the eye's, and
  favour the match by pixels.)
- **`gets` is a share of what is to be had**, and says nothing of how much that is:
  `followed` is given beside it (0.73 against 0.47 `watched` on DAVIS at 1 to 2 patches),
  and `gets` is not given where the two are within 0.05, or where 0 is inside the interval
  of their difference: a share of what may be nothing has an interval that says nothing.
- The rows of 114 to 116, 131 and 132 mix a jump of 16 to 32 px in one frame with 3 to 5 px a
  frame over six. The readings by h are given beside them.
- With 30 videos the intervals are too narrow (95% ones held 83 to 89 times in 100 on
  made-up rows as uneven as these), and a true 0.75 passes a line at 0.80 28 times in 100. The
  share of the largest video and the mean over videos are printed.
- A velocity over 24 px a frame cannot be found over g of 4 (the search ends at 96 px).
- Time is counted in frames. This foretells by going on; no step is told a time.
- This is a test of claim B alone (design notes, section 28): nothing is said of a token
  holding a speed.

**Limits.** A frame is the unit of time and the frame rates of the two sets are not
read here. Points marked by people are on things that stand out; the velocity of a
whole picture is not asked. Nothing is put into a grid: where two things land on one
place, and what is left behind, are the trained step's to answer. The memory is not in
it: it is a part to be trained later (§11a, the ruling on 111).

### 2026-12-27: claim B asked again, where it can be answered (`pointtrack-ahead` with `path`; `pointtrack-loop`), with predictions before any run

**Why.** 114 and 133 failed on DAVIS (§11a, 2026-12-27) and by the rule no step that carries
by a constant velocity is built. That stands, and is not read again here. The user holds to
claim B and asked for the flaws in how it was tested. There are four.
1. **The memory was looked at where nothing moves.** `pointtrack-follow` (113) looks at every
   frame. Between two frames of DAVIS 0.9 in 100 points go a patch, and a thing is looked
   for up to 2.5 patches from where it was: hardly any velocity could have helped. V-JEPA
   2.1 is taught at 4 frames a second and `w14` with pairs 0.25 s apart, which is six frames
   of a video of 24; so far apart 41 in 100 go a patch.
2. **The velocity was the plainest there is.** It goes on for ever and at full strength, where
   things change how they go: the tracks' own gets 0.44 of what there is at 1 to 2 patches.
   This is most of it. The error of the match, taken for motion h / g times over, is the
   lesser part (0.36 for 0.44), and it is what is lost on points that hardly move.
3. **Claim B is foretell, compare, put right. The test only foretold**, six frames on, and
   never looked again.
4. **133 had hardly any room.** Over every point the tracks' own velocity gets 0.02 [0.00,
   0.04]; a line that perfect knowledge just passes says little of what fails it. (It was
   written on 2026-12-26 on a reviewer's advice and by me.)

**What is new.** (a) `foresee.py`: where a thing will be, from all the places it was found at
in the last frames. A velocity is a chance quantity of a size s that lasts a time T; what
sizes, times and errors there are is learned from the tracks of **other** videos, and weighed
again for each thing by how well they explain its own last places. What hardly moves is left
where it is, what shakes is not carried on, and every velocity fades with the time ahead.
Set by hand: the grid; that a mark is off by 0.5 px; that a match may be off by 4 times its
usual error; 400 rows a video. In `pointtrack-ahead` as `path` (the places as `both` finds
them 1, 2 and 4 frames before) and `path_true` (as people marked them: what can be had if
the matches were right). On DAVIS each video is foreseen from the other 29; RoboTAP from
what DAVIS taught, none of its own tracks being used. The readings there were are unchanged
to the last bit. (b) `loop.py`, `run pointtrack-loop`: a point given once and followed with a
look every 1, 2, 4, 6 and 12 frames, all started from and scored at the same frames.
Ways: about where it was (plain); by `follow.py`'s velocity; `path`, about where it was
**and** about where its path takes it; `mirror`, the same with the place foreseen turned
about where it was; and `wide`, about where it was in a window of twice the area (3.5 patches
about it for 2.5). `mirror`
looks at as much as `path` and the other way: **what `path` has over it is had by
foreseeing.** `wide` is the plain rival: look further and foresee nothing. A thing found
only once has no path, and `path` and `mirror` look for it as `wide` does. Memories: the first look (`fixed`, the simplest, as ruled on 2026-12-24) and
`views`.

**Seen before this was written.** Everything of 2026-12-27 in §11a, by frames ahead too. On
made-up looks: with things that turn, `path` over plain at a look every 6 frames (0.81
against 0.69), **and `wide` as good as `path` (0.83)**; with things that shake, `path` no better
than plain. And what a review of the code made up: `path` over `mirror` by 0.07 to 0.18, and
under `wide` in most of its worlds. No number of `path` or of any other rate of looks on real video.

**Predictions.** The first five for every encoder, g of 4, **2 and 4 frames ahead**; the odds
are my own (I gave 114 7 in 10).
- **134.** Over every point, `path` over `stays` in how alike the look is: interval above 0.
  (Near 6 in 10; LeVJEPA 5.)
- **142.** The same for `path_true`. (Near 8 in 10.)
- **135.** Points that go a patch or more: `path` `gets` 0.50 or more. (Near 6 in 10; LeVJEPA
  4.) On DAVIS `both` is about there already (0.5), so this says that it carries over and
  little of `path`; 137 is the line that tests what is new.
- **136.** Points that go under half a patch: `path` loses 0.01 at most. (Near 9 in 10.)
- **137.** Over every point, `path` over `both`: interval above 0. (Near 7 in 10.)

The next five with the simplest memory, `followed` (within 16 px), points a patch or more from
where they were given:
- **138.** A look every 6 frames: `path` over `mirror`, interval above 0. (Near 6 in 10.)
- **139.** The same where the thing went further between two looks than the larger window
  reaches (3.5 patches): 0.05 or more. (Near 5 in 10.)
- **140.** A look at every frame: `path` over plain, the interval under 0.02. (Near 8 in 10.)
  This is the first flaw, said as a prediction.
- **141.** A look every 6 frames: `path` over `wide`, interval above 0. (Near 3 in 10.)
- **143.** A look every 6 frames: `wide` over plain, interval above 0. (Near 6 in 10.)

**The rule, fixed now.** It is read **encoder by encoder**: a line that holds on one and not on
another is said of the one. The trained step is built on an encoder on which 134 and 135
hold, V-JEPA 2.1 first. That it holds in general, with a teacher and without, is said only if
it does on V-JEPA 2.1 and on LeVJEPA; `w14` is given beside and decides nothing.

DAVIS has been looked at by frames ahead before 134 to 137 were written, so there it is where
they were made and **RoboTAP decides them** (and 142). Neither set has been read at another
rate of looks: 138 to 141 and 143 are claimed only where both agree.
- **134 and 135 hold:** the trained step of the design, section 23, is built, for 2 to 4
  frames ahead, and `path` is the plain rival it has to beat, beside `stays` and a step
  that is told the time and moves nothing. **If 137 fails there**, the new way of foreseeing
  is no better than the plain one: nothing is claimed for it, and the rival is whichever of
  `path` and `both` carries more. 136 is a check and moves nothing.
- **134 fails and 142 holds:** where a thing goes can be foreseen from its last places, and
  they are not found well enough by these matches. **134 and 142 fail:** it cannot, over
  every point, by a rule of this kind. In both cases, and where 135 fails, no step is built
  on a path worked out by hand and it is not tried a third time. What is left of claim B is
  a step that learns from the whole picture, or a memory that is trained, and whether that
  is still a claim of ours is asked before it is built.
- **138 and 141 hold:** a memory of a stream foresees. **138 holds, 141 does not:** foreseeing
  looks in the right place, and to look further does as well without it; that is said, and
  the memory looks further if 143 holds. **138 fails:** no velocity in a memory.
- 114 to 117 and 131 to 133 are printed for RoboTAP as well and change nothing.
- None of it is evidence for claim A.

**Limits.** People's tracks teach how things move, so no word of "without labels" may be said of
`path`. In the loop places are found by token alone, off by some pixels at every look, so
that slow motion is hidden in the error. The windows are in patches and the same at every
rate, so a look every 12 frames loses most of what is quick whatever is foreseen, and a thing
that goes over 3.5 patches from its first look on is lost to all. Its rows stay among the
`leaps` to the end, which can only pull 139 towards 0; and at a look every 12 frames the first
frame scored is the first look, where nothing has a path. Near the edge of the
picture `path` can look at a little more than `wide`. The rows of 135, 136 and 139 are chosen
by how far a point went, which no one who foresees knows. RoboTAP's things move less.

**What a review found before any run** (2026-12-27; made-up tracks and looks): the mathematics
right, and no video's own tracks in what foresees it. The loop was not fair as first written:
`path` was asked to be better than `wide`, which had twice its window at the first look, so
that it would have lost by 0.10 where foreseeing was worth 0.07 to 0.18, and the rule would
have said that foreseeing does not help. `mirror` and the larger first window are from there.
The loop was also told the error of the matches by token that are left when the pixels fail,
and not of all of them; a thing lost was not looked for where it was last seen; and a file of
what was learned with another encoder or without the pixels was taken without a word. All
mended, with 142 and 143 added, before any number was seen.

### 2026-12-27, later: is D10 good on one dataset only? (the user's question), with predictions before any run

**What stands against it already.** D10 is trained on SA-V with no labels and read on RoboTAP and
DAVIS, of which it was shown nothing. The readout is scored on videos it was not fitted on. The
weights scored are those of update 9,000, fixed beforehand, and not the best on the way. `w14`,
of another family, does the same.

**What does not.** Two seeds that agree were trained on the same videos: they say that it is
not luck, and nothing of other data. **RoboTAP was looked at while the arms were designed**:
D9 was scored on it, D10 was made from what was seen there, and its screen was passed on 40
of its videos. So a gain on RoboTAP may be partly a choice of what does well on RoboTAP. D10 has
not been read on DAVIS. D9 was (§11a, 2026-12-22): the share held (0.19 to 0.23), and two things
were worse than in the released model: sensitivity (0.56 and 0.59 for 0.66 and 0.68 at 4 and
6 frames apart) and DAVIS tracking (53.5 for 57.7). And every gap read is inside of those trained
on (1/24 to 1/4 s).

**What is run.** The common test on DAVIS, every frame, on the released LeVJEPA and both seeds of
D10 at update 9,000, clips of 2, 4, 6 and 8 frames, after the same on RoboTAP.

**Predictions**, both seeds; the odds are my own.
- **144.** DAVIS, lone token: share at 2, 4 and 6 frames apart 0.50 or under. (Near 8 in 10.)
- **145.** DAVIS, end of clips of 4, 6 and 8 frames: share at 4 and 6 apart 0.50 or under. (Near
  6 in 10.)
- **146.** DAVIS: sensitivity at 2, 4 and 6 apart no more than 0.15 under the released model's
  at the same length. (Near 6 in 10.)
- **147.** RoboTAP: on the 225 videos that no reading on the way used, the share is within 0.10
  of that on the 40 that they did, lone and at the end of a clip of 4 frames, at 4 and 6
  apart. (Near 8 in 10.) From the saved rows.

**The rule.** 118, 119 and 121 (RoboTAP) and 144 to 146 (DAVIS) hold: it is said of both sets.
RoboTAP holds and DAVIS does not: it is said of RoboTAP alone, and no arm is called general.
**Neither says that it holds in general.** For that a set of tracks is needed that nobody has
looked at while anything was chosen, named before it is read, and gaps longer than 0.25 s;
neither is there yet, and no paper is written without the first.

### 2026-12-27, night: D11 (`--arm D11`), its screen and its new tests, with predictions before any run

Design, why, and what each change can go wrong by: `D11_DESIGN.md`. D11 is D10 and five changes
(`app/rate_views/kept.py`): the two views agree in the raw tokens too (`tokens`); every gap drawn
by itself, up to 1/2 s for the last and 1 s for the older ones (`gaps`); a block of patches covered in
the last one or two frames and filled in from older ones (`covers`); single and still pictures look
as they did to the released model (`looks`); patches that change count more (`moving`). With all five
left out it is D10 to the last bit, and D1 to D10 are what they were (tested).

**Seen before this was written.** D10's two runs by their own readings, and the full RoboTAP test of
seed 0 alone and at the end of 4 frames. Not D10's tracking, not its clips of 6 and 8, nothing of it
on DAVIS, and no number of the new tests for any model.

**New tests**, the same for every model: `pointtrack --layouts alone --pairs 2 4 6 9 12` (gaps to half a
second; the label stays the move over the last 0.25 s); `--layouts past --past-tokens 2 --past-stride 0`
(clips of 4 frames whose older gaps are drawn from 1 to 12 frames, the same for every pair);
`pointtrack-hidden` (M5: is a thing in the token of a place that is covered; M3: the size of motion in
the tokens). The released LeVJEPA and both seeds of D10, at 3,000 and 9,000 updates, are read by them
too.

**The screen is the first 3,000 updates of the full run of seed 0**, which pauses there
(`--pause-at 3000`) and goes on with `--resume` if it passes. A run of 3,000 of its own would have a
learning rate that has come down to a tenth by its end, where D10's was at 0.82 of its height at
3,000, and could not be held against it. The odds are my own.
- **148.** Share at 2, 4 and 6 frames apart no more than 0.10 over D10's at 3,000 updates (the mean of its
  seeds, 40 videos: 0.38, 0.30, 0.24 alone; 0.21, 0.29, 0.29 at the end of 4 frames). (7 in 10.)
- **149.** Tracking 56 or more. (6 in 10.)
- **150.** Gaps of 9 and 12 frames: share 0.55 or less. At the end of uneven clips of 4 frames, at 4 and
  6 apart, no more than 0.20 over even ones on the same rows (`--from-frame 30`). (5 in 10 for both.)
- **151.** M5-A, moving points, all of DAVIS: `margin` of 8 frames over 2, 80% interval above 0. (4 in
  10.)
  A pass is called "older frames say where it went" only if the gain in `shift` has its 80% interval
  above 0 as well (2 in 10); else "it copies better from a longer clip". With so few videos such an
  interval is above 0 by luck in 12 to 16 of 100 and not in 10. D10 at 3,000 and the released model
  are read beside it.
- **152.** M3: the size of motion at least half of D10's at the same update, at 1,000, 2,000 and 3,000
  (`app/rate_views/motion.py`, the same 16 examples and scale; the mean of D10's seeds). (6 in 10.) The
  raw agreement can be met in part by making motion small (`D11_DESIGN.md`, change 1). Under half at
  1,000 or 2,000 the run is stopped there and the floor on motion is built.

**The rule for the screen.** 148, 149 and 152 fail in any part: no full run; what fails says what is
looked at, and the leave-one-out screens are run first. 150 or 151 alone fails: `gaps` or `covers` is
taken out, and said, before the full run. Nothing else of M5 can pass or fail the screen.

**The full run**: two seeds, 9,000 updates.
- **153.** The mean of the seeds is no more than 0.05 over D10's at any length and pair, and alone at
  least 0.05 under it on average over 2, 4 and 6 frames apart. (4 in 10.)
- **154.** Gaps of 9 and 12 frames 0.50 or less; uneven clips no more than 0.15 over even ones on the
  same rows. (5 in 10.)
- **155.** Tracking 56.5 or more, and following on RoboTAP (`fixed`, `moved`) 0.40 or more. (5 in 10.)
- **156.** M5-A, moving points, DAVIS: `margin` of 8 over 2, 95% interval above 0 on both seeds, and the
  mean over D10's on the same rows (`pointtrack-hidden-against`, whose paired interval is given). (3
  in 10.) What it is called: as in 151, by the 95% interval of `shift`.
- **157.** Perception Test, read once when both seeds are done, for the released model, D10 and D11: the
  lone share at 2, 4 and 7 frames of 30 a second 0.50 or less for D11, and under the released model's by
  0.30 or more. (6 in 10.) The end of clips of 4 frames is read in the same run and given beside it;
  the line hangs on the lone token alone.

**The rule.** Each goal is said by itself, on the sets it was read on. 157 decides whether anything
is said of video in general. RoboTAP and DAVIS have been looked at while D9, D10 and D11 were made,
and cannot.

**Before the screen** a run of a few updates (`--freeze 0 --ramp 0`, so that all is asked at once) says
what an update costs and holds, and how hard each term pulls at the encoder at its full weight, in a
moving batch and in a still one. If a new term pulls more than three times as hard as D10's four together its
weight is brought down until it does not, before the screen and with nothing of a result seen.

**What a review found before any run**: the maths right and D1 to D10 untouched; a failed tracking would
have ended a run that could then not go on; the first form of 148 would have stopped a run for being
better than D10; clips of two frames were never covered in training, so that 8 against 2 was not
fair; and nothing said when a gain is copying. A second review, from outside: a network between the
covered token and what it is to say would have hidden the answer from M5, and is gone; in M5 a fifth
of DAVIS's rows or so would have scored 0 for want of another video with the same patch; and the pull
of terms that come in slowly was read as 0. All mended.

**What runs first if the screen is not passed, 2026-12-28**, written at update 850 of it, before the main model
was trained at all and before any reading of it but the one at 0. Not to leave the GPU idle until somebody looks,
one leave-one-out screen (seed 0, the first 3,000 of 9,000 updates, which can go on as the full run) starts by
itself: without `tokens` if 152 fails; else without `covers` if 148, 149 or 151 does; else without `gaps`. It is
one of the five that are to be run in any case and decides nothing beforehand. A pass goes on to 9,000 by itself.

**If D10's tracking is 57 or more** the frozen copy is left out (`--looks own`), and 149 and 155 stand.

**A fault found by a run, 2026-12-27, before any number of it was seen.** `pointtrack-loop` on DAVIS
stopped before the encoder was loaded, for all three models: it refused fewer than 5,000 moving labels,
and of DAVIS's 18,189 it counted every 12th, 1,510. The least is there for the
readouts that `pointtrack` fits; the loop fits none and does not use the labels. `pointtrack-hidden` on
DAVIS (every 4th frame), which 151 and 156 are read by, would have stopped the same way. Neither asks
for it now. My tests had set the least to 5 and so could not see it; those of these two commands leave
it as it is. DAVIS's loops are run with `--max-videos 30`, which is all of its videos and leaves the
check out; RoboTAP has labels enough and is as it was. No prediction and no rule is changed.

### 2026-12-28: where a point goes next, at frame rates the predictor was not built at (`pointtrack-future`); predictions before any run

**Why.** The paper shows that a state that holds distance does not fix the future when the time between frames
changes, and that one that holds speed does. That is a proof about even motion. An outside reader of the draft: a
probe that is told the gap does on the released model what our training does, so what is the training good for? The
answer that can be shown is a predictor that was built at one frame rate and is used at another, or on a stream
whose frames are not even.

**What is run** (`future.py`). A small network gets the frozen token of a moving point at frame s and a time h (2, 4 or
6 frames), and says how far and which way the point goes from s to h later. Five folds over videos, five starts of
every network, errors averaged over them. `one`: fitted at a gap of 4 frames and told nothing. `told`: fitted at every
gap and told which. `still`: on the token of the last frame twice, for what the look and the drift give. `skill`: 1
less the error over that of saying nothing moves. **`cost`: `told` less `one`**, what a predictor loses at a frame rate
it was not built at; the claim is on this, since an encoder that is only better has more skill at every gap. Two
references from the tracks alone. RoboTAP every 12th frame decides; DAVIS is beside it. Two layouts: pairs, and the end
of clips of 4 frames whose older gaps are uneven (`--layout past --past-stride 0`). The released LeVJEPA, D10 (both
seeds) and the last weights of D11; V-JEPA 2.1 and `w14`.

**Reviewed once before any run**, and changed for it: one start of the network alone moved the skill by up to 0.08
on 30 videos; the difference in skill did not test the claim; a state with no motion read as one of speed; the
rival put right by hand was a weak one (it multiplies noise), and `told` is the fair one; the tokens were not kept.
No leak and no wrong unit or sign was found.

**Predictions**, RoboTAP; the odds are my own.
- **158.** The tracks alone (`--tracks-only`): at a gap of 1 frame the reference of distance is under that of speed by
  0.10 or more. (8 in 10.) If not, these tracks cannot show it, and no encoder is run. (The reference of speed is the
  move of the quarter second before, carried on. As first written it was the move over the gap shown, which over one
  frame is mostly the hand of who drew the track; found on made-up tracks and changed before any run.)
- **159.** Pairs, at the gap it was fitted at: `one` is over `still` by 0.05 or more on every encoder. (8 in 10.) Where
  it is not, nothing is said of that encoder.
- **160.** Pairs, gaps of 1 and 6: the cost on D11 is under that on the released LeVJEPA, 95% interval above 0, both
  seeds (7 in 10); the same for `w14` against V-JEPA 2.1 (7 in 10).
- **161.** The end of uneven clips, last gap drawn for each row: the same as 160 for the LeVJEPA pair. (7 in 10.)
- **162.** Pairs, gaps of 1 and 6: `one` on D11 less `told` on the released model is between -0.05 and +0.05. (6 in 10.)
  Then somebody who knows the gap loses nothing by staying with the released model.
- **163.** At the gap of 4 the skill of `one` on D11 is no more than 0.05 under that on the released model. (7 in 10.)

**158 was read first, 2026-12-28 (no encoder; every number is of the tracks), and 160 and 162 were changed for it
before any encoder was run.** Skill at gaps of 1, 2, 4 and 6 frames, fitted at 4:

| | speed | distance |
|---|---|---|
| RoboTAP | 0.30 [0.25, 0.35] at each | 0.16, 0.27, 0.30, -0.06 |
| DAVIS | 0.21 [0.07, 0.32] at each | 0.13, 0.21, 0.21, -0.06 |

**158: met**, 0.141 at a gap of 1 frame on RoboTAP. At 2 frames the two are 0.03 apart: to foretell half of a move that
may turn is nearly as good as to foretell all of it. At 6 they are 0.36 apart: to foretell too much costs. So 2 cannot
show anything and 6 can, and 160 and 162 are asked at 1 and 6 and no longer at 1 and 2. No more than 0.30 of skill can be had
by carrying the last quarter second on; a network may find more.

**The rule.** 160 holds for the LeVJEPA pair on both seeds: it is the paper's section on prediction, with 162 and 163
in the same table, whatever they are, and it is said there that our encoder is told the times and the released one cannot be.
161 is said if it holds. 160 fails: the section is left out, the abstract says nothing of prediction, and that the
proof was not borne out is said under limitations. No other gap to fit at, no other network and no other row is
tried for a better number.

### 2026-12-24, night: one test for every model (pairs that end at the label; clips of 2, 4, 6 and 8 frames); nothing trained

**Why.** The user: the test cannot change with the model. It has. Meta's model and `w14`
were scored with pairs that start at the label, alone and at the end of a clip of 8
frames; the released LeVJEPA and D9 with pairs that end at it, D9 at 2, 4, 6 and 8
frames (§11a, "Not compared", 2026-12-22). So "holds its share in a clip" has been said
of `w14` and "loses it with four frames" of D9 from readings that are not the same.

**What is run.** One command for all, RoboTAP, every 12th frame, 256 pixels:
`run pointtrack --anchor last --layouts alone past --past-tokens 2`, then `--layouts past
--past-tokens 3` and `4`, on Meta's V-JEPA 2.1 (ViT-B), `w14` at epoch 90 and the
released LeVJEPA (ViT-L), into `$L/common`. D9 has these four lengths from this command
already (§11a, 2026-12-24, 4 and 6 frames; stage D, 2 and 8), and the command has not
changed since. The pair is read by the token of the frame the pair ends at, at the
patch that holds the point there, for every model.

**Expected, written before the run; no claim hangs on it.** Share at 2, 4 and 6 frames
apart, at every length of clip:
- Meta 0.70 or more (near 8 in 10). The released LeVJEPA 0.80 or more (near 8 in 10).
- `w14` 0.20 or under (near 7 in 10). Seen with pairs that start at the label: -0.19 to
  +0.10 alone, -0.29 to +0.02 at the end of a clip of 8. It was trained on clips of 16.
- **If `w14` does not hold at some length**, that is said, and the model with a teacher
  has the gap that D9 has.

**From here on** every model that is trained is read by this command, at these four
lengths, and no two models are set beside each other from readings that differ.

### 2026-12-24, night, later: the model without a teacher shown clips of several lengths (D10); predictions before any run

**Why.** D9 was shown two frames and never more. Read alone its token says how fast
(share 0.38, 0.31, 0.28 at 2, 4 and 6 frames apart on RoboTAP); read at the end of a
clip of 4, 6 or 8 frames it says how far again (0.76 to 0.80 at 4 and 6 frames apart;
§11a, 2026-12-24). `w14` was trained on clips of 16 frames. The user (2026-12-24,
night): this, and that it is one seed of a short run whose loss of tracking is not
accounted for, are the two gaps to close first, and the model without a teacher is to
be brought to where `w14` is, read by the same test.

**The user's point on tubelets, and what follows from it.** V-JEPA 2.1 makes one
token of every two frames. In every reading of Meta's model and of `w14`, alone or at
the end of a clip, the pair that is measured lay inside one such token: the move is
in the token before any attention. LeVJEPA makes a token of every frame, so its
motion is got by attention in every reading, with two frames as with eight. Two
things follow. D9's fall with four frames is not a step from one level to the other:
it is the same level with more frames to attend to, which it was never shown; that
is what D10 changes. And `w14` has never been asked for the speed of a move that
lies between two of its tokens. A reading that asks it (each frame shown twice, so
that the move lies only between tokens) is not built; what `w14` is to be told of
the time there has to be settled first, and it is designed once the common test is
read.

**What D10 is.** D9 with one thing changed. The drawn view is L frames, k apart,
that END at frame s, with L drawn for each batch from 2, 3, 4, 6 and 8 (one length a
batch, so that a batch stacks), and the encoder is told the seconds between them. The
reference view stays the two frames (s - r, s) and the later frame stays s + h. Every
term is D9's, on the tokens of frame s. The rate term then asks that the token of
frame s be the same whether one frame was seen before it or seven. These are the
clips the common test feeds a model with a token a frame: frames evenly k apart that
end at the label. `app/rate_views/stage_d.py` (`--arm D10`, `--lengths`,
`--start-from`) and `app/rate_views/video.py`. D1, D5, D8 and D9 give the numbers
they gave, to the last bit: 8 updates each on the small model, on rendered frames and
through the loader of a list of videos, under the last commit's code and under this
one, every loss and the saved weights the same. A view of two frames is picked as it
was (held against a copy of the old picker in the tests). That is with a stand-in for
the decoder. With decord the frames of an example are now asked for once each and in
the order they lie in the video: the same frames if decord gives the frame asked for
whatever the order, which one command on the server checks before the cost run.

**Where what is trained on and what the test feeds are not the same** (an independent
review, before any run; none of it is new with D10 but the third):
- The gaps. The test reads pairs 1, 2, 4 and 6 frames apart, as many of each. Training
  draws the gap evenly in the logarithm of seconds, as D9's did: at 24 frames a second
  6 frames is drawn in about 1 example in 20, and 3 or 5, which are never read, in
  about 3 in 10.
- The picture. The test feeds the centre square of the whole frame at 256 pixels;
  training a random crop, mirrored half the time, at 224.
- The lengths. Training also shows 3 frames.
- The time. The test counts from the first frame of a clip, training from the last;
  only the time between frames is used, so they agree. RoboTAP's seconds are those of
  the rate the test takes it to have.
The frames, their order, which is last and the token read are the same.

**What a run can no longer do** (found by the review, mended before any run). The
folder of a run says the lengths where they are not the arm's own, and that it began
from saved weights (`-len8`, `-len2-4`, `-warm`); and a folder that holds the weights
of a run is not written into without `--overwrite`. Before this, `--arm D9 --lengths
2 4` would have written over the folder that holds D9's weights, which the screen
begins from. Every line of the log ends with the GPU memory in use and held so far,
so that a run that dies has said it; and what is held and not in use is given back
before a reading, which is another program on the same GPU.

**An outside review the user brought, 2026-12-24, before any run; what holds of it and
what was done.**
- *Does `--past-tokens 2` feed four frames to a model with a token a frame?* It does:
  four frames, evenly spaced, that end at the label (the real command is run whole on
  a stand-in in the tests and the clips it feeds are counted).
- *What an update held was still held when a reading began*: the gradient of every
  weight and the graph of the last batch, which emptying the cache cannot give back.
  They are let go now as soon as the update is made.
- *A sensitivity that is not a number passed the rule that stops a run.* It stops it
  now, in every arm, and a first reading that is not a number is refused.
- *The time told to a view of eight frames.* Only the time between one frame and the
  next is used, 0.25 s at most as with two frames, never the 1.75 s the view reaches
  back; held in a test.
- *A short video cannot give a long view with a wide gap*, and the gap is drawn again
  with the video, so that long views could be of narrower gaps than was drawn for.
  Every example now says how many videos gave way to it, the run counts them by
  length of view, and the count is read in the cost run before anything is said of
  the gaps of long views.
- *The first batch is of the longest length*, so that a run with no room for it says
  so at the first update and not hours in.
- *Frames are read once each and in the order they lie in the video* (the reference
  frame lies before the view's last but one, and is the same frame where r equals k).
- *A run begun from weights waits for nothing* unless told to: its head is trained
  and its terms are in. `--lengths` are put in order, so that one run has one folder.
- *The rate and prediction terms are also logged by length of view*: a mean over every
  length hides one that does not come down.
- **What D10 cannot show, and no line of it stands for.** The cheapest way to give
  the same token of frame s whatever came before is to attend to the frame before it
  and to nothing older. So if 118 to 120 hold, the speed is counted in time at any
  length of clip; nothing is known from it of whether more than the last two frames
  are put to use. That is the memory of the design's section 23, a part still to be
  trained.

**Not in it.** 16 frames, the length the tracking test feeds and the released model
was made for: what it costs on the GPU is not measured, and the first run below
measures it. A length held back: 3 is trained on and not tested; 2, 4, 6 and 8 are
both; whether a length never shown does as well is not asked here.

**The runs, in order; each waits for the one before.**
1. *Cost* (not measured yet): 20 updates with views of 8 frames only, then 20 with 16
   only, at D9's batch of 32, with `--freeze 0` and a reading at update 10. Read:
   seconds an update, the GPU memory in use and held, and what a reading takes. With
   the default wait the released weights would get no gradient in 20 updates and the
   optimiser would hold nothing for them, so that the memory read would be under what
   the run holds from update 900 on; and the first reading of a run is taken before
   training holds anything. It sets the batch and whether 16 goes in.
2. *Screen*: D10 begun from D9's weights at update 9,000 (seed 0), 3,000 updates, no
   wait and no ramp, read every 500 updates on 40 videos of RoboTAP, alone and at the
   end of a clip of 4 frames. Its reading at update 0 is D9's own, and the rule that
   stops a run reads the fall from there. The two readings are not on the same
   labels: with every 12th frame the lone token is read from frame 12 and the clip
   from frame 24; each is held against its own value at update 0.
3. *The run that is claimed*: D10 from the released model, D9's recipe, 9,000
   updates, seeds 0 and 1; read by the common test (2, 4, 6, 8 frames), tracking and
   `pointtrack-follow`.

**The batch, set 2026-12-25 from run 1 and before any update of D10** (figures: §11a,
"The memory of D10's views").
- Run 1 as written did not fit: 32 views of 8 frames need about 69 GB where the GPU
  has 48. What an update holds goes by the frames of its batch, 4.5 GB and 0.184 GB a
  frame, and an example of a view of L frames is L + 3 frames.
- **A batch of views of L frames has as many examples as make no more frames than
  `--batch` views of two: the whole part of 5 x batch / (L + 3), and 2 at least.** At
  D9's batch of 32: 32, 26, 22, 17 and 14 examples for 2, 3, 4, 6 and 8 frames, 153
  to 160 frames a batch, 34 GB at most by the fit. A batch of two-frame views is D9's.
- **The regulariser is weighed as in a batch of `--batch`, whatever the batch has.**
  Its weight was by the example of the batch (as in stage A), and the rate and
  prediction terms are means that do not go by the size of a batch: left so, it would
  pull 14/32 as hard in a batch of views of 8 frames as in one of two.
- **What that weight does not make even** (an independent review of this change,
  before any run). What is left of the regulariser on tokens that are Gaussian
  already goes as 1 over the examples of the batch, and so does its gradient there:
  about twice as much in a batch of 14 as in one of 32 (0.15 and 0.07 on made-up
  Gaussian tokens of a small width; at the run's width it is not measured). Far from
  Gaussian, where a run begins (0.94 to 0.97 before its weight in the rows of the
  table), value and gradient do not go by the batch, and that is what the weight was
  set for. Where D9 ended is not on record. So late in a run a batch of long views
  logs a higher regulariser than one of short views for the same tokens, and is
  noisier.
  The regulariser is logged by length of view beside the rate and prediction terms,
  so that this is seen and not taken for a length that does not come down.
- **The first batch is the one of the most frames**, not the longest view: at 32 the
  batch of two-frame views (160 frames; 153 to 156 for the others). It is the frames
  that an update holds by. A run that waits 900 updates before it trains the released
  weights holds less until then, as before; what five lengths in turn hold together
  is not measured, and the screen's log gives it on every line.
- What this makes of the design: a length is still drawn evenly by the batch, so by
  the example the mix is 29, 23, 20, 15 and 13 in a hundred for 2, 3, 4, 6 and 8
  frames, and by the frame about even. Predictions 118 to 124 and the rule stand as
  they were written.
- 16 frames fit by the same rule (a batch of 8: 32.7 GB, 3.13 s an update, measured).
  They are not put into D10, whose lengths and predictions were written for 2 to 8.
- A reading takes 12.6 minutes. The screen keeps one every 500 updates, since 124 is
  read from them; run 3 is read every 1,000 (D9 was read every 500), so that the rule
  that stops a run sees a fall up to 1,000 updates later than it would have.
- By these figures an update of D10 takes about 2.1 s (worked out from the seconds
  measured an example at each length, 3 frames by the lengths beside it; not
  measured), where D9's takes 1.95.

**Predictions** for run 3, each seed, on RoboTAP by the common test. A size is a guide
(the user's ruling of 2026-12-24): a miss by a hair is given as its figure.
- **118.** At the end of clips of 4, 6 and 8 frames the share at 4 and 6 frames apart
  is 0.50 or under (D9: 0.76 to 0.80; the released model: 1.0 or more). Near 6 in 10.
- **119.** The lone token keeps it: share at 2, 4 and 6 frames apart 0.50 or under
  (D9: 0.38, 0.31, 0.28). Near 7 in 10.
- **120.** The token says the same whatever came before: at 4 and 6 frames apart the
  share at 4, 6 and 8 frames is within 0.15 of the lone token's. Near 5 in 10.
- **121.** The motion is not dropped: at every length, and at 2, 4 and 6 frames apart,
  sensitivity is no more than 0.15 under the released model's at that length (the
  common test gives the released model's). Near 7 in 10.
- **122.** Tracking is no worse than D9's 53.5 (released 57.7). Near 6 in 10. Why D9
  lost 4.2 is not known; the tracking test feeds clips of 16 frames, which neither D9
  nor D10 is shown. No rule hangs on it.
- **123.** The two seeds agree: their shares are within 0.10 of each other at every
  length. Near 6 in 10.

For the screen (run 2), on its own readings:
- **124.** By update 3,000 the share at the end of a clip of 4 frames, at 4 and 6
  frames apart, is under its value at update 0 by 0.20 or more, and the lone token's
  is over its value at update 0 by 0.10 at most. Near 6 in 10.

**The rule.**
- *Screen.* 124 holds: run 3 is begun. The share at the end of a clip does not fall
  (by under 0.05): run 3 is not begun, and how the rate term goes for long views is
  read first. Between the two: run 3 is begun and this is said.
- *Run 3.* 118, 119 and 121 hold on both seeds: the model without a teacher is where
  `w14` is on this test; next are the reading across tokens for `w14`, views of 16
  frames, and the step on real video (`pointtrack-ahead`). 118 fails where 124 held:
  one thing is changed, a longer run or a heavier rate term. 119 fails: the long
  views took the two-frame behaviour away, and more of the batches are given two
  frames. 121 fails: the motion was dropped (failure F1), which the run's own stop
  rule is there for.

### 2026-12-25: the common test by how far the point moves (`pointtrack-distance`); no encoder, nothing trained; predictions before any output

**Why.** The common test gives one share for a readout over all its labels. A share
of 0.3 can be a token that is part way to a speed for every point, or one that is a
speed for some points and a distance for the rest. And a token can see a motion two
ways: a move under a patch stays inside the token, a move over a patch takes the
content to another token. If these are two cases to the model, what it does when the
pair changes goes by how far the point is seen to move between the two frames and not
by the time between them: the same point is under a patch at 1 frame apart and over
it at 6. The user asked on 2026-12-25 whether one geometry serves the whole problem;
this is the reading that can say, and it is made before D10 is scored so that D10
needs no second run.

**Written five times, after four reviews and before any output.** The reading
was first built this morning against an even speed: a part's "response" was how far
the answer moves per octave of the pair, over the sensitivity, with 1 a distance and
0 a speed, and predictions 125 to 130 were written on that. An independent review of
the code, before the command had been run on any model's rows, found no fault in the
arithmetic and two faults in what the numbers mean; I checked the first with a
calculation of my own (10% of frames standing still: a perfect code of the distance
reads 0.94 in the slowest part and 1.26 in the fastest from 1 to 2 frames, where it
reads 1.00 in every part at an even speed).
1. The parts are cut by the label, which is the move over 6 frames. A real point does
   not move evenly, so among points with a short label the move over 1 frame is more
   than a sixth of it and among points with a long one less. A perfect code of the
   distance then has no response of 1 in every part, nor a perfect code of the speed
   one of 0, nor either a difference of 0 between parts. 126, 127 and 128 (a) as
   first written could be met or failed by that alone.
2. "The same move shown, twice the time" is the difference between two steps on the
   same points less the difference between two parts at one step. A token that goes
   by the point's own speed, and not by the move shown, gives it a value inside the
   0.15 allowed. The rule of 128 could not tell the two apart.

A second review, of the reading rebuilt against perfect codes, found the arithmetic
and the moves the command rebuilds right, and three faults in what was concluded from
them. I repeated each on tokens made up so that the place of every row is known.
3. The two comparisons lie different numbers of octaves apart (the fastest part from
   the slowest, 3.9; a longer gap, 0.8) and had thresholds that did not go by that. A
   token that goes by the move shown and one that goes by the point's own speed, each
   by 0.08 an octave, got the same verdict, "by the point".
4. "Both fail: every point alike" was said of a token that is a distance for 30% of the
   points and a speed for the rest, which is the very question of this entry; and the
   margin for looks was taken off both ways where looks can only push one way.
5. The place is the share of the way only where the readout is straight in what the
   token says. A token whose features bend, with one share for every point, showed 0.26
   between the slowest and the fastest part.

A third check, of the mends, found what is computed right and the rule as worded still
wrong in three cases.
6. "The first less the second leaves out 0" did not say in which of the four readings,
   nor with what sign, and at one end it does for every token there is.
7. An error of the annotation (0.75 px) moves the place of every token, from 2 to 4
   frames more than from 4 to 6, and so made a trend by the gap where there was none.
8. Where the two forms of a trend disagreed the rule said "no trend", and then "alike".

A rule in words had been wrong three times, so **the rule is now in the code**
(`pointtrack.what_it_goes_by`): it has one meaning, is tested, and its sentence is
printed under every reading ("SAYS").

An outside review the user brought (2026-12-25) read that code. I repeated its cases on
tokens made up, and three of its points were faults.
9. A trend had to be the same with the controls' taken off and without. With an error of
   the annotation of 0.5 px no token could then be said to have no trend: 0.3 for every
   point, a speed, and a control against itself all came out "not read".
10. A distance for every point whose readout answers by more for some points than for
    others (gains of 0.5 to 1.5) was called a mix: covariance 0.12 where 0.05 was asked.
11. The interval of a difference of two models was the two intervals added up. They are
    read on the same labels, and are now resampled together.
One more came of the repeat: the controls' trend was taken off all four readings, from
one form of theirs. It is that of a token that reads the move, so it is taken off form by
form, all of it where nothing in the token is looks and none where all that can be is.

The sizes were set by judgement, and three (that two trends lie 0.10 apart to be told
from each other, and the two mean places between which a mix is read) after they were
seen to be needed on tokens made up. On 76 cases drawn anew after that, with other
tracks and other noise, the code said nothing that is not so.

Nothing was run on a model's rows between the five wordings, and none was committed.
What follows is the fifth, and is the one that counts.

**What is read** (`pointtrack.by_distance`, `run pointtrack-distance`). The rows
every `pointtrack` run saves (`..._rows.npz`: for every label the answer of the
readout fitted at each pair, at every pair), and the tracks the run was made on. No
encoder, no GPU. The size of the square, the frame the pairs share and the order of
a point are read from the run's `.json` beside its rows; the rows are refused unless
the tracks give their labels back to 0.001 px. The command writes
`..._bydistance.json` beside the rows and changes no other file. No other command is
changed.
- **Two perfect codes on the same rows** (`reference_predictions`). For every row
  the tracks give how far the point moved between the two frames of each pair. A
  code of that distance, and the same code rescaled to 0.25 s (a speed), are given
  readouts fitted and scored on the model's own rows and folds, as `run reference`
  does on its own. These are what a perfect token of each kind answers on these very
  points, uneven as they move.
- **Place** of a row, at a step: (model less the speed code) over (distance code
  less the speed code), each being how far its answer moves between the two pairs,
  in octaves per octave of the pair, over its sensitivity. 1 where the model does
  what a perfect code of the distance does on that row, 0 where it does what a
  perfect code of the speed does, under 0 a correction too far. A code of the
  distance, of the speed, or one any share of the way between them, with noise of
  its own, has that share as its place in every part and at every step, however
  unevenly the points move (tested).
- The rows of a readout are put in parts by the label, at 4, 8, 16 and 32 px in
  0.25 s: the same parts for every model. A part of fewer than 300 rows, or from
  fewer than 20 videos, or from fewer than 3 in any fold, is given and not read (the
  intervals resample videos, and are too narrow over a few: the reviews measured 25%
  coverage with one fast video a fold, 91% with three or more, and 69% with 20 videos
  dealt 1, 1, 2, 6 and 10 to the folds).
- Steps: from 1 to 2 frames apart, 2 to 4, 4 to 6. Beside each part and step: how far
  the point is shown to move between the two frames if its speed were even, in
  patches (a guide); the part's own sensitivity; and what the two perfect codes
  themselves do there, which is how uneven the points of that part are.
- **The same points, a longer gap**: in a part, the place at a step less the place
  at the step before, row by row.
- **The same pair, other points**: the place of a part less that of the part an
  octave slower, and of the fastest part read less the slowest, inside a fold and
  averaged over folds (each fold has a readout of its own), with how many octaves
  lie between the two.
- "The same move shown, twice the time": a part from 2 to 4 frames less the next from
  1 to 2. 0 where the place goes by the move shown.
- Beside every difference, **the distance code's own**: the same difference for the
  perfect code of the distance (see the first point below).
- The text gives the readout fitted at 6 frames, where both perfect codes are
  answered exactly; the others are in the file.

**The numbers the questions are answered by.** The parts and the steps above are there
to be looked at. The questions are answered over all rows of 8 px and more and the
steps from 2 to 6 frames together: a readout fitted at 6 frames has seen no move under
2 px, and a point of 8 px is shown 2.7 px at 2 frames, so none of these answers is
asked about a move shorter than the readout was fitted on.
- **By the point**: how the place changes per octave of the point's own speed (least
  squares over rows, inside folds). **By the gap**: per octave of the gap, inside
  rows. **The first less the second.** A token that goes by the point's speed has the
  first alone; by the time between the frames, the second alone; by the move shown,
  both and alike, so that their difference is 0.
- Each is given **at the two ends of what looks can do**: a token of which a share c
  is looks has its differences moved by minus c times the distance code's own, c
  between 0 and 1 and not known; so as it is (c = 0), and with the distance code's own
  added (c = 1).
- Each is given **as answered and straightened**. The readout's own answers at its own
  pair, against the label, give the curve it bends along (a line with seven knots, one
  curve for all folds, a constant for each); every answer is put back along that curve.
- **A trend is there** if in all four readings (both forms, both ends) it has one sign,
  is as large as asked, and its interval leaves out 0. Otherwise the code says which:
  "looks" (there as it is, and not with looks added), "bends" (there in one form and not
  in the other), or "none". The first two are not "no trend": that trend is not read.
- **What two models held to be a distance agree on is taken off** (`--control`). An
  error of the annotation moves the place of every token that reads the move alike, and
  a distance for every point has no trend of its own. So the mean of the controls' trends
  is taken off, form by form, resampled with the token's. Both controls see the same
  annotation: where their own trends differ by as much as a trend has to be (0.05 by the
  point, 0.10 by the gap) that is a model's own and no error of the annotation, and the
  trend is not read ("controls differ"). This is also the guard against a control being
  the model that D9 was trained from. With one control, or none, the sentence says so.
  What is left once theirs is taken off is printed whatever the rule says.
- **Two trends are told from each other** if they lie 0.10 an octave or more apart in all
  four readings, of one sign, with 0 left out, and if the controls agree on that
  difference as closely (they can agree on each trend and not on the difference).
- **Alike or mixed**: the covariance over rows, inside a fold and a part, of a row's
  place from 1 to 2 frames and from 4 to 6, two readings with no answer in common. 0 if
  every point has the same place. If every point is wholly a distance or wholly a
  speed it is m (1 - m), m the mean place, whatever sorts them; that is printed beside
  it, and the distance code's own. "Mixed" if it is a third of that or more, and 0.05 or
  more, with an interval over 0, once the distance code's own is taken off where that is
  over 0 (a part of looks has it), and if m lies between 0.15 and 0.75: past those a
  third of m (1 - m) is no mark, and gains that differ from point to point give as much.
  "Alike" if its interval lies under that, at any m; else "not told".
- **Inside videos.** Fast points are often those of other videos. So the trend by the
  point, and the covariance, are given a second time with the mean of each video taken
  off. The rule does not use them; what is done next does.

**What it cannot say.**
- A token that does not see a move at all (too small, or too large) answers by what
  the thing looks like, which does not change with the pair. Such a token is not
  between the two perfect codes: where the points move evenly its place is 0, like a
  speed, and elsewhere it is 1 less what the distance code does there. So a token
  that is part distance and part looks shows a difference between two parts, or two
  steps, against the sign of the distance code's own and up to its size, with nothing
  in it going by the point or by the gap. **A difference is one only if it, and it
  plus the distance code's own, both are.** On tracks made up with stops the distance
  code's own is 0.3 between the slowest and the fastest part from 1 to 2 frames; from 8
  px up and from 2 to 6 frames it is under 0.01 an octave of the point's speed, and
  0.11 an octave of the gap. So looks can hardly make a trend by the point, and can make
  one by the gap where a longer gap raises the place, not where it lowers it. (An error
  of the annotation can make one that lowers it: that is what the control is for.)
- A low place is "no code of the distance", not "a speed", at the large end as at
  the small.
- "Goes by the move shown" and "goes by the point's own speed and by the gap, each
  by itself and equally" give the same trends. This reading cannot tell them apart.
  What could: the same videos at two sizes of the square, which changes the move in
  pixels and neither the point nor the gap (not built).
- The parts do not hold the same things: fast points are other videos and other
  objects. The differences between parts are inside folds, not inside videos.
- A mix says that points differ and not what sorts them. Whatever makes one token
  answer more to the pair than another, at both steps, counts as mix (texture, the size
  of the thing, an error of the annotation that lasts).
- The mix can miss: noise that the pairs of a point share lowers the covariance (a third
  check of the reviewer's: by 0.02 to 0.12). And its first step, from 1 to 2 frames, does
  ask about moves shorter than the readout was fitted on, for a third of the rows.
- A falling trend by the point has to be about 0.20 an octave, and a rising one by the
  gap about 0.20, before it is told from what the move shown, or looks, would do. Under
  that the sentence says that the two are not told apart, or that it is not read.
- The readouts and the sensitivity are not fitted again for the intervals: they are for
  this readout on other videos. Where the sensitivity is under 0.45 they are too narrow
  by more than a little.
- Straightening takes out a bend that is the same at every pair. A token whose features
  bend one way at 2 frames and another at 6 is not put right by it.
- An error of the annotation lifts the place of a speed at short moves (0.5 px of it:
  +0.36 in the slowest part, +0.10 and +0.08 from 8 to 32 px, at the step from 2 to 4;
  the reviewer's, on tracks made up). Levels are read from 8 px up for this.
- The step from 1 to 2 frames leans on the answers at 1 frame, where a tenth of
  RoboTAP's moving points do not move at all and the perfect codes themselves stand
  on a floor of 0.25 px.
- The part's own sensitivity is at the fitted pair, not at the pairs of the step.
  The sensitivity that a place is over is one number for the readout: a part whose
  rows lie mostly in one fold is read a little off where the folds' readouts differ.
  Intervals hold the sensitivities fixed.
- At the end of a clip the earlier frames are spaced by the pair too; the move shown
  is that between the last two.
- Two files (the lone token and the end of a clip; D9 and D10) are read side by
  side, each with its own interval; no interval is given for their difference.

**Checked.** 34 tests (`tests/probes/test_pointtrack.py`: `ByDistance`, 31, and three
of the command). On tracks made up to move unevenly, with stops, a perfect code of the
distance and one of the speed are read at 1 and at 0 in every part, at every step and
for every fitted pair, where against an even speed the same rows give a difference
between parts of over 0.15 that is none. The rule, on tokens made up whose place is known
(by the point, the move shown, the gap, two of them; a step at a patch; mixes; looks;
features that bend; gains that differ by point and by video; speeds that drift; controls
that differ; an error of the annotation of 0.25 to 1 px; noise of 0.1 to 0.4 octaves): on
86 it was made with, and on 76 of them drawn anew with other tracks and noise after it
was settled, it says what each is, or that it is not told or not read, and nothing that is
not so. At an error of 1 px it mostly says that it is not read: as answered nothing is
left of the error (0.00 an octave of the gap), and straightened something is (0.15 to
0.18), because the curve is fitted to a label that has the error in it and is steeper at
its short end, where a distance's answers at 2 frames fall and a speed's do not (the
outside reviewer's account, repeated here). The derivation of what is taken off, and
where, was checked by that reviewer. It holds for controls that are not part looks; with
a quarter of looks in both 0.03 to 0.04 more is left. The numbers of a part, the
trends and the covariance are worked out again from the rows; intervals are those of
videos and not of rows; a model less itself is 0 to the last draw. The command, on videos
of a moving dot with stand-in encoders: the moves it hands on are those of the tracks for
every layout, for pairs that start at the label and pairs that end at it, with dots that
speed up and slow down; an encoder of the distance is placed at 1 and one of the speed at
0; tracks that are not the run's, or are the run's but for one video, or read from the
wrong end, are refused. 310 planted faults, all caught (some at the second try, after a
test was added). The change is additions only. On rows made up at the size of the server's
(37,517 rows, 265 videos, one layout) it takes 7.6 s on the laptop (measured; the server's
files not measured).

**What it is run on.** The RoboTAP rows of the common test (commit `609b170`): Meta's
ViT-B, `w14` at epoch 90, the released LeVJEPA and D9; the lone token and the end of a
clip of 4 frames; the readout fitted at 6 frames. Then D10 when it is scored.

**Predictions**, the fifth wording, before any output. A size is a guide. The
readout fitted at 6 frames; "the parts from 8 px" are the three of 8 to 16, 16 to 32
and 32 px and over, where they are read; levels at the steps from 2 to 4 and from 4 to
6 frames; what a token goes by is what the code says, with Meta's model and the released
LeVJEPA as controls.
- **125.** The two controls, lone token: place 0.70 or more at both steps in the parts
  from 8 px. Near 7 in 10. And they agree on their own trends well enough for both to be
  read in the others (0.05 by the point, 0.10 by the gap, in both forms). Near 5 in 10:
  the one has tokens of two frames, the other of one.
- **126.** The same two see small moves less well: from 1 to 2 frames the fastest part
  read is over the slowest read by 0.15 or more, as it is and with the distance code's
  own added, each with an interval over 0; at the readout fitted at 1 frame, which has
  seen such moves, and not at that fitted at 6 alone (`--fitted 1 6`). Near 4 in 10. The
  least sure of these.
- **127.** `w14` is a speed for every point, not on average: place 0.25 or under in
  every part from 8 px, at both steps, lone token. Near 6 in 10. (Its mean place is near
  0, where a mix is not read.)
- **128.** D9's lone token (share 0.28 to 0.38), the question itself.
  (a) It is said to go by the point's speed, alone or among others. Near 4 in 10.
  (b) By the gap, alone or among others. Near 2 in 10.
  (c) "Mixed". Near 5 in 10.
  That (a) or (b) is not read, for one of the reasons above: near 4 in 10.
  Which way (a) and (b) go is not predicted.
- **129.** D9's return to a distance at the end of a clip of 4 frames (share 0.76 to
  0.80 against 0.28 to 0.31 alone) is in every part: in the parts from 8 px, at both
  steps, the place at the end of the clip is over the lone token's by 0.20 or more, and
  the two intervals do not meet. Near 6 in 10.
- **130.** D10, if 118 holds: its gain is not a mean of points that are a speed and
  points that are a distance. At the end of a clip of 4 frames the place is 0.60 or
  under in the parts from 8 px, at both steps, and it is not "mixed". Near 5 in 10.

**The rule**: what the code says, and what is looked at next. Nothing is trained or
stopped by it.

| The code says it goes by | Looked at next |
|---|---|
| neither, points alike | Part way for every point from 8 px up. That rules out two cases by speed or by the patch; it does not say whether the run is too short or the loss is met some other way. Before a longer run: is the rate term on patches that move still falling, and has the map shrunk the direction the motion is read from? (The lone token of D10 had hardly moved after 2,000 more updates, which speaks against length alone) |
| neither, points differ | Which videos and points lie on each side, before anything is trained |
| the point's own speed | First the same trend inside videos: if it is gone there, it is one between videos. If it holds, the rate term is read by the speed of its examples |
| the gap | The gaps a run is trained on are read against the steps |
| the move shown (or both, each by itself and equally) | The reading at two sizes of the square is built; a model that treats a move under a patch and one over it as two cases is designed on paper only after it |
| the point and the gap, or the two in opposite ways | Both of the lines for the point and for the gap |
| one of them "or the move shown" | The reading at two sizes of the square, which tells them apart |
| not read | Nothing is trained on it. As a lead only: "controls differ", the token less each control by itself; "bends", the straightened form alone; "looks", what is left less the controls |

"Points differ" is read beside each of these: where the token also goes by the point,
speed sorts them in part at least. If the controls are not read as a distance (place
under 0.70 from 8 px up), nothing is read of any model until that is understood.

### 2026-12-28: pictures for the paper (`pointtrack-pictures`); written before it is run

Pictures only. No number of a table and no claim comes from them, and nothing is chosen by them.

- **What is drawn.** Per encoder: the speed the test's own probe reads from every patch of a scene at gaps of 1, 2, 4 and
  6 frames; the tokens of the still frame as colours (first three directions of their variance); and the motion part of
  the tokens of up to 3,000 points at each gap (the token less that of the last frame shown twice), along its first two
  directions of variance.
- **Which scenes.** Six of RoboTAP and six of DAVIS, of different videos, drawn with seed 0; the same for every encoder.
  All six are shown in the appendix, the poor ones too. The scene in the main text is the one drawn on 2026-12-16 with
  seed 0 (`shoe_black-sawyer_camera2_rgb_img`, frame 180). It stays, whatever the others look like.
- **Which encoders.** V-JEPA 2.1 and `w14`; LeVJEPA and the final D11, seed 0.
- **What is expected.** The cloud of a released encoder widens with the gap, about as the distance does; that of ours
  widens less, and `w14` is a little wider at short gaps, as its share is under 0. If D11's cloud widens like LeVJEPA's,
  the caption says so.
- **After an independent review of the code, the same day, before any run.** (1) An encoder that is told the time adds one
  vector to every token of a gap. The first drawing measured a cloud from one middle for all gaps, so that vector could make
  a code of distance look like one of speed, for our models alone. A cloud is now measured from the mean of its own gap, for
  every encoder, and how far that mean moves is given beside it. (2) The scale of a row is taken over all its gaps. (3) The
  tokens kept are compared with fresh ones, and refused if they are not this encoder's. (4) The colours of the still tokens
  are made at 512 px, where the tests are at 256: said in the caption. V-JEPA and LeVJEPA were trained at other sizes, so
  that picture compares each with what was trained from it, and not the two with each other.
- **What a picture cannot show.** The probe is fitted on moving points only: what it says of a still wall means nothing.
  Two directions hold a part of the variance; the caption gives how much.

### 2026-12-28, last: false timestamps on the final D11 (`pointtrack --false-clock`), with predictions before the run

**Why.** A low share says that the answer does not move with the gap. It does not say that the time told is what the encoder
uses. The paper has this test for `w14` and, for view agreement, for D9 alone (0.58, 0.58, 0.60 at 2, 4 and 6 frames), which is
not the model the paper is about.

**What is run.** D11 without covers, update 9,000, seeds 0 and 1; RoboTAP, every 12th frame, lone tokens, pairs that end at the
label (`--anchor last`), as D9 was. The pairs counted are 2, 4 and 6 frames; 1 is given. No code is new. It is run after the
scoring of D11 and before the side experiment with covers.

**Predictions.** What is known: at update 8,000 seed 0 has a share of 0.21, 0.28 and 0.22 on the 40 videos read on the way.
- **164.** 0.50 or more at 2, 4 and 6 frames, both seeds. (8 in 10.)
- **165.** 0.75 or more at 2, 4 and 6 frames, both seeds. (2 in 10.)
- **166.** Over D9 at 2, 4 and 6 frames, both seeds. (6 in 10.)
- **167.** The seeds within 0.10 of each other at 2, 4 and 6 frames. (7 in 10.)

**The rule for the words.** 165 holds: "the encoder computes speed from the time that it is given". 164 holds and 165 does not:
"it does so in part". 164 fails: "it mostly does not", and the paper says that the low gap dependence then has some other
reason, which is not known. In every case all three numbers of both seeds are given, and D9's leave the main text.

### 2026-12-29: Perception Test is opened; what is run and what is expected, written before anything is read on it

The seal ends as was written on 2026-12-27: the last weights of D11, both seeds, are fixed (update 9,000, no covers). No model
has been run on this set. Known of it: one picture of one video, looked at for the reader.

**What is run, once.** `perception.py` writes the 73 videos of `valid`, the first 300 frames of each, short side 256; a video
that is not at 30 frames a second is left out and named. Then `pointtrack --fps 30 --pairs 1 2 4 7 --label-frames 7 --every 6
--anchor last --layouts alone past --past-tokens 2` for seven encoders: the released LeVJEPA, D10 and D11 (seeds 0 and 1),
V-JEPA 2.1 and `w14` at epoch 90. 7 frames are 0.233 s. Fewer than 5,000 moving labels: `--every 3`, then 1, by that count
alone and before any encoder is run. Nothing else is changed, and nothing is run again for a better number. V-JEPA 2.1 and
`w14` were not named on 2026-12-27; they are added here, before the opening, since the paper is on both pairs.

**The chain was tried on made-up videos at 30 a second whose truth is known** (reader, labels, times told, probe, share): a
code of distance reads 1.00 and a code of speed 0.01, alone and at the end of 4 frames, and the times told are 1, 2, 4 and 7
thirtieths of a second.

**Predictions.** 157 stands as it was written (lone share of D11 at 2, 4 and 7 frames 0.50 or less, and under the released
model's by 0.30 or more; both seeds). Knowing D11 on RoboTAP and DAVIS now, I would give it 8 in 10; it was 6.
- **168.** The end of clips of 4 frames: the same as 157. (7 in 10.)
- **169.** V-JEPA 2.1 0.70 or more, alone, at 2, 4 and 7; `w14` nearer to 0 than V-JEPA 2.1 by 0.30 or more at each. (7 in 10.)
- **170.** `w14` under 0 at 2 and 4 frames, alone: it goes too far here too. (7 in 10.)
- **171.** Sensitivity of D11 no more than 0.10 under the released model's at 2, 4 and 7, alone. (5 in 10: it holds on RoboTAP and
  not on DAVIS.)

**The rule.** All seven rows go into the paper with their intervals, whatever they are. 157 holds: "it holds on a third set
that no choice was made on". 157 fails: the paper says that it does not hold there, in the abstract too. D10 is in the
protocol and in the appendix.

### 2026-12-29: a third seed of the final model, with predictions before the run

D11 without covers, seed 2, 9,000 updates, the code and the command of seeds 0 and 1 (commit `eecc4bb`); then the common test on
RoboTAP and DAVIS, clips of 2, 4, 6 and 8, as for them (commit `072f1ef`). It is not run on Perception Test: the seven encoders
of that opening were named before it.

- **172.** The share at every length and probe within 0.06 of the mean of seeds 0 and 1, both sets. (8 in 10.)
- **173.** Tracking 60.5 to 62.5. (8 in 10.)
- **174.** Sensitivity within 0.05 of their mean at every length and probe. (8 in 10.)

**The rule.** The tables give all three seeds, whatever the third is. No seed is left out and none is added after it.

### 2026-12-29: is it the data, and had it stopped improving? Two readings and one short run, with predictions

**Why.** The final D11 was trained on 7,376 videos, 8 of the parts SA-V comes in and about 15% of its training set, all at 24
frames a second. The paper wants to say that more data is the first thing to try. Nothing we have shows it. And the readings on the way
that say D11 had stopped improving are on the 40 videos that flatter it.

**What is run**, after seed 2. The code of the other seeds (`eecc4bb`), D11 without covers, seed 0.
- One part: the same run on `sav_000` alone (919 videos), with the schedule of 9,000 updates, stopped at 3,000 (`--steps 9000
  --pause-at 3000`), so that it differs from seed 0 at update 3,000 in the videos alone.
- The common test (pairs, and the end of clips of 4 frames; RoboTAP over all 265 videos and DAVIS) on: one part at 3,000; all
  8 parts at 3,000 and at 6,000 (saved). At 9,000 it has been read.

**Predictions.** Share and sensitivity as means over 2, 4 and 6 frames apart, alone. One run each; two seeds of D11 were at most 0.04
apart, so 0.05 is asked.
- **175.** RoboTAP: the share with one part is 0.05 or more over that with 8, at 3,000. (4 in 10.)
- **176.** DAVIS: the same. (4 in 10.)
- **177.** DAVIS: the sensitivity with one part is 0.03 or more under that with 8. (4 in 10.)
- **178.** RoboTAP: the share with 8 parts at 3,000 and at 6,000 is within 0.05 of that at 9,000. (7 in 10.)

**The rule for the words.** 175 or 176 holds: the paper gives both numbers and says that they suggest more data would help.
Neither holds: it says that between 919 and 7,376 videos no difference was found, and data is no longer called the first thing to try. 178
holds: "longer training on the same videos did not help"; fails: the paper says which way it goes. Nothing here changes the
final model.

### 2026-12-29: what a review of the draft asks for, with predictions before any of it is run

A review of the paper the user brought. Checked against the code and the saved numbers, claim by claim. **Holds:** the teacher's
targets look ahead, so the prediction result of `w14` does not show that speed helps; no run on real video leaves the agreement out; the paper said
nothing of clips with uneven gaps; the 40 videos ask for a control; the prediction test was not described well enough to repeat. **Does not hold:**
the two missing numbers (they are in the file), seeds more than 0.04 apart, 40% as a slip (0.123 of 0.205), anonymity (the
conference is single blind).

**Found while checking.** `pointtrack-future` on uneven clips was scored on 2026-12-29 and left out of the draft: the released LeVJEPA told only the
LAST gap has 0.33 of skill; D11 0.26 told the same, 0.24 fitted at one gap and told nothing. So "there is no single gap to correct for" is no answer in this test. It is in the paper now.

**From saved files, no encoder.**
- The 40 videos against the other 225 for V-JEPA 2.1, `w14`, the released LeVJEPA, D10 and D11 (the common test's rows).
- Tokens kept by `pointtrack-future`, pairs and uneven clips of 4: the share, and the error in octaves of one probe for all gaps, not
  told and told the last gap (`joint_answers`). LeVJEPA and D11 now; V-JEPA 2.1 and `w14` once their uneven clips are encoded.
- **179.** Others less the 40, mean over probes and the two lengths: larger on D11 than on the released LeVJEPA and than on `w14` by
  0.05 or more. (6 in 10.) Holds: the paper says that the gain is in part particular to those videos. Fails: that they are an
  easier part for every encoder.
- **180.** Uneven clips: the share of D11 0.45 or less at 2, 4 and 6, both seeds. (8 in 10.)
- **181.** Uneven clips, one probe for all gaps, not told: the error on D11 under that on LeVJEPA by 0.03 octaves or more, both seeds. (7 in 10.)
- **182.** Uneven clips: the error on D11 not told no more than 0.02 octaves over that on LeVJEPA told the last gap. (3 in 10.)
  Fails: the paper says that telling the probe the last gap is as good or better on uneven clips too, and gives no advantage there
  but that the user need not know the times.

**A new arm, D12: D11 without covers and without any agreement of the two views** (`stage_d.ARMS`; its only change in the code). Seed 0, the
schedule of 9,000 updates stopped at 3,000, set beside D11 without covers at 3,000: the common test on RoboTAP and DAVIS, and
`pointtrack-future` on RoboTAP for both.
- **183.** RoboTAP, alone, mean over 2, 4 and 6: the share of D12 is over D11's by 0.10 or more. (7 in 10. In the rendered world: 0.29 to 0.74
  without, 0.03 to 0.13 with.)
- **184.** Skill at the gap fitted at: D12 over D11 by 0.03 or more. (5 in 10.)
- **185.** DAVIS, alone: sensitivity of D12 over D11's by 0.03 or more. (5 in 10.)
183 holds: "the agreement term is needed". Fails: the paper says that on real video the future terms do as well without it, which would make the
simpler loss the one to recommend. 184 and 185 say whether agreement is what costs prediction and motion. One seed, 3,000 updates: said each time.

**Where the skill is lost.** At the gap it is fitted at, where time plays no part, the network has 0.32 on the released LeVJEPA and 0.24 on D11. The
older arms say at which step it goes: `pointtrack-future`, RoboTAP, pairs, on D5 (later features alone, no clock), D9 (two frames, agreement and change)
and D10 (clips of 2 to 8), all at 9,000. D10 is in the queue of 2026-12-28 and not read yet as this is written. Beside it the direction
read by `course` on the released model and D11, seed 0, also queued and not read.
- **186.** D5 is under the released model by 0.05 or more at a gap of 4. (5 in 10.) Holds: fine-tuning on this video by itself costs skill.
- **187.** D10, mean of the seeds, is within 0.03 of D11 at a gap of 4. (6 in 10.) Holds: D11's own changes (looks held, agreement of raw
  tokens, longer uneven gaps) are not what costs it.
- **188.** Direction, points of 8 px or more: D11 off by 3 degrees or more over the released model at 6 frames. (5 in 10.)
What is said is the table, step by step; a step is named as the cause only where the skill falls by 0.03 or more at it.

### 2026-12-29: a teacher that sees nothing of what comes (D13), and Perception Test held back for it; written before any run

**Why.** A second review the user brought. Its main charge holds: with the gap known, LeVJEPA whose predictor is told it has more skill than D11
(0.33 against 0.26 on uneven clips), so D11 costs what it was to give; and `w14`, which does not lose so, was taught to look ahead. The model
between the two was never made: targets from the released model, frozen, whose frames END where the student's end.

**Its other charges, checked.** (1) LeVJEPA is told the time at its input alone and its rotary position still counts frames: true (`timed.py`), and named there as
the one way tried. (2) In D11 motion can be made small in the raw tokens and large again by the map: true, and why its size is logged (`motion.py`). It
is not what made it small: at 9,000 updates motion was at 0.65 of its first size in D11 and at 0.65 and 0.64 in D10, which asks no agreement of raw tokens. (3) The
encoder's rate is a tenth of the head's: true. (4) That a very short last gap defeats somebody who is told it: not so here. Told the last gap, the
released model has its best skill, 0.35, where that gap is one frame.

**D13** (`stage_d.ARMS`). The encoder is shown D11's drawn views (2 to 8 frames, uneven, times told). Its raw tokens of the last frame s are to be those
that the released model gives s at the end of the two frames (s - 1/8 s, s): 3 frames at 24 a second, the whole number nearest to its own step of 1/7.5 s. "looks" and "moving" as in D11. No agreement of its own views, no
prediction, no difference, no regulariser, and no map: what is asked is asked of the tokens that are tested. With no head to train first, the released
weights are trained from the first update (`--freeze 0 --ramp 0`), where D11 waits 900; found by an outside review of the code, as three smaller faults were,
all mended before any run: D12 listed "moving", which weighs nothing in it, and it is taken out there; D13 without "looks" lost its teacher; and the folders of both
said that they left out what they never had.

**The trial.** Seed 0, the schedule of 9,000 updates stopped at 3,000. Then the common test (pairs, and the end of clips of 4; RoboTAP and DAVIS) and
`pointtrack-future` (RoboTAP, pairs).
- **189.** RoboTAP, alone, share, mean over 2, 4 and 6: 0.40 or less. (5 in 10. The clock reaches the model at its input alone.)
- **190.** Skill, `one`, at the gap fitted at (4): 0.28 or more. (6 in 10. Released 0.32, D11 0.24.)
- **191.** DAVIS, alone, sensitivity, mean over 2, 4 and 6: within 0.05 of the released model's 0.63. (6 in 10. D11 0.52.)
- **192.** No share under -0.20 on DAVIS, alone: it does not go too far as `w14` does. (7 in 10.)

**The rule.** 189 and 190 both hold: two seeds are run to 9,000 and scored as D11 was, and D13 is the paper's model for LeVJEPA; D11 stays in the paper as
the version without a teacher, with what it costs. Either fails: D11 stays as it is, the trial is given in the appendix with its numbers, and no other new
model is made for this paper. In no case is a weight or a setting of D13 changed and tried again.

**Added on 2026-12-29 at 16:00, while D13 trains and before any score of it: direction is made part of the rule.** D11 was found to have lost direction, and neither 189 nor 190 looks for it
by itself.
- **193.** RoboTAP, pairs, points of 8 px or more, direction off by (median): 12.0 degrees or less at 6 frames, and 18.0 or less at 1. (5 in 10. LeVJEPA 9.7 and 16.0, D10 12.7 and 17.0, D11 15.3 and 22.2.)
D13 goes on only if 189, 190 **and** 193 hold.

**What its loss rewards, tried on made-up tokens.** Give the encoder the right answer, let the two views differ a little as real ones do, and make the motion part of its tokens smaller or turn it. D11's
agreement of raw tokens falls the whole way to nothing as motion goes to nothing, and asks nothing for a turn that both views share. D13's loss is 3.8 times as high with no motion and 8 times with the wrong
direction; it is lowest at 0.8 of the size, since a square error pays for caution where the answer is not certain. So what blurred D11 is not in it; that it is sharp on real video is what the trial is to say.

**What it does not mend:** the time still comes in at the input alone, as in every LeVJEPA arm, while its attention goes on counting frames. `w14` has the seconds in the rotary position as well. It had the same learning
rate for its encoder (2e-5) and was at a share of -0.17 to -0.01 after 9,000 updates, where D9 to D11 stop at about 0.33: so it is this, and not the rate or the number of updates, that is named as the next thing. If D13 does
not pass in full, one more arm is run, once (D14): D13 with the seconds in LeVJEPA's rotary position along time too, and nothing else changed. The same trial, the same three lines. After it no other.

**D14, built while D13 trains** (`timed.py`, `rotary`; no score of D13 seen). In every attention layer of LeVJEPA the number of the frame is replaced by the seconds to the last frame over 1/8 s, the step of the teacher's
two frames, so that at that step it is the released model to the last bit, and at any other it is not from the start. The start of a run is checked at that step. Weights saved say that they go by seconds; code that does not know it
refuses them. Tried on LeVJEPA's own attention code in float32, float16 and bfloat16.
- **194.** RoboTAP, pairs: the share of D14 (mean over 2, 4 and 6) nearer to 0 than that of D13 by 0.05 or more. (6 in 10.)
- **195.** D14 holds 189, 190 and 193. (4 in 10.)

**Perception Test is held back** until this is decided, so that every model of the paper is read at the one opening. Nothing has been run on it: the job
was waiting. If D13 goes on, its two seeds are added to the seven encoders, with 157 asked of it as of D11.

### 2026-12-29: `w17`, `w14` with a teacher that sees nothing of what comes; predictions and rule before any run

**Why.** The pair that the frozen encoder is given for a token of `w14` begins at the token's first frame. V-JEPA 2.1 was trained on such pairs, so it was taken over
as it was (`CANONICAL_TARGETS_DESIGN.md`), and what follows from it was seen only when prediction was measured (§11a, 2026-12-28): for a token whose frames are
k < 6 frames apart, the teacher's second frame comes 6 - k frames after all that the student is shown there. So `w14` was also taught to foretell, and its lead in prediction cannot be put down
to speed. It is the fault that D13 mends for LeVJEPA.

**What is changed** (`data.canonical_anchor: last`, README §9.18). The pair ENDS at the token's last frame: (0.25 s before it, it). Nothing else. From the same draws the teacher
is given the same pair of frames of the video as for `w14`, and the student the end of it in place of the start. Clips at the original frame rate and still clips are as they were, and so is
the anchor on the former, where the frozen copy sees all that the student sees of the clip.

**The run.** Seed 239. As `w14` was made: 30 epochs, then the same weights on to 60 and to 90 (27,000 updates in three legs; every start draws anew). One seed, as `w14` at epoch 90 is.

**This goes beyond what was said for D13 and D14** ("after it no other"). That sentence was on LeVJEPA; `w17` is for V-JEPA 2.1 and was decided by the project owner on 2026-12-29, with
every result of `w14` known. One run, no setting tried twice.

**What is expected** (RoboTAP every 12th frame, pairs that end at the label, as in the paper; `w14` in brackets).
- **196.** Share, the mean of its sizes over probes at 2, 4 and 6: 0.25 or less. (7 in 10. `w14` 0.14.)
- **197.** DAVIS, the same number: under that of `w14` (0.38) by 0.10 or more. (5 in 10. Why `w14` goes too far there is not known.)
- **198.** Skill, `one`, at gaps of 1 and of 2: under `w14` (0.310 and 0.318) by 0.03 or more at both. (7 in 10. A part of its lead was foretelling.)
- **199.** Skill, `one`, mean over gaps of 1, 2 and 6: over V-JEPA 2.1 whose predictor is told the gap (0.202). (5 in 10.)
- **200.** Tracking on DAVIS, F0: 67.9 or more, within 1.0 of V-JEPA 2.1. (8 in 10. `w14` 68.5.)

**The rule.** 196 and 200 both hold: `w17` takes the place of `w14` in every figure and table of the paper, whatever 197, 198 and 199 say, and those are given as they come out. Either fails: `w14` stays, with
what its teacher saw said where its results are, and `w17` is given beside it. In both cases the paper says that a version came before, what its teacher saw, and what it scored. Stopped at epoch 30 only if the
share is over 0.50 there or tracking under 66.

**Result of `w17`, 2026-12-30 (commit `7171cb9`, epoch 90, one seed): all five hold, and it takes the place of `w14` in the
paper.**

| | Asked | Found | |
|---|---|---|---|
| 196, RoboTAP, share at 2, 4, 6 | mean size 0.25 or less | 0.231, 0.238, 0.282: 0.2500 | holds, by less than 0.0001 |
| 197, DAVIS, the same | 0.28 or less | 0.184, 0.179, 0.201: 0.188 | holds |
| 198, skill `one` at 1 and 2 | under `w14` by 0.03 | under by 0.061 [0.053, 0.068] and 0.051 [0.043, 0.058] | holds |
| 199, skill `one`, mean over 1, 2, 6 | over 0.202 | 0.249, 0.267, 0.216: 0.244 | holds |
| 200, tracking | 67.9 or more | 68.6 | holds |

- 196 is met on the line itself; the intervals of its three numbers are about 0.015 to each side. The paper gives the numbers
  and does not lean on the limit. `w14` erred to the other side (-0.20, -0.17, 0.06).
- **Not told the gap, `w17` foretells better than V-JEPA 2.1 told it, at every gap:** by 0.047, 0.051, 0.049 and 0.027 at 1,
  2, 4 and 6 frames and by 0.043 [0.036, 0.051] over drawn gaps (0.246 for 0.203). Both told: by 0.065 [0.058, 0.072].
  Neither told: by 0.084 [0.076, 0.092].
- It is also better at the gap fitted at (0.057), where the gap plays no part. So not all of the lead is timing, and whether
  other training on the same videos would give it is not known. That is asked next.
- Against `w14`, whose teacher saw what came: under it by 0.028 [0.023, 0.034] over drawn gaps, over it at 6 frames by 0.044,
  where both teachers see the same.
- The log holds two lines of a data loader that was killed, at the end of the first and of the last leg. Every step was taken
  (26,999 is the last, counted from 0), and every command ended with 0.

### 2026-12-30: D13 is not run in full, and one more arm, D15, one model held to itself; written before any run of it

**D13 is stopped by the project owner, after its trial met every line** (§11a, 2026-12-29). What LeVJEPA is for is that it needs no teacher, and D13 has one: a frozen copy of itself. That it
has one was said when it was built; that this gives up the point of the model was not said plainly. The trial is reported as what it is, a version with a frozen copy, and not as the paper's model for LeVJEPA.
D11 is not free of a copy either: its "looks" holds single and still pictures to one. D10 has none.

**What the trial says, as we read it.** Where time plays no part D13 is as good as the released model and no better: skill at the gap fitted at 0.319 for 0.319, told the gap 0.317 for 0.321, direction at 6 frames 9.7 for 9.7
degrees. D10 has 0.287, 0.307 and 12.7. So the copy taught nothing; it kept the encoder from losing what it had. In D10 and D11 both views are given by weights that are trained and both can be pulled: the cheapest way to agree is for the clear view
to lose detail too (an outside review of 2026-12-30 reads the code the same way, and adds that what is foretold is foretold from the drawn view alone, so nothing keeps the other sharp). This is a reading that fits, not a thing shown.

**D15** (`stage_d.ARMS`, `timed.TimeInLayers`). One model held to itself, and no second network. The released weights are not trained. Beside each linear layer of the 24 blocks stands a small part, B (c(g) * A x) of width 32, that goes by g, the octaves of the gap before a
frame from the model's own step of 1/8 s, and is nothing at g = 0; the embedding of the gap at the input is made nothing there too. The encoder is shown D11's drawn views (2 to 8 frames, uneven, times told) and two frames at its own step, both
ending at s, and is to give s the same raw tokens in both; patches that move count more; one batch in six is of still clips. No other term: no prediction, no regulariser, no map. The second view cannot be pulled, since nothing that is trained acts in it.

**What it is called, and what it gives up, said before it is run.** It is not called free of a teacher. At its own step it gives what the released model gives, by how it is built, so its loss has the values and the gradients that a frozen copy would give the same
parts: the model's own untrained weights stand where D13's copy stood. There is no second network, no moving average, and nothing from outside the model, and that is what the paper says of it: one model held to itself. **D10 is the one that is free of a
teacher**, whatever comes of D15: all its weights are trained, nothing fixed is beside them, and it could in principle be trained so from the start, which D15 cannot. For single frames D15 is the released model, so tracking, which shows one frame at a time, is the released model's
57.7 and cannot gain as D11's did. A seam that is known: the reference is always of two frames, so a clip of eight at exactly 1/8 s gives the released model's tokens of eight frames, and at any other gap those of two.

**Tried on a made-up world before any run.** A model of three blocks that learned from labels to say how far a texture slid between two frames 1/8 s apart, and at no other gap; like LeVJEPA it then says a distance (gap dependence 0.90, 2.7 degrees off at its
own step). Adapted without labels, 2,500 updates, pairs at gaps of 1 to 12 frames, one seed: with the parts of D15, -0.08 and 2.7 degrees (a second seed -0.02 and 3.2); with a frozen copy and all weights trained, -0.13 and 3.6; with both views pulled, all weights trained and nothing beside it to
hold them, 0.06, but 91 degrees, which is chance, and motion at 7% of what it was. So the parts are strong enough there, and gap dependence by itself is met by a model that has lost motion, which is why 202 and 203 are in the rule. The real model is larger and its videos are not slides.

**The trial.** Twenty updates first, on the GPU and in 16 bits, by themselves: a term that is not a number, or an error, stops it there. Then seed 0, the schedule of 9,000 updates stopped at 3,000, scored as D13's, and at the end of clips of 8 frames as well.
- **201.** RoboTAP, pairs, share, mean over 2, 4 and 6: 0.35 or less. (6 in 10. D10 0.33, D13 0.27.)
- **202.** Skill, `one`, at the gap fitted at (4): 0.30 or more. (6 in 10. D10 0.287, LeVJEPA and D13 0.319.)
- **203.** RoboTAP, pairs, points of 8 px or more, direction off by (median): 12.0 degrees or less at 6 frames and 17.0 or less at 1. (6 in 10. D10 12.7 and 17.0, D13 9.7 and 14.3.)
- **204.** Tracking on DAVIS within 0.1 of the released model's 57.7. (19 in 20: anything else is a fault in the code.)
- **205.** DAVIS, pairs, sensitivity, mean over 2, 4 and 6: 0.58 or more. (6 in 10. LeVJEPA 0.63, D13 0.605.)
- **206.** RoboTAP, end of clips of 8 frames, share, mean over 2, 4 and 6: 0.45 or less. (5 in 10. D10 0.32 and 0.41, D11 0.29 and 0.32; D13 was not read there. The seam above may show here.)
- **207.** Skill, `one`, over drawn gaps: 0.27 or more. (6 in 10. D10 0.256 and 0.259, LeVJEPA 0.226, D13 0.285.) 202 says that nothing is blurred; this, that what is learned at one gap serves at others.

**The rule.** All seven hold: two seeds are run to 9,000 and scored as D11 was, and D15 is given in the paper as the best version of LeVJEPA, beside D10 as the one that is free of a teacher. (All seven: 4 in 10.) Any fails: D10 is the paper's model for LeVJEPA by itself, and the trial of D15 is
given in the appendix with its numbers. No setting of D15 is changed and tried again, and no arm comes after it. The paper says how many were tried.

*Changed before any run, on 2026-12-30, after an outside review of the code and of this rule:* 201 was 0.40; 206 and 207 were not there; 204 and 205 were predictions outside of the rule; and D15 was described as having no teacher.

### 2026-12-30, later: D16, the time between frames as one more way a view can differ; written before any run of it

**Why.** The project owner: LeVJEPA is one live model whose views all learn, and is to stay so. A teacher and a stopped gradient are what V-JEPA 2.1 is built on. D11, D13 and D15 each took something from there: a frozen copy for still pictures, one for motion, the
released weights as a reference. D10 took nothing. D16 takes nothing either: **no teacher, no copy, no fixed weights, no stopped gradient**, and tests look for each. This goes beyond "no arm comes after it", written of D15 this morning and before D15 was run: the owner decided it, and the paper says how many arms there were.

**One idea in both models.** What is said at one gap is what is to be said at every gap. V-JEPA 2.1 learns it from its teacher (`w17`), because it is built on one. LeVJEPA learns by making views of one moment agree, and its own views differ in crop and colour and never in time. So here the time between the
frames is one more way in which a view can differ. D15 stands between the two.

**D16.** For a moment s: a drawn view of 2 to 8 frames that ends at s, at uneven gaps and told its times; a clear view, two frames 1/8 s apart; and one later frame. One encoder gives them all.
- The drawn view agrees with the clear one, after the map (as D10) and in the raw tokens (as D11, 0.25; here in full from the first update, since the map's agreement does not see three quarters of them). Both sides move.
- **Both views foretell** the later frame and the change to it, by the same predictors, told the same seconds. In D10 the drawn view alone did, and nothing but agreement was asked of the clear one.
- Time in every layer (the parts of D15), and LeVJEPA's own weights are trained beside them, at a quarter of the rate they had in D10 **and from the first update**, with no wait of 900.
- One batch in six of still clips, which have to be the same at every gap; uneven gaps; moving patches count more. The regulariser on every view, as ever.

**Tried on the made-up world first**, the model that says a distance at the start. The number that says most is how well speed is read over gaps of 1, 2, 4 and 6 frames by one reader that is not told the gap (R2, the mean), beside what a reader of each gap has. A reader is fitted at a gap of 4 on 4,000 examples, its strength chosen on 1,000 others at that gap, as in the real test; three draws of
all of them, one line a trained model:

| | Not told | Told | Direction off at 1 and 6 frames |
|---|---|---|---|
| The model as it began, two seeds | 0.52, 0.51 | 0.78, 0.78 | 7, 11 |
| D10, two seeds | 0.45, 0.43 | 0.74, 0.74 | 45 and 59, 18 |
| D16, one drawn view, raw agreement brought in over 1,000, two seeds | 0.73, 0.74 | 0.75, 0.78 | 7 and 9, 20 |
| D16, one drawn view, raw tokens agreeing in full from the first update (**as it is run**), four seeds | 0.72, 0.74, 0.72, 0.72 | 0.75 to 0.77 | 7 to 9, 19 to 22 |
| D16, several drawn views, four seeds | 0.68, 0.69, 0.70, 0.74 | 0.75 to 0.78 | 8 to 16, 18 to 27 |
| D16, several, with D10's wait of 900 of 9,000 updates, the same four | **-0.09, 0.52, 0.55, 0.75** | 0.75 to 0.78 | 8 to 41, 18 to 58 |

**The wait was the fault.** Two seeds of the first D16 were 0.13 apart, and the owner asked why before anything was run. In D10 to D13 the released weights are not trained for the first 900 updates. In D16 the parts that go by time were, and in the clear view they are nothing: for those updates it stood still, a fixed answer, against the rule set above (found by both reviews of the code). Nothing
yet asked the raw tokens to agree, and each gap went its own way in the directions the map does not see. The same four seeds with the wait and without it, all else the same: 0.84 between the best and the worst, and 0.06. It is taken out, and the code refuses one. It was first looked for in the wrong places: the map's random start (it matters no more than the videos or the parts), and a map of full
width (0.69 and 0.75, no better). An earlier reader, of 500 examples and one fixed strength, gave numbers that are not to be used, and one reading with a stronger one hid the difference.

**In the real models** the same directions are the weak ones. Raw tokens split by what the map sees (256 of 1,024 directions), RoboTAP pairs, share as the mean over 2, 4 and 6: D10 0.23 and 0.26 there, 0.29 and 0.36 in the rest; D11, whose raw tokens agree as well, 0.26 and 0.25, 0.34 and 0.34. So agreement of raw tokens brought the seeds together and did not lower the share.

**One drawn view and not several.** Several were the owner's idea and are how LeVJEPA is trained. Here one did as well or better, and it leaves 32, 26 and 22 videos a batch of 2, 3 and 4 frames where several leave 14, 17 and 14. What is worse than at the start in every form is direction at the widest gap, 20 degrees for 11. D10 is worse than the start here and better than it on real video, so this world does not rank models; it shows what
breaks.

**One more thing tried, on real video and without training:** the map after which D10's views agree, kept and not thrown away. On RoboTAP pairs, both seeds of D10, its share is 0.22 and 0.25 for 0.32 and 0.35, but its sensitivity at 6 frames 0.73 for 0.79 and 0.80, and direction at 6 frames 15.7 and 15.1 degrees for 12.8 and 12.5. In the
made-up world it was better in all of it. It is not kept, and the made-up world is taken for a test of what cannot work and not of what will.

Three things were needed there. Without time in every layer the model deletes motion. Without a use for the clear view (foretelling) it blurs. Without agreement in the tokens that are read, each gap has a code of its own: told the gap all is there, not told little is. About ten forms were tried; the real model is larger, its videos are no slides, and its probes are others.

**The trial.** Twenty updates by themselves, then seed 0 to 3,000 of 9,000, scored as D15's. RoboTAP pairs where nothing else is said; LeVJEPA, D10 (mean of two seeds, 9,000) and D13 in brackets.
- **208.** Share, mean over 2, 4 and 6: 0.35 or less. (6 in 10. 0.92, 0.33, 0.27.)
- **209.** Skill over drawn gaps, `one`, not told: 0.27 or more. (5 in 10. 0.226, 0.258, 0.285.)
- **210.** The same, told: 0.31 or more, so that nothing is lost. (4 in 10. 0.321, 0.307, 0.317.)
- **211.** Direction off by, points of 8 px or more: 12.0 degrees or less at 6 frames and 17.0 or less at 1. (5 in 10. 9.7 and 16.0; 12.7 and 17.0; 9.7 and 14.3.)
- **212.** Tracking on DAVIS: 55.4 or more, half of what D10 lost won back. (4 in 10. 57.7, 53.1, 59.6.)
- **213.** End of clips of 8 frames, share: 0.45 or less. (5 in 10. 0.97, 0.37.)
- **214.** DAVIS, pairs, sensitivity, mean over 2, 4 and 6: 0.58 or more. (5 in 10. 0.63; D11 0.52; D13 0.605.) Agreement cost D11 motion there while RoboTAP held.

**The rule.** All seven hold: two seeds go to 9,000 (2 in 10). Any fails: D10 is the paper's model for LeVJEPA, and the trial is given with its numbers. **It is called an upgrade over LeVJEPA only if, on both seeds at 9,000,** the share is 0.35 or less, skill not told is over
LeVJEPA's 0.226 by 0.04 or more, skill told is within 0.01 of its 0.321 or over it, direction is within 1 degree of its 9.7 and 16.0 or under them, tracking is 57.7 or more, the share at the end of clips of 8 frames is 0.45 or less, and sensitivity on DAVIS is 0.58 or more (1 in 10). Short of that the paper says which of these it meets and which not. No setting of it is changed and tried again.

### 2026-12-30, 13 h: the same motion at another frame rate, with no reader (`pointtrack-match`); written before the test was built, corrected after a review of the code, and before any run of it

**Why.** What a critic of the paper says first: who knows the gap can tell it to the reader, for nothing, and the released
encoders told the gap do as well as ours or better (§11a; Table 1 of the draft, uneven clips too). That holds where there is
a reader to tell. It does not where two moments are held against each other as they are: is this the motion I saw before, at
another frame rate? A memory that has to know a thing again asks that.

**The test.** A point that moves by 4 px or more, shown at a gap a, asks for the 10 most alike of the points of OTHER videos
that move by as much, shown at a gap b (cosine of the tokens, each number over its mean and spread over all points and gaps;
no label is used). How far off is their speed, in octaves, and their direction, in degrees: the median of the 10, the mean
over a video's points, the mean over videos, with 95% intervals over videos.
**Same**: a = b, the mean over the shortest and the longest gap. **Far**: the shortest gap against the longest, both ways.
**Cost**: far less same. On the whole token, and beside it on the token less that of the frame shown twice.
**Typical**: the error of always giving the speed in the middle of the points of other videos, whatever is asked. It is under
chance and knows nothing. Who is not under it knows nothing of the speed.

**A baseline that is to be hard to beat: `aligned`.** For each two gaps a ridge map from the tokens at a to those at b,
fitted on the same points of the other four of five parts of the videos (it needs no label of motion, but every point at both
gaps), and the match after it. Its strength is the best of 0.001, 0.01, 0.1 and 1 on videos held out. It is the counterpart
of telling a reader the gap.

**What has been seen** (RoboTAP, a script of its own, 3,000 points that ask, the median over all pairs, no intervals; the
reason for the test and no result of it). Whole token, same (over four gaps) and far, octaves, chance 0.85: LeVJEPA 0.49,
0.86; D10 0.51 and 0.52, 0.59 and 0.60; D11 0.56 and 0.55, 0.59; D13 0.51, 0.59; V-JEPA 2.1 0.62, 0.67; `w14` 0.56, 0.64.
Direction at far: LeVJEPA 46 degrees, D10 58 and 57, D13 50, D11 79 and 78, V-JEPA 2.1 74.
**Typical was not looked at then, and on that scale it is 0.58** (worked out afterwards from the tracks alone): what was seen
does not show that D10 knows a speed again at another frame rate. On the scale of this test typical is 0.79 [0.76, 0.82] on
RoboTAP and chance 0.98.
**Not seen:** any number of this test for any encoder; `aligned`, `w17`, D15, D16; anything of Perception Test.

**On RoboTAP, from tokens that are kept, whole token:**
- **215.** `aligned` LeVJEPA: its far error over D10's (not aligned) by 0.05 or more, both seeds. (4 in 10.) Holds: ours does
  what a map for every two gaps does not. Fails: such a map does it too, and what ours gives is that none is needed, nor
  points seen at both gaps; the paper says that and no more.
- **221.** D10: far less typical under 0, the interval without 0, both seeds. (6 in 10.) Fails: the test ends here. It is not
  taken to Perception Test, no claim is made, and its numbers go into the appendix.

**On Perception Test, if 221 holds, once, with the final models** (`--fps 30 --pairs 1 2 4 7 --label-frames 7 --every 6`, as
fixed on 2026-12-29; far is 1 against 7), whole token:
- **216.** The cost of LeVJEPA 0.20 octaves or more. (7 in 10.)
- **217.** The cost of D10 0.12 or less, both seeds. (6 in 10.)
- **218.** Far error of D10 under LeVJEPA's, the interval of the difference without 0, both seeds. (8 in 10.)
- **219.** Direction at far: D10 no more than 12 degrees over LeVJEPA. (6 in 10.)
- **220.** V-JEPA 2.1: a cost under 0.12, so that nothing is claimed for that pair. (7 in 10.)
- **222.** 221 there too, both seeds. (5 in 10.)
D15 or D16 are held to 217 to 219 and 222 as D10 is, if they go on. `w17` is read and given; nothing is predicted of it.

**The rule.** 216, 217, 218 and 222 hold: the paper says that the features of LeVJEPA cannot be matched across frame rates
**as they are** and that ours can, on two data sets, the second of which no choice was made on, for LeVJEPA alone. The same
sentence gives `aligned` LeVJEPA, and says that ours is told the times of its frames and LeVJEPA is not. 218 or 222 fails:
the test goes into the appendix with its numbers and the claim is not made. 219 fails: what it costs in direction stands in
the same sentence. In every case the paper says that a person who can choose the frames can make the gaps the same (that is
**same**), and that this is for where one cannot.
A cost is no proof by itself of a state that goes by the gap: a point moves less in 1 frame than in 6, and a perfect code of
speed that sees the move to within half a pixel has a cost of 0.14 on made-up points.

*Changed on 2026-12-30, before any run, after a review of the code:* **typical**, 221, 222 and the end of the test at 221
were not there (tokens of noise would have passed 217, and 218 against a code of distance); **same** was the mean over all
four gaps; the map had one strength, 1, which held it back by up to 0.05 on made-up tokens; the claim did not say "as they
are", nor name `aligned` and the times. The limits of 215 to 220 are as they were.

**Result on RoboTAP, 2026-12-30 (commit `c90eb3f`; 34,222 points of 265 videos, whole token): 221 fails and 215 fails. The
test ends here, no claim is made, and it is not taken to Perception Test.** Octaves; typical is 0.79 [0.76, 0.82], chance
0.98.

| Encoder | Same | Far | Far less typical | Far, `aligned` | Direction at far |
|---|---|---|---|---|---|
| LeVJEPA | 0.67 | 1.02 | +0.24 [0.21, 0.26] | 0.75 | 58 |
| D10, two seeds | 0.71, 0.71 | 0.78, 0.80 | -0.00 [-0.03, 0.02], +0.01 [-0.02, 0.04] | 0.75, 0.76 | 65, 64 |
| D11, two seeds | 0.76, 0.75 | 0.79, 0.79 | +0.01 [-0.02, 0.03], +0.00 [-0.02, 0.02] | 0.79, 0.78 | 81, 80 |
| D13, trial | 0.70 | 0.78 | -0.01 [-0.03, 0.01] | 0.75 | 62 |
| V-JEPA 2.1 | 0.81 | 0.87 | +0.08 [0.06, 0.10] | 0.85 | 77 |
| `w14` | 0.77 | 0.82 | +0.04 [0.01, 0.06] | 0.80 | 70 |
| `w17` | 0.81 | 0.83 | +0.05 [0.03, 0.07] | 0.83 | 73 |

- **221.** D10 at far is as far off as always giving the typical speed, on both seeds. It is less far off than LeVJEPA as it
  is (-0.24 [-0.25, -0.23] and -0.23 [-0.24, -0.21]) because LeVJEPA is led to a wrong speed, not because D10 knows the right
  one.
- **215.** `aligned` LeVJEPA is less far off than D10, by 0.04 [0.03, 0.05] and 0.05 [0.04, 0.06]: the other way round from
  what was asked.
- No encoder is under typical at far on the whole token, nor on the token less the still one. At the same rate only LeVJEPA,
  D10 and D13 are clearly under it. The nearest tokens are alike in looks first.
- The first look of the same day (D10 0.59 against LeVJEPA 0.86) had no typical beside it and was read as more than it was.

### 2026-12-30, 15 h: is the lead of `w17` that of the method, or of any more training on these videos? Written before any of it is run

**Why.** `w17` foretells better than V-JEPA 2.1 even where the gap plays no part. It has also seen 27,000 updates on videos
of SA-V that V-JEPA 2.1 has not. A critic will ask whether these gave the lead.

**The test.** `pointtrack-future` on RoboTAP as for `w17`, nothing new in the code, on models that were made long ago from
the same weights, on the same videos, 30 epochs each. None of them was ever read on it:
- `w9-warm-varied-timed` at epoch 30: the times of the frames, the loss of V-JEPA 2.1 and the frozen copy that holds every
  arm to the released model, no targets at a fixed gap. **The control.**
- `w12-warm-canonical` at epoch 30: targets at one fixed gap, no times. Its teacher's pair begins at the token's first frame,
  so it saw what comes, as that of `w14` did: this can only help it.
- `w17-warm-canonical-past` at epoch 30: as long in training as the two.

**What is expected**, skill, `one`, over drawn gaps (V-JEPA 2.1 0.162, `w17` at epoch 90 0.246).
- **223.** `w17` at epoch 30 over `w9` by 0.03 or more, the interval of the difference without 0. (7 in 10.)
- **224.** The same over `w12`. (6 in 10.)
- **225.** `w9` over V-JEPA 2.1 by less than 0.04. (6 in 10.) The more it is over, the more came from the training alone.

**The rule.** 223 holds: the paper says that the lead is that of the method, beside what `w9` gains by training alone. 223
fails: the paper says that more training on these videos gives it too, and 199 is not used against the critic. In both cases
all three rows go into the table. One seed each. Nothing is run again for a better number.

**Result, 2026-12-30 (code of commit `c90eb3f`, on the CPU; one seed each): 223 and 224 hold, 225 fails.** Skill on RoboTAP:

| Encoder | Told | 1 | 2 | 4 (fitted at) | 6 | Drawn |
|---|---|---|---|---|---|---|
| V-JEPA 2.1 | no | 0.123 | 0.174 | 0.205 | 0.154 | 0.162 |
| | yes | 0.201 | 0.215 | 0.214 | 0.189 | 0.203 |
| `w9`, times only, epoch 30 | no | 0.168 | 0.232 | 0.256 | 0.201 | 0.213 |
| | yes | 0.265 | 0.277 | 0.264 | 0.222 | 0.256 |
| `w12`, targets only, epoch 30 | no | 0.173 | 0.234 | 0.256 | 0.190 | 0.212 |
| | yes | 0.279 | 0.286 | 0.264 | 0.227 | 0.263 |
| `w17`, both, epoch 30 | no | 0.243 | 0.267 | 0.262 | 0.221 | 0.246 |
| | yes | 0.290 | 0.287 | 0.266 | 0.233 | 0.267 |
| `w17`, epoch 90 | no | 0.249 | 0.267 | 0.263 | 0.216 | 0.246 |
| | yes | 0.290 | 0.288 | 0.268 | 0.232 | 0.268 |

- **223 holds:** `w17` over `w9` by 0.033 [0.028, 0.037]. **224 holds:** over `w12` by 0.035 [0.030, 0.039].
- **225 fails:** `w9` is over V-JEPA 2.1 by 0.051 [0.046, 0.055]; under 0.04 was expected. Of the lead of `w17` over V-JEPA
  2.1, 0.084, about 0.05 is had by training on these videos in any of the three ways and about 0.03 by the method.
- **Where the method acts is where it should.** At the gap that the predictor was fitted at the three trained models are
  level (0.256, 0.256, 0.262). At 1 frame the two controls fall to 0.168 and 0.173, by about a third; `w17` is at 0.243, down
  by 7%.
- **Against "tell the reader the gap" the fair rival is a model trained as long and told the gap, and it is level or a little
  ahead:** `w9` told 0.256 and `w12` told 0.263, `w17` not told 0.246. That `w17` not told is over V-JEPA 2.1 told (199) is
  true, and so is `w9` not told (0.213 for 0.203). So 199 is not given as the answer to the critic without these rows. (This
  was not asked beforehand. Intervals are to be worked out from the saved rows.)
- **What the paper can say:** a predictor that was trained at one frame rate keeps its skill at others, without being told
  and without having seen them. Not being told costs 0.021 with `w17` and 0.043 and 0.051 with the controls. Who can train
  the predictor at every gap and tell it the gap needs no such encoder.
- Epoch 90 is no better than epoch 30 here.

### 2026-12-30, 17 h: `w17` from a second random start; written before it is run

**Why.** What the paper says of V-JEPA 2.1 rests on one run. **What is run:** `w17-warm-canonical-past-seed1239`, the code of
the first run (commit `7171cb9`), the same settings but for the seed (1239 for 239), 30 epochs, since epoch 30 of the first
run was no worse than epoch 90 on prediction. It is compared with epoch 30 of the first run, which is read beside it on
RoboTAP and DAVIS.

**What is expected** (first run at epoch 30 in brackets).
- **226.** RoboTAP, pairs, share, the mean of its sizes at 2, 4 and 6: 0.25 or less. (8 in 10. 0.21.)
- **227.** Skill, `one`, drawn gaps: within 0.01 of 0.246. (7 in 10.)
- **228.** The same over `w9` (0.213): by 0.02 or more, the interval without 0. (8 in 10. 0.033.)
- **229.** Of the skill at 4 frames, lost at 1 frame: 12% or less. (8 in 10. 7%.)
- **230.** Tracking on DAVIS, F0: 67.9 or more. (9 in 10. 68.7.)

**The rule.** All hold: the paper says that two random starts agree, and gives both. Any fails: both are given all the same,
and what the paper says of it, the abstract too, is said as a range over the two. No third is run for a better number.

**Result, 2026-12-31: all five hold. Two random starts agree.** (The predictions above were written on 2026-12-30 at 17 h,
before the run was queued; they were pushed only with this result.)

| | Asked | First run, epoch 30 | Second run | |
|---|---|---|---|---|
| 226, RoboTAP, pairs, share at 2, 4, 6 | mean size 0.25 or less | 0.21, 0.20, 0.21 | 0.16, 0.16, 0.18: 0.165 | holds |
| 227, skill `one`, drawn | within 0.01 | 0.246 | 0.248 | holds |
| 228, over `w9` | 0.02 or more | 0.033 | 0.035 [0.030, 0.040] | holds |
| 229, lost from 4 frames to 1 | 12% or less | 7% | 5% | holds |
| 230, tracking | 67.9 or more | 68.7 | 68.7 | holds |

DAVIS, share at 2, 4 and 6: pairs 0.19, 0.20, 0.20 and 0.15, 0.17, 0.17; end of 4 frames 0.00, 0.11, 0.07 and 0.00, 0.10,
0.07. RoboTAP, end of 4 frames: 0.03, 0.12, 0.08 and 0.02, 0.11, 0.06.

### 2026-12-31: the trials of D16 and of D15, scored (3,000 of 9,000 updates, seed 0); and what is expected of D15 in full, before it is run

**D16: 209, 210, 211 and 214 fail. It stops, D10 stands, and nothing of it is changed and tried again. D15: all seven hold.
By its rule two seeds are run to 9,000.**

| | LeVJEPA | D10 | D16 | D15 |
|---|---|---|---|---|
| Share, RoboTAP, pairs, mean of 2, 4, 6 | 0.92 | 0.33 | 0.058 | 0.084 |
| Share, end of 8 frames | 0.97 | 0.37 | 0.164 | -0.130 |
| Share, DAVIS, pairs | 1.13 | 0.29 | 0.04 | 0.01 |
| Skill, not told, at 1, 2, 4, 6 | 0.123, 0.243, 0.319, 0.230 | 0.230, 0.286, 0.287, 0.237 | 0.112, 0.179, 0.178, 0.130 | 0.297, 0.323, 0.319, 0.257 |
| Skill, not told, drawn | 0.226 | 0.258 | 0.149 | 0.298 |
| Skill, told, drawn | 0.321 | 0.307 | 0.177 | 0.319 |
| Direction off by, 6 and 1 frames | 9.7, 16.0 | 12.7, 17.0 | 22.2, 33.1 | 10.0, 13.8 |
| Sensitivity, DAVIS, pairs, mean | 0.63 | 0.55 | 0.514 | 0.611 |
| Tracking | 57.7 | 53.1 | 55.9 | 57.7 |

- **D16** has a state that hardly goes by the gap and has lost motion: it foretells worse than the released model at the gap
  fitted at too (0.178 for 0.319). Agreement in all numbers of the token with both views trained can be met by letting motion
  go; D11 had the same term and lost some too. Both changed other things as well, so this is a reading and not shown. The
  made-up world had put D16 first: it does not say how arms rank on real video.
- **D15** keeps what the released model has where time plays no part (skill 0.319 for 0.319, told 0.319 for 0.321, direction
  10.0 for 9.7 degrees, tracking the same by how it is built) and takes the gap out of it: of the skill at 4 frames it loses
  7% at 1 frame, where LeVJEPA loses 61%. Not told the gap it is at 0.298, within 0.001 of the true motion carried on
  (0.299).
- What D15 is, as was said before the run: the released weights are not trained, and at its own step it gives what the
  released model gives. Its reference is thus fixed. **It is not called free of a teacher. D10 is.**

**What is expected of both seeds at 9,000 updates.** 201 to 207 as they are written above. (7 in 10 that all seven hold on
both.)
- **231.** Skill, `one`, drawn gaps: 0.29 or more on both seeds. (7 in 10.)
- **232.** The two seeds within 0.05 of each other in the mean share on RoboTAP, pairs. (7 in 10.)
**The rule.** All of 201 to 207 hold on both: D15 is given as the best version of LeVJEPA, beside D10 as the one with no
teacher. One fails on either seed: both seeds are given with what failed, and D10 is the paper's model by itself. The seeds
at 9,000 are what is given, whatever 3,000 had.

### 2026-12-31, 11 h: where in the features does D15 differ from LeVJEPA? Written before it is run

**Why.** The project owner's idea: what is right is held and cannot be touched, and speed is learned in the other directions.
That what is right survives is known (tracking, direction, skill at the gap fitted at). Where the change lies is not.

**What is read**, from saved tokens of RoboTAP (12,000 points; a script of its own, on the CPU, nothing trained but ridge
readers). On half of the videos, three sets of directions of LeVJEPA's own features: **looks**, in which still pictures
differ (90% of their variance); **motion**, in which pairs of frames differ from the still picture, looks taken out (90% of
what is left); **rest**. On the other half: how the energy of (D15 less LeVJEPA) falls on the three; whether LeVJEPA's own
reader of looks still reads D15; and how much of the fall from 4 frames to 1 LeVJEPA's own reader of speed no longer sees on
D15. All of it would be 79%, since D15 is held to a step of 3 frames. D10, D11 and D13 beside it. On made-up features the
script tells a change in looks, in the motion there was, in unused directions, and noise apart.

**What is expected** (D15 at 3,000 updates).
- **233.** LeVJEPA's reader of looks loses 0.02 of its R2 or less on D15. (8 in 10.)
- **234.** LeVJEPA's own reader of speed sees 55% or more of the fall put right: the speed is written where the distance
  stood, and not in new directions. (7 in 10.)
- **235.** Of the change, 35% or less lies in the rest. (6 in 10.)
- **236.** Still pictures: D15 differs from LeVJEPA by less than a third of what D10 does. (8 in 10.)

**What follows.** 233, 234 and 235 hold: the idea holds for looks, which are left alone, and the "other directions" are those
that LeVJEPA already uses for motion. 234 fails with 235: new directions are used. It is one run at a third of its training,
and is read again on the two full ones before anything is said of it in the paper.

**Result, 2026-12-31 (12,000 points; looks 266 of LeVJEPA's 1,024 directions, motion 273, rest 485): 233 to 236 all hold.**

| | Change in looks, motion, rest | Still pictures moved by | LeVJEPA's reader of looks (0.690) | Its reader of speed: put right, of 79% |
|---|---|---|---|---|
| D15, 3,000 updates | 46%, 42%, 12% | 0.27 | 0.701 | 66% |
| D13, 3,000 updates | 47%, 40%, 12% | 0.28 | 0.709 | 61% |
| D11 | 58%, 31%, 11% | 0.50 | 0.512 | 99% |
| D10 | 63%, 20%, 16% | 2.19 | -0.713 | 57% |

- **The speed is written where the distance stood.** LeVJEPA's own reader of speed, fitted on LeVJEPA, sees 66 of the 79% put
  right on D15.
- **Looks and motion do not have directions of their own.** 63% of LeVJEPA's own motion lies in the directions in which still
  pictures differ, and so does 46% of the change. What was right is not kept by being left alone, but by being changed in a
  way that its reader does not notice (0.701 for 0.690).
- **Hardly anything goes where LeVJEPA had nothing** (12%, 0.2 times chance).
- With a fixed reference (D13, D15) the readers made for LeVJEPA go on working. With none (D10) all of it has moved, by twice
  the spread of still pictures, and they do not. That says nothing against D10's own readers.
- Moved by: the size of the difference over the spread of still pictures. A still picture is told 1/4 s here, and not D15's
  own 1/8 s, so it is not 0.

### 2026-12-31, 11:20: a predictor that was built on the released encoder, on ours, with nothing trained again; written before it is run

**Why.** Who has a system on LeVJEPA cannot tell its predictor the gap: it was built without. If the encoder can be changed
under it, that is worth more than a new predictor. LeVJEPA's own readers still read D15 (233, 234), so it may be so.

**What is run.** `pointtrack-future` on RoboTAP from saved tokens, no code of its own: the predictor is fitted on LeVJEPA's
tokens at 4 frames, on the training videos, as always, and then given D15's tokens of the test videos at 1, 2, 4 and 6. The
same for V-JEPA 2.1 and `w17` at epoch 90. D15 is the trial at 3,000 updates; it is run again on both seeds at 9,000, and
those are what is given.

**What is expected**, skill, told nothing (LeVJEPA's predictor on LeVJEPA 0.123, 0.243, 0.319, 0.230; D15's on D15 0.297,
0.323, 0.319, 0.257).
- **237.** LeVJEPA's predictor on D15 at 1 frame: 0.24 or more. (7 in 10.)
- **238.** At 4 frames: 0.30 or more, so that nothing is lost where it worked. (8 in 10.)
- **239.** Mean over 1, 2 and 6: 0.27 or more. (6 in 10. 0.199 on LeVJEPA.)
- **240.** V-JEPA 2.1's predictor on `w17` at 1 frame: over its 0.123 by 0.05 or more. (5 in 10.)

**The rule.** 237, 238 and 239 hold on both full seeds: the paper says that D15 can take LeVJEPA's place under a predictor
that is not trained again. One fails: it is said how much is kept, and not that it takes its place.

**The trial, 2026-12-31 (D15 at 3,000 updates; it decides nothing by itself): 237 holds, 238 and 239 miss by little, 240
holds by its letter and means nothing.** Skill, told nothing, at 1, 2, 4 and 6 frames:

| Predictor fitted on | Encoder in the test | 1 | 2 | 4 | 6 |
|---|---|---|---|---|---|
| LeVJEPA | LeVJEPA | 0.123 | 0.243 | 0.319 | 0.230 |
| LeVJEPA | D15 | 0.256 | 0.294 | 0.300 | 0.243 |
| D15 | D15 | 0.297 | 0.323 | 0.319 | 0.257 |
| V-JEPA 2.1 | V-JEPA 2.1 | 0.123 | 0.174 | 0.205 | 0.154 |
| V-JEPA 2.1 | `w17` | 0.204 | 0.146 | 0.047 | 0.001 |
| `w17` | `w17` | 0.249 | 0.267 | 0.263 | 0.216 |

- **LeVJEPA's predictor on D15:** twice the skill at 1 frame, more at 2 and at 6, and 6% less where it was fitted (0.300 for
  0.319; the line was 0.30 and it is under it in the fourth place). Mean over 1, 2 and 6: 0.264 for 0.199; the line was 0.27.
- **V-JEPA 2.1's predictor does not work on `w17`**: 0.047 where it was fitted, nothing at 6. All weights of `w17` were
  trained, and its features are held to those of the released model at the original frame rate alone. 240 asked at 1 frame
  only, which was the wrong question.
- So a change under a predictor that is there already is had where the released weights stay (D15), and not by training them
  all. That is for the two full seeds to confirm.

### 2027-01-01, 17 h: is agreement needed on real video? Our model without a teacher (D10) with agreement switched off; written before it is run

**Why.** The paper says that the future terms do not do by themselves and that the views have to agree. That was seen in the
rendered world alone. D12 was to ask it on real video on 2026-12-29 and was never run, and it was set beside D11, which is not
in the main text any more. A review of the draft asks for it, rightly.

**What is run.** `--arm D12 --without gaps looks`, seed 0, 9,000 updates, all else as D10 was run. **No new code**: on the
small model, 10 updates, its weights are those of D10 with the weight of agreement at 0, to the last bit (137 tensors), and the
queue holds its settings against those D10 kept before anything is trained. 9,000 and not 3,000 updates, since the numbers it
is set beside are at 9,000. It is a control and no new model; it is trained one day after the day that was set as the last for
training, and that is the one exception. Scored as D10: RoboTAP pairs and the end of clips of 4 and 8 frames, DAVIS pairs,
skill on RoboTAP, tracking. If the rule that stops a run (sensitivity under its start by 0.15) ends it, the last weights are
scored and it is said.

**What is expected**, against the mean of D10's two seeds.
- **241.** RoboTAP, pairs, share, mean over 2, 4 and 6: over D10's 0.33 by 0.10 or more. (8 in 10.)
- **242.** The same at the end of clips of 8 frames: over D10's 0.37 by 0.10 or more. (7 in 10.)
- **243.** Skill, `one`, drawn gaps: under D10's 0.258 by 0.01 or more. (6 in 10.)
- **244.** Tracking within 2.0 of D10's 53.1. (5 in 10.)

**The rule.** 241 holds: the paper says that agreement is needed on real video too, and the run is a row of the figure of the
parts. 241 fails: the paper says that on real video the future terms do as well without it, and names the simpler loss as the
one to try first. 242 to 244 are given as they come out. One seed: said. D10 stays the paper's model in either case.

**Seen when this was written:** nothing of this run, and nothing of D15 at 9,000 updates.

### 2027-01-01, 18 h: gaps that no encoder was trained on; written before any of it is run

**Why.** An outside review: every gap of the test (1 to 6 frames, 1/24 to 1/4 s) lies in the range training drew, so what is
shown is that a **predictor** serves at a frame rate it has not seen, and not that the **encoder** does. Right. It can be read
on the models there are, with nothing trained and no new code.

**What is run.** `pointtrack --pairs 6 9 12 18`, alone, pairs that end at the label, RoboTAP, every 12th frame, for the seven
encoders of the paper (V-JEPA 2.1, `w17` at epoch 90, LeVJEPA, D10 and D15 with two seeds). The probe at 6 frames, used at 9, 12
and 18: 0.375, 0.5 and 0.75 s. `w17` and D10 were trained up to 0.25 s, D15 up to 0.5 s between the last two frames.

**The yardstick.** The label is the move over the last 0.25 s. Over 0.75 s things change their speed, so a perfect code of the
mean speed has a share that is not 0. What the human tracks themselves give over the same gaps is worked out on the same rows
and taken off: **place** = share less that; 0 a code of the mean speed, 1 of the distance (made-up codes read 0.00 and 1.00).
A released encoder may also fail to follow a move of several patches, which lowers its place and is no sign of speed: `rho` and
the medians are given beside it.

**What is expected.**
- **245.** V-JEPA 2.1: place 0.50 or more. (7 in 10.) **246.** LeVJEPA: the same. (7 in 10.)
- **247.** `w17`: size 0.40 or less, and 0.30 or more under V-JEPA 2.1. (5 in 10.)
- **248.** D10, both seeds: the same against LeVJEPA. (5 in 10.) **249.** D15, both seeds. (6 in 10.)

**The rule.** What holds is said of gaps up to 0.75 s. What fails is said with its number, and as the range within which the method
is shown to work. The numbers go into the paper either way.

### 2027-01-01, 18 h: Perception Test with the final models; written before it is opened

The plan of 2026-12-29 stands: one reading, `pointtrack --fps 30 --pairs 1 2 4 7 --label-frames 7 --every 6 --anchor last --layouts
alone past --past-tokens 2`, nothing run again for a better number. **Changed before the opening:** the models are those of the
paper as it is now (V-JEPA 2.1, `w17` at epoch 90, LeVJEPA, D10 and D15 with two seeds). D11 and `w14`, named then, are not in the
main text any more and are not read; 157 and 168 to 171 are replaced by what follows. Nothing has been read on this set.
Its videos have 30 frames a second. Training had 24 alone, so none of its gaps but 4 of 30 is near one that was drawn, and 1/30 s is
shorter than any.

**What is expected**, lone pairs, mean over the probes at 2, 4 and 7 frames.
- **250.** V-JEPA 2.1 and LeVJEPA: 0.70 or more each. (8 in 10.)
- **251.** `w17`: size 0.35 or less, and 0.30 or more under V-JEPA 2.1. (7 in 10.)
- **252.** D10, both seeds: 0.50 or less, and 0.30 or more under LeVJEPA. (7 in 10.)
- **253.** D15, both seeds: size 0.30 or less, and 0.30 or more under LeVJEPA. (7 in 10.)
- **254.** The end of clips of 4 frames: 250 to 253 as well. (6 in 10.)

**The rule.** All seven go into the main text with their intervals, whatever they are, and what fails is said in the abstract too.

### 2027-01-01, 17:26: D15 in full, two seeds, 9,000 updates (server, commit `ab9be37`, `r79-d15full.log`): 201 to 207 and 231 hold on both, 232 fails by 0.002

| | Asked | Seed 0 | Seed 1 | LeVJEPA | D10 |
|---|---|---|---|---|---|
| 201, share, RoboTAP, pairs, mean | 0.35 or less | 0.122 | 0.070 | 0.92 | 0.33 |
| 202, skill at 4 frames, not told | 0.30 or more | 0.320 | 0.319 | 0.319 | 0.287 |
| 203, direction off by, 6 and 1 frames | 12.0 and 17.0 or less | 9.7, 13.6 | 9.7, 13.6 | 9.7, 16.0 | 12.7, 17.0 |
| 204, tracking | 57.7 within 0.1 | 57.7 | 57.7 | 57.7 | 53.1 |
| 205, sensitivity, DAVIS, pairs, mean | 0.58 or more | 0.613 | 0.611 | 0.63 | 0.55 |
| 206, share, end of 8 frames, mean | 0.45 or less | -0.069 | -0.059 | 0.97 | 0.37 |
| 207, 231, skill, drawn gaps, not told | 0.27, 0.29 or more | 0.301 | 0.300 | 0.226 | 0.258 |
| 232, the seeds apart, pairs | 0.05 or less | 0.052 | | | |

**By the rule** D15 is given as the best version of LeVJEPA, beside D10 as the one with no teacher.

- Share over every length, probe and set: -0.08 to 0.14. The seeds are 0.053 apart at the most.
- Not told the gap, skill is over D10's by 0.045 [0.039, 0.052] and 0.041 [0.033, 0.047] and under that of LeVJEPA **told** the
  gap by 0.020 [0.016, 0.024] and 0.021 [0.017, 0.026]. From 4 frames to 1 it loses 6 and 7% (LeVJEPA 61%, D10 20%); to 6
  frames 17% (28%, 17%).
- One probe for all gaps, not told: 0.551 and 0.552 octaves on pairs (LeVJEPA told 0.547), 0.460 and 0.461 on uneven clips
  (LeVJEPA told 0.496): on uneven clips better than LeVJEPA told the last gap.
- A false clock is followed by 0.74 to 0.86. DAVIS: skill 0.024 (LeVJEPA 0.033); direction 25.9 to 19.1 (24.8 to 18.5).
- **Tracking is the same by how it is built** and shows nothing: it is fed single frames, where the trained parts are nothing.
  A still picture told another gap than the model's own does change: its three main components follow the colours of the
  picture to 0.45 (LeVJEPA 0.30, D10 0.53; 12 pictures).
- 231 and 232 were written on 2026-12-31 before the run and were not pushed before the result was seen; 201 to 207 were
  (commit `ab9be37`).

## 11a. Results

### R1 and R2, 2026-12-11 (commit `3ac5419`, one run per model)

Validity gate passed for all four models (81 to 88%).

| Model | R1 | R2 (11 cells) | R2 (15 cells) | Against the line |
|---|---|---|---|---|
| Meta ViT-B | 0.86 [0.82, 0.90] | – | – | pass (≥ 0.60) |
| `w12` | 0.71 [0.67, 0.76] | – | – | pass (≥ 0.60) |
| `w9` | 0.81 [0.76, 0.84] | 0.07 [0.06, 0.07] | 0.07 | reported; predicted R2 ≈ 0.68 was wrong |
| `w14` | 0.24 [0.22, 0.27] | 0.52 [0.49, 0.54] | 0.54 | **R1 fail** (≤ 0.20; median reading 0.167 s, not 0.25 s, at three of four δ); **R2 fail** ([0.80, 1.20]) |

No line is changed. Discussion: `PROGRESS.md` §5.3.

### R1 and R2 on two more seeds of `w14`, 2026-12-12 (commit `3ac5419`)

Same recipe, seeds 1239 and 2239, epoch 30. Validity gate 88% for both.

| Run | R1 | R2 (11 cells) | R2 (15 cells) |
|---|---|---|---|
| `w14` (first seed) | 0.24 [0.22, 0.27] | 0.52 [0.49, 0.54] | 0.54 |
| `w14` seed 1239 | 0.25 [0.22, 0.27] | 0.52 [0.50, 0.54] | 0.54 |
| `w14` seed 2239 | 0.25 [0.22, 0.27] | 0.52 [0.50, 0.54] | 0.54 |

The three seeds differ by 0.01 in R1 and not at all in R2: less than the
interval over videos of one run. The median reading at δ = 1/24, 1/12
and 1/6 s is 0.167 s in all three. Both failures against the lines stand
and are a property of the recipe at 30 epochs, not of one run. The three
start from the same released weights; the seed changes the order of the
data and the masks.

### Tracking and the rendered velocity test on the three seeds of `w14` (read 2026-12-13)

Epoch 30. Test N (§9): the mean over seeds must be within 1.0 of Meta on
each format.

| Run | F0 | F3 | F5 | Slope, pan | Slope, object | Error at the fitted spacing, pan |
|---|---|---|---|---|---|---|
| `w14` (first seed) | 68.4 | 68.3 | 68.7 | −0.14 to −0.01 | −0.07 to 0.10 | 0.31 to 0.35 |
| `w14` seed 1239 | 68.5 | 68.3 | 68.6 | −0.15 to −0.01 | −0.08 to 0.10 | 0.31 to 0.35 |
| `w14` seed 2239 | 68.3 | 68.6 | 68.6 | −0.16 to −0.02 | −0.07 to 0.10 | 0.31 to 0.34 |
| Mean of the three | 68.4 | 68.4 | 68.6 | | | |
| Meta | 68.9 | 69.1 | 69.3 | 0.72 to 0.79 | 0.71 to 0.80 | 0.30 to 0.49 |

**Test N passes**: the means are 0.5, 0.7 and 0.7 below Meta. The rendered
slopes of the three seeds agree to 0.02. W6 (one run) is closed for `w14`
at epoch 30; `w12` and `w9` are still one run each.

### R1 and R2 on the continuation of `w14` to epoch 60, 2026-12-12 (commit `3ac5419`)

`w14-warm-canonical-instant-e60`: `w14` resumed from epoch 30, nothing
changed. Validity gate 90 to 92%. Epochs 10 to 30 are the first run.

| Epoch | R1 | R2 (11 cells) | R2 (15 cells) | Median reading at δ = 1/24, 1/12, 1/6, 1/4 s | Tokens reading 0.25 s at those δ, % |
|---|---|---|---|---|---|
| 10 | 0.80 [0.76, 0.82] | 0.12 [0.11, 0.13] | – | – | – |
| 20 | 0.39 [0.37, 0.42] | 0.42 [0.40, 0.44] | – | – | – |
| 30 | 0.24 [0.22, 0.27] | 0.52 [0.49, 0.54] | 0.54 | 0.167, 0.167, 0.167, 0.25 | 20, 17, 19, 88 |
| 40 | 0.19 [0.17, 0.21] | 0.57 [0.54, 0.59] | 0.59 | 0.167, 0.167, 0.167, 0.25 | 24, 20, 21, 90 |
| 50 | 0.16 [0.14, 0.18] | 0.60 [0.58, 0.63] | 0.63 | 0.167, 0.167, 0.167, 0.25 | 26, 22, 22, 91 |
| 60 | 0.14 [0.12, 0.15] | 0.64 [0.61, 0.66] | 0.66 | 0.25, 0.167, 0.167, 0.25 | 29, 24, 24, 92 |

Against what was written before the run:

- Stop rule (epoch 40): not met; R1 0.19 is below 0.24 and R2 0.57 above
  0.52.
- Prediction for epoch 60 (R1 0.15 to 0.20, R2 0.55 to 0.60): both are a
  little better than predicted (0.14, 0.64). The gain per ten epochs did
  not shrink to a third each time, as the prediction assumed: R2 gained
  0.05, 0.03, 0.04.
- R1 line (slope ≤ 0.20 and median reading 0.25 s at every δ): the slope
  passes from epoch 40 on; the median condition fails at two of four δ at
  epoch 60 (three of four before). **R1 still fails as a whole.**
- R2 line ([0.80, 1.20]): **fails** (0.64), still rising.

Both numbers were still moving at epoch 60. The readings stay spread: at
most 29% of the moving tokens read exactly 0.25 s off a pair that is not
0.25 s.

Tracking and the rendered velocity test at epoch 60 (run 2026-12-12):

| | Epoch 30 | Epoch 60 | Meta |
|---|---|---|---|
| Tracking F0 / F3 / F5 | 68.4 / 68.3 / 68.7 | 68.4 / 68.2 / 68.7 | 68.9 / 69.1 / 69.3 |
| Velocity slope, pan | −0.14 to −0.01 | −0.10 to 0.00 | 0.72 to 0.79 |
| Velocity slope, object | −0.07 to 0.10 | −0.15 to 0.09 | 0.71 to 0.80 |
| Error at the fitted spacing, pan (octaves) | 0.31 to 0.35 | 0.32 to 0.35 | 0.30 to 0.49 |
| Fitted at 1/4 s, used at 1/24 s; the reverse | 0.43; 0.45 | 0.46; 0.48 | 1.89; 2.11 |

Tracking is within 1 point of Meta in every format (−0.5, −0.9, −0.6) and
unchanged from epoch 30: the gain in R1 and R2 cost nothing there. The
rendered test does not move: it was already at a velocity code at epoch
30 and does not separate epoch 30 from epoch 60. Real video does.

### V0, S1 and S2, 2026-12-12 (commit `3120a10`, epoch 30 of each run)

Meta, `w12`, `w9`, `w14`; 24 test videos; 56,446 moving tokens.

| | Meta | `w12` | `w9` | `w14` | Against what was written |
|---|---|---|---|---|---|
| Harness check: slope `ahead` in A (on record 0.86, 0.71, 0.81, 0.24; ± 0.03) | 0.87 | 0.72 | 0.81 | 0.24 | pass |
| S1 gate: order share in B at 0.25 s (gate ≥ 0.70, predicted ≥ 0.80) | 97.0% | 97.4% | 96.1% | 97.8% | pass, as predicted |
| V0: slope, A minus B (predicted within 0.05) | −0.01 [−0.01, 0.00] | −0.01 [−0.02, 0.00] | 0.00 [−0.01, 0.00] | +0.01 [−0.01, +0.02] | as predicted |
| V0: direction share, A minus B's mirrored, largest of four δ, points (predicted within 5) | −0.8 | −0.5 | −0.8 | +0.2 | as predicted |

V0: R1 is the same on the videos played backward (`w14`: 0.24 both ways).
`w14` does not differ from Meta here, so its conversion does not lean on
anything that differs between the two directions of real video.

S2, C minus B on the same tokens, at δ = 1/24, 1/12, 1/6, 1/4 s:

| | `w9` | `w14` |
|---|---|---|
| Order share, points | −3.5, −1.8, −0.7, −0.7 | **+24.0, +10.5**, +2.5, −0.8 |
| Direction share, points | +3.1, +2.8, +2.2, +2.2 | **−9.5**, 0.0, +0.2, +1.3 |
| Order coordinate | −0.04, −0.03, −0.02, −0.02 | **+0.24**, +0.07, +0.03, −0.07 |
| Mean distance to the order shown, B → C | 101 → 101, 96 → 98, 93 → 96, 94 → 97 | 138 → 63, 119 → 85, 83 → 72, 58 → 65 |
| Mean distance to the other order, B → C | 136 → 132, 157 → 154, 180 → 178, 197 → 195 | 154 → 102, 149 → 125, 149 → 143, 181 → 173 |
| Slope `ahead` (as shown): B, C | 0.81, 0.83 | 0.24, **0.86** [0.83, 0.88] |
| Reads the pair shown, %: B | 65, 69, 74, 79 | 8, 16, 54, 87 |
| Reads the pair shown, %: C | 66, 69, 75, 80 | 74, 47, 71, 86 |

- `w9`: every difference is inside the band (±5 points, ±0.10). The sign
  of the clock changes nothing, **as predicted**. The small drift towards
  the other order (intervals exclude 0) is far below the band.
- `w14`: **the prediction was wrong.** The differences are far outside the
  band at short pairs. None of the four rows written before the run
  describes what happens: the coordinate rises instead of falling (not
  "turns round"), the direction share does not rise, and the distance to
  the order shown falls instead of growing (not "breaks"). Under a
  decreasing clock `w14` stops converting and reports the pair it is
  shown: slope 0.86 (Meta: 0.87), 74% at the pair shown at 1/24 s
  (Meta in B: 76%), under 2% at any 0.25 s candidate. The coordinate and
  the order share rise because in B the feature has been moved away from
  the token's own frames, towards the 0.25 s pair, and in C it has not.
- So the conversion is switched by the clock, and only by a clock of the
  kind seen in training. A negative interval is not read by its size
  (which would have left B and C alike) and does not damage the feature;
  the model falls back to the displacement code it started from. Likely
  cause, not tested: the interval input lies outside every value trained,
  and the learned conversion is a departure from Meta's weights that such
  an input does not trigger.
- The level signed off first (direction share ≤ 0.30 in C) holds for both
  (`w9` 5.5 to 12.8%, `w14` 3.0 to 12.4%); it carries no claim (§11).
- What follows for the claim: "motion per fixed interval" holds for
  increasing clocks only. Prop. 1 at c = −1 asks for v under the true
  decreasing clock; `w14` gives the displacement of the pair shown. This
  is what `w16` would train. Decision on `w16`: open.

### Compute per update, read 2026-12-13

Medians of `iter-time(ms)` and `gpu-time(ms)` in `log_r0.csv` of each run
folder, pasted from the server. No line and no prediction: a measurement
for the paper.

| Run | Wall, ms | GPU, ms |
|---|---|---|
| `w0-warm-control`; seed 1239 | 1892; 1716 | 1626; 1460 |
| `w10-warm-anchored` | 1834 | 1579 |
| `w8-warm-varied`; `w9-warm-varied-timed` | 1806; 1809 | 1550; 1553 |
| `w13-warm-canonical-fixed` | 2019 | 1633 |
| `w14-warm-canonical-instant`; seeds 1239, 2239; `-e60` | 1955; 1946, 1912; 1948 | 1571; 1562, 1528; 1565 |
| `w14-...-e90`, first 1,838 updates | 1888 | 1506 |
| `w11-warm-canonical-timed`; `w12-warm-canonical` | 3044; 3251 | 2588; 2799 |

- `w14` against the unchanged recipe (`w0`): about 7% more wall time per
  update (mean of four runs against the mean of two), nothing measurable
  on the GPU. The two `w0` runs are 10% apart, more than the difference,
  so the statement is "under 10%". 9,000 updates: 4.9 h against 4.3 to
  4.7 h.
- The added time is outside the GPU: about 385 ms for `w14` and `w13`
  against about 260 ms for `w0` and `w10`. Attributed to decoding the
  further frame of each canonical pair; not measured apart.
- With canonical targets the teacher's pass replaces the moving-average
  encoder's target pass (`train.py`, `forward_target`; checked in the
  code), which is why the GPU time does not rise.
- `w11` and `w12` took about 60% longer per update than `w14`. **Not
  explained.** Whether another job shared the GPU is not known. These two
  times are used in no cost claim and no cause is stated.
- Peak memory is not in these files.

### R1 and R2 by place in the clip and on the DAVIS-2016 videos, 2026-12-13 (commit `d6483c5`, no GPU)

`reanalyse` on the eleven saved `_tokens.npz` files, places rebuilt from
the frame counts (`--davis`), list `ImageSets/2016/val.txt`. Nothing was
recomputed on the GPU: same features, same map M, same moving-token rule.
Output: `$L/realvideo/reanalyse/g0_reanalyse_<run>_parts.json`.

Tokens: 62,592 moving of 125,184 scored (24 videos, 63 clips). First
token 7,763 of 16,128; middle tokens 48,552 of 96,768; last token 6,277
of 12,288 (48 of the 63 clips, in 17 videos). DAVIS-2016 videos (17):
48,515 of 91,136; the other 7: 14,077 of 34,048. The gate (share reading
0.25 s at the fitted cell) passes in every part of every model (72 to
95%).

**By place.** R1, then R2, with intervals over videos.

| Model | Updates | R1 first | R1 middle | R1 last | R2 first | R2 middle | R2 last |
|---|---|---|---|---|---|---|---|
| Meta | – | 0.86 [0.80, 0.90] | 0.86 [0.82, 0.89] | 0.88 [0.82, 0.92] | – | – | – |
| `w12` | 9,000 | 0.71 [0.66, 0.77] | 0.70 [0.66, 0.74] | 0.82 [0.79, 0.86] | – | – | – |
| `w9` | 9,000 | 0.80 [0.74, 0.84] | 0.80 [0.76, 0.84] | 0.83 [0.77, 0.87] | 0.07 [0.06, 0.07] | 0.07 [0.06, 0.08] | 0.04 [0.04, 0.05] |
| `w14` | 3,000 | 0.78 [0.73, 0.81] | 0.79 [0.76, 0.82] | 0.84 [0.80, 0.88] | 0.13 [0.12, 0.14] | 0.12 [0.12, 0.13] | 0.07 [0.06, 0.08] |
| `w14` | 6,000 | 0.37 [0.34, 0.40] | 0.37 [0.34, 0.40] | 0.59 [0.57, 0.61] | 0.45 [0.43, 0.47] | 0.44 [0.41, 0.46] | 0.25 [0.22, 0.28] |
| `w14` | 9,000 | 0.21 [0.19, 0.24] | 0.21 [0.19, 0.24] | 0.51 [0.48, 0.53] | 0.57 [0.54, 0.59] | 0.54 [0.52, 0.56] | 0.27 [0.24, 0.29] |
| `w14` seed 1239 | 9,000 | 0.22 [0.19, 0.25] | 0.22 [0.19, 0.24] | 0.52 [0.49, 0.54] | 0.57 [0.54, 0.60] | 0.54 [0.52, 0.56] | 0.27 [0.24, 0.29] |
| `w14` seed 2239 | 9,000 | 0.21 [0.19, 0.24] | 0.22 [0.19, 0.24] | 0.52 [0.49, 0.54] | 0.57 [0.54, 0.60] | 0.54 [0.52, 0.56] | 0.27 [0.24, 0.29] |
| `w14-e60` | 12,000 | 0.15 [0.13, 0.17] | 0.15 [0.13, 0.17] | 0.49 [0.46, 0.52] | 0.62 [0.59, 0.65] | 0.60 [0.57, 0.62] | 0.26 [0.24, 0.29] |
| `w14-e60` | 15,000 | 0.11 [0.09, 0.13] | 0.13 [0.11, 0.15] | 0.49 [0.45, 0.52] | 0.67 [0.63, 0.70] | 0.64 [0.61, 0.66] | 0.26 [0.23, 0.29] |
| `w14-e60` | 18,000 | 0.08 [0.06, 0.10] | 0.10 [0.08, 0.12] | 0.48 [0.45, 0.52] | 0.70 [0.67, 0.74] | 0.67 [0.65, 0.70] | 0.26 [0.23, 0.28] |

Against the prediction of §11 (2026-12-13):

- Meta, three places within 0.03 of each other: **holds** (0.86, 0.86,
  0.88).
- `w14`, first token within 0.03 of the middle: **holds** (0.00 at epoch
  30, 0.02 at epoch 60).
- `w14`, last token above the middle by 0.03 to 0.15: **wrong**. It is
  0.30 above at epoch 30 (all three seeds) and 0.38 above at epoch 60.
  The reason given for expecting less (few tokens read exactly 0.25 s,
  so lookup cannot be working) was a bad argument: a lookup that is
  blurred moves the reading toward 0.25 s without landing on it.
- Decision rule: last minus middle, after subtracting Meta's own 0.02, is
  0.28 and 0.36, above 0.15. **Lookup is a large part. The word
  "conversion" is withdrawn for R1; the claim becomes "the feature uses
  the scale of time".** In the paper the R1 slope is now the "interval
  slope". This file keeps the name R1.

What else the table shows.

- From 9,000 to 18,000 updates the last token does not move (R1 0.51,
  0.49, 0.49, 0.48; R2 0.27, 0.26, 0.26, 0.26) while the middle tokens go
  from 0.21 to 0.10 and from 0.54 to 0.67. Everything longer training
  bought is in tokens that have the later frame in their clip. The
  prediction for epoch 90 (R1 0.10 to 0.12 over all tokens) is therefore
  a prediction about lookup.
- Exact readings of 0.25 s off a shorter pair, at 18,000 updates: 24.5 to
  32.9% for first and middle tokens, 7.5 to 10.7% for the last (Meta's
  last token: 1.0 to 4.4%). The last token shown a 1/24 s pair reads that
  pair in 24% of cases (Meta 81%) with a median reading of 1/12 s.
- `w12` (canonical targets, no time) is at 0.70 where a later token
  exists and at 0.82 on the last token, against Meta's 0.86 and 0.88.
  Most of its "0.15 below Meta" is therefore also the next token's frame,
  which a model can take without knowing times; in the test clip that
  frame is the right one. What is left for a guess from content is at
  most 0.06. This corrects the reading of `w12` in PROGRESS §5.3 ("some
  conversion is guessed from content"). The mechanism is our reading; it
  was not tested apart.
- `w9` shows no effect of place on R1 beyond Meta's (0.83 against 0.80).
- R2 of the last token is half that of the others at every epoch from 20
  on: the clock is followed mostly by tokens that can find a frame.

Limits.

- The last-token slope (about 0.5) is an upper bound on rescaling, not a
  measure of it. Earlier tokens 0.25 s apart remain in the clip and the
  motion over 0.25 s can be extrapolated from them.
- The last token is scored in 48 of 63 clips (17 videos); the other
  places in all 63. Not crossed with place. Differences between subsets
  of videos elsewhere in this entry are at most 0.11, against an effect
  of 0.30 to 0.38.
- The first token is the control for the edge of a clip. It is not a
  perfect one: it lacks earlier context, the last token lacks later.
- The rendered speed test has not been scored by place. For a rigid
  translation both routes give the same answer, so its slope does not
  say which was used.
- The same holds in training: with token spacings of 1, 2, 3 or 6 frames
  the frame 0.25 s after a token's first frame is another frame of the
  clip. Counted the same day (§11, T5): for a third of the tokens of free
  clips that need another frame.

Tests this result calls for. 1 and 2 were built the same day with their
predictions (§11, "tests with the frame taken away": T1, T2, and T3 to T5
beside them); none of T1 to T4 has been run. 3 is not built and, after
the count T5, less promising than it looked.

1. R1 and R2 on a clip of one token (two frames and their times): no
   other frame to use. Needs the GPU, minutes per model. Out of the
   student's training distribution in length; the teacher already sees
   such clips.
2. R1 with tokens 1/3 s apart: no shown frame lies 0.25 s after a
   token's first frame for the pairs below 0.25 s, but a frame two
   frames later does, so interpolation remains possible.
3. A training arm in which the canonical frame is never another frame
   of the clip, to ask whether rescaling can be learned when lookup is
   not available.

**Prediction for the epoch-90 run by place, written before it is
scored.** Epochs 70, 80, 90: last token R1 0.46 to 0.50 and R2 0.24 to
0.28 (no change); middle tokens R1 0.07 to 0.09 and R2 0.69 to 0.74 at
epoch 90.

**DAVIS-2016 videos only.**

| Model | Updates | R1 all | R1 2016 (17) | R1 other (7) | R2 all | R2 2016 | R2 other |
|---|---|---|---|---|---|---|---|
| Meta | – | 0.86 | 0.89 [0.85, 0.92] | 0.78 [0.70, 0.84] | – | – | – |
| `w12` | 9,000 | 0.71 | 0.73 [0.68, 0.78] | 0.65 [0.58, 0.71] | – | – | – |
| `w9` | 9,000 | 0.81 | 0.83 [0.78, 0.87] | 0.71 [0.63, 0.79] | 0.07 | 0.06 | 0.07 |
| `w14` | 3,000 | 0.80 | 0.82 [0.79, 0.84] | 0.71 [0.65, 0.77] | 0.12 | 0.12 | 0.12 |
| `w14` | 6,000 | 0.39 | 0.39 [0.35, 0.42] | 0.42 [0.39, 0.43] | 0.42 | 0.44 | 0.37 |
| `w14` | 9,000 | 0.24 | 0.23 [0.20, 0.26] | 0.29 [0.26, 0.30] | 0.52 | 0.52 | 0.49 |
| `w14` seeds 1239, 2239 | 9,000 | 0.25, 0.25 | 0.23, 0.23 | 0.29, 0.29 | 0.52, 0.52 | 0.53, 0.53 | 0.49, 0.49 |
| `w14-e60` | 12,000 | 0.19 | 0.17 [0.15, 0.20] | 0.23 [0.21, 0.25] | 0.57 | 0.57 | 0.55 |
| `w14-e60` | 15,000 | 0.16 | 0.15 [0.13, 0.17] | 0.21 [0.18, 0.23] | 0.60 | 0.61 | 0.59 |
| `w14-e60` | 18,000 | 0.14 | 0.12 [0.11, 0.14] | 0.18 [0.15, 0.21] | 0.64 | 0.64 | 0.63 |

- Prediction (R1 on the DAVIS-2016 test videos within 0.05 of all test
  videos, for `w14` at epochs 30 and 60 and for Meta): **holds** (0.01,
  0.02, 0.03). No R1 or R2 in the table moves by more than 0.03.
- The two subsets differ from each other by more than 0.05 (Meta 0.11,
  `w14` 0.06). By the rule written with the prediction, the other seven
  videos differ in rate or in kind and the claim is stated on the
  DAVIS-2016 subset. In kind is shown: models that take no time (Meta,
  `w12`) are lower there too, and every model's gate share and margins
  are lower. Whether they also differ in rate cannot be told from this.
- On the DAVIS-2016 subset the lines are still missed (R1 0.12 with a
  median reading of 0.25 s at two of four pairs at epoch 60; R2 0.64).
- Not established by this: that DAVIS-2016 is 24 fps. That rests on a
  secondary source (open item: Perazzi et al. 2016).

### Tokens fed alone (T1) and the rendered test on two frames (T3), 2026-12-13 (commit `0202f2c`)

Run on the server while the epoch-90 run was training. Files:
`$L/realvideo/g0_realvideo_<run>_alone.json` (and `_tokens.npz`),
`$L/velocity_frames2/g0_velocity_<run>_frames2.json`,
`$L/realvideo/reanalyse/g0_reanalyse_<run>_places.json`,
`$L/realvideo/g0_realvideo_<run>_stride8.json`.

**T1. Real video, each token fed alone.** The 62,592 moving tokens of the
default run (125,184 scored), same candidates and cells; M fitted on
tokens fed alone.

| Model | Updates | Gate | R1 alone | R2 alone | For comparison, in a clip: R1 all / last token | R2 all / last token |
|---|---|---|---|---|---|---|
| Meta | – | 100% | 1.00 [1.00, 1.00] | – | 0.86 / 0.88 | – |
| `w12` | 9,000 | 100% | 0.99 [0.98, 1.00] | – | 0.71 / 0.82 | – |
| `w9` | 9,000 | 100% | 0.99 [0.98, 0.99] | 0.00 [0.00, 0.00] | 0.81 / 0.83 | 0.07 / 0.04 |
| `w14` | 9,000 | 99% | 0.58 [0.54, 0.61] | 0.23 [0.21, 0.24] | 0.24 / 0.51 | 0.52 / 0.27 |
| `w14-e60` | 18,000 | 99% | 0.50 [0.47, 0.54] | 0.24 [0.22, 0.26] | 0.14 / 0.48 | 0.64 / 0.26 |

Against the predictions of §11 (T1):

- Instrument check, Meta alone reads the pair shown exactly: **holds**
  (1.00 [1.00, 1.00], gate 100%).
- `w14` R1 between 0.45 and 0.75: **holds** (0.58, 0.50). R2 between 0.10
  and 0.30: **holds** (0.23, 0.24). Gate passes: **holds** (99%).
- `w14` the same at both epochs within 0.05: **wrong**, it fell by 0.08.
  Rescaling did improve a little with training; the statement of the
  by-place entry that longer training bought only lookup is too strong
  ("mostly").
- `w12` and `w9` between 0.85 and 1.00: **holds** (0.99, 0.99).
- The same at the three places within 0.05: **holds** (first, middle,
  last: 0.60, 0.57, 0.57 at epoch 30 and 0.54, 0.50, 0.50 at epoch 60;
  R2 0.22 to 0.24 everywhere). Meta is 1.00 and `w12`, `w9` are 0.99 at
  every place.
- Decision rule: `w14` alone is between 0.30 and 0.80. **Partial
  rescaling, reported with this number as its measure.**

What it shows.

- A token by itself moves about half of the way from the pair it shows to
  a fixed 0.25 s (0.50 to 0.58), and a quarter of the way after a false
  clock. Nothing else is in the input, so this is rescaling of what the
  token shows.
- It needs both ingredients. Canonical targets without time: 0.99. Time
  without canonical targets: 0.99, and R2 0.00. So `w12`'s in-clip
  0.71 was entirely the other frames (nothing is guessed from content),
  and `w9` does nothing with a clock when it has one token.
- The lone token agrees with the last token of a clip (0.58 and 0.50
  against 0.51 and 0.48; R2 0.23 and 0.24 against 0.27 and 0.26). The
  last token's earlier neighbours add little.
- The in-clip result (0.24, 0.14) is therefore about half rescaling and
  half a frame found in another token. The word "conversion" stands for
  the half that survives alone; the pre-registered lines are still
  missed, further than before when judged on a lone token.
- Limit: two frames is shorter than any clip the student trained on. The
  gate (99%) and the agreement with the last token of a full clip argue
  against a large cost; T2 keeps the clip length and has not been run.

**T3. Rendered speed test on clips of two frames.** Slope of the transfer
error for a readout fitted at 1/24, 1/12, 1/6, 1/4 s; pan, then object.

| Model | Updates | Slope, pan | Slope, object | In a 16-frame clip | Error at the fitted interval, octaves |
|---|---|---|---|---|---|
| Meta | – | 0.72, 0.74, 0.76, 0.72 | 0.66, 0.72, 0.73, 0.66 | 0.71 to 0.80 | 0.43 to 0.57 |
| `w9` | 9,000 | 0.74, 0.63, 0.59, 0.58 | 0.64, 0.61, 0.57, 0.52 | 0.30 to 0.37 | 0.40 to 0.61 |
| `w14` | 9,000 | −0.04, −0.07, −0.07, −0.01 | −0.17, −0.12, −0.08, 0.03 | −0.16 to 0.10 (three seeds) | 0.34 to 0.46 |
| `w14-e60` | 18,000 | 0.01, −0.02, −0.03, 0.04 | −0.12, −0.09, −0.04, 0.09 | – | 0.33 to 0.46 |

Fitted at 1/4 s and used at 1/24 s: Meta 1.92 (pan) and 1.86 (object);
`w14` 0.41 and 0.46; `w14-e60` 0.38 and 0.48. Always answering the mean is
off by 1.50.

Against the predictions of §11 (T3):

- Meta between 0.70 and 1.00 on both families: **holds on pan, misses on
  object by 0.04** (0.66 at two fitted intervals).
- `w14` between 0.20 and 0.60: **wrong**. It is −0.17 to 0.09, the same as
  in a 16-frame clip.
- Decision rule: `w14` is at most 0.15 on both families. **On rendered
  translation the encoder rescales what one token shows; the rendered
  claim stands without other frames.**
- `w9` (no prediction written): 0.52 to 0.74 on two frames against 0.30 to
  0.37 in a 16-frame clip. Most of what supplied time alone buys on the
  rendered test needs the other frames of the clip; on a single token it
  is between 0.02 above and 0.17 below Meta.

**T4. Places inside the clips that have a last token** (48 of 63 clips;
5,773 moving first tokens, 36,861 moving middle tokens; `reanalyse`, no
GPU, all sixteen files).

- Prediction, middle tokens inside those clips within 0.03 of the middle
  tokens over all clips, for every model, R1 and R2: **holds**. The
  largest difference is 0.01 (for example `w14` epoch 60: R1 0.10 and
  0.10, R2 0.68 and 0.67; epoch 30: 0.21 and 0.21, 0.54 and 0.54; Meta
  0.86 and 0.86). First tokens: within 0.02.
- With T1 by place this closes the limit noted for the by-place result:
  the gap between the last token and the others is not an effect of
  which clips, or which frames of the videos, the last token is scored
  on. Inside the same clips it is 0.30 (epoch 30) and 0.38 (epoch 60),
  and with every token fed alone it is 0.00.

**T2. Tokens 1/3 s apart (`--stride 8`).** 16 test videos and 44 fit
videos are long enough (24 and 54 in the default layout); 38,272 moving
tokens of 76,544.

| Model | Updates | Gate | R1 | R2 | Default layout, all 24 videos: R1, R2 |
|---|---|---|---|---|---|
| Meta | – | 84% | 0.86 [0.80, 0.90] | – | 0.86 |
| `w12` | 9,000 | 87% | 0.60 [0.54, 0.65] | – | 0.71 |
| `w14` | 9,000 | 91% | 0.30 [0.28, 0.33] | 0.42 [0.39, 0.44] | 0.24, 0.52 |
| `w14-e60` | 18,000 | 94% | 0.17 [0.15, 0.19] | 0.53 [0.50, 0.57] | 0.14, 0.64 |

- Prediction, Meta within 0.05 of 0.86: **holds** (0.86).
- Prediction, `w14` at epoch 60 between 0.20 and 0.40: **wrong by 0.03**
  (0.17).
- The slope alone could not be read: `w12`, which has no time, also
  falls in this layout (0.60), because a slope falls whenever readings
  are pulled toward the next token's frame, here 1/3 s after the token's
  first frame. So the readings per cell were read off the result files,
  and the default layout was scored on the same 16 videos
  (`reanalyse --videos-file long16.txt`).

| Same 16 videos | Meta | `w12` | `w14` | `w14-e60` |
|---|---|---|---|---|
| R1, default layout (frame present) | 0.86 | 0.71 | 0.25 | 0.14 |
| R1, tokens 1/3 s apart (frame absent) | 0.86 | 0.60 | 0.30 | 0.17 |
| R1, each token alone (all 24 videos) | 1.00 | 0.99 | 0.58 | 0.50 |

Share of moving tokens reading 1, 2, 3, 4, 6, 8, 12 frames, true clock
(6 frames is 0.25 s; 8 frames is where the next token starts at stride
8). Default and alone over all 24 videos, stride 8 over 16.

| `w14-e60` | pair 1 | pair 2 | pair 4 |
|---|---|---|---|
| default | 7, 11, 13, 17, **29**, 19, 5 | 3, 13, 16, 19, **24**, 20, 5 | 1, 3, 10, 51, **24**, 9, 3 |
| stride 8 | 9, 13, 14, 16, **18**, 23, 6 | 4, 18, 20, 20, **17**, 15, 5 | 1, 3, 10, 60, **18**, 6, 2 |
| alone | 26, 28, 19, 13, **7**, 5, 2 | 6, 34, 26, 18, **9**, 5, 2 | 1, 3, 9, 67, **14**, 4, 1 |

`w14` at epoch 30: default 20, 18, 19 at 0.25 s; stride 8 14, 13, 15;
alone 6, 6, 10. `w12` at pair 1: default 52, 23, 11, 7, 4, 2, 1; stride 8
40, 23, 14, 11, 7, 5, 1; alone 98, 2, 0, 0, 0, 0, 0. Meta is the same in
default and stride 8 (79% at the pair shown) and exact alone.

- By the rule written (below 0.20: interpolates a frame about as well as
  it finds one): **yes by the slope** (0.17 against 0.14 on the same
  videos, 0.30 against 0.25), **less so by the exact reading**: the share
  at 0.25 s falls from 29, 24, 24% to 18, 17, 18%, and for the shortest
  pair the commonest reading becomes 0.33 s, the next token's frame as it
  stands.
- So most of what a clip adds to a lone token (0.50 to 0.14) does not
  need the exact frame; a frame two frames later does nearly as well.
  With the last token (only earlier frames: 0.48, no better than alone)
  this says the model interpolates between frames it can place in time
  around the wanted moment and does not extrapolate past the frames it
  has. "Lookup" was too narrow a word: it is use of the neighbouring
  frames, placed by their times.
- `w12` without time is also moved by the neighbouring frames (0.71,
  0.60) but its readings do not gather at 0.25 s (4% and 7% at pair 1):
  other frames blur its reading, and time is what turns them into an
  estimate.
- The clip length is kept here, so the fall from alone (0.50) to in-clip
  (0.14 to 0.17) is not a cost of the two-frame clip being short.
- Limits: 16 videos, the longer ones (fast, short videos are left out);
  the 24-video numbers for default and alone in the table of shares are
  not on the same sample as stride 8.

Read together: rescaling from one token is complete on rendered rigid
translation and about half on real video. The difference between the two
is not explained. Candidates, untested: on real motion the target for a
short pair is partly a forecast (acceleration, occlusion, things entering
the frame); the rendered readout is fitted and may use any part of the
feature, while the real-video reading sees only the part that lines up
with the teacher's.

### `w14` from epoch 60 to epoch 90, scored 2026-12-13 (commit `0202f2c`)

`w14-warm-canonical-instant-e90`, checkpoints `e69`, `e79`, `e89`
(21,000, 24,000, 27,000 updates). Files in `$L/realvideo/` and
`$L/realvideo/reanalyse/`; tracking and the rendered speed test in the
run's `g1/`.

| Epoch | R1 | R2 | R2, all 15 cells | Gate | Median reading at pairs of 1, 2, 4, 6 frames, s | Share at 0.25 s, % |
|---|---|---|---|---|---|---|
| 70 | 0.12 [0.10, 0.14] | 0.66 [0.63, 0.69] | 0.68 | 93% | 0.25, 0.25, 0.167, 0.25 | 31, 26, 25, 93 |
| 80 | 0.10 [0.09, 0.12] | 0.68 [0.65, 0.70] | 0.70 | 93% | 0.25, 0.25, 0.167, 0.25 | 33, 27, 26, 93 |
| 90 | 0.09 [0.08, 0.11] | 0.69 [0.66, 0.72] | 0.72 | 94% | 0.25, 0.25, 0.167, 0.25 | 34, 28, 27, 94 |

By place (first, middle, last token; inside the clips that have a last
token every value is within 0.01):

| Epoch | R1 | R2 |
|---|---|---|
| 70 | 0.06, 0.08, 0.47 | 0.74, 0.70, 0.26 |
| 80 | 0.04, 0.07, 0.46 | 0.76, 0.72, 0.27 |
| 90 | 0.03, 0.06, 0.46 | 0.79, 0.73, 0.27 |

Each token fed alone, epoch 90: gate 99%, **R1 0.47 [0.43, 0.51], R2
0.25 [0.22, 0.27]** (epoch 30: 0.58, 0.23; epoch 60: 0.50, 0.24).

Rendered speed test at epoch 90, pan (16 frames): slope −0.08, −0.09,
−0.08, +0.01 for a readout fitted at 1/24, 1/12, 1/6, 1/4 s; error at
the fitted interval 0.36, 0.33, 0.32, 0.32 octaves; fitted at 1/4 s and
used at 1/24 s: 0.48 (epoch 60: slope −0.10 to 0.00, 0.46). The
prediction (inside −0.16 to 0.10) **holds on pan**. Object family
(received 2026-12-14): slope −0.14, −0.08, 0.00, +0.09; error at the
fitted interval 0.43, 0.40, 0.38, 0.33; fitted at 1/4 s and used at
1/24 s: 0.58. **Holds on object.**

Tracking at epoch 90, J&F: F0 68.5, F3 68.7, F5 68.7 (Meta 68.9, 69.1,
69.3; epoch 30: 68.4, 68.3, 68.7; epoch 60: F0 68.4, F3 68.2). Small,
medium, large objects at F0: 46.1, 70.9, 78.6.

Against what was written before the run and before the scoring:

- Stop rule at epoch 70 (R1 not below 0.14 and R2 not above 0.64): not
  met (0.12, 0.66).
- R1 at epoch 90 between 0.10 and 0.12: **wrong by 0.01** (0.09).
- R2 at epoch 90 between 0.70 and 0.76: **wrong by 0.01** (0.69). By the
  rule written (below 0.70) this is **read as flattening**. The margin
  is inside the interval of the estimate, so the rule alone would be a
  thin basis; the gains agree with it. Per ten epochs from epoch 30:
  R2 +0.05, +0.03, +0.04, +0.02, +0.02, +0.01; R1 −0.05, −0.03, −0.02,
  −0.02, −0.02, −0.01.
- Neither line met at epoch 90: **holds**. R2 is 0.69. For R1 the slope
  passes and the median reading is 0.167 s for the pair of 4 frames
  (47% of the moving tokens read the pair shown there), as predicted.
- By place at epoch 90: last token R1 0.46 to 0.50 **holds** (0.46), R2
  0.24 to 0.28 **holds** (0.27); middle tokens R1 0.07 to 0.09 **wrong
  by 0.01** (0.06), R2 0.69 to 0.74 **holds** (0.73).
- Each token alone at epoch 90, R1 0.44 to 0.50 and R2 0.22 to 0.27:
  **holds** (0.47, 0.25).
- Tracking within 1 point of Meta in every format: **holds** (−0.4,
  −0.4, −0.6). F3, which was at −0.9 at epoch 60, is at −0.4.

What it shows.

- The curve is flattening near epoch 90, as the project owner guessed.
  Over the last 9,000 updates R1 moved by −0.05 and R2 by +0.05, against
  −0.10 and +0.12 over the 9,000 before. R2 is 0.11 short of its line and
  gained 0.01 in the last 3,000 updates.
- What still moves is the part that uses other frames: middle tokens
  0.10 to 0.06 and R2 0.67 to 0.73 from epoch 60 to 90. What a token
  carries by itself has nearly stopped: alone 0.58, 0.50, 0.47; last
  token 0.51, 0.48, 0.46; and the clock slope of a lone token has not
  moved since epoch 30 (0.23, 0.24, 0.25; last token 0.27, 0.26, 0.27).
- Tracking does not fall with more training.
- Our reading, not a measurement: more training of this recipe will not
  reach either line. The run is one seed from epoch 30 on.

### `w16` (signed spacing), epochs 70, 80, 90, scored 2026-12-14 (commit `f9e04b0`)

`w16-warm-canonical-signed-e90`, trained 2026-12-13 19:38 to 2026-12-14
01:03 and scored by `scripts/overnight_continuation.sh` (every step
`ok`). The training log shows `'p_reverse': 0.5`, so the run counts as
`w16`. Control: `w14-warm-canonical-instant-e90` (entry above), from the
same epoch-60 weights. Files: `$L/clocksign/`, `$L/realvideo/`,
`$L/realvideo/reanalyse/`, the run's `g1/`.

**Sign test, condition C** (frames reversed, true decreasing clock), at
δ = 1/24, 1/12, 1/6, 1/4 s; 56,448 moving tokens.

| Epoch | Direction share (reads a pair that runs as filmed), % | Slope among those | Reads the 0.25 s pair as filmed, % | Reads the pair shown, % | Slope `ahead` (as shown) |
|---|---|---|---|---|---|
| `w14`, 30 (on record) | 3.0 to 12.4 | – | under 2 | 74, 47, 71, 86 | 0.86 |
| `w14` control, 90 | 5.1, 23.0, 5.9, 1.7 | 0.42 [0.33, 0.50] | 0.4, 3.7, 1.0, 0.3 | 79.6, 31.8, 69.1, 89.7 | 0.87 [0.85, 0.89] |
| `w16`, 70 | 80.9, 81.1, 77.5, 67.6 | −0.03 | 27.7, 23.4, 20.4, 19.1 | 4.8, 4.5, 5.2, 7.9 | 0.10 |
| `w16`, 80 | 85.7, 84.8, 82.7, 78.0 | −0.03 | 33.8, 27.1, 24.7, 26.5 | 3.0, 3.5, 3.6, 4.8 | 0.04 |
| `w16`, 90 | 87.1, 86.0, 84.2, 80.4 [78.3, 82.3] | −0.03 [−0.04, −0.02] | 36.7, 29.0, 26.6, 29.5 | 2.5, 3.1, 3.3, 4.1 | 0.03 |

Conditions A and B at epoch 90: direction share 89.4, 90.6, 94.3, 99.1
in A and 10.2, 9.2, 5.5, 0.9 in B (B mirrors A, as it should: an
increasing clock on reversed frames is an ordinary video); slope `ahead`
0.09 in A, 0.07 in B. V0, A minus B: +0.02 [0.00, 0.03]. S2, direction
share C minus B: +76.9, +76.9, +78.7, +79.5 points.

**Real video, increasing clock.**

| Epoch | R1 `w16` | R1 control | R2 `w16` | R2 control |
|---|---|---|---|---|
| 70 | 0.12 [0.10, 0.14] | 0.12 | 0.66 [0.62, 0.68] | 0.66 |
| 80 | 0.10 [0.08, 0.12] | 0.10 | 0.69 [0.66, 0.72] | 0.68 |
| 90 | 0.08 [0.07, 0.10] | 0.09 | 0.71 [0.68, 0.74] | 0.69 |

By place at epoch 90 (first, middle, last): R1 0.02, 0.04, 0.50
(control 0.03, 0.06, 0.46); R2 0.81, 0.76, 0.24 (control 0.79, 0.73,
0.27). The last token at epochs 70 and 80: R1 0.56, 0.53 and R2 0.19,
0.22 (control 0.47, 0.46 and 0.26, 0.27). Median reading at epoch 90:
0.25, 0.25, 0.167, 0.25 s, as the control.

Each token fed alone, epoch 90: gate 96%, **R1 0.52 [0.48, 0.57], R2
0.14 [0.12, 0.16]** (control 0.47 [0.43, 0.51] and 0.25 [0.22, 0.27]).

Tracking at epoch 90, J&F: F0 68.4, F3 69.1, F5 69.3 (control 68.5,
68.7, 68.7; Meta 68.9, 69.1, 69.3).

Rendered speed test at epoch 90: pan slope −0.05, −0.06, −0.06, +0.02;
object −0.07, 0.00, +0.05, +0.12 [0.11, 0.14]; error at the fitted
interval 0.31 to 0.37 (pan) and 0.33 to 0.42 (object); fitted at 1/4 s
and used at 1/24 s: 0.50 (pan), 0.64 (object). Control: pan −0.09 to
0.01 and 0.48; object −0.14, −0.08, 0.00, +0.09 and 0.58, error at the
fitted interval 0.33 to 0.43.

Against the lines (§11):

- C: direction share ≥ 0.80 at every δ, with slope among the forward
  readings ≤ 0.20: **met at epoch 90** (87.1, 86.0, 84.2, 80.4; −0.03).
  At 1/4 s the value is 0.4 points over the line and its interval runs
  from 78.3. Not met at epochs 70 and 80.
- R1 no more than 0.03 above the control at the same epoch: **met**
  (0.00, 0.00, −0.01).
- Tracking within 1 point of the control in every format: **met** (−0.1,
  +0.4, +0.6).
- B stays like A (V0 within 0.05): **holds** (+0.02).

Against the predictions:

- Direction share in C above 50% at every δ: **holds**. Share reading
  the 0.25 s pair as filmed above 10% at every δ: **holds**.
- The C line not met at epoch 90: **wrong**; it is met, narrowly at one
  δ. The sign was learned faster than the forward conversion had been.
- R1 0.12 to 0.15: **wrong** (0.08). Halving the forward free clips cost
  nothing on R1 in a clip.
- Tracking unchanged: **holds**.
- Alone, R1 0.47 to 0.53: **holds** (0.52). Alone, R2 0.22 to 0.27:
  **wrong** (0.14).
- Stop rule (direction share in C below 20% at every δ at epoch 70): not
  met (67.6 to 81.1).

What it shows.

- With reversed clips and their true times in training, the feature
  describes the scene as filmed under a clock of either sign, at no
  measured cost to R1, R2 or tracking in a clip. The S2 failure of `w14`
  is a matter of what was trained, not of the method.
- It does not improve what a token carries by itself, and lowers its
  use of the clock: alone, R2 falls from 0.25 to 0.14, and the last
  token of a clip is worse early in the run (R1 0.56 at epoch 70 against
  0.47) and still a little worse at epoch 90 (0.50 against 0.46).
  Reading, not measured: a reversed token never shows the interval it
  must describe, so reversed clips can only be solved from the frames of
  other tokens, and training moves toward using them.
- Rendered object family: the slope for a readout fitted at 1/4 s is
  0.12 and its transfer to 1/24 s costs 0.64 octaves; the control at
  the same epoch has 0.09 and 0.58, with the same error at the fitted
  intervals. The slopes of `w16` are 0.03 to 0.08 above the control's on
  object and 0.01 to 0.03 on pan: a small shift toward displacement,
  inside the range called a speed code.

Limits.

- The limit of the design stands (§11): in training and in C the sign of
  the interval inside a token equals the sign of the spacing between
  tokens. The pass shows that the code follows the direction of the
  clock across the clip, not that it reads the sign inside a token. A
  lone backward pair, and frames swapped inside tokens only, are not
  built.
- One run.
- The control on the sign test at epoch 90 (scored 2026-12-14 after
  the prediction was written: direction share in C under 15% at every
  δ, slope `ahead` in C at least 0.75, at least 60% reading the pair
  shown at 1/24 s). Direction share 5.1, 23.0, 5.9, 1.7: **wrong at
  1/12 s** (23.0), holds at the others. Slope `ahead` 0.87: **holds**.
  79.6% read the pair shown at 1/24 s: **holds**. So 60 more epochs of
  the unchanged recipe leave the S2 failure as it was at epoch 30; the
  difference to `w16` is the reversed clips. In A and B the control
  reads as `w16` does (slope `ahead` 0.10 and 0.09; V0 +0.01).
- The interval at 1/4 s includes values under the line.

### Readings per pair at epoch 90, read off the result files 2026-12-14

Share in percent of moving tokens reading 1, 2, 3, 4, 6, 8, 12 frames
(6 frames is 0.25 s), true clock, all 24 test videos. No prediction: a
description of what the slopes summarise, and the numbers of the paper's
figure of readings.

| Pair shown | Control (`w14`), in a clip | Control, alone | `w16`, in a clip | `w16`, alone |
|---|---|---|---|---|
| 1 frame | 5, 9, 11, 16, **34**, 21, 5 | 23, 26, 20, 15, **8**, 5, 2 | 5, 8, 10, 15, **38**, 19, 5 | 34, 23, 15, 11, **8**, 6, 3 |
| 2 frames | 3, 10, 13, 17, **28**, 24, 5 | 6, 31, 26, 19, **10**, 6, 3 | 3, 10, 12, 15, **30**, 26, 5 | 13, 33, 20, 15, **9**, 6, 4 |
| 4 frames | 1, 3, 10, 47, **27**, 10, 3 | 1, 3, 10, 61, **16**, 6, 2 | 1, 3, 10, 45, **26**, 11, 3 | 3, 7, 16, 50, **15**, 7, 3 |
| 6 frames | 0, 0, 1, 2, **94**, 3, 0 | 0, 0, 0, 0, **99**, 0, 0 | 0, 0, 1, 2, **93**, 3, 1 | 0, 0, 0, 1, **96**, 2, 0 |

- A low slope is a statement about where the readings are centred. In a
  clip 27 to 34% of tokens read exactly 0.25 s off a shorter pair, and
  about as many read 0.167 or 0.333 s. Alone, 8 to 16% read 0.25 s and
  the commonest reading is the pair shown or one step longer.
- `w16` alone reads the pair shown more often at a one-frame pair (34%
  against 23%), in line with its lone-token slopes (§ above).

### Batch of 2026-12-14: other seeds alone, tokens 1/3 s apart and two-frame rendered test at epoch 90

Predictions in §11 (2026-12-14). Files: `$L/realvideo/*_alone.json`,
`*_stride8.json`, `$L/velocity_frames2/`.

**Tokens fed alone, the three runs of `w14` at epoch 30.**

| Run | Gate | R1 | R2 |
|---|---|---|---|
| first (on record) | 99% | 0.58 [0.54, 0.61] | 0.23 [0.21, 0.24] |
| seed 1239 | 99% | 0.57 [0.54, 0.61] | 0.22 [0.21, 0.24] |
| seed 2239 | 99% | 0.54 [0.51, 0.57] | 0.24 [0.22, 0.26] |

- R1 0.55 to 0.61: **holds for seed 1239, misses by 0.01 for seed 2239**.
  R2 0.21 to 0.25: **holds**. Both inside the band of 0.50 to 0.66, so
  the lone-token number is stable across runs: 0.54 to 0.58 at epoch 30.

**Tokens 1/3 s apart, epoch 90** (16 videos, 38,272 moving tokens).

| Model | Gate | R1 | R2 | In the standard clip, all 24 videos |
|---|---|---|---|---|
| control (`w14`) | 96% | 0.14 [0.12, 0.16] | 0.59 [0.56, 0.64] | 0.09, 0.69 |
| `w16` | 95% | 0.12 [0.09, 0.15] | 0.60 [0.57, 0.64] | 0.08, 0.71 |

- Control R1 0.10 to 0.14 and R2 0.55 to 0.62: **holds**. `w16` R1 0.09
  to 0.14 and R2 0.56 to 0.64: **holds**. Neither is above 0.20: the
  exact frame matters no more at epoch 90 than at epoch 60 (0.17). The
  standard clip on the same 16 videos at epoch 90 has not been scored.

**Rendered speed test on two frames, epoch 90.** Slope for a readout
fitted at 1/24, 1/12, 1/6, 1/4 s.

| Model | Pan | Object | Error at the fitted interval | Fitted at 1/24 s, used at 1/4 s |
|---|---|---|---|---|
| control (`w14`) | −0.10, −0.02, −0.03, +0.05 | −0.11, −0.09, −0.03, +0.11 [0.10, 0.13] | 0.33 to 0.38; 0.39 to 0.45 | 0.70; 0.79 |
| `w16` | −0.08, −0.02, −0.05, 0.00 | −0.05, −0.04, 0.00, +0.09 | 0.33 to 0.38; 0.38 to 0.44 | 0.62; 0.74 |

- Control inside −0.17 to 0.10 on both families: **holds on pan, misses
  on object by 0.01** (0.11 at 1/4 s).
- `w16` inside −0.12 to 0.15: **holds**. Above the control by more than
  0.05 at most fitted intervals: **no** (differences +0.02, 0.00, −0.02,
  −0.05 on pan and +0.06, +0.05, +0.03, −0.02 on object). The lone-token
  cost of `w16` on real video does not show on rendered translation.
- Not in the predictions and worth stating: the slope is of the signed
  error. The unsigned error of a readout fitted at 1/24 s and used at
  1/4 s is 0.62 to 0.79 octaves on two frames at epoch 90, about twice
  the error at the fitted interval (in a 16-frame clip at the same
  epoch: 0.47 on pan, 0.62 on object for the control). The code carries
  no bias with the interval; it is noisier far from the fitted interval,
  more so from a single token.

### C0, compression control, scored 2026-12-14

Predictions in §11 (2026-12-12; epoch 90 added 2026-12-14). Five copies
of DAVIS as built (§11, "C0 as built"): H.264 at `--crf 23` and at
`--crf 35`, each coded forward and coded backward, and every frame coded
alone at `--qp 35`. Same 24 test videos and 62,592 moving tokens. Files:
`$L/realvideo/*_h264_<copy>.json`. Each cell is R1, then R2 for the timed
models; the gate is 80 to 95% on every copy, within 2 points of the image
files.

| Model | Image files | crf 23 forward | crf 23 backward | crf 35 forward | crf 35 backward | Frame alone, qp 35 |
|---|---|---|---|---|---|---|
| Meta | 0.86 | 0.86 | 0.87 | 0.86 | 0.86 | 0.87 |
| `w12` | 0.71 | 0.71 | 0.71 | 0.69 | 0.69 | 0.73 |
| `w9` | 0.81, 0.07 | 0.80, 0.06 | 0.80, 0.07 | 0.80, 0.07 | 0.80, 0.07 | 0.81, 0.06 |
| `w14`, epoch 30 | 0.24, 0.52 | 0.24, 0.52 | 0.24, 0.52 | 0.23, 0.52 | 0.23, 0.52 | 0.25, 0.52 |
| `w14`, epoch 90 | 0.09, 0.69 | 0.09, 0.70 | 0.09, 0.70 | 0.09, 0.70 | 0.09, 0.70 | 0.09, 0.69 |

- Each model's R1 within 0.05 of its R1 on images: **holds** on all 25
  cells; the largest change is 0.02 (`w12`: down on the strong copies, up
  on the frame-alone copy). R2: largest change 0.01.
- `w14` or `w12` lower by more than 0.05: **not observed**.
- Forward-coded against backward-coded within 0.05: **holds**; the
  largest gap is 0.01.
- Reading: frames that pass through H.264, at a quality where the traces
  are plain to the eye, give the same readings as the image files, in
  either coding direction. Compression added at test time plays no part
  in R1 or R2.
- What this does not show. Student and teacher see the same frames, so
  a trace changes both sides of the match; the test is of whether the
  readings move, not of whether a model can read traces. It bounds the
  effect of compression we add, not of whatever the source footage of
  DAVIS went through at capture. And it says nothing on what training on
  compressed SA-V video taught the model; S3 is the test of that.

### R3: the point-track file read, 2026-12-14 (no model run)

`python -I evals/input_format_study/tapvid.py` on
`tapvid_davis/tapvid_davis.pkl` (restricted reader: arrays of numbers
only). This settles the two points §6 left open.

- 30 videos, the DAVIS 2017 val list. Per video: `points` [points,
  frames, 2] float32 in 0 to 1, `occluded` [points, frames] bool, `video`
  [frames, 480, 854, 3] uint8. 5 to 25 points and 34 to 104 frames a
  video.
- Labels with the point visible at a frame and 6 frames (0.25 s) later:
  23,515 over the 30 videos; 20,459 on the 24 videos of 49 frames or
  more, which the 8-token clip of R1 needs (short: `motocross-jump`,
  `judo`, `shooting`, `lab-coat`, `car-shadow`, `scooter-black`).
- Median move over 0.25 s, as a share of the frame: 0.0003
  (`drift-chicane`) to 0.20 (`motocross-jump`); under 2 px at 256 px in
  two videos (`drift-chicane`, `breakdance`).
- Not yet counted: how many labels stay inside the centre square the
  model is shown (the frame is 854 wide and the square keeps the middle
  56% of the width). The test prints this count before it loads a model.
- Which of the two numbers of a point is x is not stated in the file and
  is checked on the pixels before any use.

### R3 on Meta's model, 2026-12-14 (commit `bd749b6`)

Predictions in §11 (two entries of 2026-12-14). File:
`$L/pointtrack/g0_pointtrack_vjepa2_1_vitb_dist_vitG_384.json`.

**Before the model.** A point is stored as (x, y): following it beats
staying in 0.89 of 4,944 moving labels, against 0.43 read the other way.
19,690 labels have the point visible and inside the square in the five
frames (23,515 by the looser count of the file's own listing); 18,184
move at least 2 px, in all 30 videos. In clips: 13,541 labels in 24
videos, 45,265 rows. Median move 14.1 px in 0.25 s (12.8 in clips).

**The readout works.** Error of answering the mean 1.05 to 1.09 octaves
(predicted 0.9 to 1.3: **holds**). Error at the fitted pair 0.63 to 0.84
alone and 0.66 to 0.71 in a clip (predicted 0.5 to 0.9: **holds**).
First frame twice: 1.07, no better than the mean; a pair 0.25 s apart
0.63; the second frame takes off 0.44 [0.35, 0.54]. So the readout reads
motion, and what the picture alone gives is nothing. Direction, readout
fitted at 6 frames: 35 degrees at 6 frames, 50 at 1 (chance 90).

**Fitted at 1, 2, 4, 6 frames.**

| Layout | Slope | Sensitivity | Share |
|---|---|---|---|
| Alone | 0.36, 0.45, 0.55, 0.52 | 0.35, 0.45, 0.60, 0.61 | 1.03, 1.00, 0.92, 0.84 [0.76, 0.99] |
| Alone, first-frame feature subtracted | 0.53, 0.57, 0.54, 0.51 | 0.42, 0.48, 0.56, 0.60 | 1.24, 1.18, 0.97, 0.86 [0.79, 0.97] |
| Clip | 0.12, 0.17, 0.24, 0.21 | 0.49, 0.51, 0.53, 0.53 | 0.25, 0.33, 0.45, 0.40 [0.35, 0.49] |
| Clip, first token | 0.09, 0.12, 0.18, 0.20 | 0.37, 0.31, 0.41, 0.45 | 0.23, 0.38, 0.43, 0.44 |
| Clip, middle tokens | 0.07, 0.12, 0.20, 0.18 | 0.47, 0.48, 0.52, 0.49 | 0.15, 0.26, 0.38, 0.36 |
| Clip, last token | 0.06, 0.17, 0.21, 0.19 | 0.22, 0.37, 0.53, 0.55 | not readable, 0.45, 0.39, 0.34 |

Labels of 12 px or more, slope: alone 0.37, 0.51, 0.65, 0.63; subtracted
0.56, 0.64, 0.65, 0.65; clip 0.13, 0.18, 0.30, 0.28.

**Against the predictions.**
- Slope alone 0.45 to 0.80: **holds at 2, 4 and 6 frames, fails at 1**
  (0.36). Sensitivity 0.30 to 0.70: **holds**. Share alone 0.60 to 1.00:
  **holds** (1.03 at 1 frame, interval from 0.89).
- Share with the first-frame feature subtracted, 0.80 to 1.10: **holds
  at 4 and 6 frames, exceeded at 1 and 2** (1.24, 1.18).
- Slope in a clip 0.45 to 0.80: **fails** (0.12 to 0.24). Share in a
  clip 0.60 to 1.00: **fails** (0.25 to 0.45).

**Reading.**
- A lone token of Meta's model is a displacement code by this test:
  share 0.84 to 1.03. The slope itself (0.36 to 0.55) is under the 0.60
  line of §6 at every fitted pair, because the readout follows only 0.35
  to 0.61 of the label; the review had this right, and without the
  sensitivity the released model would have looked like half a speed
  code.
- In a clip the same model's share is 0.25 to 0.45, at every place. The
  tokens of the clip are always 6 frames apart, whatever the pair inside
  them, so the motion from one token to the next spans exactly the 0.25 s
  of the label and does not change with the pair. The feature of a token
  in a clip carries that motion as well (attention), and a readout of
  the label leans on it. So in this layout a low slope does not show a
  speed code, for any model. By the rule written before the run (Meta's
  slope under 0.60), **the clip layout is inconclusive**, and the §6
  lines, which were to be judged there, cannot be judged.
- This is not in conflict with R1, where the same model in the same clip
  reads the pair shown (0.86). R1 asks which reference the whole feature
  is nearest to; R3 asks for the best linear reading of one number, and
  finds it in the part of the feature that R1's distance averages over.
- What is left to read is the lone token, by its share. The predictions
  for the other models there stand as written.
- Two things in these numbers are not explained and need a reference
  that no model enters. (a) The share falls with the fitted pair (1.03
  to 0.84) and exceeds 1 after the subtraction at short pairs. (b) The
  slope rises on labels of 12 px or more. Both are what annotation error
  and unsteady motion would do: the displacement over 1 frame is not a
  sixth of the displacement over 6, and a 2 px label is 0.33 px at 1
  frame. A stand-in encoder whose "feature" is the annotated
  displacement between the two frames shown, put through the same
  analysis, would say what a perfect displacement code scores on these
  labels. Proposed to the user, not built.

### R3 on the five other models, 2026-12-14 (commit `bd749b6`)

Predictions in §11 (three entries of 2026-12-14). Files:
`$L/pointtrack/g0_pointtrack_<run>_<checkpoint>.json` and `_rows.npz`.
Same 18,184 labels (30 videos) alone and 13,541 labels (24 videos,
45,265 rows) in clips for every model.

**Lone token, readout fitted at 1, 2, 4, 6 frames.**

| Model | Slope | Sensitivity | Share | Share, first-frame feature subtracted |
|---|---|---|---|---|
| Meta | 0.36, 0.45, 0.55, 0.52 | 0.35, 0.45, 0.60, 0.61 | 1.03, 1.00, 0.92, 0.84 | 1.24, 1.18, 0.97, 0.86 |
| `w12` | 0.30, 0.39, 0.46, 0.46 | 0.35, 0.46, 0.58, 0.62 | 0.86, 0.85, 0.79, 0.75 | 1.47, 1.27, 0.98, 0.84 |
| `w9` | 0.31, 0.37, 0.44, 0.45 | 0.37, 0.48, 0.62, 0.62 | 0.85, 0.78, 0.72, 0.73 | 1.01, 0.90, 0.76, 0.73 |
| `w14`, epoch 30 | −0.13, −0.13, −0.14, −0.09 | 0.44, 0.50, 0.61, 0.62 | −0.30, −0.25, −0.23, −0.15 | −0.28, −0.23, −0.18, −0.10 |
| `w14`, epoch 90 | −0.15, −0.15, −0.17, −0.11 | 0.43, 0.51, 0.60, 0.62 | −0.34, −0.29, −0.29, −0.18 | −0.31, −0.28, −0.21, −0.10 |
| `w16`, epoch 90 | −0.10, −0.10, −0.13, −0.12 | 0.45, 0.50, 0.60, 0.61 | −0.22, −0.20, −0.22, −0.20 | −0.19, −0.18, −0.17, −0.16 |

Intervals of the share: the highest upper end among the three `w14` and
`w16` rows is −0.11; the lowest lower end among Meta, `w12` and `w9` is
0.66. Error at 0.25 s, first frame twice against a real pair: Meta 1.07
and 0.63; `w12` 1.05 and 0.62; `w9` 1.07 and 0.62; `w14` epoch 30 1.07
and 0.60; epoch 90 1.08 and 0.60; `w16` 1.07 and 0.61. Error of
answering the mean: 1.09.

**In a clip (inconclusive by the rule written before the run).** Share:
Meta 0.25 to 0.45; `w12` −0.02 to 0.26; `w9` 0.17 to 0.37; `w14` epoch
30 −0.43 to −0.22; epoch 90 −0.34 to −0.17; `w16` −0.31 to −0.17.

**Direction, readout fitted at 6 frames, median error at 1, 2, 4, 6
frames, lone token.** Meta 50, 45, 37, 35 degrees; `w12` 42, 39, 33, 31;
`w9` 43, 37, 31, 31; `w14` epoch 30 33, 30, 27, 30; epoch 90 35, 32, 27,
29; **`w16` 87, 78, 36, 27**. In a clip `w16` is at 34, 32, 30, 33.

**Against the predictions.**
- `w14` epoch 90, lone token: slope 0.10 to 0.45 and share 0.20 to 0.60:
  **both fail, on the side of a stronger effect** (−0.17 to −0.11;
  −0.34 to −0.18). Epoch 30 (slope 0.15 to 0.50) and `w16` (slope 0.10
  to 0.50, share 0.20 to 0.65): **fail the same way**. Share after the
  subtraction (0.20 to 0.70; 0.20 to 0.75): **fails the same way**.
- `w14` epoch 90, sensitivity within 0.15 of Meta: **holds** (largest
  gap 0.08, in `w14`'s favour). Error at the fitted pair within 0.10 of
  Meta: **holds** (0.60 against 0.63).
- `w12`, `w9` share within 0.15 of Meta: **holds for `w12` at 2, 4, 6
  frames and fails at 1 (0.17); fails for `w9` at 1, 2, 4 (0.18 to
  0.22)**. Both controls sit 0.1 to 0.2 under Meta. Slopes within 0.15
  of Meta: **holds** for both.
- In a clip: `w14` epoch 90 and `w16` at most 0.15 (slope) and at most
  0.25 (share): **holds**; epoch 30 slope 0.05 to 0.30: **fails** (−0.20
  to −0.13). None of this is read, the layout being inconclusive.
- The lines of §6: not judged. They were written for clips, and on lone
  tokens Meta's and `w12`'s slopes (0.30 to 0.55) are under the 0.60 the
  line asks of them, for the reason given on 2026-12-14 (the readout
  follows 0.35 to 0.62 of the label). `w14`'s slope is under 0.20 with a
  readable readout.

**Reading, with what is still to be checked.**
- By its share a lone token of `w14` does not code the displacement
  between its two frames: −0.34 to −0.15 against 0.72 to 1.03 for the
  three models that were not trained for it, with the same sensitivity
  and the same error, and with nothing coming from the picture alone.
  This is the rendered result (a speed code from one token) on real
  motion and on labels no model made. Training from epoch 30 to 90
  changes it little.
- It differs from R1 on lone tokens (0.47 to 0.58 of the way). The
  entry written before the run says how to read that: the length of the
  motion is converted; what R1's nearest reference also asks for, and a
  lone token does not have, is the rest of the teacher's feature of the
  frame 0.25 s later.
- **Not yet excluded: a readout that goes quiet.** The slope is of the
  mean answer. If the readout fitted at 6 frames answered near the mean
  when shown a pair of 1 frame, its slope would also be near 0. The
  error of each readout at each pair settles it (for a code that holds,
  the readout fitted at 6 frames is about as good at 1 frame as the one
  fitted there; for one that goes quiet it is at the error of the mean,
  1.09). Those numbers are in the result files and were not in what was
  pasted; asked for.
- **The shares are below 0, not at 0.** A code that scales what two
  near frames show by their clock would do that if short moves are
  longer than their share of the 0.25 s move (annotation error,
  unsteady motion). The references (§11, same day) say whether −0.2 to
  −0.3 is what such a code gives; not run yet.
- `w16` loses the direction of a lone token at short pairs (87 and 78
  degrees at 1 and 2 frames, chance 90), in a clip it does not. Not
  predicted, not explained. It joins the fall of its lone-token clock
  slope (0.25 to 0.14) as a cost of training with reversed clips.

### R3: the two open checks, 2026-12-14 (commit `02aab9c`)

Read from the logs of the six runs, and `run reference`
(`$L/pointtrack/g0_pointtrack_reference.json`; no encoder).

**1. Does the readout go quiet at the other pairs? No.** Error in
octaves of each lone-token readout at each pair (answering the mean:
1.09).

| Model | Fitted at 6, used at 1, 2, 4, 6 | Fitted at 1, used at 1, 2, 4, 6 |
|---|---|---|
| Meta | 1.41, 1.07, 0.72, 0.63 | 0.84, 0.85, 1.01, 1.14 |
| `w12` | 1.31, 1.04, 0.72, 0.62 | 0.85, 0.83, 0.93, 1.04 |
| `w9` | 1.27, 0.93, 0.67, 0.62 | 0.81, 0.81, 0.96, 1.00 |
| `w14`, epoch 30 | 0.74, 0.77, 0.71, 0.60 | 0.75, 0.72, 0.69, 0.85 |
| `w14`, epoch 90 | 0.76, 0.78, 0.73, 0.60 | 0.73, 0.71, 0.67, 0.85 |
| `w16`, epoch 90 | 0.80, 0.86, 0.81, 0.61 | 0.74, 0.73, 0.72, 0.82 |
| Reference, displacement | 2.50, 1.54, 0.60, 0.00 | 0.59, 0.81, 1.42, 1.82 |
| Reference, rescaled | 0.61, 0.52, 0.29, 0.00 | 0.59, 0.53, 0.39, 0.30 |

- For `w14` the readout of 6 frames, shown a pair of 1 frame, is off by
  0.76; the readout fitted at 1 frame is off by 0.73 there. For Meta the
  same two numbers are 1.41 and 0.84. The answer of `w14`'s readout keeps
  following the label at the other pairs.
- It is not the same code at every pair. From the pairs under 6 frames
  to the pair of 6 the error rises to 0.82 to 0.87 (0.60 for the readout
  fitted there); among 1, 2 and 4 frames it stays within 0.06. The pair
  of 6 frames is the one that needs no conversion, and its feature sits
  a little apart from the converted ones.
- For the rescaled reference the transfer from 1 frame to 6 improves
  (0.59 to 0.30); for `w14` it worsens. `w14` is not a perfect rescaler.

**2. What a perfect code scores on these labels.**

| Reference | Slope | Sensitivity | Share |
|---|---|---|---|
| Displacement | 0.70, 0.76, 0.89, 0.98 | 0.60, 0.69, 0.88, 1.00 | 1.17, 1.10, 1.01, 0.98 |
| Rescaled | −0.02 at every fitted pair | as above | −0.03, −0.03, −0.02, −0.02 |

Mean of the displacement code minus the label: −2.52, −1.54, −0.56, 0
octaves at 1, 2, 4, 6 frames (steady motion: −2.58, −1.58, −0.58, 0).
Moves under the 0.25 px floor: 1.9% at 1 frame, 0.4% at 2. Direction of
the move shown against the direction of the label: 18, 14, 6, 0 degrees.

- Predicted: displacement share 1.00 to 1.30 fitted at 1 frame:
  **holds** (1.17); 0.80 to 0.95 fitted at 6: **fails** (0.98).
  Sensitivity 0.55 to 0.85 and 0.97 to 1.00: **holds**. Rescaled slope
  −0.30 to −0.05: **fails** (−0.02). Mean code minus label at 1 frame
  −2.4 to −2.0: **fails** (−2.52). Rows at the floor 2 to 10%: **fails**
  (1.9%). Motion on these labels is steadier, and the annotations
  cleaner, than I assumed.
- The displacement reference falls with the fitted pair by 0.19 (1.17
  to 0.98) and Meta's share by 0.19 (1.03 to 0.84). **The fall is in
  the labels**, as the entry before the run said it might be.
- Share as a position between the two references (0 = the rescaled
  one, 1 = the displacement one), fitted at 1, 2, 4, 6 frames: Meta
  0.88, 0.91, 0.91, 0.86; `w12` 0.74, 0.78, 0.78, 0.77; `w9` 0.73,
  0.72, 0.71, 0.75; `w14` epoch 30 −0.23, −0.19, −0.20, −0.13; `w14`
  epoch 90 −0.26, −0.23, −0.26, −0.16; `w16` −0.16, −0.15, −0.19,
  −0.18.
- **The shares below 0 are not explained by the labels.** A perfect
  rescaler is at −0.02. `w14`'s readout answers a longer move the
  closer the two frames are: by 0.11 to 0.17 octaves per octave of the
  pair. Either it converts too far, or its feature carries something
  that moves with the pair beside the motion code; the two are not
  separated. The rendered test on two frames shows slopes of the same
  size and sign at epoch 90 (−0.11 to +0.11).

**R3, as it stands.**
- On labels no model made, a lone token of `w14` and of `w16` does not
  code the displacement between its two frames: position −0.26 to −0.13
  where the released model is at 0.86 to 0.91 and the two controls at
  0.71 to 0.78; same sensitivity (0.43 to 0.62 against 0.35 to 0.62),
  same error at 0.25 s (0.60 against 0.62 to 0.63), nothing from the
  picture alone (1.07, the mean 1.09), and readouts that hold at the
  other pairs. The prediction (0.20 to 0.60, half as in R1) was wrong on
  the side of the method.
- R1 on lone tokens (0.47 to 0.58) and R3 on lone tokens do not measure
  the same thing, and the reading agreed before the run stands: the
  length of the motion is converted; the rest of the teacher's feature
  of the later frame is not there to be had from two near frames.
- Limits. One dataset (30 videos, about 650 tracks). Lone tokens only:
  in a clip the test separates nothing. A linear readout that follows
  0.35 to 0.62 of the label. The lines of §6 could not be judged as
  written. The conversion overshoots by an amount that is not explained.
  `w14` at epoch 90 is one run; epoch 30 is one of three seeds.

### R3 on the other seeds and on epoch 60, 2026-12-14 (commit `02aab9c`)

No prediction was written before this run; it is a repeat of the
lone-token test on the three other `w14` runs on disk. Files as above.

| Run | Share, fitted at 1, 2, 4, 6 frames | Sensitivity | 6-frame readout at 1 frame; own readout |
|---|---|---|---|
| seed 239, epoch 30 (on record) | −0.30, −0.25, −0.23, −0.15 | 0.44 to 0.62 | 0.74; 0.75 |
| seed 1239, epoch 30 | −0.32, −0.27, −0.25, −0.17 | 0.43 to 0.62 | 0.76; 0.74 |
| seed 2239, epoch 30 | −0.41, −0.35, −0.33, −0.24 | 0.43 to 0.61 | 0.81; 0.74 |
| seed 239, epoch 60 | −0.31, −0.26, −0.25, −0.16 | 0.43 to 0.62 | 0.75; 0.74 |
| seed 239, epoch 90 (on record) | −0.34, −0.29, −0.29, −0.18 | 0.43 to 0.62 | 0.76; 0.73 |

- The three seeds agree in sign and size (−0.41 to −0.15), and epochs
  30, 60 and 90 of one seed differ by at most 0.06. The highest upper
  end of any interval is still −0.11.
- The overshoot below 0 is in every run, largest for seed 2239, whose
  6-frame readout is also the worst at 1 frame (0.81). It is a property
  of the method as trained, not of one run.

### R3 with a false clock on lone tokens, 2026-12-15 (commit `2775962`)

Design, predictions and reading rule in §11 (2026-12-15). Files:
`$L/pointtrack/g0_pointtrack_<run>_<checkpoint>_clock.json`. Same 18,184
labels in 30 videos. Under the true clock every slope, sensitivity and
share of the run of 2026-12-14 came out again to the second decimal.

**Clock share (1 = follows its clock, 0 = ignores it), pair of 1, 2, 4,
6 frames, each with its own readout.**

| Model | Clock share | Lowest lower end, highest upper end |
|---|---|---|
| `w14`, epoch 90 | 0.99, 1.05, 1.60, 2.00 | 0.88, 2.29 |
| `w14`, epoch 30 | 0.84, 1.02, 1.59, 1.89 | 0.75, 2.14 |
| `w16`, epoch 90 | 0.77, 1.01, 1.60, 1.89 | 0.66, 2.19 |
| `w9` | 0.04, 0.11, 0.30, 0.32 | 0.04, 0.38 |

With the first-frame feature subtracted: `w14` epoch 90 1.09, 1.15,
1.58, 1.80; epoch 30 0.94, 1.12, 1.60, 1.80; `w16` 0.84, 1.08, 1.62,
1.77; `w9` 0.04, 0.12, 0.34, 0.36.

**Move of the answer in octaves, `w14` epoch 90** (sensitivity of the
readout; what an exact follower would give):

| Pair shown | Told | Move | Exact follower |
|---|---|---|---|
| 1 (0.43) | 2 | −0.43 | −0.43 |
| 2 (0.51) | 1, 3, 4 | +0.48, −0.32, −0.60 | +0.51, −0.30, −0.51 |
| 4 (0.60) | 2, 3, 6 | +0.67, +0.34, −0.86 | +0.60, +0.25, −0.35 |
| 6 (0.62) | 3 | +1.23 | +0.62 |

**The response to the clock is not the same everywhere.** Move of the
answer over the sensitivity, per octave of the time told (1 = exact),
between the frames told; where two readouts measure the same step both
are given.

| Model | 1 to 2 | 2 to 4 | 3 to 4 | 4 to 6 | 3 to 6 |
|---|---|---|---|---|---|
| `w14`, epoch 90 | 1.00, 0.94 | 1.18, 1.12 | 1.32, 1.37 | 2.45 | 1.98, 2.00 |
| `w14`, epoch 30 | 0.84, 0.86 | 1.18, 1.20 | 1.20, 1.30 | 2.33 | 1.87, 1.90 |
| `w16`, epoch 90 | 0.78, 0.80 | 1.18, 1.07 | 0.77, 0.80 | 2.65 | 1.89, 1.88 |
| `w9` | 0.05, 0.04 | 0.17, 0.16 | 0.10, 0.08 | 0.58 | 0.32, 0.37 |

- Two readouts fitted on different pairs agree on the same step to
  within 0.11 in every case.
- From 1 to 6 frames told the answer of `w14` moves by 3.55 octaves of
  the label where the clock asks for 2.58. The excess is between 4 and 6
  frames (1.43 against 0.58).

**The overshoot of R3 rebuilt (calculated after the run, from the
printed means).** Take the frames as a displacement code (the answer
moves by the sensitivity times log2 of the pair shown) and add the
response to the clock measured above. Slope over the pairs, readout
fitted at 1, 2, 4, 6 frames, rebuilt against measured:

| Model | Rebuilt | Measured |
|---|---|---|
| `w14`, epoch 90 | −0.14, −0.16, −0.19, −0.20 | −0.15, −0.15, −0.17, −0.11 |
| `w14`, epoch 30 | −0.12, −0.14, −0.17, −0.17 | −0.13, −0.13, −0.14, −0.09 |
| `w16`, epoch 90 | −0.12, −0.14, −0.17, −0.17 | −0.10, −0.10, −0.13, −0.12 |
| `w9` | 0.30, 0.39, 0.50, 0.50 | 0.31, 0.37, 0.44, 0.45 |

Within 0.04 at 1, 2, 4 frames for the three trained models, 0.05 to
0.09 off at 6 frames, where the step from 4 to 6 is borrowed from
another readout. The one step from 4 to 6 frames carries most of it and
is measured once per model.

**Against the predictions.**
- `w14`, 0.60 to 1.10 at each pair: **holds at 1 and 2 frames, fails at
  4 and 6 (above).** `w16`, 0.50 to 1.10: **the same.** `w9`, 0.00 to
  0.30: **holds at 1, 2, 4; fails at 6 (0.32).**
- Pair share + clock share − 1 for `w14` in −0.65 to −0.05: −0.35,
  −0.24, +0.31, +0.82: **fails at 4 and 6.** The sum was written for a
  response that is the same at every time told, and it is not, so the
  sum is not read. The rebuilt slopes above replace it.
- Part of the conversion does not come from the clock: **wrong.** The
  frames as a displacement code plus the response to the clock give
  the slopes that were measured.
- Moves proportional to −log2(c) within 0.05: **fails** (pair of 4
  frames: +0.67, +0.34, −0.86 against +0.96, +0.40, −0.56 on a line).
- True-clock numbers within 0.01 of 2026-12-14: **holds.**

**By the rule written before the run.**
- `w14` at epoch 90: at least 0.85 at every pair. **A lone token
  converts by its clock.** At epoch 30 it is 0.84 at the pair of 1
  frame and `w16` 0.77 there, under the 0.85 by 0.01 and 0.08; at the
  other three pairs both are over.
- The second half of the rule (sum within 0.1 of 0) is not met as
  written; see above.

**Reading.**
- What makes the answer of a lone token of `w14` independent of the
  pair shown is the time it is given. Nothing else is needed to account
  for R3: no cue in the frames, no effect of the pair beside the clock.
- The negative share of R3 is a conversion by the clock that is too
  strong when the time told nears 0.25 s. Between 1 and 2 frames it is
  exact at epoch 90 (0.94 to 1.00) and a little short at epoch 30 and
  for `w16` (0.78 to 0.86).
- `w9`, which has the time input and no fixed target, follows its clock
  a little (0.04 to 0.32), which is its distance below Meta in R3. Its
  response steepens toward 6 frames too (0.05, then 0.58). The
  steepening is therefore not made by the fixed target alone.
- **Not known:** why the response steepens. 5 frames was not told, so a
  step at 0.25 s and a steep rise from 4 to 6 frames are not told apart.
  0.25 s is both the interval of the target and the longest time
  training drew.
- Limits as written before the run; and one run per model.

### R3 false clock over every time from 1 to 6 frames, 2026-12-15 (commit `b00f9a4`)

Design, predictions and reading rules in §11 (two entries of
2026-12-15). Six models: `w14` at epoch 90 and epoch 30, its seeds 1239
and 2239 at epoch 30, `w16` at epoch 90, `w9`. Meta's model and `w12`
have no time input and cannot be told a clock. Same 18,184 labels in 30
videos, lone tokens. Files:
`$L/pointtrack/g0_pointtrack_<run>_<checkpoint>_clockgrid.json` and
`_rows.npz`; log `r3-grid.log`. The command was started twice by
mistake; both copies were stopped during the encoder pass and the log
and files are those of one run started after. About 33 minutes per
model (6 for the encoder and the first analysis, 14 for the analysis
with the first-frame feature subtracted, 12 for the 10 partitions); I
had said 10. After the commit the 106 deliberate breaks were run again:
102 caught, 4 no longer matched the code, were written again against
it and were caught. Under the true clock every slope, sensitivity and
share of 2026-12-14 came out again to the second decimal.

Each table gives the pairs of 1, 2, 4, 6 frames in that order, each
with its own readout. Numbers with the first-frame feature subtracted
are in the files and are not copied here.

**Response to the clock, step by step** (move of the answer per octave
of the time told, over the sensitivity; 1 is exact).

| Model | Pair | 1 to 2 | 2 to 3 | 3 to 4 | 4 to 5 | 5 to 6 |
|---|---|---|---|---|---|---|
| `w14`, epoch 90 | 1 | 0.99 | 0.97 | 1.01 | 1.19 | 1.13 |
| | 2 | 0.95 | 1.08 | 1.32 | 1.79 | 1.86 |
| | 4 | 0.73 | 0.96 | 1.36 | 2.26 | 2.72 |
| | 6 | 0.60 | 0.87 | 1.29 | 2.19 | 2.90 |
| `w14`, epoch 30 | 1 | 0.84 | 1.01 | 0.94 | 1.24 | 1.33 |
| | 2 | 0.86 | 1.16 | 1.20 | 1.72 | 1.95 |
| | 4 | 0.75 | 1.13 | 1.30 | 2.08 | 2.62 |
| | 6 | 0.67 | 1.04 | 1.22 | 2.02 | 2.78 |
| seed 1239 | 1 | 0.90 | 1.08 | 0.88 | 1.36 | 1.28 |
| | 2 | 0.91 | 1.23 | 1.13 | 1.90 | 1.97 |
| | 4 | 0.78 | 1.17 | 1.18 | 2.25 | 2.62 |
| | 6 | 0.69 | 1.07 | 1.11 | 2.17 | 2.79 |
| seed 2239 | 1 | 1.00 | 1.11 | 1.00 | 1.35 | 1.31 |
| | 2 | 0.98 | 1.25 | 1.27 | 1.91 | 2.01 |
| | 4 | 0.83 | 1.18 | 1.33 | 2.28 | 2.69 |
| | 6 | 0.73 | 1.09 | 1.26 | 2.22 | 2.87 |
| `w16`, epoch 90 | 1 | 0.77 | 1.26 | 0.59 | 1.20 | 1.41 |
| | 2 | 0.79 | 1.45 | 0.80 | 1.79 | 2.32 |
| | 4 | 0.62 | 1.27 | 0.79 | 2.08 | 3.35 |
| | 6 | 0.45 | 1.02 | 0.68 | 1.97 | 3.68 |
| `w9` | 1 | 0.04 | 0.25 | 0.09 | 0.49 | 0.96 |
| | 2 | 0.04 | 0.23 | 0.08 | 0.44 | 0.88 |
| | 4 | 0.03 | 0.21 | 0.08 | 0.41 | 0.81 |
| | 6 | 0.03 | 0.18 | 0.07 | 0.35 | 0.69 |

Intervals for `w14` at epoch 90 are 0.2 to 0.4 wide up to 4 frames told
and 0.5 to 0.8 wide above; for example pair of 6 frames, 5 to 6:
[2.65, 3.38]; pair of 1 frame, 5 to 6: [0.94, 1.53].

**The same over wider steps** (1 to 2, 2 to 4, 4 to 6 frames told).

| Model | Pair of 1 | Pair of 2 | Pair of 4 | Pair of 6 |
|---|---|---|---|---|
| `w14`, epoch 90 | 0.99, 0.99, 1.16 | 0.95, 1.18, 1.82 | 0.73, 1.13, 2.46 | 0.60, 1.04, 2.51 |
| `w14`, epoch 30 | 0.84, 0.98, 1.28 | 0.86, 1.18, 1.82 | 0.75, 1.20, 2.32 | 0.67, 1.12, 2.36 |
| seed 1239 | 0.90, 1.00, 1.32 | 0.91, 1.19, 1.93 | 0.78, 1.17, 2.41 | 0.69, 1.09, 2.45 |
| seed 2239 | 1.00, 1.06, 1.33 | 0.98, 1.26, 1.96 | 0.83, 1.24, 2.47 | 0.73, 1.16, 2.51 |
| `w16`, epoch 90 | 0.77, 0.98, 1.30 | 0.79, 1.18, 2.03 | 0.62, 1.07, 2.65 | 0.45, 0.88, 2.74 |
| `w9` | 0.04, 0.19, 0.70 | 0.04, 0.17, 0.64 | 0.03, 0.15, 0.59 | 0.03, 0.13, 0.50 |

**Clock share** (slope of the answer over the times told, over the
sensitivity; 1 follows the clock, 0 ignores it).

| Model | All six times | 1, 2, 4, 6 frames | Times of the first run |
|---|---|---|---|
| `w14`, epoch 90 | 1.02, 1.21, 1.22, 1.14 | 1.02, 1.21, 1.22, 1.14 | 0.99, 1.05, 1.60, 2.00 |
| `w14`, epoch 30 | 0.99, 1.18, 1.23, 1.17 | 0.99, 1.18, 1.24, 1.18 | 0.84, 1.02, 1.59, 1.89 |
| seed 1239 | 1.03, 1.22, 1.25, 1.18 | 1.02, 1.22, 1.25, 1.19 | 0.90, 1.05, 1.60, 1.89 |
| seed 2239 | 1.09, 1.28, 1.31, 1.24 | 1.09, 1.28, 1.31, 1.24 | 1.00, 1.11, 1.67, 1.99 |
| `w16`, epoch 90 | 0.96, 1.19, 1.17, 1.03 | 0.96, 1.19, 1.19, 1.06 | 0.77, 1.01, 1.60, 1.89 |
| `w9` | 0.22, 0.20, 0.18, 0.16 | 0.23, 0.20, 0.19, 0.16 | 0.04, 0.11, 0.30, 0.32 |

Over all six times the lowest lower end for the four runs of `w14` is
0.86 and the highest upper end 1.55; for `w9` 0.14 and 0.27.

**Frame share** (the clock held, the frames changed; 1 is a
displacement code). First way: every pair told its own time, compared
with the readout's pair told that time. Second way: every pair told the
readout's time. Then their mean and the first less the second.

| Model | First way | Second way | Mean | First less second |
|---|---|---|---|---|
| `w14`, epoch 90 | 0.68, 0.92, 0.93, 0.96 | 1.04, 1.07, 0.96, 0.82 | 0.86, 1.00, 0.95, 0.89 | −0.37, −0.16, −0.02, +0.14 |
| `w14`, epoch 30 | 0.68, 0.93, 1.01, 1.03 | 1.02, 1.07, 0.96, 0.83 | 0.85, 1.00, 0.98, 0.93 | −0.34, −0.14, +0.04, +0.20 |
| seed 1239 | 0.70, 0.95, 1.00, 1.02 | 1.05, 1.08, 0.97, 0.84 | 0.88, 1.01, 0.99, 0.93 | −0.36, −0.13, +0.03, +0.18 |
| seed 2239 | 0.68, 0.93, 0.99, 1.00 | 1.04, 1.08, 0.97, 0.84 | 0.86, 1.01, 0.98, 0.92 | −0.36, −0.15, +0.02, +0.17 |
| `w16`, epoch 90 | 0.75, 0.99, 0.97, 0.86 | 0.95, 1.07, 1.01, 0.82 | 0.85, 1.03, 0.99, 0.84 | −0.21, −0.08, −0.04, +0.04 |
| `w9` | 1.07, 0.98, 0.90, 0.89 | 1.13, 1.01, 0.90, 0.85 | 1.10, 1.00, 0.90, 0.87 | −0.05, −0.03, +0.01, +0.05 |

Intervals of the difference, `w14` at epoch 90: [−0.55, −0.20],
[−0.22, −0.10], [−0.13, +0.07], [−0.00, +0.29]. At the pair of 1 frame
the interval leaves out 0 for all four runs of `w14` and for `w16`; at
the pair of 6 frames for three of the four runs of `w14` (epoch 30:
[+0.08, +0.32]).

**The identity, on the printed slopes** (frame slope, first way, minus
clock slope over 1, 2, 4, 6 frames = slope of the pair test). `w14` at
epoch 90: 0.29 − 0.44, 0.47 − 0.62, 0.56 − 0.73, 0.59 − 0.70 against
−0.15, −0.15, −0.17, −0.11. `w9`: 0.39 − 0.08, 0.47 − 0.10, 0.56 −
0.12, 0.55 − 0.10 against 0.31, 0.37, 0.44, 0.45. In shares, `w14` at
epoch 90: 0.68 − 1.02, 0.92 − 1.21, 0.93 − 1.22, 0.96 − 1.14 against
−0.34, −0.29, −0.29, −0.18.

**Where the answer told 5 frames lies between those told 4 (0) and 6
(1)**; a response even in the logarithm of the time gives 0.55, one
even in the time 0.50. The move from 4 to 6 frames leaves out 0 for
every model and pair, so all are read.

| Model | Pair of 1, 2, 4, 6 | Interval at the pair of 1 frame, of 6 frames |
|---|---|---|
| `w14`, epoch 90 | 0.56, 0.54, 0.50, 0.48 | [0.55, 0.57], [0.46, 0.50] |
| `w14`, epoch 30 | 0.53, 0.52, 0.49, 0.47 | [0.52, 0.55], [0.46, 0.48] |
| seed 1239 | 0.56, 0.54, 0.51, 0.49 | [0.55, 0.58], [0.47, 0.50] |
| seed 2239 | 0.56, 0.54, 0.51, 0.49 | [0.55, 0.57], [0.47, 0.50] |
| `w16`, epoch 90 | 0.51, 0.49, 0.43, 0.40 | [0.49, 0.53], [0.37, 0.42] |
| `w9` | 0.38, 0.38, 0.38, 0.38 | [0.38, 0.39], [0.37, 0.39] |

**Direction, median error in degrees** (90 is chance), readout fitted
at 6 frames, then each pair with a readout of its own.

| Model | Readout of 6 frames | Own readout |
|---|---|---|
| `w14`, epoch 90 | 35, 32, 27, 29 | 34, 30, 25, 29 |
| `w14`, epoch 30 | 33, 30, 27, 30 | 33, 28, 25, 30 |
| seed 1239 | 33, 30, 27, 29 | 33, 28, 25, 29 |
| seed 2239 | 33, 29, 27, 30 | 32, 27, 25, 30 |
| `w16`, epoch 90 | 87, 78, 36, 27 | 93, 94, 35, 27 |
| `w9` | 43, 37, 31, 31 | 48, 41, 32, 31 |

**Other partitions** (the videos dealt into five folds in 10 other
orders; lowest to highest, with the number scored in brackets). The
same 10 orders are used for every model.

| Number | `w14`, epoch 90 | `w9` |
|---|---|---|
| Pair share, fitted at 1 | −0.40 to −0.32 (−0.34) | 0.77 to 1.02 (0.85) |
| Pair share, fitted at 2 | −0.37 to −0.30 (−0.29) | 0.73 to 0.86 (0.78) |
| Pair share, fitted at 4 | −0.34 to −0.27 (−0.29) | 0.67 to 0.77 (0.72) |
| Pair share, fitted at 6 | −0.18 to −0.14 (−0.18) | 0.68 to 0.78 (0.73) |
| Frame share, first way, pair 1 | 0.66 to 0.82 (0.68) | 0.99 to 1.29 (1.07) |
| Frame share, second way, pair 1 | 0.97 to 1.21 (1.04) | 1.04 to 1.35 (1.13) |
| First less second, pair 1 | −0.40 to −0.31 (−0.37) | −0.06 to −0.05 (−0.05) |
| Frame share, second way, pair 6 | 0.78 to 0.89 (0.82) | 0.79 to 0.90 (0.85) |
| First less second, pair 6 | +0.10 to +0.15 (+0.14) | +0.04 to +0.05 (+0.05) |
| Response 4 to 6, pair 1 | 1.14 to 1.39 (1.16) | 0.67 to 0.84 (0.70) |
| Response 4 to 6, pair 6 | 2.31 to 2.59 (2.51) | 0.48 to 0.53 (0.50) |
| 5 between 4 and 6, pair 1 | 0.55 to 0.56 (0.56) | 0.38 to 0.38 (0.38) |
| 5 between 4 and 6, pair 6 | 0.48 to 0.49 (0.48) | 0.38 to 0.38 (0.38) |

- Over the four runs of `w14` the pair share is at most −0.11 in every
  partition at every fitted pair.
- **The partition scored is at an end of the range, or just outside
  it, in many numbers**: in the pair share fitted at 2 frames it is
  above all 10 others for three of the four runs of `w14` (by 0.01), in the
  response from 4 to 6 at the pair of 1 frame below all 10 for three of
  them (by 0.02 to 0.04). The 10 orders are the same for every model,
  so this is one comparison and not six. The scored partition deals the
  videos in the order of their names; nothing else is known to set it
  apart. No reading below changes inside these ranges.

**Against the predictions.**
- Frame share, first way, 0.85 to 1.20 at every pair: **fails at the
  pair of 1 frame for `w14` (0.68 to 0.70, four runs) and `w16`
  (0.75); holds at 2, 4, 6 and for `w9`.**
- Frame share, second way, 0.85 to 1.20: **fails at the pair of 6
  frames for `w14` (0.82 to 0.84) and `w16` (0.82); holds at 1, 2, 4
  and for `w9`.**
- Difference of the two ways within 0.15 of 0, every pair and model:
  **fails** at 1 frame for `w14` (−0.34 to −0.37) and `w16` (−0.21), at
  6 frames for three runs of `w14` (+0.17 to +0.20) and at 2 frames for
  one (−0.16). Holds for `w9` and at 4 frames.
- The readouts of two pairs give the same response for the same step
  within 0.15: **wrong.** `w14` at epoch 90, 1 to 2 frames: 0.99 at the
  pair of 1 frame, 0.60 at the pair of 6; 5 to 6 frames: 1.13 and 2.90.
  The first run compared neighbouring pairs only (1 with 2, 2 with 4, 4
  with 6), which do agree here too (0.99 and 0.95; 1.18 and 1.13).
- Steps of `w14` at epoch 90: each range **holds at the pairs it had
  been measured at and fails at others**, because of the line above. 1
  to 2 (0.90 to 1.05): holds at 1, 2; 0.73 and 0.60 at 4, 6. 2 to 3
  (0.95 to 1.20): holds at 1, 2, 4; 0.87 at 6. 3 to 4 (1.20 to 1.50):
  holds at 2, 4, 6; 1.01 at 1. 4 to 5 (1.4 to 2.2): holds at 2, 6; 1.19
  at 1, 2.26 at 4. 5 to 6 (2.6 to 4.0): holds at 4, 6; 1.13 and 1.86 at
  1, 2. Wider steps the same: 2 to 4 (1.05 to 1.25) holds at 2, 4 (0.99
  and 1.04 at 1, 6); 4 to 6 (2.2 to 2.7) holds at 4, 6 (1.16 and 1.82
  at 1, 2).
- The answer told 5 frames between 4 and 6, 0.30 to 0.50: **holds at
  the pairs of 4 and 6 frames (0.50, 0.48), fails at 1 and 2 (0.56,
  0.54).** I expected a rise that steepens between 4 and 6; it is even.
- The move from 4 to 6 leaves out 0 everywhere: **holds.**
- Clock share over the times of the first run within 0.01 of it:
  **holds**, all four models, to the second decimal.
- Seeds 1239 and 2239 over those times, 0.75 to 1.10 at 1 and 2 frames
  and 1.45 to 2.10 at 4 and 6: **holds in seven of eight** (seed 2239
  at 2 frames: 1.11).
- `w9`, under 0.25 up to 4 frames and 0.3 to 0.9 from 4 to 6: **holds
  on the wider steps at every pair** (0.03 to 0.19; 0.50 to 0.70). On
  the narrow steps the pair of 1 frame is at 0.25 from 2 to 3 and 0.96
  from 5 to 6.
- Direction with its own readout: `w14` within 6 degrees of the readout
  of 6 frames, **holds** (within 2). `w16` at 1 and 2 frames 35 to 55
  degrees: **wrong; 93 and 94, chance.**
- Partitions: pair share of `w14` under −0.05 in all 10, **holds**
  (at most −0.11). Range of any share at most 0.15 wide: **fails for
  the frame shares, most at the pairs of 1 and 2 frames** (up to 0.27
  wide for `w14` and `w16`, 0.31 for `w9` at 1 frame) and for the pair share
  of `w9` at 1 frame (0.25); holds for the pair shares of `w14` (at
  most 0.09 wide).

**By the rules written before the run.**
- A response is exact from 0.85 to 1.15. `w14` at epoch 90, pair of 1
  frame: exact at four of five steps (1.19 from 4 to 5). Pair of 6
  frames: too weak from 1 to 2 (0.60), exact from 2 to 3 (0.87), too
  strong from 3 frames on (1.29, 2.19, 2.90). The pairs of 2 and 4
  frames lie between.
- 5 frames between 4 and 6: 0.47 to 0.56 for the four runs of `w14`,
  inside 0.45 to 0.65: **even between 4 and 6 frames; no jump at
  0.25 s.** `w16` at 4 and 6 frames (0.43, 0.40) and `w9` (0.38): a
  rise that steepens.
- Frame share outside 0.85 to 1.20 at a pair: "something beside the
  clock moves with the frames there, and the paper's sentence on the
  rebuilt slopes is withdrawn for it." It is outside at the pair of 1
  frame the first way and at 6 frames the second way. **The sentence is
  withdrawn from the paper** and replaced by the measured split.

**Reading.**
- **A lone token of `w14` converts by its clock, over the whole range
  training drew.** Told every time from 1 to 6 frames, its answer moves
  by 0.99 to 1.31 of what the clock asks (four runs, four pairs; 1.02
  to 1.22 at epoch 90). `w9`, with the time input and no fixed target:
  0.16 to 0.22.
- **The conversion is not exact, and how it departs depends on the
  frames shown.** For the pair of 1 frame the answer follows the
  logarithm of the time told (0.97 to 1.19 per step at epoch 90). For
  the pair of 6 frames it moves by about the same amount per frame
  told: 0.36, 0.32, 0.33, 0.43, 0.47 octaves for the five steps
  (calculated after the run from the printed moves), where an exact
  response gives 0.62, 0.36, 0.26, 0.20, 0.16. Per octave that is too
  little at short times and too much at long ones. This fits the 0.48
  to 0.50 at which 5 frames lies between 4 and 6 for the pairs of 4 and
  6 frames (even in the time: 0.50; in its logarithm: 0.55; the
  intervals at 6 frames leave out 0.55). That it is linear in the time
  is a description made after the run, not a test.
- **What I wrote after the first run is corrected.** "Too strong when
  the time told nears 0.25 s" was read off cells that lay near each
  pair's own time. With every time told there is no jump at 0.25 s, the
  excess from 4 to 6 frames is 2.3 to 2.5 times for the pairs of 4 and
  6 frames and 1.16 to 1.33 for the pair of 1 frame, and the same pairs
  convert too little from 1 to 2 frames. "No effect of the pair beside
  the clock" was wrong: what the clock does depends on the frames (the
  difference of the two frame shares, −0.37 at the pair of 1 frame,
  interval [−0.55, −0.20]).
- **The negative share of R3, split with no assumption.** Pair share =
  frame share − clock share over 1, 2, 4, 6 frames. For `w14` the
  frames give 0.68 to 1.03 and the clock takes 0.99 to 1.31. The other
  order of the split gives frames 0.82 to 1.08 and, by subtraction, a
  clock share measured on the other pairs' frames of 1.38, 1.36, 1.25,
  1.00 at epoch 90 (against 1.02, 1.21, 1.22, 1.14 on the pair's own
  frames). At both ends the difference says the same: the clock moves
  the answer more on frames that are further apart. The mean of the
  two orders: frames 0.85 to 1.01, so clock 1.07 to 1.36.
  How much of the negative share is "frames read short" and how much
  "clock too strong" depends on the order at the pairs of 1 and 6
  frames, and is not a fact about the model there.
- `w9`: frames 0.85 to 1.13 either way, clock 0.16 to 0.22, nearly all
  of it from 4 to 6 frames (0.50 to 0.70 there, at most 0.19 below).
  Its distance under 1 in R3 is this response to the clock, and at the
  longer pairs a frame share of 0.85 to 0.90.
- **`w16` has lost the direction of a short pair, not moved it.** With
  a direction readout fitted on the pair itself the error at 1 and 2
  frames is 93 and 94 degrees. A linear readout finds no direction
  there. At 4 and 6 frames it is as for `w14` (35, 27). Its response to
  the clock is uneven step by step (2 to 3 high, 3 to 4 low at every
  pair), which `w14` does not show. Neither is explained.
- **Not known:** why the response depends on the frames, why it is
  near linear in the time for the longer pairs, and why `w16` loses the
  direction. Candidates written before the run stand untested: the
  interval enters the embedding as a ratio on a linear scale; the
  spacing input of a lone token is 0; 29% of training clips have a pair
  of 0.25 s. Training always gave frames and clock that agree, so every
  cell off the diagonal is an input it never saw, and the split of the
  pair test is a difference of two such responses.
- Limits as written before the run: lone tokens, a linear readout, 30
  videos from DAVIS, one run of `w16` and of `w9`, epoch 90 of one seed
  only.

### Check 1: the response to the clock by how far the point moves, 2026-12-15 (commit `2f22e68`, no GPU)

Design, predictions and reading rules in §11 (2026-12-15, after the
grid). `run pointtrack-rows` on the six `_clockgrid_rows.npz` of the
grid; files `..._clockgrid_bymotion.json` beside them; log
`r3-motion.log`. Lone tokens, 18,184 rows per pair, split into thirds at
9.7 and 21.4 px in 0.25 s (medians 5.9, 14.1, 34.1 px; 30, 30 and 28
videos). The numbers with the first-frame feature subtracted are in the
files and were not read here.

**`w14` at epoch 90: response (clock slope over the sensitivity of the
readout on all its rows; 1 is exact).** "Shown" is the median label
times pair / 6, the move between the two frames if the speed is even.

| Pair | Third | Shown, px | All six times | 1 to 2 | 2 to 4 | 4 to 6 | Own sensitivity |
|---|---|---|---|---|---|---|---|
| 1 | slowest | 1.0 | 0.64 | 0.77 | 0.57 | 0.58 | 0.26 |
| 1 | middle | 2.4 | 1.03 | 1.11 | 0.98 | 1.02 | 0.58 |
| 1 | fastest | 5.7 | 1.39 | 1.11 | 1.41 | 1.89 | 0.46 |
| 2 | slowest | 2.0 | 0.96 | 0.98 | 0.91 | 1.04 | 0.32 |
| 2 | middle | 4.7 | 1.31 | 1.07 | 1.31 | 1.77 | 0.68 |
| 2 | fastest | 11.4 | 1.37 | 0.78 | 1.32 | 2.66 | 0.54 |
| 4 | slowest | 4.0 | 1.23 | 0.98 | 1.22 | 1.70 | 0.39 |
| 4 | middle | 9.4 | 1.35 | 0.76 | 1.28 | 2.68 | 0.77 |
| 4 | fastest | 22.8 | 1.08 | 0.44 | 0.88 | 3.01 | 0.56 |
| 6 | slowest | 5.9 | 1.36 | 0.89 | 1.34 | 2.30 | 0.43 |
| 6 | middle | 14.1 | 1.21 | 0.58 | 1.09 | 2.78 | 0.75 |
| 6 | fastest | 34.1 | 0.84 | 0.32 | 0.68 | 2.46 | 0.55 |

Intervals are about 0.2 wide over all times and 0.2 to 0.6 wide from 4
to 6 frames. The three other runs of `w14` give the same table to
within 0.1 over all times (epoch 30: 0.64, 1.00, 1.32; 0.94, 1.26,
1.34; 1.24, 1.34, 1.13; 1.33, 1.23, 0.94).

**Fastest third less slowest third, inside folds** (pairs of 1, 2, 4, 6
frames).

| Model | All six times | 1 to 2 | 2 to 4 | 4 to 6 |
|---|---|---|---|---|
| `w14`, epoch 90 | +0.73, +0.41, −0.12, −0.48 | +0.34, −0.17, −0.51, −0.54 | +0.82, +0.42, −0.31, −0.62 | +1.20, +1.56, +1.31, +0.17 |
| `w14`, epoch 30 | +0.66, +0.39, −0.07, −0.36 | +0.31, −0.09, −0.38, −0.42 | +0.72, +0.40, −0.20, −0.47 | +1.17, +1.37, +1.01, +0.15 |
| seed 1239 | +0.70, +0.40, −0.07, −0.36 | +0.33, −0.10, −0.38, −0.43 | +0.74, +0.38, −0.21, −0.46 | +1.26, +1.44, +1.02, +0.13 |
| seed 2239 | +0.72, +0.39, −0.11, −0.41 | +0.31, −0.16, −0.44, −0.48 | +0.79, +0.39, −0.25, −0.52 | +1.29, +1.48, +1.05, +0.12 |
| `w16`, epoch 90 | +0.58, +0.29, −0.24, −0.54 | +0.10, −0.17, −0.39, −0.41 | +0.64, +0.19, −0.42, −0.66 | +1.39, +1.53, +0.73, −0.34 |
| `w9` | +0.05, +0.05, +0.03, +0.01 | +0.01, 0.00, 0.00, 0.00 | +0.04, +0.04, +0.02, 0.00 | +0.20, +0.22, +0.14, +0.06 |

Over all six times the interval leaves out 0 at every pair in all four
runs of `w14` and for `w16` (the narrowest margin: [−0.17, −0.01] at
the pair of 4 frames). From 4 to 6 frames at the pair of 6 frames it
holds 0 for the four runs of `w14` ([−0.14, +0.33] at epoch 90).

**Against the predictions.**
- Over all six times, above 0 at the pairs of 1 and 6 frames and +0.10
  to +0.60 at every pair: **wrong.** Above 0 at 1 and 2 frames (+0.73,
  over the range, and +0.41), **below 0 at 4 and 6** (−0.12, −0.48).
- From 4 to 6 frames, above 0 at every pair and at least +0.3 at the
  pair of 6 frames: **holds at 1, 2, 4 (+1.20 to +1.56); fails at 6**
  (+0.17, interval holds 0).
- From 1 to 2 frames, within 0.3 of 0 at every pair: **holds at 2
  frames only** (+0.34, −0.17, −0.51, −0.54).
- The three other runs have the signs of epoch 90 over all six times
  at every pair: **holds.**
- `w9` within 0.15 of 0 everywhere: **holds but from 4 to 6 frames at
  the pairs of 1 and 2 frames** (+0.20, +0.22).
- From 4 to 6 frames, the slowest third of the pair of 6 frames higher
  than the fastest third of the pair of 1 frame by more than 0.3, though
  both show about 5.8 px: **holds at epoch 90 (2.30 against 1.89), not
  in the three other runs** (higher by 0.25, 0.25, 0.28).

**By the rule written before the run.** The rule read "depends on how
far the point moves" from an interval that leaves out 0 with the same
sign at three of four pairs, and "does not" from intervals that all
hold 0. Neither is met: every interval leaves out 0, and the sign turns
between the pairs of 2 and 4 frames. By the rule this is said as found,
with no reading. What follows is description.

**What is found.**
- Inside one pair, where every row is answered by the same readout,
  the response differs between slow and fast points at every pair in
  every run of `w14` and in `w16`. So the dependence on the pair found
  in the grid is not only between readouts.
- **Arranged by the move between the two frames shown, the twelve
  cells lie close to one curve, whichever pair they come from** (an
  arrangement made after the run). Over all six times at epoch 90: 0.64
  at 1 px; 0.96 and 1.03 at 2.0 and 2.4 px; 1.23 to 1.39 from 4 to 11
  px; 1.21 at 14 px; 1.08 at 23 px; 0.84 at 34 px. Cells of different
  pairs that show nearly the same move agree within 0.08: 1.39 (pair 1,
  5.7 px) and 1.36 (pair 6, 5.9 px); 1.23 and 1.31 (4.0 and 4.7 px);
  1.35 and 1.37 (9.4 and 11.4 px). The three other runs: within 0.04
  at the first of these.
- By step: where the two frames are 2 to 2.4 px apart the response is
  about exact at every step (0.91 to 1.11). Below that it is short at
  every step (0.57 to 0.77). Above about 4 px it is short between 1
  and 2 frames told, the more so the larger the move (0.89 at 5.9 px,
  0.32 at 34 px), and too strong between 4 and 6 (1.7 to 3.0).
- One remainder: at equal moves (5.7 and 5.9 px) the pairs of 1 and 6
  frames differ by 0.22 from 1 to 2 frames and by 0.41 from 4 to 6, in
  opposite directions, which cancel over all times. Those two cells
  hold the fastest and the slowest points of the file.
- It is not the speed the clock implies (the move shown over the time
  told) that sets the response: from 4 to 6 frames told it is 2.3 to
  3.0 for every cell of 6 px or more, whose implied speeds differ
  sixfold (calculated after the run).
- **The outside review's testable point, checked.** The readout does
  follow small and large moves unequally: its sensitivity inside a third
  is 0.26 to 0.43 for the slowest, 0.58 to 0.77 for the middle, 0.46
  to 0.56 for the fastest. That does not account for the pattern: the
  slowest third has the lowest sensitivity at every pair, and the
  lowest response at the pair of 1 frame (0.64) but the highest at the
  pair of 6 frames (1.36).
- `w9`: no dependence over all times (at most +0.05); a small one from
  4 to 6 frames, where its response is.
- **Correction to the grid's reading.** "The clock moves the answer
  more on frames that are further apart" holds up to about 10 px
  between the frames and turns round above.
- **Not known:** why. Limits as written before the run; the thirds
  differ in videos and in what moves, the move shown is taken from the
  label by proportion, and the curve is a description of twelve cells.

### Check 2: the token last in a clip at an even frame rate, 2026-12-15 (commit `2f22e68`)

Design, predictions and reading rules in §11 (2026-12-15, after the
grid). `run pointtrack --layouts past --partitions 10` on eight models
(Meta, `w12`, `w9`, `w14` at epoch 90, at epoch 30 and its two other
seeds, `w16`); log `r3-past.log`; files
`$L/pointtrack/g0_pointtrack_<run>_<checkpoint>_past.json` and
`_rows.npz`. No encoder refused a clip of 8 frames; the fallback was not
run. **6,526 labels in 24 videos** for every model, median move 13.9 px
in 0.25 s; error of answering the mean 1.18 octaves. Every readout is
readable by the rule of 2026-12-14 (sensitivity at least 0.25, interval
above 0), Meta and `w9` narrowly at 1 frame (0.26 and 0.25).

**Readout fitted at 1, 2, 4, 6 frames.**

| Model | Slope | Sensitivity | Share | Intervals of the share |
|---|---|---|---|---|
| Meta | 0.20, 0.36, 0.43, 0.39 | 0.26, 0.40, 0.54, 0.57 | 0.77, 0.90, 0.80, 0.69 | [0.60, 1.08], [0.78, 1.16], [0.72, 0.99], [0.60, 0.91] |
| `w12` | 0.12, 0.25, 0.31, 0.32 | 0.32, 0.42, 0.50, 0.59 | 0.37, 0.59, 0.62, 0.54 | [0.28, 0.55], [0.50, 0.78], [0.53, 0.77], [0.47, 0.71] |
| `w9` | 0.03, 0.08, 0.15, 0.30 | 0.25, 0.32, 0.42, 0.57 | 0.12, 0.26, 0.36, 0.52 | [−0.05, 0.30], [0.14, 0.41], [0.28, 0.47], [0.46, 0.67] |
| `w14`, epoch 90 | −0.19, −0.20, −0.24, −0.09 | 0.38, 0.42, 0.55, 0.58 | −0.50, −0.47, −0.43, −0.16 | [−0.77, −0.41], [−0.69, −0.40], [−0.58, −0.38], [−0.22, −0.12] |
| `w14`, epoch 30 | −0.17, −0.20, −0.23, −0.08 | 0.40, 0.45, 0.56, 0.59 | −0.43, −0.44, −0.41, −0.14 | [−0.69, −0.35], [−0.64, −0.37], [−0.57, −0.35], [−0.21, −0.09] |
| seed 1239 | −0.17, −0.20, −0.23, −0.08 | 0.40, 0.44, 0.55, 0.59 | −0.44, −0.45, −0.42, −0.14 | [−0.70, −0.35], [−0.68, −0.38], [−0.58, −0.36], [−0.21, −0.09] |
| seed 2239 | −0.18, −0.20, −0.23, −0.08 | 0.40, 0.44, 0.55, 0.58 | −0.45, −0.45, −0.42, −0.14 | [−0.73, −0.36], [−0.68, −0.38], [−0.58, −0.36], [−0.22, −0.09] |
| `w16`, epoch 90 | −0.18, −0.19, −0.22, −0.07 | 0.38, 0.43, 0.55, 0.58 | −0.46, −0.43, −0.40, −0.12 | [−0.72, −0.38], [−0.63, −0.36], [−0.56, −0.35], [−0.18, −0.09] |

**Videos dealt into folds ten other ways, share, lowest to highest over
the four fitted pairs.** Meta 0.63 to 1.22; `w12` 0.34 to 0.73; `w9`
0.08 to 0.57; `w14` epoch 90 −0.68 to −0.09; the three other runs −0.62
to −0.11; `w16` −0.60 to −0.10. Every scored value lies inside its
range.

**Direction, each pair with its own readout, median error in degrees at
1, 2, 4, 6 frames.** Meta 44, 40, 35, 35; `w12` 38, 38, 33, 34; `w9` 36,
32, 30, 34; `w14` epoch 90 36, 32, 31, 35; the three other runs 33, 29
to 30, 30, 34 to 35; `w16` 35, 33, 29, 34.

**Against the predictions.**
- Rows 6,000 to 11,000 in 22 to 30 videos: **holds** (6,526 in 24).
- Meta readable at 2, 4, 6 frames with share 0.60 to 1.10: **holds**
  (0.90, 0.80, 0.69; also 0.77 at 1 frame).
- `w12` 0.50 to 1.10: **holds at 2, 4, 6 frames, fails at 1** (0.37).
- `w9` 0.40 to 1.00: **holds at 6 frames only; fails at 1, 2, 4**
  (0.12, 0.26, 0.36).
- `w14` (four runs) and `w16`, −0.40 to +0.30: **holds at 6 frames
  (−0.16 to −0.12); fails at 1, 2, 4 on the side of a stronger effect**
  (−0.50 to −0.40; `w16` at 4 frames is at the edge).
- The lowest lower end of Meta, `w12`, `w9` above the highest upper end
  of `w14` and `w16`: **holds, by 0.04 over all pairs** (−0.05, `w9` at
  1 frame, against −0.09 at 6 frames); pair by pair the gap is 0.30 or
  more (0.30, 0.50, 0.63, 0.55).

**By the rule written before the run.** Meta is at 0.60 or more at
every fitted pair and `w14` at 0.30 or less: **the token of `w14` is not
a displacement code in a clip with real spacing between its tokens and
no later frame to look up.** The lone-token result is not a property of
the lone token only.

**What else is found (description; none of it was predicted).**
- `w14` lies further below 0 here (−0.50 to −0.43 at 1, 2, 4 frames)
  than alone (−0.34 to −0.29), and its slopes are −0.19 to −0.24 where
  alone they were −0.15 to −0.17. **Not on the same labels:** these are
  6,526 of the 18,184, all at least 36 frames into their videos. The two
  references that no model enters (0.98 to 1.17 and −0.03 to −0.02 on
  the 18,184) were not computed on these labels, so what a perfect
  rescaling scores here is not known; `run reference` has no option for
  it.
- **The two controls are no longer near Meta.** `w12` (no clock, fixed
  target) is at 0.37 to 0.62 where alone it was 0.75 to 0.86; `w9`
  (clock, target at the clip's own times) is at 0.12 to 0.52 where alone
  it was 0.72 to 0.85, with intervals apart from Meta's at 1, 2 and 4
  frames. In a clip the times of the tokens also reach the encoder
  through the rotary position, which a lone token does not have. Whether
  that is why is **not tested**: no false clock has been told in this
  layout (the code allows one for lone tokens only). The first clip
  layout, which could not be read, had the same order (Meta 0.25 to
  0.45, `w9` 0.17 to 0.37, `w12` −0.02 to 0.26).
- So the claim that needs care is the one about the controls: "the
  released model and both controls are displacement codes" holds for
  lone tokens; in this clip it holds for the released model, and the
  controls sit between it and `w14`.
- `w16` reads the direction in this clip at the two shortest pairs (35
  and 33 degrees, against 93 and 94 for the lone token). Its loss of
  direction is of the lone token.
- The four runs of `w14` agree to 0.07 at every pair; they start from
  one checkpoint, so this is less than four independent runs.
- Limits as written before the run: a clip of 8 frames is a length no
  model here was trained on; one dataset; fewer labels, all from the
  later part of their videos.

### Check 3: the lone token and the clip that ends at the token on RoboTAP, 2026-12-16 (commit `44c7ca8`)

Design, predictions and reading rules in §11 (two entries of
2026-12-15). `run pointtrack --layouts alone past --every 12
--partitions 3` on eight models; log `r3-robotap.log`; files in
`$L/pointtrack_robotap`. 265 robot videos; frames told at a nominal 24
a second (the true rate is stated nowhere). 39,903 labels alone and
32,643 at the end of a clip, in 265 videos both; median move 13.7 px in
6 frames; error of answering the mean 0.98 octaves; a readout that sees
the first frame twice 0.88 to 0.90, a real pair 6 frames apart 0.40 to
0.43.

**On the record of the predictions.** They were written into this file
before the run was started and were **not pushed before its results
came back**: I asked for the push in the message that gave the command,
and the results were pasted next. The commit that carries them carries
the results too, so their order rests on this file's own account.

**Lone token, readout fitted at 1, 2, 4, 6 frames** (read at 2, 4, 6;
the pair of 1 frame is given and not counted, as decided before the
run).

| Model | Sensitivity | Share | Place between the two references |
|---|---|---|---|
| Displacement reference | 0.33, 0.47, 0.74, 1.00 | 1.35, 1.14, 1.01, 1.05 | 1 |
| Rescaled reference | as above | 0.06, 0.05, 0.04, 0.05 | 0 |
| Meta | 0.38, 0.49, 0.68, 0.79 | 0.91, 0.98, 0.84, 0.81 | 0.66, 0.85, 0.82, 0.76 |
| `w12` | 0.40, 0.49, 0.69, 0.79 | 0.81, 0.90, 0.79, 0.74 | 0.58, 0.78, 0.77, 0.69 |
| `w9` | 0.39, 0.50, 0.70, 0.80 | 0.71, 0.77, 0.68, 0.67 | 0.50, 0.66, 0.66, 0.62 |
| `w14`, epoch 90 | 0.42, 0.54, 0.71, 0.80 | −0.19, −0.17, −0.10, +0.10 | −0.19, −0.20, −0.14, +0.05 |
| `w14`, epoch 30 | 0.43, 0.54, 0.72, 0.81 | −0.17, −0.16, −0.12, −0.01 | −0.18, −0.19, −0.16, −0.06 |
| seed 1239 | 0.43, 0.54, 0.71, 0.81 | −0.18, −0.18, −0.14, −0.02 | −0.19, −0.21, −0.19, −0.07 |
| seed 2239 | 0.43, 0.54, 0.72, 0.81 | −0.25, −0.25, −0.20, −0.09 | −0.24, −0.28, −0.25, −0.14 |
| `w16`, epoch 90 | 0.43, 0.54, 0.71, 0.81 | −0.14, −0.15, −0.08, +0.08 | −0.16, −0.18, −0.12, +0.03 |

Intervals over the 265 videos are within 0.04 of every share. At 2, 4
and 6 frames the lowest lower end of Meta, `w12`, `w9` is 0.75, 0.66,
0.66 and the highest upper end of `w14` and `w16` is −0.14, −0.06,
+0.12. Three other partitions move no share by more than 0.03.

**The token last in a clip at an even frame rate.**

| Model | Sensitivity | Share at 1, 2, 4, 6 |
|---|---|---|
| Meta | 0.39, 0.48, 0.67, 0.78 | 1.01, 1.02, 0.91, 0.85 |
| `w12` | 0.42, 0.50, 0.69, 0.79 | 0.80, 0.91, 0.84, 0.76 |
| `w9` | 0.41, 0.49, 0.67, 0.78 | 0.49, 0.62, 0.58, 0.55 |
| `w14`, epoch 90 | 0.45, 0.53, 0.70, 0.80 | −0.29, −0.20, −0.12, +0.02 |
| `w14`, epoch 30 | 0.45, 0.53, 0.69, 0.80 | −0.20, −0.18, −0.15, −0.02 |
| seed 1239 | 0.45, 0.53, 0.68, 0.80 | −0.17, −0.16, −0.14, −0.01 |
| seed 2239 | 0.45, 0.53, 0.68, 0.80 | −0.18, −0.17, −0.13, −0.02 |
| `w16`, epoch 90 | 0.46, 0.53, 0.69, 0.79 | −0.27, −0.19, −0.11, +0.04 |

Intervals within 0.05 of every share; other partitions within 0.08
(`w14` epoch 90 at 4 frames: −0.20 to −0.15 against −0.12 as scored).

**Direction, each pair with its own readout, at 1, 2, 4, 6 frames.**
Alone: Meta 38, 32, 24, 21; `w12` 30, 25, 21, 17; `w9` 32, 26, 20, 18;
`w14` (four runs) 27 to 28, 22, 18, 17 to 18; **`w16` 55, 45, 21, 16**.
In the clip: Meta 32, 28, 22, 19; the others 28 to 30, 25, 19 to 20, 17
to 19, `w16` among them (29, 25, 19, 19).

**The reference with the floor at 0.05 px** (no prediction): 9.5% of
the moves over 1 frame are still under it, so a tenth of the moving
labels show no move at all between the first two frames (motion that
starts and stops, or annotations held between frames). Displacement
reference 1.24, 1.12, 1.05, 1.14; rescaled 0.13 to 0.14. The floor
accounts for 0.11 of the 1.35 at 1 frame and not for the rest. The
references of record are those with the floor of 0.25 px, as on DAVIS.

**Against the predictions, lone token at 2, 4, 6 frames.**
- Readable for every model: **holds.** Sensitivity 0.30 to 0.70:
  **holds at 2 frames; exceeded at 4 by up to 0.02 and at 6** (0.79 to
  0.81).
- Meta 0.70 to 1.20: **holds** (0.98, 0.84, 0.81).
- `w12`, `w9` 0.55 to 1.10 and at or below Meta by up to 0.25:
  **holds** (`w12` below by 0.05 to 0.08, `w9` by 0.14 to 0.21).
- `w14` at epoch 90, −0.50 to +0.20: **holds** (−0.17, −0.10, +0.10).
- The three other runs within 0.10 of it: **holds at 2 and 4 frames,
  fails at 6** (apart by 0.11, 0.12, 0.19; epoch 90 is the higher).
- `w16` −0.50 to +0.25: **holds.**
- Intervals of Meta, `w12`, `w9` above those of `w14`, `w16` at each of
  2, 4, 6: **holds**, by 0.89, 0.72, 0.54.
- `w16` off by 70 degrees or more at 1 and 2 frames alone: **fails**
  (55, 45; still 17 to 27 degrees worse than every other model). Under
  50 in the clip: **holds.** Every other model under 55: **holds.**

**Against the predictions, the clip.** Rows 30,000 to 39,903 in 250 to
265 videos: **holds.** Meta 0.50 to 1.10: **holds.** `w14`, `w16` −0.60
to +0.20: **holds.** `w9` 0.00 to 0.70 and between: **holds.** `w12`
0.20 to 0.80: **fails at 2 and 4 frames, on the side of the released
model** (0.91, 0.84); it is under Meta by 0.07 to 0.11 only.

**By the rules written before the run.** Meta is at 0.60 or more at 2,
4 and 6 frames and `w14` at epoch 90 at 0.30 or less, their intervals
far apart: **the result on DAVIS holds on a second set of videos from
other sources.** The same in the clip (Meta at 0.50 or more).

**What else is found (description).**
- `w14` sits nearer the perfect rescaling here than on DAVIS: −0.20 to
  +0.05 of the way between the references, where on DAVIS it was −0.26
  to −0.16. The overshoot below zero is smaller, and at 6 frames the
  run of 27,000 updates is just above the rescaled reference (+0.10
  [+0.08, +0.12] against 0.05 [0.03, 0.06]).
- **The controls in a clip, corrected.** On DAVIS both controls fell
  between Meta and `w14` in the clip. Here the untimed one does not
  (`w12` 0.76 to 0.91, Meta 0.85 to 1.02); the timed one does (`w9`
  0.55 to 0.62, where alone it is 0.67 to 0.77). So what replicates is
  that the model with a clock and no fixed target loses part of its
  displacement code in a clip, where its rotary position carries the
  times. The fall of `w12` on DAVIS (6,526 labels, 24 videos) does not
  replicate. Whether the clock is why `w9` falls is still not tested.
- `w16` reads the direction of a lone token worse than every other
  model at the two shortest pairs on this set too (55 and 45 degrees
  against 27 to 38 and 22 to 32), by less than on DAVIS (93, 94), and
  not in a clip.
- Limits. The frame rate is not known; the test is in frames. Small
  frames are enlarged. Labels start at every 12th frame. The false
  clock has not been told on these videos, so that the clock is the
  cause is shown on DAVIS only.

### Check 4: moving against still, scored 2026-12-16 (commit `baa0d11`)

Run once, by `run pointtrack-still`, lone tokens, readout fitted at 6
frames; design, predictions and the rule for the claim are in §11 and
were pushed before the command was given. Five models on each set of
videos, one output pasted.

**Rows.** RoboTAP: 39,903 moving rows and 56,705 still rows, each in
all 265 videos; 2,098 points with rows of both kinds, in 215 videos.
DAVIS: 18,184 moving rows in 30 videos, 401 still rows in 7 videos, 15
points of both kinds in 6 videos.

**RoboTAP, mean over videos, interval from resampling videos.**

| | Meta | `w12` | `w9` | `w14` e90 | `w14` seed 1239 |
|---|---|---|---|---|---|
| answer at moving, px, shown 1, 2, 4, 6 | 3.9, 5.4, 8.5, 11.6 | 4.3, 5.7, 8.6, 11.5 | 4.6, 6.6, 10.0, 11.5 | 10.6, 12.6, 13.8, 11.5 | 12.8, 15.3, 15.9, 11.5 |
| answer at still, px, shown 1, 2, 4, 6 | 2.6, 2.8, 3.1, 3.3 | 2.9, 3.0, 3.2, 3.4 | 2.9, 3.1, 3.3, 3.2 | 3.5, 3.5, 3.5, 3.2 | 3.7, 3.7, 3.7, 3.2 |
| separation, octaves, shown 1 | +0.56 | +0.57 | +0.68 | +1.60 | +1.78 |
| separation, shown 6 | +1.80 | +1.75 | +1.86 | +1.86 | +1.83 |
| change of the separation, 6 to 1 | −1.23 [−1.26, −1.20] | −1.18 [−1.21, −1.15] | −1.17 [−1.20, −1.14] | −0.26 [−0.29, −0.22] | −0.05 [−0.09, −0.01] |
| change of the still answer, 6 to 1 | −0.34 | −0.25 | −0.14 | +0.13 | +0.21 |
| same point, change 6 to 1 | −1.03 [−1.11, −0.97] | −1.01 [−1.09, −0.95] | −0.99 [−1.07, −0.92] | −0.40 [−0.50, −0.31] | −0.31 [−0.40, −0.22] |
| ranked above, shown 1 | 0.75 | 0.77 | 0.79 | 0.88 | 0.89 |
| ranked above, shown 6 | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 |
| separation, first frame twice | +0.05 | +0.02 | +0.06 | +0.01 | +0.05 |
| moving rows, shown 6 over first frame twice | +2.07 | +1.83 | +2.07 | +2.17 | +2.13 |
| change of the separation by the pair fitted, 1, 2, 4, 6 | −0.76, −1.01, −1.17, −1.23 | −0.81, −0.98, −1.13, −1.18 | −0.77, −0.93, −1.05, −1.17 | +0.15, +0.17, +0.08, −0.26 | +0.21, +0.23, +0.20, −0.05 |

**Against the six predictions: all met.**
1. Still rows within 0.4 octaves between 1 and 6 apart, every model:
   met (−0.34 to +0.21). Meta is the closest to the bound.
2. Separation shown 6 apart at least 1 octave: met (1.75 to 1.86).
3. Change of the separation: Meta −1.23 (range −0.8 to −1.8), `w12`
   −1.18 and `w9` −1.17 (−0.5 to −1.8), `w14` −0.26 and −0.05 (within
   ±0.4): met.
4. Same point (215 videos): same sign as 3 and within 0.5 of it for
   every model (largest gap 0.26, seed 1239): met.
5. Ranked above shown 1 apart: `w14` 0.88 against Meta 0.75 (0.03 or
   more asked); shown 6 apart 0.94 for both: met.
6. First frame twice: Meta's moving rows 2.07 octaves below shown 6
   apart (1 asked), `w14` 2.17 (0.5 asked, the least sure line);
   separation with the first frame twice +0.05 and +0.01 (under 0.5
   asked): met.

**The rule for the claim, RoboTAP: all four hold.** Meta's change is
−1.23 with its interval below 0; `w14` at epoch 90 is at −0.26, within
±0.5; the intervals are 0.91 apart; `w14`'s separation with the first
frame twice (0.01) is under half its separation shown 6 apart (0.93).
Seed 1239 is inside ±0.5 too. So it is claimed, for RoboTAP: `w14` puts
moving points above still ones by an amount that does not depend on the
frame interval to within 0.3 octaves, and the released model and both
controls lose 1.2 octaves of 1.8.

**DAVIS: given and not read.** Only 7 videos have still rows, fewer
than the 10 the rule asks. The numbers run the same way (change of the
separation: Meta −0.52, `w12` −0.49, `w9` −0.55, `w14` −0.02 and
−0.03).

**What the run does not show, and what was not predicted.**
- `w14`'s change is small and not zero. In the same-point reading,
  which is the one free of what the surface looks like, its separation
  falls by 0.40 and 0.31 octaves with intervals that exclude 0, against
  1.03 for Meta: 60 to 70% of the dependence is gone, not all of it.
  Its share ranked above falls from 0.94 to 0.88.
- The sign of `w14`'s change depends on the pair the readout is fitted
  at (+0.08 to +0.23 fitted at 1, 2, 4; −0.05 and −0.26 fitted at 6);
  its size is under 0.3 in every case. Meta's is −0.76 to −1.23
  whatever the fit.
- `w14`'s answer at moving points is highest at 2 and 4 frames apart
  (the overshoot of the lone-token share), and its answer at still
  points rises by 0.13 to 0.21 octaves at the shorter pairs.
- Both controls stand with Meta. Neither the clock alone (`w9`) nor
  the fixed target alone (`w12`) gives the separation at 1 frame apart.
- With the first frame twice every model answers its moving rows as it
  answers still ones (separation 0.01 to 0.06): the readouts do not
  tell a moving point from a still one by the look of its patch.
- Limits. One set of videos (robots, frame rate not known, labels at
  every 12th frame, at most 400 still labels a video); still points are
  mostly background; a linear readout fitted on moving points only; one
  run of the command; the false clock was not told here.

### R3 on two other released encoders (LeVJEPA ViT-L, Meta's ViT-L), scored 2026-12-17 (commit `b2d9c83`)

Design, six predictions and the rule for the claim are in §11 (entry
of 2026-12-16, last) and were pushed before the command was given.
`run pointtrack --layouts alone past --partitions 3` and
`run pointtrack-still`, RoboTAP at every 12th frame and DAVIS at every
frame, 256 px; logs `r3-levjepa.log`, `r3-levjepa-still.log`; files in
`$L/pointtrack_levjepa`. One run of each command, one output pasted.
Labels, rows and folds are those of checks 3 and 4 (39,903 and 32,643
rows on RoboTAP, 18,184 and 6,526 on DAVIS).

**The token read (prediction 1).** When the later frame of a pair is
replaced, LeVJEPA's tokens of the first frame move by 0.0000 of their
size and those of the later frame by 0.575 (first video of RoboTAP) and
0.775 (of DAVIS). The first frame does not see the second; the later
frame's token is the one that can hold the move. **Met.**

**Lone token, readout fitted at 1, 2, 4, 6 frames.** Interval over
videos given where it matters.

| Model, videos | Sensitivity | Share |
|---|---|---|
| LeVJEPA, RoboTAP | 0.46, 0.56, 0.73, 0.82 | 0.97, 1.05, 0.92, 0.91 |
| Meta ViT-L, RoboTAP | 0.40, 0.51, 0.72, 0.82 | 0.95, 0.98, 0.84, 0.82 |
| Meta ViT-B, RoboTAP (check 3) | 0.38, 0.49, 0.68, 0.79 | 0.91, 0.98, 0.84, 0.81 |
| LeVJEPA, DAVIS | 0.49, 0.52, 0.60, 0.66 | 0.99 [0.91, 1.17], 1.15 [1.08, 1.33], 1.14 [1.04, 1.32], 1.13 [1.01, 1.36] |
| Meta ViT-L, DAVIS | 0.37, 0.46, 0.61, 0.67 | 0.90 [0.79, 1.16], 0.93 [0.84, 1.13], 0.86 [0.81, 0.97], 0.81 [0.75, 0.93] |
| Meta ViT-B, DAVIS | 0.35, 0.45, 0.60, 0.61 | 1.03, 1.00, 0.92, 0.84 |

On RoboTAP every interval is within 0.05 of its share. Three other
partitions: within 0.03 on RoboTAP; on DAVIS LeVJEPA 0.98 to 1.23 and
Meta's ViT-L 0.78 to 0.93.

**The token last in a clip at an even frame rate.**

| Model, videos | Sensitivity | Share at 1, 2, 4, 6 |
|---|---|---|
| LeVJEPA, RoboTAP | 0.48, 0.56, 0.70, 0.77 | 0.96, 1.10, 1.03, 0.94 |
| Meta ViT-L, RoboTAP | 0.45, 0.52, 0.71, 0.81 | 0.95, 0.98, 0.87, 0.83 |
| Meta ViT-B, RoboTAP (check 3) | 0.39, 0.48, 0.67, 0.78 | 1.01, 1.02, 0.91, 0.85 |
| LeVJEPA, DAVIS | 0.40, 0.45, 0.56, 0.58 | 1.13 [0.97, 1.48], 1.17 [1.07, 1.52], 1.06 [0.97, 1.30], 1.00 [0.88, 1.29] |
| Meta ViT-L, DAVIS | 0.34, 0.40, 0.54, 0.54 | 0.69 [0.51, 1.03], 0.79 [0.65, 1.08], 0.72 [0.63, 0.89], 0.70 [0.57, 0.92] |

Other partitions on DAVIS: LeVJEPA 1.04 to 1.26 (the partition scored
is the lowest of the four at 2, 4 and 6 frames), Meta's ViT-L 0.61 to
0.87.

**Direction, each pair with its own readout, at 1, 2, 4, 6 frames.**
RoboTAP alone: LeVJEPA 24, 20, 16, 14; Meta's ViT-L 35, 28, 21, 17. In
the clip: 27, 23, 19, 19 and 27, 23, 19, 16. DAVIS alone: 29, 29, 27,
29 and 48, 38, 30, 28. DAVIS in the clip: **LeVJEPA 42, 44, 46, 55**,
Meta's ViT-L 39, 37, 37, 34.

**Moving against still, RoboTAP, readout fitted at 6** (39,903 moving
and 56,705 still rows in 265 videos; 2,098 points of both kinds in 215).

| | LeVJEPA | Meta ViT-L | Meta ViT-B (check 4) |
|---|---|---|---|
| answer at moving, px, shown 1, 2, 4, 6 | 3.3, 4.9, 8.4, 11.7 | 3.6, 5.2, 8.4, 11.6 | 3.9, 5.4, 8.5, 11.6 |
| answer at still, px, shown 1, 2, 4, 6 | 3.2, 3.2, 3.4, 3.6 | 2.4, 2.7, 3.0, 3.2 | 2.6, 2.8, 3.1, 3.3 |
| separation, octaves, shown 1 | +0.05 [−0.00, +0.10] | +0.57 [+0.53, +0.61] | +0.56 |
| separation, shown 6 | +1.69 | +1.86 | +1.80 |
| change of the separation, 6 to 1 | −1.64 [−1.68, −1.60] | −1.29 [−1.32, −1.25] | −1.23 [−1.26, −1.20] |
| change of the still answer, 6 to 1 | −0.20 | −0.39 | −0.34 |
| same point, shown 1 and 6 | +0.27, +1.54 | +0.53, +1.60 | |
| same point, change 6 to 1 | −1.26 [−1.34, −1.19] | −1.07 [−1.14, −1.01] | −1.03 [−1.11, −0.97] |
| ranked above, shown 1 | 0.47 [0.44, 0.49] | 0.74 | 0.75 |
| ranked above, shown 6 | 0.93 | 0.94 | 0.94 |
| separation, first frame twice | −0.07 [−0.09, −0.06] | −0.00 | +0.05 |
| answer with the first frame twice, px, moving and still | 4.7, 5.0 | 2.4, 2.4 | |
| moving rows, shown 1 over first frame twice | −0.53 [−0.58, −0.49] | +0.62 | |
| moving rows, shown 6 over first frame twice | +1.31 | +2.30 | +2.07 |
| change of the separation by the pair fitted, 1, 2, 4, 6 | −1.03, −1.40, −1.40, −1.64 | −0.82, −1.05, −1.21, −1.29 | −0.76, −1.01, −1.17, −1.23 |

DAVIS has still rows in 7 videos, under the 10 the rule of check 4
asks: given and not read (change of the separation: LeVJEPA −0.81,
Meta's ViT-L −0.73).

**Against the six predictions.**
1. First frame under 0.001, later frame over 0.01: **met** (0.0000;
   0.575, 0.775).
2. Readable on RoboTAP at 2, 4, 6 alone (0.25 or more): **met** (0.56,
   0.73, 0.82). Below the released ViT-B: **missed.** LeVJEPA is read
   as well as Meta's ViT-L and a little better than ViT-B at every
   pair, on both sets. The range I wrote for ViT-B there, 0.35 to 0.61,
   is its reading on DAVIS, not on RoboTAP (0.49, 0.68, 0.79); the
   prediction fails against either.
3. Displacement code, lone token, 0.6 to 1.2: **met** (RoboTAP 1.05,
   0.92, 0.91; DAVIS 0.99 to 1.15).
4. End of a clip, 0.5 to 1.2: **met** (RoboTAP 0.94 to 1.10, DAVIS 1.00
   to 1.17; in other partitions of DAVIS up to 1.26).
5. Meta's ViT-L alone on RoboTAP, share 0.7 to 1.2 and sensitivity 0.35
   or more: **met** (0.82 to 0.98; 0.40 to 0.82).
6. Moving against still: change of the separation −1.64 (−0.5 to −1.8
   asked) and −1.29 (−0.8 to −1.8); first frame twice −0.07 and −0.00
   (under 0.5); shown 6 apart 1.69 (0.5 asked) and 1.86 (1 asked):
   **met.**

**The rule for the claim: it holds on both sets and in both layouts.**
At every pair read (2, 4, 6 on RoboTAP, all four on DAVIS) LeVJEPA's
sensitivity is 0.40 or more and its share 0.91 or more, the lowest
lower end of an interval 0.88. So it is claimed: **the released LeVJEPA
ViT-L, trained without a teacher and given no time, is a displacement
code by this test.** The sentence of the related work stands and now
has a measurement under it.

**What else is found (description, not predicted).**
- **LeVJEPA sits at the displacement reference, the V-JEPA models a
  little under it.** Of the way between the two references on RoboTAP
  at 2, 4, 6 frames (references 1.14, 1.01, 1.05 and 0.05, 0.04, 0.05):
  LeVJEPA 0.92, 0.91, 0.86; Meta's ViT-L 0.85, 0.82, 0.77; ViT-B 0.85,
  0.82, 0.76. On DAVIS its shares (0.99 to 1.15) are inside the range of
  the displacement reference (0.98 to 1.17).
- **Size does not move the released model.** ViT-L against ViT-B:
  share alone 0.82 to 0.98 against 0.81 to 0.98 (RoboTAP), 0.81 to 0.93
  against 0.84 to 1.03 (DAVIS); in the clip 0.83 to 0.98 against 0.85 to
  1.02 and 0.69 to 0.79 against 0.69 to 0.90; change of the separation
  −1.29 against −1.23.
- **One frame apart, LeVJEPA's readout no longer tells moving from
  still at all** (separation 0.05 of 1.69 octaves, 97% gone; ranked
  above 0.47, under a half). The V-JEPA models keep a third (0.57 of
  1.86). Inside the points of both kinds it keeps 0.27 of 1.54.
- **A repeated frame is not LeVJEPA's zero.** With the first frame
  shown twice its readout answers 4.7 to 5.0 px for moving and still
  rows alike, more than for a real pair 1 frame apart (3.2 to 3.3 px);
  Meta's ViT-L answers 2.4 px, its lowest. Not explained. The check
  that the readout does not go by the look of the patch does not rest
  on this level: the separation with the first frame twice is −0.07.
- LeVJEPA reads direction better than Meta's ViT-L from a lone token
  (14 to 24 degrees against 17 to 35 on RoboTAP) and worse at the end
  of a DAVIS clip (42 to 55 against 34 to 39), where its error grows
  with the gap between frames.
- Limits. One model trained without a teacher, one size, at 256 px
  where it was trained at 224, fed 2 or 8 frames where it was trained
  on 16 at about 7.5 a second (a step of 3.2 of our frames: the pair 1
  apart is far inside one step of its training, as it is for V-JEPA at
  4 a second); the later frame's token read at the patch of the first
  frame; a linear readout; one run. It says what a released model
  holds, not what an objective without a teacher must give, and it
  says nothing about whether such a model can be given a fixed
  interval: nothing was trained.

### Stage A of the design without a teacher, scored 2026-12-18 (commit `962aff0`, laptop, no GPU)

Design, settings, the list of runs, the predictions and the rule for
the claim are in §11 (entry of 2026-12-17) and were pushed before any
of these runs began. 3 starts and 13 arms, three at a time, 20:44 on
2026-12-17 to 00:59 on 2026-12-18; every run exited 0. One run each
(A1 and A3 on two seeds). Each is read on 600 scenes no model trained
on (2,380 rows), with the point-track test's own analysis; a readout is
fitted at each of the pairs 1, 2, 4, 6 frames apart, so a run has four
values of each number, given in that order. Intervals are over scenes.
Reports: `report.json` of each run (laptop, not in the repository).

**Starts (displacement codes made with labels).** Token per frame, seed
0: share 0.97, 0.94, 1.03, 1.29, sensitivity 0.93, 0.93, 0.87, 0.75;
seed 1: 0.96, 0.94, 1.01, 1.23 and 0.94, 0.94, 0.90, 0.79. Tokens of
two frames, seed 0: 0.99, 0.98, 0.98, 1.21 and 0.96, 0.97, 0.93, 0.83.
All three meet their line (share 0.8 to 1.3, sensitivity 0.5 or more).

**Arms on a token per frame, after 2,500 updates.**

| Arm | Share | Sensitivity | Clock share | Direction error, degrees |
|---|---|---|---|---|
| A1, seed 0 | 0.03, 0.03, 0.05, 0.11 | 0.82, 0.81, 0.74, 0.58 | 0.65, 0.80, 0.80, 0.77 | 20, 22, 36, 50 |
| A1, seed 1 | 0.11, 0.09, 0.09, 0.13 | 0.86, 0.85, 0.80, 0.65 | 0.58, 0.72, 0.70, 0.63 | 16, 18, 32, 46 |
| A2, no clock | 1.02, 0.91, 0.90, 1.01 | 0.47, 0.52, 0.47, 0.28 | – | 28, 28, 39, 53 |
| A3, no prediction term, seed 0 | not readable | 0.00 at all four | – | 94 at all four |
| A3, seed 1 | not readable | 0.00 at all four | – | 95 at all four |
| A4, no rate term | 0.29, 0.43, 0.62, 0.74 | 0.74, 0.76, 0.72, 0.51 | 0.63, 0.44, 0.23, 0.35 | 24, 25, 39, 51 |
| A5, baseline | 0.83, 0.87, 0.78, 0.70 | 0.68, 0.75, 0.70, 0.52 | – | 28, 23, 36, 48 |
| A6, targets detached | 0.05, −0.13, −0.17, −0.10 | 0.68, 0.64, 0.52, 0.35 | 0.62, 1.01, 1.20, 1.31 | 60, 66, 75, 90 |
| A7, regulariser on frame means only | not readable | 0.00, 0.00, 0.07, 0.08 | – | 93 at all four |
| `A1r`, A1 from random weights | not readable | 0.00 at all four | – | 94 at all four |
| `A5r`, A5 from random weights | not readable | 0.03, 0.08, 0.19, 0.18 | – | 87, 87, 90, 91 |

Every interval of A1's shares is within 0.02 of its value, of its clock
shares within 0.05. A5's share at the pair of 6: 0.695 [0.64, 0.76].

| Arm | Object against ground, AUC | Spread inside a frame over spread overall | Directions used |
|---|---|---|---|
| start, seed 0 | 0.813 | 0.49 | 6.9 |
| A1, seeds 0 and 1 | 0.797, 0.782 | 0.59, 0.59 | 26.1, 25.9 |
| A2, A4, A5, A6 | 0.775, 0.789, 0.778, 0.788 | 0.63, 0.62, 0.61, 0.56 | 25.2, 28.7, 26.7, 31.6 |
| A3, seeds 0 and 1 | 0.711, 0.719 | 0.59, 0.58 | 31.5, 27.0 |
| A7 | 0.742 | 0.13 | 10.5 |

**Arms on tokens of two frames, seed 0.** A1: share 0.27, 0.39, 0.32,
0.33, sensitivity 0.76, 0.80, 0.76, 0.62, clock share 0.51, 0.47, 0.45,
0.47. A5: share 1.02, 0.85, 0.78, 0.90, sensitivity 0.59, 0.71, 0.69,
0.53.

**Against the predictions.**
1. A1, both seeds, share −0.2 to 0.3 at all four: **met** (0.03 to
   0.13). Sensitivity 0.5 or more at all four: **met** (0.58 to 0.86).
   Clock share 0.7 to 1.3 at all four: **missed on both seeds** (0.65
   to 0.80 and 0.58 to 0.72; inside the range at 3 of 4 pairs on seed 0
   and at 1 of 4 on seed 1).
2. A2, share 0.5 or more at all four, or sensitivity under 0.25 at all
   four: **met** by the first (0.90 to 1.02, readable at all four).
3. A3, mean sensitivity under half of A1's, both seeds: **met** (0.00
   against 0.74 and 0.79). The line I was least sure of.
4. A4, mean share at least 0.3 above A1's: **met** (0.52 against 0.06).
5. A5, share 0.7 or more at all four: **missed** (0.695 at the pair of
   6; 0.78 to 0.87 at the other three). Sensitivity 0.5 or more:
   **met** (0.52 to 0.75).
6. A6, mean share within 0.15 of A1's: **met** (−0.09 against 0.06, a
   difference of 0.14). Mean sensitivity within 0.15: **missed** (0.55
   against 0.74).
7. A7, object against ground 0.05 below A1's, or spread inside a frame
   under half of A1's: **met** by both (0.742 against 0.797; 0.13
   against 0.59).
8. `A1r`, sensitivity under 0.25 at all four: **met** (0.00). `A5r`, no
   prediction: it does not reach 0.25 (highest 0.19).
9. Tokens of two frames, "the ranges of A1 and A5": A1 **missed** on
   share (0.27 to 0.39, over 0.3 at three pairs) and on clock share
   (0.45 to 0.51), met on sensitivity; A5 **met** (0.78 to 1.02; 0.53
   to 0.71).

**The rule for the claim.** A1 meets share and sensitivity on both
seeds and misses the clock share, so the sentence is said without its
last clause and the number is given. A5's line is missed as written,
by 0.005 at one pair of four, and the interval there holds the line.
The rule's first sentence asks A5 to meet its line; its second, the one
that applies, names A1 alone. I read it as: the sentence is said, with
A5's reading beside it and the baseline described by its numbers, not
as "a displacement code". This reading was made after the numbers were
seen and is marked as such. **What is said: in a rendered world, on a
small encoder with one token per frame, the three terms turn a
displacement code made with labels into a speed code with no teacher
and no stop-gradient (share 0.03 to 0.13 from 0.94 to 1.29, sensitivity
0.58 to 0.86, two seeds); a false clock moves the readout by 0.58 to
0.80 of what a true one would; the same encoder under prediction
inside the clip with no clock reads 0.70 to 0.87.** Not said: "it is
the clock that does it". A2 shows the clock is needed (without it the
share stays at 0.90 to 1.02); the clock share shows it is not all of
what the readout goes by. A1 does not miss share or sensitivity, so the
design goes on to stage B.

**What the other arms decide (the design file's table).**
- **Term 2 stays (A3).** With terms 1 and 3 only, motion is gone from
  the tokens on both seeds: sensitivity 0.39 to 0.60 and 0.59 to 0.78
  at update 625, 0.00 to 0.02 and 0.18 to 0.33 at 1,250, 0.00 at 2,500;
  direction at chance. Failure F1, as the design has it. Stage D does
  not replace term 2 by LeVJEPA's own loss on this evidence.
- **Term 1 stays (A4), with a limit.** Prediction over seconds alone
  moves the share from 0.94 to 1.29 down to 0.29 to 0.74 and the clock
  share to 0.23 to 0.63: the predictor, not told the gap, pushes part
  of the division into the encoder, and term 1 does the rest. A4's
  share was still falling when the run ended (0.50 to 1.15, 0.47 to
  1.17, 0.30 to 0.83, 0.29 to 0.74 at updates 625 to 2,500), so the
  difference from A1 is shown at 2,500 updates, not at an end state.
- **No stop-gradient (A6).** With the targets detached the share is as
  A1's and the clock share nearer 1 (0.62 to 1.31), but less of the
  motion is read (sensitivity 0.35 to 0.68) and its direction is mostly
  lost (60 to 90 degrees against 20 to 50). The prediction term ends at
  1.19 against 0.34. Gradients through the target matter here, and in
  favour of the design as written.
- **The regulariser inside a frame stays (A7).** On frame means only,
  the tokens of a frame draw together (spread 0.13 against 0.59, 10.5
  directions against 26) and motion is gone with position (sensitivity
  0.08 at most). Failure F3 happens at this size. I predicted the loss
  of position, not the loss of motion.

**What else is found (description, not predicted).**
- **From random weights (F10, now on reported runs).** A1 puts no
  motion in the tokens in 2,500 updates (0.00). The baseline, with no
  rate term, puts in a little (0.03, 0.08, 0.19, 0.18, under the floor
  of 0.25, rising through the run). One run each.
- **With tokens of two frames the same terms go two thirds of the
  way.** Share 0.98 to 1.21 at the start, 0.31 to 0.41 at update 1,250,
  0.25 to 0.44 at 1,875, 0.27 to 0.39 at 2,500: it stopped moving. One
  seed. This is the kind of encoder of stages C and E, not of stage D.
- **The baseline's share falls slowly with no clock.** Lowest of four:
  0.84, 0.86, 0.78, 0.70 at updates 625 to 2,500, with sensitivity
  steady from 625 on (0.52 to 0.77). Not explained; where it would stop
  is not known.
- **Without the clock, the rate term costs sensitivity, not share.**
  A2 against A5: share 0.90 to 1.02 against 0.70 to 0.87, sensitivity
  0.28 to 0.52 against 0.52 to 0.75.
- **A1 was close to still at the end on share and not on the clock.**
  Seed 0, updates 625 to 2,500: share 0.16 to 0.23, 0.02 to 0.12, −0.02
  to 0.06, 0.03 to 0.11; clock share 0.55 to 0.68, 0.65 to 0.79, 0.70
  to 0.84, 0.65 to 0.80. The clock share does not rise after 1,250.
- **Sensitivity is lowest at the pair of 6 in every arm and in the
  starts** (0.58 and 0.65 for A1, 0.75 and 0.79 for the starts), and
  direction error grows with the pair (20 to 50 degrees for A1).

**Limits.** One rendered world of rigid motion, one size of encoder
(width 128, 4 blocks), 2,500 updates, two seeds for A1 and A3 and one
for the rest. The start is made with labels: a stand-in for a released
encoder, not one. The attention preference, the world and the horizon
were set on pilots of A1. Nothing here is about real video, and the
only statements about random weights are those of `A1r` and `A5r`.
The cost I wrote ("about 20 minutes an arm") was for one arm alone;
three together took 58 to 61 minutes each.

### Stage B on the released LeVJEPA, scored 2026-12-18 (commit `25766c2`, server; gate B1 passes, gate B2 does not)

Run once, 11:20 to 15:50 (4.5 hours; B1 ended 14:17), with another
program on the GPU for at least the first part. LeVJEPA ViT-L, 256 px;
RoboTAP at every 12th frame (38,147 moving labels in 265 videos, 55,716
still), DAVIS at every frame (18,189 labels in 30 videos). The later
frame's token is read; replacing the later frame moves the first
frame's tokens by 0.0000 of their size (the encoder is causal, as
read).

**B1, pairs that end at the label: the token of the frame at the
point's own patch.**

| | Fitted at 1 | 2 | 4 | 6 frames |
|---|---|---|---|---|
| RoboTAP alone, sensitivity | 0.48 | 0.59 | 0.75 | 0.83 |
| RoboTAP alone, share | 0.89 [0.86, 0.93] | 0.98 [0.96, 1.02] | 0.89 [0.87, 0.93] | 0.89 [0.86, 0.92] |
| RoboTAP end of a clip, sensitivity | 0.82 | 0.83 | 0.79 | 0.77 |
| RoboTAP end of a clip, share | 0.78 [0.76, 0.80] | 0.92 [0.90, 0.94] | 1.00 [0.98, 1.03] | 1.00 [0.98, 1.03] |
| DAVIS alone, sensitivity | 0.50 | 0.54 | 0.66 | 0.68 |
| DAVIS alone, share | 1.04 [0.95, 1.21] | 1.17 [1.09, 1.33] | 1.13 [1.04, 1.29] | 1.08 [0.96, 1.28] |
| DAVIS end of a clip, sensitivity | 0.69 | 0.71 | 0.67 | 0.60 |
| DAVIS end of a clip, share | 0.79 [0.68, 0.99] | 0.89 [0.80, 1.12] | 0.96 [0.84, 1.30] | 1.00 [0.85, 1.38] |

Three other ways of dealing the videos into folds move the share by
0.01 on RoboTAP and by up to 0.11 on DAVIS. Direction, each pair with
its own readout: 13 to 21 degrees alone on RoboTAP, 25 to 30 on DAVIS.

Moving against still, RoboTAP, readout fitted at 6 frames, shown 1, 2,
4, 6 apart and the last frame twice: answer at moving 3.4, 5.0, 8.5,
11.9 and 4.1 px; at still 3.1, 3.2, 3.4, 3.6 and 4.3 px; separation
0.15, 0.63, 1.31, 1.73 and −0.06 octaves; change of the separation from
6 apart to 1: −1.57 [−1.61, −1.54]; inside the 2,034 points that both
move and rest −1.20 [−1.28, −1.11]; moving ranked above still 0.54 at 1
apart, 0.93 at 6.

**B2, how far a token moves when only the pair changes** (squared
distance between the tokens of one label at two inputs, as a share of
the distance between tokens of different videos; mean over videos).

| Inputs (frames apart; 0 = the anchor frame twice) | LeVJEPA, pairs end at the label: moving | still | moving less still | LeVJEPA, pairs start at the label: moving | still | Meta ViT-B, pairs start at the label: moving | still |
|---|---|---|---|---|---|---|---|
| 0 and 1 | 0.623 | 0.481 | +0.142 | 0.661 | 0.460 | 0.213 | 0.072 |
| 0 and 6 | 0.759 | 0.603 | +0.156 | 0.905 | 0.625 | 0.474 | 0.152 |
| 1 and 2 | 0.110 | 0.115 | −0.006 [−0.013, 0.002] | 0.217 | 0.225 | 0.131 | 0.042 |
| 1 and 4 | 0.248 | 0.256 | −0.008 [−0.018, 0.002] | 0.422 | 0.372 | 0.287 | 0.083 |
| 1 and 6 | 0.320 | 0.338 | −0.018 [−0.031, −0.006] | 0.529 | 0.453 | 0.372 | 0.107 |
| 2 and 4 | 0.136 | 0.164 | −0.028 [−0.034, −0.022] | 0.270 | 0.191 | 0.209 | 0.054 |
| 2 and 6 | 0.213 | 0.249 | −0.036 [−0.045, −0.027] | 0.402 | 0.281 | 0.320 | 0.082 |
| 4 and 6 | 0.086 | 0.109 | −0.023 [−0.028, −0.018] | 0.224 | 0.132 | 0.194 | 0.046 |

**Against the predictions of §11 (2026-12-17, later).**

| | Prediction | Result | |
|---|---|---|---|
| 1 | readable alone on RoboTAP: sensitivity 0.25 or more at 2, 4, 6 and 0.70 or more at 6 | 0.59, 0.75, 0.83 | met |
| 2 | a displacement code alone: share 0.7 to 1.2 at 2, 4, 6 on RoboTAP, 0.7 to 1.4 at all four on DAVIS | 0.89 to 0.98; 1.04 to 1.17 | met |
| 3 | at the end of a clip: share 0.6 to 1.25, both sets | 0.78 to 1.00; 0.79 to 1.00 | met |
| 4 | read no worse at its own patch: 0.68 and 0.77 or more at 4 and 6 | 0.75, 0.83 (pairs starting at the label: 0.73, 0.82) | met |
| 5 | moving against still: separation at 6 apart 1 octave or more; change to 1 apart −0.5 to −1.8; last frame twice under 0.5 | 1.73; −1.57; −0.06 | met |
| 6 | the difference between pairs is about motion: moving less still above 0 for each of the six pairs of real inputs | not above 0 for any of the six; below 0 for four | **failed** |
| 7 | grows with the ratio of the gaps on moving rows | 0.320 > 0.213 > 0.086 and 0.320 > 0.248 > 0.110 | met |
| 8 | the floor is under half: still under half of moving, 2 against 4 frames | 0.164 against 0.136: 1.21 times | **failed** |
| 9 | every part of the encoder is reached: each term's gradient above 0, at most 10 weight tensors reached by no term | second run of the preflight (below): rate 0.049 to 0.072, prediction 0.44, regulariser 0.12 to 0.91; 1 of 293 not reached, the summary token | met |
| 10 | a batch of 16 fits and takes 9.6 s or less an update | 1.54 s, 19.0 GB, GPU shared | met |

**The gates, by the rules written.**
- **B1 passes.** Alone on RoboTAP at 2, 4 and 6 frames the sensitivity
  is 0.59 to 0.83 and the share 0.89 to 0.98 with every interval above
  0.86. Pairs that end at a shared frame are the alignment for stage D,
  and the token term 1 would act on is a displacement code. The
  released LeVJEPA is therefore a displacement code under both
  alignments, alone and at the end of a clip, on both sets.
- **B2 does not pass.** When only the earlier frame changes, the token
  of a point that does not move changes as far as the token of a point
  that does, at every pair of real inputs, and a little farther at four
  of the six. By the rule: the number is given here, and **term 1 is
  looked at again before anything of stage D is trained**; the stage D
  entry of §11 said the same of itself. Nothing of stage D has run.
- **B3:** by the rule (the largest batch that fits and gives 9,000
  updates in a day) the batch is 32, from the second run below: 1.80 s
  an update, 33.8 GB, 4.5 hours. The stage D entry of §11 was written
  on the first run and names 16, `w14`'s; which of the two is used is
  settled when that entry is revised. The regulariser's weight is per
  frame of the batch, so its size doubles with the batch.

**The second run of the preflight** (commit `5d7ebf1`, after stage B
had ended; no program was on the GPU at 15:57, not checked during the
run; `preflight_LeVJEPA-1.5-Large_224px_real_second.json`).

| Batch | Seconds an update | Peak memory | 9,000 updates | Gradient on the encoder: rate, prediction, regulariser |
|---|---|---|---|---|
| 4 | 0.42 | 7.8 GB | 1.0 h | 0.072, 0.441, 0.115 |
| 8 | 0.57 | 11.6 GB | 1.4 h | 0.0494, 0.441, 0.242 |
| 16 | 0.96 | 18.9 GB | 2.4 h | 0.0586, 0.440, 0.464 |
| 24 | 1.38 | 26.3 GB | 3.5 h | 0.0539, 0.441, 0.692 |
| 32 | 1.80 | 33.8 GB | 4.5 h | 0.0508, 0.441, 0.905 |

Terms at every batch: rate 0.006 to 0.010, prediction 0.65. The rate
term's gradient no longer falls with the batch (first run: 0.076,
0.019, 0.0011), so the defect was the 16-bit rounding and the fix
holds. The one weight no term reaches is `model.encoder.cls_token`,
which the patch tokens never see. Times are about 0.6 of the first
run's, which shared the GPU; they do not include decoding video. At
the first update the rate term's gradient on the encoder is about an
eighth of the prediction term's, with a linear map of fresh weights.

**What the failure of 6 and 8 does and does not say.**
- The move of a point is still read from the token by a linear readout
  (separation 1.73 octaves at 6 apart; the answer at still points stays
  at 3.1 to 3.6 px whatever the pair). So what follows the motion of
  the patch is a small part of what changes in the token when the
  earlier frame changes. The larger part is there on still points too.
- It is this model and not the measure: Meta's ViT-B, on the same rows
  with pairs starting at the label, has a floor of about a quarter of
  the moving rows' distance (0.054 against 0.209 at 2 against 4). The
  two readings differ in more than the model (alignment, tokens of two
  frames), so this is a description, not a controlled comparison.
- A frame shown twice is far from every real pair, on still points too
  (0.48 of the distance between videos, 1 frame apart). The earlier
  finding that a repeated frame is not this model's zero is the same
  fact.
- **Not known: what the larger part is.** Two readings fit: something
  every token of a frame shares (how much the scene changed, or what
  the earlier frame held), or something of each patch that is not its
  motion. The run does not tell them apart. Stage A did not meet this
  case: its small encoder attends near its own patch.
- For term 1 this means: at its first update most of its value, on
  every patch, is not the motion the point-track test reads. Whether
  minimising it converts the motion, removes the larger part first, or
  drops what the token holds of the earlier frame (F1) is not answered
  by stage A.

**Limits.** One run. Still points are points at rest in a scene where
other things move. The distance is on the encoder's tokens, not on the
linear map term 1 acts on, and its scale is the distance between videos
at the pair of 6 frames.

### The difference term in the rendered world, scored 2026-12-19 (commit `5d7ebf1`, server; 2 starts and 12 arms, all exited 0)

Run 2026-12-18, 16:20 to 17:48, two at a time on the GPU (11 to 15
minutes a pair of runs). Token per frame, seeds 0 and 1, 2,500 updates.
The numbers are the lowest and highest over the readouts fitted at 1,
2, 4 and 6 frames, as the command's table gives them; the values pair
by pair are in the reports and have not been read.

| Run | Share | Sensitivity | Clock share | Readable at every pair |
|---|---|---|---|---|
| start, seed 0 | 0.94 to 1.29 | 0.75 to 0.93 | – | yes |
| start, seed 1 | 0.94 to 1.23 | 0.80 to 0.95 | – | yes |
| A1 from the start, seed 0 | 0.00 to 0.07 | 0.58 to 0.80 | 0.71 to 0.83 | yes |
| A1 from the start, seed 1 | 0.10 to 0.15 | 0.65 to 0.85 | 0.56 to 0.70 | yes |
| A8 from the start, seed 0 | −0.03 to 0.06 | 0.68 to 0.87 | 0.66 to 0.81 | yes |
| A8 from the start, seed 1 | 0.09 to 0.17 | 0.75 to 0.91 | 0.54 to 0.71 | yes |
| `A1r` (random weights), seed 0 | – | 0.00 | – | no |
| `A1r`, seed 1 | – | 0.00 | – | no |
| `A5r`, seed 0 | – | 0.01 to 0.18 | – | no |
| `A5r`, seed 1 | – | 0.02 to 0.18 | – | no |
| **`A8r`, seed 0** | **−0.13 to 0.06** | **0.40 to 0.68** | 0.55 to 1.88 | **yes** |
| **`A8r`, seed 1** | **−0.14 to −0.03** | **0.39 to 0.67** | 0.71 to 1.65 | **yes** |
| `A9r`, seed 0 | – | 0.00 to 0.06 | – | no |
| `A9r`, seed 1 | – | 0.02 to 0.11 | – | no |

A share is not given where the sensitivity is under 0.25 (it is a
ratio with that below the line).

**Against the predictions of §11 (2026-12-18, later).**

| | Prediction | Result | |
|---|---|---|---|
| 1 | the laptop's result holds on the server: A1 from the start with share under 0.3 and sensitivity 0.5 or more at all four pairs, both seeds; `A1r` not readable | 0.00 to 0.15 and 0.58 to 0.85 (laptop: 0.03 to 0.13 and 0.58 to 0.86); 0.00 | met |
| 2 | the timed form lets motion in: `A8r` readable on both seeds (the least sure, near even odds) | sensitivity 0.39 to 0.68 at every pair, both seeds | **met** |
| 3 | and as a speed code: share −0.2 to 0.5 | −0.14 to 0.06 | **met** |
| 4 | the published form lets more motion in than its baseline, as a displacement code: `A9r` above `A5r` at 6 frames on both seeds and readable on at least one | not readable on either seed; its highest sensitivity at any pair is 0.06 and 0.11, `A5r`'s 0.18 and 0.18 | **failed** |
| 5 | from a displacement code the term does no harm: A8 with share under 0.3 and sensitivity 0.5 or more | −0.03 to 0.17 and 0.68 to 0.91 | met |

**What is said, by the rule written.**
- 2 and 3 hold, and 1 holds: **in the rendered world a timed term on
  the difference of frames removes F10. Motion enters from random
  weights, as a speed code, with no teacher and no label, on both
  seeds.** By the same rule a difference arm is added to stage D, with
  its own predictions first.
- 4 failed on sensitivity: the term in its published form, on our
  baseline, network and weights, did not bring motion in here. By the
  rule nothing is said of the kind of code it would give, and nothing
  of MotionJEPA's own result, which is in another setting.

**Described, not predicted.**
- From random weights the speed code is read less well than from the
  displacement code made with labels (0.39 to 0.68 against 0.58 to
  0.85 for A1), after the same 2,500 updates. Whether it is still
  rising at the end has not been read from the reports.
- The clock share of `A8r` is 0.55 to 1.88: above 1.3 at one pair or
  more on both seeds. A share near 0 with a clock share far from 1 is
  the pattern stage A left unexplained, now on the other side.
- From the start, A8 is read better than A1 on both seeds (0.68 to
  0.91 against 0.58 to 0.85) at the same share. Two seeds; the
  difference between seeds is of the same size.
- A1's clock share on the server: 0.71 to 0.83 on seed 0, inside the
  range stage A missed, and 0.56 to 0.70 on seed 1, outside it.

**What these runs cannot say.**
- **Whether it is the timing of the term or the term.** `A8r` and
  `A9r` differ in two things at once: the form of the difference term
  (over a horizon and told it, against the two frames shown and told
  nothing) and what it is added to (the three terms with a clock,
  against the baseline). The design with the published form of the
  term was not run. Until it is, the sentence is "the timed term added
  to the three terms", not "the timing".
- Why the published form did nothing on the baseline. One reading, not
  tested: its predictor is given both frames' tokens and can work the
  difference out itself, so no single token has to hold the motion.
- Anything about video, or about a network of real size.

**Limits.** One rendered world of rigid motion, one small network, two
seeds, one weight for the term, 2,500 updates. The difference encoder
is a second set of weights that sees pixels; no target comes from a
frozen or averaged copy of anything. The environment the runs used was
not written down: the server has torch 2.14.1 in `modeldeploy` and
2.14.0 in `base`, both with CUDA, and the command was started in one
of them.

### The two other combinations of the difference term, scored 2026-12-19 (commit `969aee4`, server, `modeldeploy`; 4 runs, all exited 0)

From random weights, token per frame, 2,500 updates, about 15 minutes a
pair of runs. Sensitivity of the readout fitted at 1, 2, 4, 6 frames:

| Run | 1 | 2 | 4 | 6 | Readable |
|---|---|---|---|---|---|
| `A10r` (the design, the term as published), seed 0 | 0.00 | 0.01 | 0.01 | 0.02 | no |
| `A10r`, seed 1 | 0.00 | 0.00 | 0.00 | 0.00 | no |
| `A11r` (the baseline, the term over its own horizon), seed 0 | 0.00 | 0.00 | 0.03 | 0.02 | no |
| `A11r`, seed 1 | 0.01 | 0.01 | 0.03 | 0.02 | no |

Shares are not given: every sensitivity is under 0.25.

**Against the predictions of §11 (2026-12-19).**

| | Prediction | Result | |
|---|---|---|---|
| 1 | the published form does not let motion in on the design either: `A10r` not readable on either seed | sensitivity 0.02 at most | met |
| 2 | the term over the later frame lets motion in on the baseline too: `A11r` readable on both seeds | sensitivity 0.03 at most | **failed** |
| 3 | and there it is a displacement code | not readable, so not scored | – |

**The square, from random weights** (sensitivity, lowest to highest
over the four pairs and both seeds; `A8r` and `A9r` from the entry
before):

| | The term over the later frame, from the moment's tokens | The term over the two frames shown, from both frames' tokens | No difference term |
|---|---|---|---|
| The design | **0.39 to 0.68, a speed code** (`A8r`) | 0.00 to 0.02 (`A10r`) | 0.00 (`A1r`) |
| The baseline | 0.00 to 0.03 (`A11r`) | 0.00 to 0.11 (`A9r`) | 0.01 to 0.18 (`A5r`) |

**What is said, by the rule written.**
- 2 failed: the term over the later frame needs the design around it.
  By the rule that is said with no reason given. Which of the three
  things the design has and the baseline has not (the clock, the rate
  term, a horizon in seconds) it needs is not known.
- 1 held: on the design, the form of the term decides. `A8r` and
  `A10r` have the same three terms, clock and settings and differ only
  in the difference term: over a horizon from one moment's tokens, a
  speed code on both seeds; over the two frames shown from both
  frames' tokens, no motion.
- Together: **in this world motion enters from random weights in one
  cell of six, the design with the difference of a later frame
  predicted from one moment's tokens. Neither the design without it,
  nor that term on the baseline, nor the published form on either
  does it.** The sentence of the entry before stands and is made
  sharper: it is the timed term on the timed design, and neither
  half alone.
- The sentence that was hoped for under prediction 3 ("the term
  brings motion in and the clock decides which code") is **not**
  made: the term did not bring motion in without the design.

**Described, not predicted.** On the baseline the difference term in
either form leaves less motion than the baseline alone (0.03 and 0.11
at most against 0.18). Two seeds; not explained.

**Limits.** As before: one world, one small network, two seeds, 2,500
updates, one weight for the term. The form "as published" is its
form with our network and weights, on a token per patch.

### What gate B2's floor is made of, scored 2026-12-19 (commit `5a7c76d`, server; LeVJEPA ViT-L, RoboTAP, no training)

38,147 moving rows in 265 videos, pairs that end at the label, 256 px.
**The whole table came out as in the stage B entry** (2 against 4
frames: moving 0.136, still 0.164; all ten rows equal), so the run is
the same and is read. Squared distance between the tokens of one label
at two inputs, as a share of the distance between tokens of different
videos; the two parts are on the scale of the whole.

| Inputs (frames apart) | Whole: moving | Whole: still | Frame's mean: moving | Frame's mean: still | Rest: moving | Rest: still | Rest: moving less still | Share of the still distance in the frame's mean |
|---|---|---|---|---|---|---|---|---|
| 1 and 2 | 0.110 | 0.115 | 0.013 | 0.012 | 0.104 | 0.108 | −0.004 [−0.011, 0.002] | 0.11 |
| 1 and 4 | 0.248 | 0.256 | 0.061 | 0.057 | 0.233 | 0.222 | 0.011 [0.002, 0.020] | 0.22 |
| 1 and 6 | 0.320 | 0.338 | 0.095 | 0.090 | 0.299 | 0.285 | 0.015 [0.004, 0.025] | 0.27 |
| 2 and 4 | 0.136 | 0.164 | 0.030 | 0.029 | 0.134 | 0.146 | −0.012 [−0.018, −0.007] | 0.18 |
| 2 and 6 | 0.213 | 0.249 | 0.057 | 0.055 | 0.207 | 0.216 | −0.009 [−0.017, −0.002] | 0.22 |
| 4 and 6 | 0.086 | 0.109 | 0.016 | 0.016 | 0.085 | 0.100 | −0.014 [−0.019, −0.010] | 0.14 |

Against the last frame shown twice the frame's mean holds more: 0.42,
0.46, 0.53, 0.56 of the still rows' distance at 1, 2, 4, 6.

**Against the predictions of §11 (2026-12-19, later).**

| | Prediction | Result | |
|---|---|---|---|
| 1 | most of the floor is shared by the frame: half or more at 2 against 4, 0.4 or more at each of the six pairs | 0.18 at 2 against 4; 0.11 to 0.27 over the six | **failed** |
| 2 | with the frame's mean taken off, moving less still is above 0 at each of the six pairs | above 0 at two (1 and 4, 1 and 6); not apart from 0 at one; **below 0 at three** | **failed** |
| 3 | with the frame's mean taken off, the gate's line is still not met: still at half or more of moving, 2 against 4 | 0.146 against 0.134 | met |

**What is said, by the rule written.**
- 1 failed with the frame's mean under a quarter at 2 against 4 (and
  0.27 at most over the six pairs): **the floor is of each patch, and
  it is not explained.** When only the earlier frame changes, about
  four fifths of how far a still point's token moves belongs to that
  patch and is not shared by the frame. Arm D8 is not "the arm aimed
  at that part"; it stays what it was, the test of failure F8.
- 3 held and 2 failed: setting the shared part aside does not bring
  the gate's line back. Prediction 6 of stage B and gate B2 stay
  failed, in the whole and in what is left.
- For stage D, as decided before the run: term 1 stays on every patch
  token, unsplit, and every run reports it in the two parts.

**Described, not predicted.** (a) The frame's mean moves the same on
moving and on still rows (they are of the same frames), so all of the
difference between the two is in the rest. (b) The share in the
frame's mean grows with how far apart the two inputs are (0.11 at 1
against 2, 0.27 at 1 against 6) and is largest against a frame shown
twice. (c) The two parts add up to a little more than the whole on
still rows (0.029 + 0.146 against 0.164 at 2 against 4): the labelled
rows are not every patch, as the entry said.

**Limits.** As written: one model, one set, one run; what the
per-patch change of a still point encodes is not known (the frame
before it, seen through attention to other patches, is one reading;
it was not tested).

### The interval told to the readout, the half that needs no encoder, scored 2026-12-21 (commit `6d44c1e`, server; saved rows, no GPU)

`run pointtrack-told` on the saved rows under `pointtrack`,
`pointtrack_robotap` and `pointtrack_levjepa`; design, predictions 17
to 24 and the rule are in §11 and were pushed before the command was
given. Lone token, readout fitted at 6 frames. Two outputs pasted:
the first run left out `pointtrack_still`, a folder it was not
pointed at, where the still files of Meta's ViT-B, the controls and
`w14` are; a second run of the same command read them. Not read: the
joint readouts, which need an encoder pass. How long either took was
not pasted.

**The right files were read.** "As scored" gives back the record on
every file: on RoboTAP sensitivity and share 0.79, 0.81 for Meta;
0.79, 0.74 for `w12`; 0.80, 0.67 for `w9`; 0.80, +0.10 for `w14` at
epoch 90; −0.01, −0.02, −0.09 for epoch 30 and the two seeds; +0.08
for `w16`; on DAVIS Meta's error at 1 frame 1.41 and 0.84 with its
own readout, `w14`'s 0.76 and 0.73. The two lines of arithmetic: the
offset puts Meta at −0.47 (−0.46 written) and `w14` at −1.14 (−1.15).

**RoboTAP, 39,903 rows in 265 videos: error in octaves at 1, 2, 4, 6
frames.**

| Model | As scored | Offset | Fitted offset | Own readout per pair | Coefficient; left in a fold |
|---|---|---|---|---|---|
| Meta ViT-B | 1.64, 1.21, 0.66, 0.43 | 1.16, 0.79, 0.53, 0.43 | 0.82, 0.71, 0.53, 0.43 | 0.74, 0.67, 0.53, 0.43 | 0.63 to 0.64; ±0.01 |
| `w12` | 1.53, 1.16, 0.65, 0.42 | 1.25, 0.81, 0.53, 0.42 | 0.80, 0.70, 0.53, 0.42 | 0.74, 0.67, 0.52, 0.42 | 0.58 to 0.59; ±0.01 |
| `w9` | 1.43, 0.99, 0.54, 0.42 | 1.36, 0.96, 0.59, 0.42 | 0.79, 0.68, 0.51, 0.42 | 0.74, 0.66, 0.51, 0.42 | 0.54; ±0.01 |
| Meta ViT-L | 1.74, 1.26, 0.65, 0.39 | 1.09, 0.75, 0.50, 0.39 | 0.80, 0.70, 0.50, 0.39 | 0.73, 0.66, 0.49, 0.39 | 0.67; −0.01 to +0.02 |
| LeVJEPA ViT-L | 1.88, 1.34, 0.65, 0.39 | 0.97, 0.70, 0.49, 0.39 | 0.81, 0.68, 0.49, 0.39 | 0.70, 0.63, 0.48, 0.39 | 0.75 to 0.76; −0.02 to +0.01 |
| `w14`, epoch 90 | 0.82, 0.71, 0.56, 0.41 | 2.52, 1.79, 0.94, 0.41 | 0.83, 0.74, 0.58, 0.41 | 0.72, 0.64, 0.49, 0.41 | 0.08; ±0.01 |
| `w14`, epoch 30 | 0.85, 0.82, 0.66, 0.40 | 2.74, 2.05, 1.11, 0.40 | 0.84, 0.81, 0.66, 0.40 | 0.71, 0.64, 0.49, 0.40 | −0.01 to 0.00; ±0.02 |
| seed 1239 | 0.86, 0.82, 0.67, 0.40 | 2.78, 2.06, 1.12, 0.40 | 0.85, 0.81, 0.66, 0.40 | 0.71, 0.64, 0.49, 0.40 | −0.02; ±0.02 |
| seed 2239 | 0.91, 0.87, 0.69, 0.41 | 2.92, 2.14, 1.15, 0.41 | 0.86, 0.82, 0.67, 0.41 | 0.71, 0.64, 0.49, 0.41 | −0.08 to −0.07; ±0.02 |
| `w16`, epoch 90 | 0.83, 0.79, 0.68, 0.40 | 2.58, 1.95, 1.12, 0.40 | 0.85, 0.83, 0.71, 0.40 | 0.71, 0.64, 0.49, 0.40 | 0.06 to 0.07; ±0.02 |

**DAVIS, 18,184 rows in 30 videos.**

| Model | As scored | Offset | Fitted offset | Own readout per pair | Coefficient; left in a fold |
|---|---|---|---|---|---|
| Meta ViT-B | 1.41, 1.07, 0.72, 0.63 | 1.40, 0.95, 0.70, 0.63 | 0.86, 0.77, 0.67, 0.63 | 0.84, 0.75, 0.66, 0.63 | 0.50 to 0.53; ±0.08 |
| `w12` | 1.31, 1.04, 0.72, 0.62 | 1.53, 0.99, 0.70, 0.62 | 0.86, 0.78, 0.67, 0.62 | 0.85, 0.75, 0.66, 0.62 | 0.45 to 0.48; −0.09 to +0.10 |
| `w9` | 1.27, 0.93, 0.67, 0.62 | 1.54, 1.07, 0.73, 0.62 | 0.83, 0.74, 0.66, 0.62 | 0.81, 0.73, 0.66, 0.62 | 0.44 to 0.47; ±0.07 |
| Meta ViT-L | 1.49, 1.08, 0.69, 0.60 | 1.30, 0.89, 0.64, 0.60 | 0.82, 0.72, 0.62, 0.60 | 0.78, 0.72, 0.61, 0.60 | 0.53 to 0.57; −0.08 to +0.09 |
| LeVJEPA ViT-L | 1.89, 1.32, 0.74, 0.59 | 0.97, 0.75, 0.62, 0.59 | 0.81, 0.72, 0.61, 0.59 | 0.68, 0.65, 0.59, 0.59 | 0.73 to 0.76; −0.09 to +0.05 |
| `w14`, epoch 90 | 0.76, 0.78, 0.73, 0.60 | 3.02, 2.14, 1.17, 0.60 | 0.69, 0.71, 0.70, 0.60 | 0.73, 0.69, 0.61, 0.60 | −0.11 to −0.10; ±0.03 |
| `w14`, epoch 60 | 0.75, 0.76, 0.71, 0.60 | 2.98, 2.11, 1.14, 0.60 | 0.69, 0.70, 0.69, 0.60 | 0.74, 0.69, 0.61, 0.60 | −0.10 to −0.09; −0.02 to +0.03 |
| `w14`, epoch 30 | 0.74, 0.77, 0.71, 0.60 | 2.95, 2.11, 1.13, 0.60 | 0.70, 0.71, 0.68, 0.60 | 0.75, 0.69, 0.63, 0.60 | −0.09 to −0.08; −0.02 to +0.01 |
| seed 1239 | 0.76, 0.78, 0.73, 0.61 | 3.00, 2.13, 1.16, 0.61 | 0.70, 0.71, 0.70, 0.61 | 0.74, 0.69, 0.63, 0.61 | −0.11 to −0.10; ±0.02 |
| seed 2239 | 0.81, 0.81, 0.74, 0.61 | 3.11, 2.20, 1.17, 0.61 | 0.70, 0.71, 0.69, 0.61 | 0.74, 0.69, 0.63, 0.61 | −0.15 to −0.14; ±0.02 |
| `w16`, epoch 90 | 0.80, 0.86, 0.81, 0.61 | 3.03, 2.21, 1.25, 0.61 | 0.72, 0.77, 0.77, 0.61 | 0.74, 0.69, 0.62, 0.61 | −0.13 to −0.11; −0.06 to +0.05 |

**Moving against still by the readout, RoboTAP, shown 1, 2, 4, 6
apart** (56,705 still rows in 265 videos). The lines for the readout
fitted at 6 frames are check 4's and give its numbers back (Meta 0.56
and 1.80, `w14` 1.60 and 1.86, ranked above 0.75 and 0.88 shown 1
apart).

| Model | Separation, readout fitted at 6 frames | Separation, readout fitted at the pair shown | Ranked above, fitted at 6 frames | Ranked above, fitted at the pair shown |
|---|---|---|---|---|
| Meta ViT-B | 0.56, 0.94, 1.46, 1.80 | 0.60, 0.81, 1.43, 1.80 | 0.75, 0.84, 0.91, 0.94 | 0.75, 0.80, 0.92, 0.94 |
| `w12` | 0.57, 0.93, 1.42, 1.75 | 0.62, 0.77, 1.38, 1.75 | 0.77, 0.84, 0.90, 0.94 | 0.74, 0.78, 0.91, 0.94 |
| `w9` | 0.68, 1.11, 1.61, 1.86 | 0.64, 0.83, 1.48, 1.86 | 0.79, 0.87, 0.92, 0.94 | 0.75, 0.80, 0.92, 0.94 |
| Meta ViT-L | 0.57, 0.97, 1.51, 1.86 | 0.53, 0.68, 1.45, 1.86 | 0.74, 0.83, 0.91, 0.94 | 0.72, 0.76, 0.90, 0.94 |
| LeVJEPA ViT-L | 0.05, 0.61, 1.29, 1.69 | 0.40, 0.50, 1.36, 1.69 | 0.47, 0.72, 0.87, 0.93 | 0.66, 0.70, 0.90, 0.93 |
| `w14`, epoch 90 | 1.60, 1.83, 1.96, 1.86 | 0.46, 0.67, 1.33, 1.86 | 0.88, 0.91, 0.93, 0.94 | 0.70, 0.75, 0.90, 0.94 |
| `w14`, seed 1239 | 1.78, 2.04, 2.12, 1.83 | 0.46, 0.67, 1.32, 1.83 | 0.89, 0.92, 0.94, 0.94 | 0.69, 0.75, 0.90, 0.94 |

Intervals over videos are within 0.08 of every separation and 0.03
of every share ranked. Inside the points that both move and rest,
shown 1 apart: Meta 0.52 with the 6-frame readout and 0.53 with the
readout fitted at 1 frame; `w14` 1.23 and 0.52.

DAVIS has still rows in 7 videos, under the 10 asked: given by the
command, not read (shown 1 apart, 6-frame readout: Meta 0.31, `w14`
0.85).

**Against the predictions (RoboTAP, Meta's ViT-B against `w14` at
epoch 90).**
17. What one coefficient leaves in a fold, within ±0.08: **met**
   (±0.01; on DAVIS ±0.08, at the bound).
18. The offset at least 0.10 worse than the fitted offset at 1 frame:
   **met** (1.16 against 0.82).
19. The fitted offset within 0.15 of the readout fitted at 1 frame:
   **met** (0.82 against 0.74).
20. Meta after the fitted offset at least 0.05 worse than `w14` as
   scored at 1 frame: **failed.** 0.82 against 0.82. At 1, 2, 4, 6
   frames Meta after the fitted offset is at 0.82, 0.71, 0.53, 0.43
   and `w14` at epoch 90 as scored at 0.82, 0.71, 0.56, 0.41: within
   0.03 at every pair.
21. Meta, shown 1 apart, the readout fitted at 1 frame: separation
   0.7 to 1.4, at least 0.2 under `w14`'s, ranked above at least
   0.03 under `w14`'s: **failed on the range, on the side against the
   baseline.** The separation is 0.60 [0.54, 0.66], under the 0.7 I
   set as its floor and 1.00 under `w14`'s 1.60; ranked above 0.75
   against 0.88. Labels at the pair shown buy the released encoder
   0.04 octaves there (0.56 to 0.60) and nothing in the ranking.
22 to 24. Not run: they need the encoder.

**What this says, by the rule, so far.** The first half of the tie
is met on RoboTAP: with one coefficient, measured on other videos
with no labels, the released encoder is read at every interval as
well as `w14` at epoch 90 is with nothing told, and better than the
three other runs of `w14` at 2 and 4 frames (0.71 and 0.53 against
0.82 to 0.87 and 0.66 to 0.69). The second half is not: the best of
the released encoder's readouts scored here separates moving from
still by 0.60 octaves shown 1 apart, 1.00 under `w14`. So unless the
joint readout told the pair brings Meta within 0.2 of `w14` there
(predictions 23 and 24, not run), the rule's second line applies:
"told the interval, a readout on the released encoder matches `w14`
on points that move; it does not tell moving from still at a short
interval as `w14` does." The paper is changed when 23 and 24 are
read.

**Not predicted, and to go in the paper with the rest.**
- For `w14` the readout fitted at the pair shown is the worse one on
  still points: shown 1 apart it separates by 0.46 and ranks 0.70,
  where its 6-frame readout separates by 1.60 and ranks 0.88 (seed
  1239: 0.46 and 0.69 against 1.78 and 0.89), and it is under the
  released encoder's own (0.60, 0.75). So what `w14` adds on still
  points is not in the tokens of a short interval for any readout to
  find from labels there; it is that a readout fitted where motion is
  large carries over to where it is small. A readout fitted at 1 frame
  follows the label by 0.38 to 0.43 for Meta's ViT-B, the controls and
  `w14`, and one that follows it that little puts every point near
  the mean; whether that is the whole of it was not tested.
- `w14`'s one readout is worse than a readout per pair at every pair
  but its own: by 0.10, 0.07, 0.07 octaves at 1, 2, 4 frames at epoch
  90 on RoboTAP and by 0.14 to 0.23 for the other three runs; by
  0.03, 0.09, 0.12 on DAVIS. Its share is near 0 because the mean
  error does not move with the pair; row by row the answers still
  scatter more away from the pair fitted at. The share does not show
  this and the error does.
- On DAVIS `w14` is ahead where RoboTAP shows a tie: as scored it is
  0.10 better than Meta after the fitted offset at 1 frame (0.76
  against 0.86), level at 2 and 0.06 worse at 4; and with its own
  fitted offset (a coefficient of −0.10, the overshoot below 0 taken
  back) it is at 0.69, 0.71, 0.70, under Meta's 0.86, 0.77 at 1 and 2
  frames and under its own readouts at 1 frame. 30 videos; what is
  left in a fold is up to 0.08 for Meta there.
- With labels at every pair the encoders are within 0.05 of each
  other at every pair on RoboTAP (0.70 to 0.74 at 1 frame), `w14`
  and LeVJEPA lowest.

### Stage D: the tokens read through the map, and the first three scoring steps, scored 2026-12-21 (server; map readings at commit `400b8b0`, scoring at `2e9b63e`)

Lone token, pairs that end at the label, RoboTAP at every 12th frame,
all 265 videos (38,147 labels), one seed. The map readings are the
entry of 2026-12-21 in §11; the tokens' own numbers are the first
three steps of the scoring chain (D9, D5, D1 on RoboTAP), the same
command without the option. One output pasted. The chain is still
running: D8 on RoboTAP and 19 steps after it (tracking, the false
clock, still points, DAVIS) are not read here. Measured: an
all-video map reading took 37 to 42 minutes with the GPU shared; a
RoboTAP scoring step 95 and 99 minutes alone and 141 shared.

**Sensitivity and share at 2, 4, 6 frames.**

| Read | Sensitivity | Share |
|---|---|---|
| Released model (gate B1) | 0.59, 0.75, 0.83 | 0.78 to 1.17 |
| D5 at 9,000, tokens | 0.60, 0.74, 0.82 | 1.00, 0.90, 0.89 |
| D5, through its map | 0.58, 0.72, 0.78 | 1.04, 0.92, 0.90 |
| D9 at 9,000, tokens | 0.56, 0.70, 0.79 | 0.38, 0.31, 0.28 |
| D9, through its map | 0.52, 0.65, 0.71 | 0.18, 0.19, 0.21 |
| D9, through the random map | 0.50, 0.65, 0.71 | 0.38, 0.34, 0.32 |
| D1 at 2,000 (stopped), tokens | 0.44, 0.58, 0.65 | 0.49, 0.39, 0.32 |
| D1, through its map | 0.33, 0.43, 0.49 | 0.35, 0.30, 0.26 |

Intervals over videos are within 0.03 of every sensitivity and 0.05
of every share. At 1 frame (given, not counted): D9 0.45 and 0.40,
through its map 0.41 and 0.17; D5 0.48 and 0.98; D1 0.34 and 0.46.
The maps' singular values are those of the 40-video reading (the map
is the same file).

**The token last in a clip at an even rate (`past`), 31,218 labels
in 264 videos, share at 2, 4, 6:** D5 0.96, 1.05, 1.03; D1 0.82,
0.89, 0.87; D9 0.68, 0.80, 0.80 (sensitivity 0.77, 0.71, 0.68). No
prediction was written for this layout.

**Against the predictions of the map reading.**
13. After its map D9 is a speed code (sensitivity 0.25 or more, share
   −0.2 to 0.2 at each pair): **failed by the letter, at one pair.**
   Sensitivity 0.52 to 0.71; share 0.18, 0.19 and, at 6 frames, 0.21
   [0.19, 0.22].
14. The random map leaves D9's share within 0.15 of the tokens' own:
   **met** (0.00, 0.03, 0.04 away).
15. D5 through its map keeps a share of 0.5 or more: **met** (0.90 to
   1.04).
16. D1's map holds less motion than D9's by 0.10 (mean sensitivity):
   **met** (0.42 against 0.63).

**By the rule for the map reading.** 13 fails on the share, so the
map is not where the change stopped, the arm with the terms on the
tokens themselves is not built on this evidence, and the false-clock
scores are read before anything is changed. What the numbers do
show, and no more: the map the loss trained takes D9's share down by
0.07 to 0.20 (to about half at 2 frames) where a map no loss trained
takes off nothing and a map trained without the rate term takes off
nothing from D5; most of the change from the released model (0.8 to
1.0 down to 0.28 to 0.38) is in the tokens themselves; neither the
tokens nor the map reach 0 though the rate term at the map ended at
0.0085.

**Against the predictions of stage D that these steps score.**
1. D1 keeps the motion: **failed** (stopped by the rule at update
   2,000; at its last weights 0.65 at 6 frames, 0.18 under the
   released model's). For D9 the same line **holds**: not stopped,
   0.56 to 0.79, and 0.04 under the released model's at 6 frames.
2. No longer a displacement code (share −0.3 to 0.5, upper ends under
   0.7): on RoboTAP **met** for D1's stopped weights (0.32 to 0.49,
   upper ends to 0.52) and for D9 (prediction 10). The DAVIS half is
   not run yet.
5. The baseline stays a displacement code, 0.6 or more and 0.3 above
   D1: **met** (0.89 to 1.00; 0.51 to 0.57 above).
9. D9 keeps the motion at least as well as D1: **met** (0.12 to 0.14
   above D1 at each pair).
10. D9's share −0.3 to 0.5, upper ends under 0.7: **met** (0.28 to
   0.38, upper ends to 0.40).
3, 4, 6, 7 and the DAVIS half of 2: steps not run yet. 11 and 12 are
read from the training logs and have not been.

**By the rule of 2026-12-19, so far.** 1 fails for D1; 1 holds for
D9, 5 holds, and 2 holds for D9 on RoboTAP with its DAVIS half
outstanding. If that half holds, the claim is the one written for
four terms, with D1's loss of motion beside it. Said with it,
whatever the DAVIS half shows: the share stops at 0.28 to 0.38, not
near 0, and did not move in the last 8,000 updates; at the end of a
clip the same weights are at 0.68 to 0.80, nearer the baseline than
the lone token is; "by its clock" is not said until the false clock
is read.

### The interval told to the readout, the joint readouts, scored 2026-12-22 (commit `6d44c1e`, server; one encoder pass each)

`run pointtrack-still --joint` on RoboTAP at every 12th frame: Meta's
ViT-B and `w14` at epoch 90, 39,903 moving rows in 265 videos and the
56,705 still rows. One readout is fitted on the moving rows of the
other folds with the four pairs together, once not told the pair and
once told it. One output pasted; the run printed `=== JOINT DONE`.
Measured: Meta's pass 26.6 minutes and `w14`'s 33.3, the GPU shared
with the stage D scoring chain throughout.

| | Meta, not told | Meta, told | `w14`, not told | `w14`, told |
|---|---|---|---|---|
| Share | 0.56 [0.54, 0.58] | 0.00 (arithmetic) | 0.07 [0.06, 0.09] | 0.00 (arithmetic) |
| Sensitivity at the 6-frame pair | 0.52 | 0.70 | 0.65 | 0.70 |
| Error at 1, 2, 4, 6 frames, octaves | 0.86, 0.73, 0.62, 0.64 | 0.76, 0.67, 0.53, 0.48 | 0.73, 0.64, 0.52, 0.50 | 0.72, 0.64, 0.52, 0.49 |
| Coefficient of log2 of the pair, over folds | | −0.55 to −0.49 | | −0.16 to −0.09 |
| Moving less still, shown 1, 2, 4, 6 apart, octaves | 0.38, 0.62, 0.91, 1.09 | 0.55, 0.92, 1.37, 1.66 | 0.69, 0.80, 0.86, 0.76 | 0.67, 0.80, 0.91, 0.90 |
| Moving ranked above still | 0.69, 0.78, 0.86, 0.90 | 0.73, 0.84, 0.91, 0.95 | 0.76, 0.79, 0.81, 0.77 | 0.75, 0.79, 0.81, 0.80 |

Intervals over videos are within 0.02 of each share and sensitivity
and within 0.07 of each separation.

**Against the predictions.**
22. Not told, the tokens decide: **failed in one part of four.** Share
   0.56 for Meta (0.5 or more: met) and 0.07 for `w14` (within ±0.3:
   met); `w14`'s error at 1 frame is 0.01 above its told readout's
   (within 0.1: met); Meta's is 0.10 above its told readout's, where
   0.2 or more was written (0.86 against 0.76).
23. Told, the released encoder is read at every pair: **met.** Meta's
   error is 0.02, 0.00, 0.00, 0.05 above the readout fitted at that
   pair (0.74, 0.67, 0.53, 0.43); its coefficient is −0.55 to −0.49
   and `w14`'s −0.16 to −0.09.
24. Told, still not level on still points: the wording did not say
   which of `w14`'s readouts, and the two readings differ. Against
   `w14`'s 6-frame readout (1.60, the number prediction 21 names):
   **met**, Meta's told readout is at 0.55, 1.05 under. Against
   `w14`'s own told readout (0.67 [0.61, 0.73]): **not met**, 0.12
   under where 0.2 was written. Both are given wherever this is
   quoted.

**By the rule, now complete.** On the error at moving points Meta
after the fitted offset is within 0.03 of `w14` as scored at every
pair (0.82, 0.71, 0.53, 0.43 against 0.82, 0.71, 0.56, 0.41). On the
separation shown 1 apart the best of Meta's readouts is the one
fitted at 1 frame, 0.60 (0.56 with the 6-frame readout, 0.55 told,
0.38 not told), against `w14`'s 1.60: not within 0.2. So the third
line of the rule applies and both are given: "Told the interval, a
readout on the released encoder matches `w14` on points that move; it
does not tell moving from still at a short interval as `w14` does."
The rows go into the paper and "the readout baseline was not
compared" leaves the limitations. One departure from the letter of
the rule, said here: the rows are a table of their own beside the
point-track table and not rows of it, because that table's columns
are shares and the baseline's share is 0 by construction.

**Not predicted, and in the paper with the rest.**
- `w14`'s lead on still points belongs to its 6-frame readout. Shown
  1 apart its readouts separate by 1.60 (fitted at 6 frames), 0.69
  and 0.67 (fitted on the four pairs, not told and told) and 0.46
  (fitted at 1 frame); Meta's by 0.56, 0.38, 0.55 and 0.60. Readout
  for readout `w14` is ahead by 1.04 with the 6-frame readout, by
  0.31 and 0.12 with the joint ones, and behind by 0.14 with the
  1-frame one. Shown 6 apart `w14`'s joint readouts separate by 0.76
  and 0.90 where its 6-frame readout gives 1.86 and Meta's told
  readout 1.66: a readout made to serve every pair on `w14` gives a
  separation that hardly moves with the pair (0.67 to 0.91) and is
  about half the size. Why is not known and was not tested. The
  paper's sentence on moving against still names the readout.
- What `w14` does that the released encoder does not, on labels at
  every pair with nobody told the interval: one readout has an error
  of 0.73, 0.64, 0.52, 0.50 where Meta's has 0.86, 0.73, 0.62, 0.64,
  better by 0.09 to 0.14 at every pair, and `w14` gains nothing from
  being told (0.01 at every pair) where Meta gains 0.06 to 0.16. Told,
  the two are within 0.04 at every pair.
- Meta's told readout is 0.06, 0.04, 0.03 better than `w14` as
  scored at 1, 2, 4 frames and 0.07 worse at 6: with labels at every
  pair and the interval told, a readout on the released encoder is a
  little ahead of `w14`'s single 6-frame readout away from 6 frames.

**Limits.** One run of `w14` (epoch 90), one seed of the folds,
RoboTAP only; the joint readouts were not run on DAVIS, on the
controls or on the other seeds. Linear readouts. Nothing here is a
task.

### The interval told to the readout: where each readout puts moving and still points, read 2026-12-22 (saved rows of the joint run, no GPU, no prediction)

Asked by an outside review of the joint readouts: does `w14`'s
smaller separation with the readouts fitted on all four pairs come
from still points put higher or from moving points put lower? Read
from the rows the joint run saved (RoboTAP, 265 videos with rows of
both kinds); mean over videos of the mean answer, log2 px in 0.25 s,
shown 1, 2, 4, 6 apart. The label at moving rows is 3.53. One output
pasted. No prediction was written; this describes and does not test.

| Readout | Meta, moving | Meta, still | `w14`, moving | `w14`, still |
|---|---|---|---|---|
| Fitted at 6 frames | 1.96, 2.44, 3.10, 3.53 | 1.40, 1.49, 1.63, 1.73 | 3.40, 3.65, 3.79, 3.53 | 1.81, 1.83, 1.82, 1.67 |
| Fitted at the pair shown | 3.55, 3.55, 3.53, 3.53 | 2.95, 2.75, 2.11, 1.73 | 3.55, 3.55, 3.53, 3.53 | 3.09, 2.88, 2.20, 1.67 |
| All pairs, not told | 3.18, 3.40, 3.70, 3.90 | 2.80, 2.78, 2.80, 2.81 | 3.44, 3.57, 3.65, 3.51 | 2.75, 2.77, 2.79, 2.75 |
| All pairs, told | 3.60, 3.50, 3.51, 3.55 | 3.06, 2.58, 2.14, 1.89 | 3.53, 3.56, 3.58, 3.48 | 2.85, 2.76, 2.66, 2.58 |

- `w14`'s readouts fitted on all pairs state the moving points
  rightly (3.44 to 3.65) and put still points at 2.75 to 2.85 at
  every pair, 0.8 to 1.1 octaves above where its 6-frame readout puts
  them (1.67 to 1.83). The smaller separation is still points raised,
  not moving points lowered.
- Shown 1 apart, every readout with rows of 1 frame in its fit puts
  still points high, for both encoders (2.75 to 3.09); the only
  readout that keeps them low there is `w14`'s fitted at 6 frames
  (1.81).
- Meta's 6-frame readout lowers moving points by 1.57 from 6 apart to
  1 and still points by 0.33: the displacement code, on moving
  points.
- Every readout here is fitted on moving rows alone, so where a still
  row lands is outside what the fit asks for. The fair form of the
  question fits on both kinds; that is the classifier of the
  mixed-frame-rate task (§11, 2026-12-22).

### Stage D: the rest of the scoring chain, scored 2026-12-22 (server, commit `2e9b63e`)

The chain printed `=== SCORING DONE` with every one of its 23 steps
at exit 0. Read here: D8 on RoboTAP, DAVIS tracking of the released
model and the four arms, the false clock on RoboTAP and DAVIS (D9,
D1, D8; D5 takes no time), still points on RoboTAP, and the
point-track test on DAVIS. Pairs that end at the label; one seed
each; D1 is its weights at update 2,000 and D8 at 3,000, where the
stop rule ended them, D5 and D9 at 9,000. One output pasted. Measured,
from the chain's own clock: D8 on RoboTAP 177 minutes with the GPU
shared with two other jobs of ours for part of it; then, with nothing
else of ours on the GPU, tracking 6 to 7 minutes a model, a RoboTAP
false clock 82 to 83, a still step 22, a DAVIS step 27 to 28, a DAVIS
false clock 29 to 30.

**Lone token, sensitivity and share.** RoboTAP at 2, 4, 6 frames
(38,147 labels, 265 videos); DAVIS at 1, 2, 4, 6 (18,189 labels, 30
videos; intervals there are up to 0.3 wide).

| | RoboTAP sensitivity | RoboTAP share | DAVIS sensitivity | DAVIS share |
|---|---|---|---|---|
| Released model (gate B1) | 0.59, 0.75, 0.83 | 0.98, 0.89, 0.89 | 0.50, 0.54, 0.66, 0.68 | 1.04, 1.17, 1.13, 1.08 |
| D5, 9,000 | 0.60, 0.74, 0.82 | 1.00, 0.90, 0.89 | 0.42, 0.46, 0.52, 0.54 | 0.91, 1.09, 1.14, 1.14 |
| D1, stopped at 2,000 | 0.44, 0.58, 0.65 | 0.49, 0.39, 0.32 | 0.30, 0.33, 0.41, 0.47 | 0.49, 0.57, 0.61, 0.57 |
| D8, stopped at 3,000 | 0.44, 0.59, 0.66 | 0.68, 0.59, 0.54 | 0.27, 0.34, 0.41, 0.43 | 0.84, 0.94, 0.92, 0.88 |
| D9, 9,000 | 0.56, 0.70, 0.79 | 0.38, 0.31, 0.28 | 0.42, 0.47, 0.56, 0.59 | 0.19, 0.23, 0.23, 0.23 |

Upper ends of the DAVIS share intervals: D1 0.72 to 0.88, D9 0.26 to
0.31. D8 on RoboTAP at 1 frame (not counted): 0.36 and 0.64.

**The token last in a clip (`past`), share.** RoboTAP at 2, 4, 6
(31,218 labels): released 0.92, 1.00, 1.00; D5 0.96, 1.05, 1.03; D1
0.82, 0.89, 0.87; D8 0.91, 0.99, 0.99; D9 0.68, 0.80, 0.80. DAVIS at
1, 2, 4, 6 (6,523 labels, 24 videos): released 0.79, 0.89, 0.96,
1.00; D5 0.80, 1.01, 1.22, 1.38; D1 0.72, 0.82, 0.97, 0.86; D8 0.85,
0.99, 1.01, 1.00; D9 0.45, 0.60, 0.71, 0.64. No prediction was
written for this layout.

**False clock, lone token, clock share over all times told (1 follows
the clock, 0 ignores it), readouts fitted at 1, 2, 4, 6 frames.**

| | RoboTAP | DAVIS |
|---|---|---|
| D1 | 0.34, 0.42, 0.47, 0.45 | 0.42, 0.43, 0.41, 0.35 |
| D8 | 0.26, 0.25, 0.23, 0.22 | 0.17, 0.17, 0.15, 0.13 |
| D9 | 0.56, 0.58, 0.58, 0.60 | 0.85, 0.83, 0.75, 0.72 |

Intervals on RoboTAP are within 0.04; on DAVIS up to +0.2 above. With
the feature of the first frame shown twice taken off: D1 0.12, 0.31,
0.47, 0.38 and 0.51, 0.55, 0.50, 0.43; D8 0.02, 0.24, 0.25, 0.23 and
0.22, 0.20, 0.16, 0.14; D9 0.48, 0.57, 0.61, 0.63 and 0.80, 0.82,
0.75, 0.71. For scale, from the record: `w14` 0.99 to 1.31 on DAVIS,
the timed control `w12` 0.16 to 0.22, with pairs that start at the
label.

**Moving against still, RoboTAP, readout fitted at 6 frames** (38,147
moving rows, 55,716 still rows, 2,034 points with rows of both kinds).

| | Separation shown 1, 2, 4, 6 apart, octaves | Last frame twice | Change 6 to 1 | The same inside one point | Ranked above at 1, 6 |
|---|---|---|---|---|---|
| Released model (gate B1) | 0.15, 0.63, 1.31, 1.73 | −0.06 | −1.57 | −1.20 | 0.54, 0.93 |
| D5 | 0.05, 0.54, 1.22, 1.62 | −0.03 | −1.57 | −1.22 | 0.47, 0.92 |
| D1 | 0.40, 0.65, 1.00, 1.29 | +0.01 | −0.89 | −0.74 | 0.68, 0.89 |
| D8 | 0.45, 0.75, 1.20, 1.43 | +0.29 | −0.98 | −0.84 | 0.69, 0.89 |
| D9 | 0.77, 1.12, 1.46, 1.66 | +0.08 | −0.88 | −0.75 | 0.80, 0.92 |

**DAVIS-2017 tracking, frame mode, J&F over 61 objects:** released
57.7; D1 57.6; D8 55.8; D9 53.5; D5 46.2.

**Against the predictions.**
2. The DAVIS half (D1's share under 0.6 at each pair): **failed by
   the letter at one pair**, 0.61 at 4 frames (0.49, 0.57, 0.57 at
   the others). D9, read on the same line: 0.19 to 0.23, **holds**.
3. D1's clock share 0.4 to 1.3 at 2, 4, 6 frames, lone token,
   RoboTAP: **met by the letter**, 0.42, 0.47, 0.45 with lower ends
   0.40, 0.45, 0.43; with the first frame's feature taken off it is
   0.31 and 0.38 at 2 and 6 frames. No line was written for D9: it is
   at 0.58, 0.58, 0.60, and 0.72 to 0.83 on DAVIS.
4. D1 loses less than half the separation the released model loses
   from 6 apart to 1: **failed.** D1 loses 0.89 and D9 0.88 where the
   released model loses 1.57: 0.57 and 0.56 of it, not under half.
6. D8's share falls less than half as far from the released model's
   as D1's: **failed.** D8 falls by 0.30, 0.30, 0.35 where D1 falls
   by 0.49, 0.50, 0.57: 0.60 to 0.61 of it. D8 was stopped at 3,000
   updates and D1 at 2,000, so the two are not at the same number of
   updates.
7. D1's tracking not more than 3 points under the released model's:
   **met** (57.6 against 57.7), for weights stopped at 2,000 updates.
   No line was written for D9: it is 4.2 under.
11. In D1 both parts of the rate term fall to under half (mean over
   the last 500 updates against updates 501 to 900, from each run's
   `report.json`; a second output pasted): **met.** The term 0.1786
   to 0.0103 (0.06 of it), the part of the frame means 0.0400 to
   0.0035 (0.09), the rest 0.1386 to 0.0068 (0.05). D9, on which no
   line was written: 0.1818 to 0.0082 (0.05); 0.0407 to 0.0031
   (0.08); 0.1410 to 0.0051 (0.04).
12. In D5 it does not fall under three quarters: **met**; it rises,
   0.2435 to 0.3461 (1.42 of it), the part of the frame means 0.1296
   to 0.1353 and the rest 0.1139 to 0.2107.

**By the rules of 2026-12-18 and 2026-12-19.**
- 1 fails for D1; 1 holds for D9; 2 holds for D9 on RoboTAP
  (prediction 10) and on DAVIS; 5 holds. **The claim is the one
  written for four terms**, the three and the timed difference term,
  with D1's loss of motion and its readings on the way beside it, one
  seed and one model said.
- "It converts by its clock" was to be added only if 3 holds. 3 is a
  line on D1 and holds by the letter for D1's stopped weights. For
  D9, the run the claim is about, what is said is the number: its
  lone token follows a false clock by 0.58 to 0.60 on RoboTAP and
  0.72 to 0.83 on DAVIS, short of 1, and no line was written for it.
- 6: D8 does not do as D1 (its share is 0.19 to 0.22 above D1's, its
  intervals apart), so the claim is not made for the simpler loss. A
  loss on the summary token moved the patch tokens' share part of the
  way (to 0.54 to 0.68), lost as much motion as D1 (0.44 to 0.66),
  does not follow its clock (0.22 to 0.25), and its readout tells
  moving from still with one frame shown twice (0.29 octaves, ranked
  0.62), so part of what it reads is the look of the patch. F8 is on
  record as found in part.
- 7 was a line on D1 and held. D9's tracking is reported with its
  code: 4.2 points under the released model.
- 11 and 12 hold, so the rule does not bar "by the rate term": the
  term fell to a twentieth, in both its parts, in the two runs
  trained on it, and rose in the run that was not. Said with it: the
  term is measured after the map and ends near 0 there (0.008 to
  0.010) while the share read through that map is still 0.18 to 0.21
  and in the tokens 0.28 to 0.38, so the term being met is not the
  share being 0.

**Said with the claim, each a number above.**
- The share stops at 0.28 to 0.38 on RoboTAP and 0.19 to 0.23 on
  DAVIS, not near 0, and on the readings on the way it did not move
  after update 1,000.
- At the end of a clip D9 is at 0.68 to 0.80 on RoboTAP and 0.45 to
  0.71 on DAVIS: most of the change is in the lone token.
- Prediction 4 failed: D9 keeps 0.77 octaves between moving and still
  shown 1 apart, where the released model keeps 0.15 and D5 0.05, and
  it still loses 0.88 from 6 apart.
- D9 reads less motion on DAVIS than the released model (0.59 against
  0.68 at 6 frames) though not on RoboTAP (0.79 against 0.83).
- Without the difference term (D1) motion was lost and the run
  stopped at 2,000.

**Not predicted.**
- The baseline loses the most tracking: D5, 9,000 updates of the form
  of LeVJEPA's own loss at a batch of 32 with no clock, is 11.5
  points under the released model (46.2), and D9, the same updates
  with the four terms, 4.2 under. D5's motion on RoboTAP is that of
  the released model and on DAVIS it is lower (0.54 against 0.68 at 6
  frames). So the 4.2 points cannot be put down to the four terms;
  continuing to train this encoder on these videos at this batch
  costs more without them. Why is not known. Nothing was run to
  separate the batch, the videos and the length of the run.
- D8's readout separates moving from still by 0.29 octaves when the
  last frame is shown twice, where every other model here is within
  0.08 of 0.

**Not compared.** D9 with `w14`: the stage D scores use pairs that
end at the label and the scores of `w14` in the paper pairs that
start at it; `w14` has not been scored with pairs that end at the
label. D9 is compared here with the released LeVJEPA and with D5
only.

### The false clock on RoboTAP, scored 2026-12-22 (server; `w14` at epoch 90, seed 1239, `w9`; no error in the log)

Design, predictions 25 to 28 and the rule: §11. Lone token, 39,903 rows in
265 videos, clock share over all six times told, each pair with its own
readout. The pairs counted are 2, 4 and 6 frames.

| Model | 1 (given, not counted) | 2 | 4 | 6 |
|---|---|---|---|---|
| `w14` epoch 90 | 0.69 [0.66, 0.74] | 1.03 [1.00, 1.08] | 1.02 [1.00, 1.05] | 0.78 [0.76, 0.80] |
| `w14` seed 1239 | 0.69 [0.66, 0.74] | 1.06 [1.02, 1.10] | 1.10 [1.08, 1.13] | 0.93 [0.91, 0.95] |
| `w9` | 0.23 [0.22, 0.24] | 0.19 [0.19, 0.20] | 0.16 [0.16, 0.17] | 0.15 [0.15, 0.16] |

- **25 met**: 1.03, 1.02, 0.78, sensitivity 0.54, 0.71, 0.80. The last is
  near the lower line of 0.75.
- **26 met**: under the DAVIS values (1.21, 1.22, 1.14) at each pair.
- **27 met**: 0.15 to 0.19.
- **28 failed**: at 6 frames the two runs are 0.15 apart (0.78 and 0.93)
  where 0.10 was written; 0.03 and 0.08 at the others.

**By the rule:** "it follows a false clock on both sets"; both runs are
given and no single range is quoted; the shares go into the point-track
table; the two sentences that say no false clock was told here leave the
paper. The interval share is the frame share less the clock share, as it
has to be (epoch 90 at 6 frames: 0.88 less 0.78 is 0.10).

**The mean over the six times hides a response that is far from even.** At
the pair of 6 frames, epoch 90, the three thirds respond by 0.23 to 0.69
between 1 and 2 frames told and by 1.52 to 1.94 between 4 and 6. A share
near 1 there is a mean of too little and too much.

**Prediction 46 met** (`run pointtrack-rows` on the same rows). Fastest
third less slowest, response over all six times:

| | 1 | 2 | 4 | 6 |
|---|---|---|---|---|
| `w14` epoch 90, RoboTAP | +0.58 [+0.54, +0.62] | +0.50 [+0.44, +0.54] | −0.01 [−0.05, +0.04] | −0.42 [−0.44, −0.40] |
| `w14` seed 1239, RoboTAP | +0.56 | +0.50 | +0.05 | −0.35 |
| `w9`, RoboTAP | +0.02 | +0.04 | +0.03 | −0.00 |
| `w14` epoch 90, DAVIS (before) | +0.73 | +0.41 | −0.12 | −0.48 |

Epoch 90, the twelve thirds by the move they show, px between the two
frames and response: 0.9: 0.38; 1.9: 0.71; 2.3: 0.71; 3.7: 0.95; 4.1:
0.97; 4.6: 1.18; 5.6: 0.97; 8.2: 1.21; 9.1: 1.19; 13.7: 0.83; 16.5: 0.94;
24.7: 0.54. The shape of DAVIS (up to some 10 px, then down) is found on
videos it was not drawn from; its level is lower and thirds near each
other differ by some 0.2, where on DAVIS they agreed to 0.08. Whether
real motion asks for this shape: predictions 40 to 45, scored next.

### Does unsteady motion explain the uneven response, scored 2026-12-22 (server, commit `81671a7`, `run reference --clock`, no GPU, both sets at exit 0)

Design, predictions 40 to 45 and the rule: §11. An encoder that does not
exist reads the annotated move and converts it by the time told. Fastest
third less slowest, response over all six times, inside folds (read from
the saved files):

| | 1 | 2 | 4 | 6 |
|---|---|---|---|---|
| DAVIS, `w14` epoch 90 | +0.73 | +0.41 | −0.12 | −0.48 |
| steady | 0.000 | 0.000 | 0.000 | 0.000 |
| learned from moving points | −0.191 [−0.217, −0.156] | −0.142 [−0.159, −0.120] | −0.185 [−0.197, −0.172] | −0.210 [−0.215, −0.204] |
| learned from all points | −0.127 [−0.136, −0.114] | −0.140 [−0.156, −0.119] | −0.182 [−0.193, −0.168] | −0.208 [−0.213, −0.202] |
| RoboTAP, `w14` epoch 90 | +0.58 | +0.50 | −0.01 | −0.42 |
| steady | 0.000 | 0.000 | 0.000 | 0.000 |
| learned from moving points | −0.242 [−0.280, −0.206] | −0.420 [−0.458, −0.387] | −0.637 [−0.654, −0.621] | −0.669 [−0.680, −0.658] |
| learned from all points | +0.111 [+0.088, +0.132] | −0.085 [−0.108, −0.064] | −0.338 [−0.353, −0.324] | −0.516 [−0.530, −0.503] |

No end third has more than half of its answers at a move no row shows (at
most 31%, the slowest of the pair of 1 frame on DAVIS; 26% for the fastest
of 6), so every end is read.

Error in octaves of the 6-frame readout at 1, 2, 4, 6 frames (at 6 the
reference is the label itself):

| | DAVIS | RoboTAP |
|---|---|---|
| steady | 0.61, 0.52, 0.29, 0.00 | 0.93, 0.76, 0.43, 0.00 |
| learned from moving points | 0.56, 0.48, 0.28, 0.00 | 0.71, 0.58, 0.33, 0.00 |
| learned from all points | 0.61, 0.50, 0.29, 0.00 | 1.25, 0.88, 0.44, 0.00 |
| `w14` epoch 90 (on record) | 0.76, 0.78, 0.73, 0.60 | 0.82, 0.71, 0.56, 0.41 |
| Released ViT-B (on record) | 1.41, 1.07, 0.72, 0.63 | 1.64, 1.21, 0.66, 0.43 |

**Predictions (DAVIS): five met, one failed.**
- 40 met (1.19 to 1.20, 1.12 to 1.13, 1.03, 1.00).
- 41 met (below 0 at all four pairs).
- **42 failed**: −0.13 at the pair of 1 frame, where 0 to +0.36 was
  written.
- 43 met (−0.21 both ways).
- 44 met (neither way is above 0 at 1 or 2 frames).
- 45 met (0.56).

**By the rule, one verdict a set.**
- **DAVIS: not explained.** At 6 frames the sign is right and the size is
  0.44 of `w14`'s where half was asked; at 1 and 2 the sign is wrong.
- **RoboTAP: half explained**, the end at 6 frames (−0.52 and −0.67
  against −0.42). At 1 frame the best way gives 0.19 of `w14`'s number and
  at 2 the sign is wrong.
- On both sets the rise at the short pairs is not what motion asks for.
  The slowest third shown 1 frame apart answers by 0.64 (DAVIS) and 0.38
  (RoboTAP) where the learned ways ask for 1.30 to 1.55 and 0.79 to 2.21.
- The end at 6 frames is not claimed as the cause either: at the pair of 4
  frames on RoboTAP motion asks for −0.34 to −0.64 and `w14` gives −0.01.

**After the numbers, not predicted.** On RoboTAP `w14` shown 1 frame is
nearer the label than the annotated move converted as if steady (0.82
against 0.93) and 0.11 behind the conversion learned from other tracks. It
is not a floor or a ceiling for an encoder, which sees the pixels: with
readouts fitted at 1 frame, LeVJEPA's ViT-L is off by 0.70 there and the
learned conversion by 0.71.

**Why the response is weak at 1 to 2 px is not known.** That such moves are
too small to be seen is a guess the record speaks against: from a lone pair
of rendered frames the released encoder tells moving from still with an AUC
of at least 0.96 from 0.5 px, and the size of the move is read to 0.46 to
0.62 octaves from 1 px (part D). That was the released encoder, not `w14`,
and rendered images, not video. Nor does saturation at large moves fit the
far end: with the frames held fixed, the fastest third of the pair of 6
frames on DAVIS responds by 0.32 between 1 and 2 frames told and by 2.46
between 4 and 6. A code that had stopped reading the move would be weak at
both.

### The mixed-frame-rate task, scored 2026-12-22 (server, commit `ea700b0`; five encoders, no error in the log)

Design, predictions 29 to 39 and the rule: §11. RoboTAP, 39,903 moving and
56,705 still rows in 265 videos, 2,098 points with both. **A probe on the
test's own point tracks and not a benchmark of a downstream task.**

**Retrieval**, motion part, gallery shown 6 frames apart, error in octaves.
Answering with the mean label is off by 0.98.

| Encoder | shown 1 | 2 | 4 | 6 | Share | At 1, fitted offset taken off | At 1, gallery at 1 |
|---|---|---|---|---|---|---|---|
| Released ViT-B | 1.26 | 0.95 | 0.66 | 0.58 | 0.77 | 0.89 | 0.85 |
| `w12` (no time) | 1.34 | 0.99 | 0.66 | 0.55 | 0.77 | 0.89 | 0.83 |
| `w9` (time, no fixed target) | 1.23 | 0.92 | 0.64 | 0.57 | 0.73 | 0.87 | 0.82 |
| `w14` epoch 90 | 0.86 | 0.74 | 0.63 | 0.56 | 0.23 | 0.83 | 0.77 |
| `w14` seed 1239 | 0.85 | 0.74 | 0.63 | 0.57 | 0.21 | 0.83 | 0.77 |

**Moving or still**, shown 1 frame apart. Balanced accuracy with no label
at the rate shown: as fitted at 6; threshold moved; tokens translated;
both.

| Encoder | Ranked, in a video | Ranked, in one point | As fitted | Moved | Translated | Both | Labels at the pair, in one point |
|---|---|---|---|---|---|---|---|
| Released ViT-B | 0.97 | 0.84 [0.82, 0.86] | 0.89 [0.88, 0.90] | 0.92 | 0.93 | 0.93 [0.92, 0.94] | 0.85 |
| `w12` | 0.97 | 0.86 | 0.92 [0.91, 0.93] | 0.93 | 0.93 | 0.93 | 0.86 |
| `w9` | 0.97 | 0.86 | 0.92 [0.91, 0.93] | 0.93 | 0.93 | 0.93 | 0.86 |
| `w14` epoch 90 | 0.96 | 0.84 [0.81, 0.86] | 0.92 [0.91, 0.93] | 0.92 | 0.93 | 0.93 | 0.85 |
| `w14` seed 1239 | 0.97 | 0.85 | 0.92 [0.92, 0.93] | 0.92 | 0.93 | 0.93 | 0.86 |

One frame shown twice gives 0.87 to 0.89 in a video and 0.62 to 0.66 in one
point.

**Predictions: six met, five failed.**
- 29 met (0.58 and 0.56 against 0.98; sensitivity 0.60 and 0.63).
- 30 met (whole token at 6 against 6: 0.69 and 0.68).
- 31 met (0.77 and 0.23).
- 32 met (0.86 against 1.26).
- 33 met (0.89 against 0.86).
- **34 failed**: 0.84 against 0.84 inside one point, 0.96 against 0.97 in a
  video, where 0.05 and 0.03 in favour of `w14` were written.
- **35 failed**: 0.92 against 0.89, where 0.05 was written.
- **36 failed**: the released encoder reaches 0.93 with no label, above
  `w14` as fitted.
- 37 met (within 0.01 at each pair).
- **38 failed upward inside one point**: 0.62 for both, where 0.45 to 0.60
  was written. The measure is not free of what one frame shows.
- **39 failed**: both fall by 0.11 from 6 frames to 1, to two decimals.

**By the rule.**
- (ii) holds: the retrieval. (i) does not, **not even against the released
  encoder as fitted**, on which the ranking inside one point is level. So
  **no gain is said in the main text**, on either use; both go into the
  supplement as a table; and the paper says no gain was found on moving
  or still.
- **No new training arm (the missing controls and seeds) is run for this
  submission**, and the paper is written as a test and a partial method.
- The number for one frame goes beside every ranking.

**Two readings of my own, after the numbers.**
- The 0.03 by which `w14` calls better at its own threshold is not the
  clock's doing: `w12`, which gets no time, and `w9` have it too.
- The use did not test the unit of time. Whether something moves at all is
  whether its displacement is 0, and a displacement code holds that. The
  released encoder's 6-frame classifier is at 0.84 inside one point shown
  1 apart and one fitted there with labels at 0.85, so there was nothing
  to gain for any encoder.

**What it corrects in the paper.** Check 4 and the readout baseline had
`w14` ahead on still points (1.60 octaves against 0.60 shown 1 apart;
ranking 0.88 against 0.75). Those readouts were fitted on moving points
only. Fitted on both kinds, the released encoder ranks 0.97. The lead
belongs to readouts of speed that never saw a still point and not to what
the token holds. The abstract, the introduction, the results and the
limitations give it as something training adds; that is changed.

### Gate W of the split state, read 2026-12-22 (server, commit `81671a7`; 12 starts, all at exit 0)

What is asked: does the rendered world hold the problem the split is for,
still patches whose tokens change with the gap as much as moving ones'
(design, section 5; the rule in §11, 2026-12-22, last). Still over moving at
the six pairs of gaps; share and sensitivity of the start by the present
test, lowest and highest over the four gaps.

| Start | 1-2 | 1-4 | 1-6 | 2-4 | 2-6 | 4-6 | share | sensitivity | W | line of 47 |
|---|---|---|---|---|---|---|---|---|---|---|
| no flicker, seed 100 | 0.12 | 0.13 | 0.14 | 0.21 | 0.21 | 0.26 | 0.97 to 1.13 | 0.86 to 0.98 | no | yes |
| hold 2, 250 ms | 0.70 | 0.70 | 0.73 | 0.78 | 0.82 | 0.85 | 0.99 to 1.30 | 0.76 to 0.93 | no | no |
| hold 2, 125 ms | 0.81 | 0.77 | 0.78 | 0.86 | 0.86 | 0.91 | 0.99 to 1.30 | 0.76 to 0.92 | no | yes |
| **hold 2, 62.5 ms** | 0.89 | 0.83 | 0.81 | 0.91 | 0.90 | 0.96 | 0.98 to 1.27 | 0.76 to 0.92 | **yes** | **yes** |
| hold 4, 250 ms | 0.77 | 0.80 | 0.83 | 0.83 | 0.87 | 0.86 | 1.01 to 1.52 | 0.65 to 0.89 | no | no |
| hold 4, 125 ms | 0.85 | 0.85 | 0.86 | 0.88 | 0.90 | 0.91 | 0.99 to 1.47 | 0.68 to 0.89 | yes | no |
| hold 4, 62.5 ms | 0.92 | 0.89 | 0.89 | 0.93 | 0.93 | 0.95 | 0.97 to 1.45 | 0.68 to 0.88 | yes | no |
| hold 8, 250 ms | 0.73 | 0.78 | 0.82 | 0.81 | 0.85 | 0.83 | 0.99 to 2.06 | 0.44 to 0.84 | no | no |
| hold 8, 125 ms | 0.83 | 0.84 | 0.86 | 0.87 | 0.89 | 0.89 | 0.97 to 1.87 | 0.49 to 0.86 | yes | no |
| hold 8, 62.5 ms | 0.90 | 0.88 | 0.88 | 0.92 | 0.91 | 0.94 | 0.94 to 1.74 | 0.48 to 0.84 | yes | no |
| **seed 0**, the setting chosen | 0.88 | 0.83 | 0.82 | 0.90 | 0.88 | 0.93 | 0.99 to 1.28 | 0.76 to 0.91 | **yes** | **yes** |
| **seed 1**, the setting chosen | 0.89 | 0.84 | 0.82 | 0.91 | 0.90 | 0.96 | 0.98 to 1.27 | 0.76 to 0.93 | **yes** | **yes** |
| LeVJEPA, real video | 1.05 | 1.03 | 1.06 | 1.21 | 1.17 | 1.27 | | | | |

**By the rule** the setting is hold 2, memory 0.0625 s, strength 0.5: the
only one of the nine that passes both. Seeds 0 and 1 pass with it. **Gate W
holds, and prediction 47 is met** on both seeds.

- **It holds by little.** The lowest ratio is 0.81 to 0.82 on all three
  seeds where 0.8 was asked, the highest share 1.27 to 1.28 where 1.3 was
  allowed. The three seeds agree within 0.03 at every pair, so the pass is
  not a draw of the seed, but it is near both lines.
- **Still patches change less than moving ones here** (0.81 to 0.96) and
  more on LeVJEPA (1.03 to 1.27). The world holds most of the problem and
  not its full size.
- W is made and not found. It says nothing about a released model.
- Without a flicker the ratios are 0.12 to 0.26: a split tried in the old
  world could not have failed, as feared.
- **Seen on the starts, and bearing on prediction 52.** The colour of the
  patch is read from the tokens with R² 0.24 on both seeds, the flicker of
  the other frame with 0.70 and 0.71. 52 asks 0.6 for the colour from the
  look part. The arms train the encoder on, so it can rise, but this start
  does not hold it. 52 stays as written; its odds are lower than the 4 in
  10 given.
- No vector share is given on seeds 0 and 1 (the two whose logs were
  read): the degree is under 0.25 at every gap, as expected of a code that holds the way and the logarithm of
  the displacement apart.
- Measured: 376 to 448 s a start with a flicker, two at once; training alone
  451 s for seeds 0 and 1, with the rendered check on the same GPU.

Next: step 2 of the design (arms S1 to S5 and their readings). No arm exists.

### Is the clock followed less on small moves when the move is exact, scored 2026-12-23 (server, commit `689b596`, `run clockcurve`; three encoders, all at exit 0)

The rule: §11, 2026-12-22, evening and night. "Response" is the clock's
effect over the readout's sensitivity, as in the real test; "same change"
is the clock's effect over that of the same change made to the move, 1 for
any code of speed. 80 test scenes, 1 px moves, readouts of k = 1, 2, 4, 6
frames.

| 1 px | response | same change | rise, k = 1 | verdict |
|---|---|---|---|---|
| **`w14`, epoch 90, picture** | 0.40, 0.58, 0.73, 0.81 | 1.02, 0.83, 0.80, 0.85 | +0.66 | **as found** (k = 4: 0.80 [0.78, 0.81] holds the line) |
| **`w14`, seed 1239, picture** | 0.45, 0.60, 0.78, 0.89 | 1.14, 0.86, 0.84, 0.91 | +0.65 | **the move** |
| `w9`, picture | 0.19, 0.19, 0.19, 0.18 | 0.65, 0.30, 0.22, 0.19 | −0.01 | not here |
| `w14`, epoch 90, object | 0.36, 0.49, 0.66, 0.76 | 1.23, 0.75, 0.74, 0.79 | +0.64 | the clock |
| `w14`, seed 1239, object | 0.47, 0.58, 0.74, 0.85 | 1.57, 0.85, 0.81, 0.87 | +0.60 | as found |
| `w9`, object | 0.18, 0.18, 0.18, 0.17 | 1.07, 0.31, 0.20, 0.17 | 0.00 | not here |

**By the rule: the two runs of `w14` differ, so it is given as found and "we
do not know its cause" stays in the paper.** No claim is touched and no
training follows.

**Predictions.** 65 met (mean response 0.76 to 0.87 and 0.81 to 0.97 for the
two runs, 0.17 to 0.19 for `w9`). 66 met (lowest sensitivity 0.91). 67 met
(+0.66). 68 met (1.02). **69 failed:** the runs get different verdicts. **70
failed:** on a still pair the clock moves the answer by 0.03, 0.13, 0.23,
0.24 octaves per octave at epoch 90 and 0.07, 0.18, 0.28, 0.35 on seed 1239,
where under 0.15 was written. 71 met. **72 not decided:** 0.85 at k = 6, but
the interval at k = 4 holds the line of 0.8.

**What is seen, and is not a verdict.**
- The weak response is there on exact, steady motion: 0.40 and 0.45 at 1 px
  against 0.96 to 1.20 at 4 and 8 px (k = 1). So nothing that only real
  video has is needed for it.
- Under the readout of 1 frame a small move is itself answered as little:
  the same change made to the move is followed by 0.38 at 1 px in both runs,
  and the ratio is 1.02 and 1.14. This speaks for the size of the move and
  does not prove it: there the ratio compares with moves of 1/6 to 1 px,
  below the smallest fitted, which can hide a clock that fails (§11, night).
- A part may be the clock's. Under k = 4 and 6 the ratio at 1 px is 0.80 to
  0.91 on pictures and 0.74 to 0.87 on objects, and nearer to 1 at 4 px (0.94
  to 1.11). Of the two effects known to act on this ratio both raise it.
- The longer run is not better here: the ratio of epoch 90 is under that
  of seed 1239 (epoch 30) at every readout and in both families.
- `w9` answers the clock by 0.11 to 0.20 at every size: it does not follow it
  less on small moves, it hardly follows it.

Measured: 3,001 to 3,201 s to encode a family, 105 to 107 minutes an
encoder. Not compared with real video: the level (the sizes fitted on
differ), only the shape.

### The split of look and motion, scored 2026-12-23 (server, commit `2f98c6d`; 18 arms, 2,500 updates each, all at exit 0)

Predictions 47 to 56, 62 and 64 and the rule: §11, 2026-12-22, last. The
step test (57 to 61, 63) is not built. Lowest and highest over the four
gaps, except where a mean is named.

| Tokens, present test | sensitivity, mean | share | clock share |
|---|---|---|---|
| start, seeds 0 / 1 | 0.86 / 0.88 | 0.99 to 1.28 / 0.98 to 1.27 | not read |
| A1 | 0.72 / 0.47 | 0.01 to 0.18 / 0.20 to 0.32 | 0.70 to 0.80 / 0.63 to 1.83 |
| A8 | 0.84 / 0.67 | 0.01 to 0.21 / 0.03 to 0.07 | 0.60 to 0.74 / 0.67 to 1.34 |
| **S1** | 0.86 / 0.86 | −0.06 to 0.08 / −0.07 to 0.02 | 0.66 to 0.79 / 0.62 to 0.85 |
| S2 | 0.85 / 0.86 | −0.01 to 0.17 / −0.05 to 0.00 | 0.61 to 0.73 / 0.60 to 0.84 |
| S3 | 0.86 / 0.87 | −0.02 to 0.06 / −0.09 to 0.04 | 0.52 to 0.74 / 0.56 to 0.82 |
| S4 | 0.85 / 0.86 | −0.07 to 0.08 / −0.07 to 0.00 | 0.66 to 0.79 / 0.61 to 0.87 |
| S5 | 0.86 / 0.83 | 0.02 to 0.12 / −0.18 to −0.11 | 0.63 to 0.85 / 0.69 to 1.19 |
| A8r, random weights | 0.35 / 0.32 | 0.35 to 0.51 / 0.08 to 0.28 | not read at every gap |
| S1r, random weights | 0.57 / 0.57 | 0.36 to 0.58 / 0.03 to 0.24 | 0.62 to 1.40 / 0.75 to 1.52 |

| Parts | m: directions | m: present share | m: still over moving | m: look swap | m: colour | a: colour | a: log speed | a: velocity | two steps |
|---|---|---|---|---|---|---|---|---|---|
| asked (49, 52, 53) | 0.5 or more | within 0.2 | under 0.3 | 0.3 or less | 0.2 or less | 0.6 or more | under 0.25 | under 0.25 | |
| **S1, seed 0** | 0.32 to 0.43 | −0.02 to −0.01 | 0.03 to 0.04 | 0.03 to 0.08 | 0.09 | 0.71 | **0.67 to 0.81** | **0.46 to 1.19** | 0.27 |
| **S1, seed 1** | 0.25 to 0.57 | −0.01 to 0.01 | 0.03 to 0.05 | 0.03 to 0.09 | 0.06 | 0.71 | **0.70 to 0.81** | **0.46 to 1.14** | 0.28 |
| S2, seed 0 | 0.25 to 0.38 | −0.01 | 0.04 | 0.02 to 0.07 | 0.02 | 0.71 | 0.66 to 0.76 | 0.43 to 1.20 | 0.28 |
| S2, seed 1 | 0.15 to 0.56 | 0.00 | 0.04 | 0.02 to 0.08 | 0.03 | 0.71 | 0.72 to 0.82 | 0.40 to 1.18 | 0.26 |
| S3, seed 0 | 0.34 to 0.49 | 0.00 | 0.77 to 0.82 | 0.35 to 0.39 | 0.39 | 0.67 | 0.75 to 0.88 | 0.44 to 1.05 | 0.27 |
| S3, seed 1 | 0.07 to 0.58 | 0.02 to 0.03 | 0.49 to 0.51 | 0.04 to 0.08 | 0.22 | 0.69 | 0.70 to 0.86 | 0.40 to 1.10 | 0.25 |
| S4, seed 0 | 0.25 to 0.38 | −0.02 to −0.01 | 0.03 to 0.04 | 0.03 to 0.08 | 0.10 | 0.71 | 0.67 to 0.81 | 0.45 to 1.16 | 0.23 |
| S4, seed 1 | 0.23 to 0.53 | −0.01 to 0.00 | 0.03 to 0.05 | 0.03 to 0.09 | 0.06 | 0.71 | 0.70 to 0.81 | 0.46 to 1.14 | 0.21 |
| S5, seed 0 | 0.31 to 0.36 | −0.03 to −0.02 | 0.07 to 0.08 | 0.03 to 0.08 | 0.21 | 0.71 | 0.67 to 0.81 | 0.44 to 1.15 | 0.26 |
| S5, seed 1 | 0.07 to 0.82 | −0.01 | 0.03 to 0.05 | 0.04 to 0.08 | 0.02 | 0.71 | 0.59 to 0.85 | 0.15 to 0.78 | 0.26 |
| S1r, seed 0 | 0.00 to 0.14 | nowhere readable | 0.71 to 0.77 | 0.01 to 0.02 | 0.02 | 0.71 | 0.18 to 0.50 | 0.00 | 0.22 |
| S1r, seed 1 | 0.14 to 0.29 | nowhere readable | 0.80 to 0.85 | 0.01 | 0.02 | 0.72 | 0.23 to 0.60 | 0.00 | 0.19 |

The vector share and the degree of m are given in no arm: at one gap or more
no velocity vector is read from it.

**Predictions.** Each has to hold on both seeds.

| | Asked | Found | |
|---|---|---|---|
| 47 | the start is a displacement code | §11a, gate W | met |
| 48 | A1 loses 0.15 of the start's sensitivity, or A8's share is 0.2 at two gaps | A1 loses 0.14 and 0.40; A8 at one gap and at none | **failed**, see below |
| 49 | m has a readable vector share within 0.2, directions 0.5 | not readable, directions 0.32 and 0.25 | **failed** |
| 50 | S1's mean share under A8's by 0.1 in size | by 0.075 and 0.015 | **failed**: A8 had little left to lose |
| 51 | S1's mean sensitivity within 0.10 of the start's | 0.01 and 0.02 under it | met |
| 52 | m without look, a without motion | m holds: 0.09 and 0.06, swap 0.09 at most. a does not | **failed**, on a's half |
| 53 | m at still patches under 0.3 | 0.05 at most | met |
| 54 | S2 leans less towards a velocity | two steps 1.04 and 0.93 of S1's where 1.5 was asked; share not given | **failed** |
| 55 | without the still view m holds colour, by 0.2 more, and still patches fail | colour by 0.30 and 0.16; still patches fail in both | **failed**, by the colour of one seed |
| 56 | S1r's vector share within 0.3 | not given | **failed** |
| 62 | S5 leaves 1.5 times more of m at still patches | about twice on seed 0, the same on seed 1 | **failed** |
| 64 | S1's degree 0.8 to 1.2 | not given | **failed** |

**On 48.** "Loses 0.15 or more of the start's mean sensitivity" can be read
as 0.15 or as 15 parts in a hundred. Seed 0 loses 0.14, which is 16 parts in
a hundred, so the two readings give different answers. The wording is my
fault. Taken is the one against us, which is also how 51 is worded.

**By the rule.**
- **The state did not split.** 49, 52 and 64 fail, so m is called neither a
  velocity nor a split, and S1 does not go to LeVJEPA.
- 48 fails, so the lump does not clearly fail in this world, and nothing
  here shows that a split is needed.
- 62 fails: a plain repeated frame does as well and is used, as the simpler
  one, if there is a next design.
- Nothing enters the paper.

**What is seen, and is not a verdict.**
- m says whether and how fast a patch moves (its logarithm is read from m
  free of the gap) and hardly which way. a holds the look, the way and the
  speed.
- **As whole tokens S1 to S5 keep the start's motion on both seeds** (0.83
  to 0.87) with a share near 0. A1 does on neither (0.72 and 0.47) and A8 on
  one (0.84 and 0.67). S3, which
  has no still view, does it too, so it is not the still view that does it.
  They differ from A8 in more than one thing (a later moment whose motion is
  a target too, more frames a scene, a spread that is held), so which of them
  does it is not known. No prediction asked for this.
- From random weights more motion enters with S1's loss than with A8's (0.57
  against 0.35 and 0.32), on both seeds. Not predicted.
- Two steps of h/2 miss one step of h by 0.27 and 0.28 of the size of the
  step in S1, and by 0.23 and 0.21 in S4, which trains on two.

**Read further from the same reports, the same day.** m uses 1.00 to 1.02 of
its 8 directions in every arm, so it is one number. The number 1 is read from
it with 0.97 to 1.00 in S1, S3, S4 and S5 from the starts and with 0.81 and
0.89 in S2: it is close to "it moves" (from random weights S1 gives 0.09 and
0.75). a uses 9.6 to 13.1 of 32. What follows from this is in
§11, 2026-12-23.

**The runs.** A second copy of the command was started by mistake while S2
ran and was stopped after about 47 minutes; it had written no report. S2 took
3,421 s to its last update for that reason where S1 took 882 s. A pair took 889 to
973 s otherwise.

### The split repaired and the leak test, scored 2026-12-23 (server, commit `a434624`; S8 on two seeds, 2,500 updates, exit 0; the leak test on the 12 saved models with a state in parts)

Predictions 73 to 80 and the rule: §11, 2026-12-23. The stop at update 500 was
not needed: `odd_least` 0.94 and 0.95.

| | Asked | Seed 0 | Seed 1 | |
|---|---|---|---|---|
| 73 | S1, *reversed*: from the look above 0.75 | 0.98 [0.98, 0.98] | 1.01 [1.01, 1.01] | met |
| 74 | rank of m 1.6 | 1.99 | 2.00 | met |
| 75 | vector share within 0.2 at every gap, readable, directions 0.5 | not given, not readable; directions 0.92 to 0.97 | the same; 0.93 to 0.98 | **failed** |
| 76 | m: colour R² 0.2, look swap 0.3 at most | 0.00; 0.17 | 0.00; 0.15 | met |
| 77 | reaches half or more of S1's, *reversed* | 0.162 of 0.321 | 0.156 of 0.278 | met, by 0.001 on seed 0 |
| 78 | m at still patches under 0.3 | 0.19 | 0.20 | met |
| 79 | mean sensitivity within 0.10 of the start's, or 75 and 80 | 0.67 of 0.86 | 0.47 of 0.88 | **failed** |
| 80 | degree 0.8 to 1.2 at every gap | 0.18, 0.08, -0.52, not given | 0.11, 0.06, -0.58, not given | **failed** |

**By the rule.** The step of the trained S1 takes the way from the look (73).
**No split is claimed:** 75 and 80 fail, the step test is not built on S8, and
the design goes back to review. 79 fails, so nothing goes further. Nothing goes
to LeVJEPA and nothing enters the paper.

**What is seen, and is not a verdict.**
- **S1 had the two halves of a motion in two places.** The way came from the
  look (0.96 to 1.01 on *reversed* and *turned*, both seeds) and how fast from m
  (-0.21 and -0.19 on *speed*). In S3 how fast came mostly or half from the look
  as well (0.81, 0.50).
- **S8 holds which way, and in m alone.** The look, also the one read from the
  token of two frames, holds no speed and no velocity (0.00), and the colour with
  R² 0.71 in both seeds.
- **S8 lost how fast.** On *speed* its step reaches 0.00 and -0.02 where S1's
  reached 0.26 and 0.27. m goes with about the 0.1 power of the speed, and for
  one speed it is smaller by 0.4 at 6 frames than at 1.
- **It was not stopped too early.** `clock`, the term that asks for the speed,
  is 0.154 and 0.142 at update 300 and 0.121 and 0.121 at 2,500.
- With both parts from one token the step does as well as with the look of the
  frame alone (0.17 and 0.16 against 0.16 and 0.16), with 0.03 and 0.04 from the look.
- S1 from random weights: its step does not know the way at all (reaches 0.02
  and 0.01).

**The runs.** 1,495 s and 1,489 s, the two side by side.

### Motion as a way and the logarithm of the speed (S10), scored 2026-12-23 (server, commit `0df5b56`; two seeds, 2,500 updates, exit 0)

Predictions 84 to 90 and the rule: §11, 2026-12-23, night. *Near*: patches that
move by a patch, 8 pixels, at most between the two frames of the widest gap.

| | Asked | Seed 0 | Seed 1 | |
|---|---|---|---|---|
| 84 | near: degree 0.8 to 1.2 at every gap | 0.85 to 0.89 | 0.86 to 0.93 | met |
| 85 | near: vector share within 0.2, readable, directions 0.5 | 0.03; yes; 0.93 to 0.97 | -0.01; yes; 0.97 to 0.99 | met |
| 86 | S8, read again, misses the line of 85 | not readable, no share | the same | met |
| 87 | *speed* reaches half or more of S1's | 0.26 of 0.262 | 0.25 of 0.268 | met |
| 88 | *reversed* reaches half or more of S1's; m: colour R² 0.2, near look swap 0.3 at most | 0.25 of 0.321; 0.00; 0.12 | 0.26 of 0.278; 0.00; 0.13 | met |
| 89 | still over moving under 0.3 at every gap | 0.05 to 0.09 | 0.03 to 0.05 | met |
| 90 | mean sensitivity within 0.10 of the start's | 0.86 of 0.86 | 0.86 of 0.88 | met |

**By the rule** (its sixth sentence): **in a rendered world, for moves of up to a
patch between the frames shown, the state splits into a look and a velocity, with
no teacher and no label.** The look holds no motion by construction, being that of
one frame. The step test is now to be built on S10. Nothing goes to LeVJEPA and
nothing enters the paper without a new decision.

**What bounds it.**
- **"No label" is of the training that splits, not of the encoder it began
  from.** The starts were taught with labels how far each patch moved (`start.py`),
  as a stand-in for a released encoder, which holds that without them. So what is
  shown is that an encoder that holds how far can be brought to hold how fast,
  apart from the look, with no teacher and no label from there on. The rule's
  sentence left this out; it is to be said with it. S10 has not been run from
  random weights, and S1 from random weights learned no way.
- **Past a patch there is no velocity.** Over all speeds m has no share and no
  degree, its look swap goes to 0.51 and 0.57, and its speed is read with a
  sensitivity of 0.38 and 0.39 at the worst gap.
- **The step is no better at the way than S1's was.** It reaches 0.25 and 0.26 of
  what it could for *reversed* and 0.26 and 0.25 for *speed*: a quarter. What is
  new is that it takes both from m.
- The whole token is not free of the gap: share 0.22 to 0.35, where S1 to S5 had
  one near 0. The velocity is in m and not in the token as it lies.
- The lines above are read at gaps and speeds inside the range it was trained on (1
  to 6 frames; 8 to 96 pixels a second), on new scenes of the same kind. Outside it,
  see below.
- Two seeds, one small network, steady rigid motion. S10 is the third form of the
  motion part tried in this world (after S1 and S8), and its weight was chosen on
  short runs of the same world; the predictions were pushed before the run.

**Seen, and not a verdict.**
- S8 read again: near, a degree of 0.03 to 0.44 and -0.15 to 0.39, with directions
  of 0.94 to 0.97 and a ceiling of 0.93 to 1.01. It lacked the speed alone.
- S10's ceiling is 0.92 to 0.99, so its degree has 0.05 to 0.1 left to gain.
- With both parts from the one token that saw two frames the step reaches as much
  (0.26 and 0.26 for both twins), with 0.02 at most from the look: a stream would
  need no pass over each frame alone.

**Where it ends, read the same day** (server, the two saved models and their
starts, no training; no predictions; asked for by an outside review). By how far
the patch moved between the two frames shown, seed 0 / seed 1:

| px | 0-4 | 4-8 | 8-12 | 12-16 | 16-25 |
|---|---|---|---|---|---|
| the start, way (mean cosine, linear readout of the token) | 0.96 / 0.96 | 0.91 / 0.91 | 0.52 / 0.48 | -0.15 / -0.05 | -0.18 / -0.10 |
| S10, its own way | 0.98 / 0.98 | 0.94 / 0.94 | 0.70 / 0.73 | 0.00 / 0.07 | -0.30 / -0.18 |
| S10, speed off by, octaves (median) | 0.17 / 0.15 | 0.20 / 0.20 | 0.36 / 0.37 | 0.63 / 0.71 | 1.02 / 1.05 |
| S10, the part of the way that does not change sign over the part that does | 0.06 / 0.06 | 0.13 / 0.11 | 0.35 / 0.33 | 0.82 / 0.86 | 0.80 / 0.95 |

- **The end at about a patch is the starting encoder's.** It has lost the way past 8
  to 12 px before S10's loss is seen; S10 holds it further than its start.
- **Speeds never trained on are read right, gaps never trained on are not.** Moves
  under a patch: at 4 to 8 and 96 to 140 px/s the speed is off by 0.20 to 0.22 of an
  octave (0.16 and 0.17 inside the range); at a gap of 1/3 s it is 0.62 and 0.47 too
  high and at 1/64 s 0.47 and 0.65 too low. The way holds (0.96 to 0.98). The encoder
  has learned the clock over the gaps it was told and not beyond.
- Still patches have 0.03 and 0.02 of the weight in the clock's term on the speed and
  0.23 and 0.21 of what it still misses.

**The runs.** 1,471 s and 1,470 s, the two side by side.

### Time by a formula (S12), S10 from random weights, and how far a point can move in the released LeVJEPA, scored 2026-12-24 (server, commit `1d77217`; four runs, 2,500 updates, exit 0; LeVJEPA read and not trained)

Predictions 94 to 100 and the rule: §11, 2026-12-24. S11 was put off and S13 did not
pass its screen, so 91, 92, 93 and 97 are not read.

| | Asked, on both seeds | Seed 0 | Seed 1 | |
|---|---|---|---|---|
| 94 | S12, the split's lines. Near: degree 0.8 to 1.2 at every gap | **0.79** to 0.90 | 0.84 to 0.94 | **failed** |
| | near: vector share within 0.2, readable; directions 0.5 | -0.03; yes; 0.95 to 0.97 | -0.04 to -0.03; yes; 0.96 to 0.99 | holds |
| | still over moving under 0.3; colour R² of m 0.2, near look swap 0.3 at most | 0.02 to 0.06; 0.00; 0.11 | 0.02 to 0.05; 0.00; 0.12 | holds |
| 95 | S12, speed off by 0.30 of an octave at most at 1/3 s and 1/64 s | 0.17, 0.15 | 0.16, 0.14 | met |
| 96 | S12, *reversed* and *speed* 0.9 or more of S10's (0.25, 0.26; 0.26, 0.25) | 0.27, 0.26 | 0.27, 0.25 | met |
| 98 | S10r, the split's lines, and 99 | degree 0.49 to 0.86; look swap 0.61 | 0.42 to 0.72; 0.63 | **failed** |
| 99 | S10r, near: both directions 0.5; *reversed* 0.05 | 0.01; 0.14 | 0.00 to 0.01; 0.15 | **failed** |
| 100 | LeVJEPA, moves of 1 to 2 patches: way 0.5 or more, and over one frame shown twice | 0.92 [0.91, 0.93]; over it 0.80 [0.77, 0.83] | | met |

**By the rule.**
- **S10 stays; S12 does not take its place.** 94 misses by one gap on one seed, by 0.01.
  The line is not moved. *What the formula loses:* a little of how the velocity grows
  with the speed (lowest near degree 0.79 and 0.84, S10's 0.85 and 0.86). *What it
  gains:* gaps never trained on, where S10 is off by 0.47 to 0.65 of an octave and S12
  by 0.14 to 0.17, no more than at the gaps it saw.
- **"From an encoder that holds displacement" stays in the claim**, and no arm from
  random weights is run again in this world without a new reason.
- **100 holds:** the wall at a patch is not a reason to keep S10 from LeVJEPA. That is
  leave to propose it and not a decision to do it.

**LeVJEPA by distance moved** (patches of 16 px; RoboTAP, 265 videos; the way is a mean
cosine on videos not fitted on; the token of the pair's last frame).

| patches moved | 0 to 0.25 | 0.25 to 0.5 | 0.5 to 1 | 1 to 2 | 2 to 4 | 4 or more |
|---|---|---|---|---|---|---|
| tokens | 46,059 | 34,994 | 34,724 | 20,011 | 4,409 | 608 |
| way | 0.90 | 0.95 | 0.95 | 0.92 | 0.80 | 0.67 |
| way, one frame shown twice | 0.10 | 0.10 | 0.12 | 0.12 | 0.16 | 0.28 |
| distance off by, octaves (median) | 0.25 | 0.20 | 0.20 | 0.23 | 0.39 | 0.71 |

- The small start of this world is at 0.50 at 1 to 1.5 patches and at nothing past
  that. The released encoder has 0.80 at 2 to 4. So that wall is the start's own and
  not one every encoder has.
- What bounds it: a linear readout fitted with the tracks as labels says that the way
  is there, not that S10's terms would find it; videos of robots on a table; past 4
  patches there are 608 tokens of 71 videos.

**Seen, and not a verdict.**
- **What the step reaches hardly hangs on how good the velocity is.** *Speed* reaches
  0.26 and 0.25 in S10, 0.26 and 0.25 in S12, and 0.24 and 0.25 in S10r, whose speed is
  off by 0.34 to 0.41 of an octave where the other two are off by 0.15 to 0.17. So with
  the step S10 has, a better velocity buys little. It does not say that a better step
  would do by itself: on the laptop's S10 neither helped without the other (§11,
  2026-12-24, evening).
- **S10r learned the way along one line only**, not no way: `directions` is the weaker
  axis over the stronger. Its way has a mean cosine of 0.62 and 0.63 within a patch,
  where knowing the sign along one axis and nothing across it would give 0.64, and the
  matrix from its way to the picture has a determinant of 0.00. S1r had none. The terms ask for two numbers that change
  sign and are not copies of each other; they do not ask that the two be two axes.
  A map made by hand of that kind, both numbers from the motion across alone and by an
  amount that hangs on the look, meets the reversed view, the clock and the spread
  exactly, and has what S10r shows: 0.00 of the weaker axis, a mean cosine of 0.64, and
  a change of 0.60 with the look (S10r's near look swap: 0.50 to 0.63; S10's: 0.13 at
  most). So the terms allow it, and S10r looks like it; its tokens were not opened.
- The stop did not catch it, nor could it: `odd_least` was 0.98 and 0.99, since it asks
  whether the numbers change sign and not what they say.
- S12 came out mirrored on seed 1 (determinant -0.36) and not on seed 0. Nothing in S12
  minds; a step that moves content would.
- Past a patch S12 ends where S10 does: way 0.74 and 0.73 at 8 to 12 px, 0.14 and 0.15
  at 12 to 16.

**The runs.** S12 2,436 s and 2,471 s, S10r 1,746 s and 1,729 s, two side by side, with
the reading of LeVJEPA beside them for a part; so S12's time is not to be held against
S10's 1,471 s.

### Where S10's step loses what its state knows, scored 2026-12-24 (server, commit `44dcf21`, `leaks.py`; the two saved S10, nothing of them trained; exit 0)

Predictions 101 to 106 and the rule: §11, 2026-12-24, evening. *Reversed* / *speed*.

| step, given, velocity | updates | Seed 0 | Seed 1 |
|---|---|---|---|
| S10's own step, as trained | | 0.25 / 0.26 | 0.26 / 0.26 |
| network, look, own, at 5e-4 (the control) | 2,500 | 0.27 / 0.28 | 0.26 / 0.27 |
| network, look, own | 2,500 | 0.30 / 0.32 | 0.30 / 0.31 |
| network, look, true | 2,500 | 0.47 / 0.47 | 0.37 / 0.38 |
| carry, look, own | 2,500 | 0.33 / 0.30 | 0.34 / 0.30 |
| carry, look, true past a patch | 2,500 | 0.47 / 0.50 | 0.47 / 0.50 |
| carry, look, true | 2,500 | 0.67 / 0.65 | 0.67 / 0.65 |
| carry, picture, own | 2,500 | 0.39 / 0.34 | 0.40 / 0.34 |
| carry, picture, true | 2,500 | 0.79 / 0.75 | 0.79 / 0.75 |
| network, look, own | 10,000 | 0.43 / 0.40 | 0.35 / 0.34 |
| carry, look, own | 10,000 | 0.35 / 0.32 | 0.35 / 0.31 |
| carry, look, true | 10,000 | 0.70 / 0.68 | 0.70 / 0.67 |

About 0.87 can be reached. S10's velocity says 0.90 and 0.89 of the true one's square
within a patch, 0.19 and 0.14 past it.

| | Asked, for *reversed*, on both seeds | Seed 0 | Seed 1 | |
|---|---|---|---|---|
| 101 | the control within 0.05 of S10's own step | 0.01 | 0.01 | met |
| 102 | true velocity: carry over network 0.15 or more | 0.20 | 0.29 | met |
| 103 | own velocity: carry over network 0.05 or more | 0.03 | 0.04 | **failed** |
| 104 | the velocity costs 0.15 or more, half or more of it past a patch | 0.34; 0.40 of it | 0.33; 0.41 of it | **failed**, the second half |
| 105 | own velocity: the pixels add less than 0.10 | 0.06 | 0.07 | met |
| 106 | network, own: 10,000 updates add less than 0.05 | 0.13 | 0.05 (0.053) | **failed** |

**By the rule.**
- 102 holds and 103 fails: **S11 is not run in this world.** The step that moves content
  goes to real video, on an encoder that has the way further out, with its own design
  and predictions.
- 106 fails: **S10 was trained too short for what is said of its step.** "A quarter of
  what it could" is a number of 2,500 updates. S10 is trained longer before anything
  else is claimed of its step.

**Seen, and not a verdict.**
- **The two together do what neither does.** For *reversed*, from 0.30: the new step
  alone adds 0.03 and 0.04, the true velocity alone 0.17 and 0.07, both 0.37 on each
  seed.
- With S10's own velocity the network, trained for 10,000, does as well as the step that
  moves content or better (0.43 and 0.35 against 0.35). With the true velocity it is the
  other way round by far.
- More than half of what the velocity costs for *reversed* is within a patch, where it
  is right to nine tenths of its square: a small error in the velocity is a large one a
  second later.

**The runs.** 497 s and 480 s.

### The trained LeVJEPA at the end of clips of 4 and 6 frames, scored 2026-12-24 (server, commit `1d77217`; D9 at 9,000 updates, RoboTAP, both at exit 0; no claim)

What was expected and why: §11, 2026-12-24, later (pushed while it ran, before its
output was read). Share of a readout fitted at the end of such clips, at 1, 2, 4 and 6
frames apart; the first and last rows are stage D's, from §11a.

| Clip | Labels | Sensitivity | Share |
|---|---|---|---|
| 2 frames (the lone token) | 38,147 | 0.45, 0.56, 0.70, 0.79 | 0.40, 0.38, 0.31, 0.28 |
| 4 frames | 35,700 | 0.65, 0.81, 0.76, 0.74 | 0.34, 0.47, 0.76, 0.80 |
| 6 frames | 33,344 | 0.75, 0.80, 0.72, 0.69 | 0.41, 0.66, 0.80, 0.80 |
| 8 frames | 31,218 | not listed, 0.77, 0.71, 0.68 | not listed, 0.68, 0.80, 0.80 |

- **As expected: at 4 and 6 frames apart nearly all of the loss is there with a clip of
  4** (0.76 and 0.80; 0.55 was the mark). For readouts fitted at 2 frames apart it grows
  with the length (0.47, 0.66, 0.68), and at 1 it hardly comes.
- **The motion is not lost.** The answer follows the label as well as before or better,
  and which way is read to 16 to 18 degrees at 2, 4 and 6 frames for a clip of 4. What
  goes is that it is counted in time: with more frames the token says how far again.
- By what was written, the next training of LeVJEPA has to show it clips of several
  lengths that end at the same frame and ask for the same token. No training is begun
  on this alone.
- 33 and 45 minutes, one after the other.

### Following things through real video by their look, on DAVIS, scored 2026-12-24 (server, commit `609b170`, `pointtrack-follow --every 1 --tag davis`; the released V-JEPA 2.1 ViT-B and LeVJEPA ViT-L; nothing trained, no readout fitted)

Predictions 107 to 113 and the rule: §11, 2026-12-24, last. The 30 DAVIS videos of
TAP-Vid, every frame a start, 256 pixels. The run on RoboTAP ended later the same
evening and is below, after DAVIS; DAVIS is the set that counts for 111 to 113. In brackets: LeVJEPA where the prediction was made of V-JEPA 2.1.

| | Asked | V-JEPA 2.1 | LeVJEPA | |
|---|---|---|---|---|
| 107 | `closer` 0.70 or more at 1 to 2 patches, interval above 0.5, both | 0.90 [0.88, 0.92] | 0.86 [0.84, 0.88] | met |
| 108 | pixels: way 0.92 at 1 to 2 patches and 0.80 at 2 to 4 | 0.58 [0.50, 0.67]; 0.52 [0.37, 0.66] | | **failed** |
| 109 | V-JEPA 2.1 by its token: way 0.80 at 2 to 4 patches | 0.91 [0.88, 0.95] | (0.84 [0.78, 0.88]) | met |
| 110 | pixels: going back tells a match off by over 4 px, 0.80 | 0.96 [0.95, 0.97] | | met |
| 111 | `changed`: `views, foreseen` over the better of `first, foreseen` and `fixed, foreseen` by 0.05, interval above 0, and by more than on `unchanged` | over `fixed, foreseen` (the better, 0.328 against 0.319): **+0.048** [+0.004, +0.099]; `unchanged` +0.013 [-0.029, +0.061] | (+0.07 [+0.03, +0.11]; -0.01 [-0.03, +0.01]) | **failed**, by 0.002 |
| 112 | the same over `latest, foreseen`: 0.02, interval above 0, and by more than on `unchanged` | +0.18 [+0.12, +0.25]; `unchanged` +0.43 [+0.36, +0.49] | (+0.20 [+0.13, +0.27]; +0.43 [+0.37, +0.50]) | **failed** |
| 113 | `views, foreseen` over `views`, after the point was hidden: 0.02, interval above 0 | +0.01 [-0.02, +0.04] | (+0.00 [-0.03, +0.02]) | **failed** |

**The match, V-JEPA 2.1**, way by how far the point moved (patches):

| | 0 to 0.25 | 0.25 to 0.5 | 0.5 to 1 | 1 to 2 | 2 to 4 | 4 or more |
|---|---|---|---|---|---|---|
| by its token (wrong is over 16 px) | 0.27 | 0.51 | 0.77 | 0.89 | 0.91 | 0.88 |
| by the 16 x 16 pixels about it (over 4 px) | 0.84 | 0.78 | 0.69 | 0.58 | 0.52 | 0.32 |
| pixels, share wrong | 0.12 | 0.23 | 0.33 | 0.46 | 0.54 | 0.70 |

Going back tells a wrong match: pixels 0.96, tokens 0.84 (LeVJEPA 0.85). LeVJEPA by its
token: way 0.22, 0.43, 0.69, 0.81, 0.84, 0.76.

**The memory**, share of frames in which the point followed is within 16 px of the true
one (5,973 frames; 4,401 a patch or more from where it was given; 1,467 in each third;
869 after it was hidden). V-JEPA 2.1 / LeVJEPA:

| | all | moved | `changed` | `unchanged` | after hidden | says it is sure where it is off the thing |
|---|---|---|---|---|---|---|
| `first` | 0.69 / 0.62 | 0.62 / 0.54 | 0.30 / 0.22 | 0.89 / 0.82 | 0.54 / 0.48 | 0.39 / 0.37 |
| `fixed` | 0.69 / 0.63 | 0.64 / 0.57 | 0.34 / 0.28 | 0.87 / 0.83 | 0.51 / 0.45 | 0.37 / 0.38 |
| `latest` | 0.41 / 0.35 | 0.33 / 0.25 | 0.19 / 0.14 | 0.45 / 0.39 | 0.14 / 0.07 | 0.87 / 0.84 |
| `blended` | 0.58 / 0.52 | 0.52 / 0.44 | 0.30 / 0.28 | 0.70 / 0.63 | 0.30 / 0.23 | 0.81 / 0.81 |
| `views` | 0.72 / 0.65 | 0.66 / 0.60 | 0.37 / 0.33 | 0.88 / 0.82 | 0.55 / 0.44 | 0.89 / 0.89 |
| `views, foreseen` | 0.72 / 0.65 | 0.66 / 0.59 | 0.38 / 0.34 | 0.88 / 0.81 | 0.56 / 0.44 | 0.90 / 0.88 |
| `still` (never moves) | 0.26 | 0.00 | 0.00 | 0.00 | 0.22 | |

**By the rule.**
- **107 holds, and 109.** The look of a thing goes with it in both encoders on real video,
  and the tokens say which way it went once it has gone half a patch or more. The step
  that moves content is designed for real video, on V-JEPA 2.1 (the larger `closer`),
  with predictions of its own and a step that is told the time and moves nothing as what
  it has to beat.
- **Its velocity comes from neither alone.** The rule said whichever of pixels and tokens
  finds the way better. Under half a patch that is the pixels (0.84 and 0.78 against
  0.27 and 0.51); over it the tokens (0.77 to 0.91 against 0.69 to 0.32).
- **108 failed, and the rendered world had said otherwise.** On real video the pixels
  about a point are wrong by more than 4 px in 0.46 of the moves of 1 to 2 patches.
  Section 20 of the design (0.54 against 0.21) was of sliding textures.
- **110 holds:** going back may say what is written into a memory. But a memory that
  changes cannot tell that it has left the thing: it calls itself sure in 0.81 to 0.90
  of the frames in which it is off it, where the first look does in 0.37 to 0.39.
- **112 failed as it was written to be able to.** `latest` loses more where the thing
  looks as at first (0.43) than where it does not (0.18): it drifts off, which is not
  forgetting. What stands without a prediction: a memory replaced by each latest look is
  the worst of all (0.41 of all frames against 0.69 for one never changed).
- **113 failed:** the velocity adds nothing to any memory here (0.00 to 0.01 everywhere).
  By the rule foreseeing is left out of the memory.
- **111 failed, on both sets, by the size asked** (read off the report files to four
  places: +0.048 on DAVIS and +0.045 on RoboTAP where 0.05 was asked). Its two other
  parts hold on both: the interval is above 0 and the gain is larger than on
  `unchanged`. So several views do gain where a thing looks otherwise and nowhere else,
  and the gain is under what was asked before the run. **By the rule the idea is not
  claimed on this evidence and the simplest memory is used**: the first look, which
  always answers. Between `unchanged` and `changed` the first look loses 0.57 (0.89 to
  0.32, foreseen) and several views get back 0.05 of it; in LeVJEPA 0.07 to 0.12 of
  0.60. Most of what is lost when a thing looks otherwise is not got back by any memory
  made of these tokens. That is of tokens no one taught to be remembered by; it says
  nothing of an encoder that is.
- **The user's ruling, the same night.** The 0.05 was a size chosen by judgement, and
  0.048 is not another result than 0.05. The line as written before the run is left
  above as it was. What is recorded as the finding is the figure: a gain of 0.045 to
  0.048, on both sets, its interval above 0, only where the thing looks otherwise. The
  idea is not called failed and **the memory stays in the long-term design, as a part
  to be trained**. Nothing more than that figure is claimed of it from frozen tokens,
  and the step below is built without it.
- None of it enters the present paper.

**Limits.** 30 videos, so the intervals are wide and one video can move a line. The third
called `changed` is by how alike the encoder's own token at the true place is to the
first: it holds turning, but also blur, shade and a thing partly covered. One square of
256 pixels. No run time was in what was pasted.

**RoboTAP, in the same evening** (265 videos, every 12th frame a start, `=== FOLLOW DONE`;
D9 at 9,000 updates and `w14` at epoch 90 read beside, in brackets where the prediction
was of another model). The two sets agree on every line.

| | Asked | V-JEPA 2.1 | LeVJEPA | D9 | `w14` | |
|---|---|---|---|---|---|---|
| 107 | `closer` 0.70 at 1 to 2 patches, both | 0.93 [0.92, 0.93] | 0.86 [0.85, 0.87] | (0.84 [0.83, 0.85]) | (0.93 [0.92, 0.93]) | met |
| 108 | pixels: way 0.92 and 0.80 | 0.79 [0.76, 0.80]; 0.67 [0.63, 0.71] | | | | **failed** |
| 109 | token: way 0.80 at 2 to 4 patches | 0.90 [0.88, 0.92] | (0.79 [0.75, 0.82]) | (0.69 [0.66, 0.73]) | (0.92 [0.90, 0.93]) | met |
| 110 | pixels: going back 0.80 | 0.94 [0.93, 0.94] | | | | met |
| 111 | `changed`, over the better of the two first looks by 0.05, more than on `unchanged` | over `fixed, foreseen` (0.301 against 0.171): **+0.045** [+0.024, +0.068]; `unchanged` +0.007 [-0.012, +0.029] | (+0.05 [+0.04, +0.06]; -0.02) | (+0.02 [+0.02, +0.04]; -0.01) | (+0.03 [+0.02, +0.05]; +0.01) | **failed**, by 0.005 |
| 112 | over `latest, foreseen`, more than on `unchanged` | +0.23 [+0.21, +0.25]; `unchanged` +0.50 [+0.47, +0.53] | (+0.14; +0.44) | (+0.05; +0.40) | (+0.23; +0.51) | **failed** |
| 113 | over `views`, after hidden, 0.02 | +0.00 [-0.00, +0.01] | (-0.00) | (-0.00) | (-0.00) | **failed** |

The memory on RoboTAP, share of frames within 16 px, `moved` / `changed` / `unchanged`
(166,735 frames a patch or more from where the point was given; 55,579 in each third).
Six frames in ten of all are of points still within 16 px of where they were given
(`still` 0.60), so `all` says little here.

| | V-JEPA 2.1 | LeVJEPA | D9 | `w14` |
|---|---|---|---|---|
| `first` | 0.45 / 0.16 / 0.79 | 0.43 / 0.19 / 0.68 | 0.25 / 0.07 / 0.49 | 0.47 / 0.16 / 0.79 |
| `fixed` | 0.58 / 0.31 / 0.82 | 0.44 / 0.19 / 0.68 | 0.32 / 0.10 / 0.56 | 0.59 / 0.32 / 0.83 |
| `latest` | 0.22 / 0.12 / 0.32 | 0.15 / 0.10 / 0.20 | 0.11 / 0.07 / 0.16 | 0.22 / 0.12 / 0.32 |
| `blended` | 0.34 / 0.18 / 0.51 | 0.24 / 0.15 / 0.34 | 0.18 / 0.09 / 0.28 | 0.33 / 0.18 / 0.49 |
| `views` | 0.59 / 0.34 / 0.82 | 0.44 / 0.23 / 0.64 | 0.33 / 0.12 / 0.55 | 0.60 / 0.35 / 0.83 |

- **Both sets say the same**, on robots at a table and on things filmed out of doors:
  the look goes with the thing; tokens find the way past half a patch and pixels under
  it; several views gain 0.05 where the thing looks otherwise and nothing where it does
  not; a memory replaced by the latest look is the worst; the velocity adds nothing.
- **`w14` follows things as well as the model it began from** (0.60 / 0.35 / 0.83
  against 0.59 / 0.34 / 0.82; way 0.92 against 0.90 at 2 to 4 patches). No prediction was
  made of it. Being taught speed has cost it nothing here.
- **D9 follows them worse than the released LeVJEPA** (0.33 / 0.12 / 0.55 against 0.44 /
  0.23 / 0.64), and its tokens of two points of one video are far more alike (0.73
  against 0.35 at 1 to 2 patches). No prediction was made of it.
- **A first look that answers only when sure does worse than one that always answers**
  on RoboTAP (`first` 0.16 on `changed`, `fixed` 0.31), and not on DAVIS (0.30, 0.34).
- **What `foreseen` could show is narrow.** A point is looked for within 2.5 patches of
  where it is foreseen, more for each frame it is lost, and few points go further than
  that in a frame; after it was hidden is where a velocity could tell, and it did not.

**Where the point followed is when the thing is lost** (read off the saved rows the same
night, no GPU, no prediction; V-JEPA 2.1, `views` / `fixed`; pixels of the 256-pixel
square from the true place):

| | frames | within 16 | 16 to 32 | 32 to 64 | over 64 | median patches from its start, frames after it |
|---|---|---|---|---|---|---|
| DAVIS, `changed` | 1,467 | 0.37 / 0.34 | 0.25 / 0.24 | 0.20 / 0.20 | 0.18 / 0.22 | 4.1, 40 |
| DAVIS, `unchanged` | 1,467 | 0.88 / 0.87 | 0.06 / 0.04 | 0.03 / 0.02 | 0.04 / 0.07 | 2.3, 24 |
| RoboTAP, `changed` | 55,579 | 0.34 / 0.31 | 0.25 / 0.20 | 0.19 / 0.20 | 0.22 / 0.29 | 5.0, 160 |
| RoboTAP, `unchanged` | 55,579 | 0.82 / 0.82 | 0.07 / 0.05 | 0.04 / 0.03 | 0.07 / 0.10 | 2.9, 116 |

- Where the thing looks otherwise a quarter of the frames are one to two patches off,
  which is on the thing or beside it, and four in ten are further than two patches,
  which is on something else.
- **The third called `changed` is also later and further from where the point was
  given** (4.1 patches and 40 frames on DAVIS where `unchanged` has 2.3 and 24), so it is
  not of the look alone. Time alone does not make the loss: of the moved frames `views`
  is on the point in 0.77, 0.64, 0.63 and 0.64 on DAVIS at up to 12, 24, 48 and more
  frames after its start, and in 0.79, 0.76, 0.72 and 0.55 on RoboTAP.

### One test for every model, scored 2026-12-25 (server, commit `609b170`, `r23-common.log`; RoboTAP, every 12th frame; nine commands, all at exit 0; nothing trained)

What was expected: §11, 2026-12-24, night. Pairs that end at the label; the token of
the frame the pair ends at. Share (1 a distance, 0 a speed) of readouts fitted at 2, 4
and 6 frames apart; D9's rows are from this command too (§11a, 2026-12-24, and stage
D).

| Clip | Meta ViT-B | `w14`, epoch 90 | LeVJEPA, released | D9 |
|---|---|---|---|---|
| 2 frames (alone) | 0.93, 0.83, 0.80 | -0.20, -0.17, +0.06 | 0.98, 0.89, 0.89 | 0.38, 0.31, 0.28 |
| 4 frames | 0.98, 0.93, 0.87 | -0.20, -0.16, +0.08 | 0.94, 0.99, 0.97 | 0.47, 0.76, 0.80 |
| 6 frames | 0.97, 0.95, 0.87 | -0.30, -0.24, +0.01 | 0.92, 0.99, 0.98 | 0.66, 0.80, 0.80 |
| 8 frames | 0.98, 0.95, 0.87 | -0.36, -0.30, -0.03 | 0.92, 1.00, 1.00 | 0.68, 0.80, 0.80 |

Sensitivity, the same order (2, 4, 6 frames apart):

| Clip | Meta ViT-B | `w14` | LeVJEPA, released | D9 |
|---|---|---|---|---|
| 2 frames (alone) | 0.51, 0.69, 0.77 | 0.57, 0.73, 0.80 | 0.59, 0.75, 0.83 | 0.56, 0.70, 0.79 |
| 4 frames | 0.72, 0.77, 0.77 | 0.70, 0.78, 0.79 | 0.84, 0.81, 0.79 | 0.81, 0.76, 0.74 |
| 6 frames | 0.73, 0.77, 0.76 | 0.72, 0.77, 0.78 | 0.83, 0.80, 0.78 | 0.80, 0.72, 0.69 |
| 8 frames | 0.73, 0.77, 0.76 | 0.73, 0.77, 0.78 | 0.83, 0.79, 0.77 | 0.77, 0.71, 0.68 |

At 1 frame apart, share: Meta 0.93, 0.95, 0.94, 0.94; `w14` -0.21, -0.25, -0.32, -0.41;
LeVJEPA 0.89, 0.81, 0.80, 0.78. Labels: 38,147 alone, 35,700, 33,344 and 31,218 at the
end of clips of 4, 6 and 8 frames. Which way, readout fitted at 6 frames, median error
at 2, 4, 6 frames apart in a clip of 4: Meta 23, 18, 18 degrees; `w14` 21, 17, 18;
LeVJEPA 16, 14, 15.

- **All three as expected.** Meta 0.80 to 0.98 (0.70 or more was written). The
  released LeVJEPA 0.89 to 1.00 (0.80 or more). `w14` -0.36 to +0.08 (0.20 or under).
- **`w14` does not go back to a distance at any length of clip**, so the model with a
  teacher has not the gap that D9 has. Read the same way, at the end of a clip of 4
  frames or more and at 4 and 6 frames apart: `w14` -0.30 to +0.08, D9 0.76 to 0.80.
  That is now said from one test. `w14` was trained on clips of 16 frames, D9 on two.
- **Not written beforehand, and said: `w14` is under 0, and further under in a longer
  clip.** At 2 frames apart -0.20, -0.20, -0.30, -0.36 for clips of 2, 4, 6 and 8
  frames; at 1 frame apart down to -0.41. At 6 frames apart, which is the 0.25 s its
  target was fixed at, it is at 0 at every length (+0.06, +0.08, +0.01, -0.03). So it
  holds a speed at the interval it was taught at and corrects too far under it, the
  more the longer the clip: at 8 frames by about as much as D9's lone token falls
  short (0.28 to 0.40). An over-correction of `w14` was on record (PROGRESS §5); that
  it grows with the length of the clip is new. No line was written for it and none is
  drawn after the fact; it is an open end of the model with a teacher.
- **The motion is kept by every model**: `w14`'s sensitivity is Meta's or over it at
  every length.
- **For prediction 121** (D10): the released LeVJEPA's sensitivities above are what
  D10's are held against, length by length.
- **Still not the same in one thing** (the user's point, §11, 2026-12-24, night,
  later): for Meta's model and `w14` the pair lies inside one token of two frames at
  every length here; for LeVJEPA and D9 it never does.
- Time, from the log: Meta and `w14` 19, 13 and 15 minutes for the three commands
  each; LeVJEPA 51, 45 and 59 minutes; 4 hours 10 minutes in all.

### The cost of D10's views, first try, 2026-12-25 (server, commit `513f27d`, `r24-cost.log`)

Two runs of 20 updates, views of 8 frames and of 16, batch 32, the encoder trained
from the first update (`--freeze 0`), a reading alongside.

- **Neither made an update: out of GPU memory at the first, 46 GB in use of 47.3.** A
  batch of 32 with a view of 8 frames (11 frames an example with the reference view
  and the later frame, where D9 has 5) does not fit while the encoder is trained. The
  longest view is the first batch, so each run said so at once (exit 1).
- **A reading of both layouts takes 759 s and 755 s** (measured, 40 videos): one every
  500 updates would be about 4 hours of a run of 9,000.
- The reading before the first update is the released model on the run's own reading:
  alone, share 0.91, 0.96, 0.85, 0.79 at 1, 2, 4 and 6 frames apart (sensitivity 0.52,
  0.59, 0.74, 0.85); at the end of a clip of 4 frames 0.74, 0.90, 0.91, 0.87 (0.67,
  0.87, 0.79, 0.82). These are what a reading on the way of D10 is held against.
- A try before it the same day ran on the commit before, since the tree on the server
  had not been moved to `513f27d`, and was refused at once; nothing is read from it.
- Next: the memory by length of view and size of batch (the entry below). Whether the
  decoder gives the same frames whatever the order asked is still to be confirmed on
  the server.

### The memory of D10's views, measured 2026-12-25 (server, commit `513f27d`, `r25-mem.log`)

Seven runs of 12 updates, one length of view each, the encoder trained from the first
update (`--freeze 0`), 32 workers, no reading; all at exit 0. The released ViT-L at
224 px, 16-bit autocast. Seconds are those of the last four updates.

| Frames of the view | Batch | Frames a batch | GPU in use, GB | held, GB | s an update |
|---|---|---|---|---|---|
| 2 | 32 | 160 | 34.3 | 35.2 | 1.95 |
| 4 | 32 | 224 | 45.9 | 46.9 | 2.88 |
| 6 | 16 | 144 | 30.9 | 31.8 | 2.09 |
| 8 | 16 | 176 | 36.8 | 37.7 | 2.71 |
| 8 | 8 | 88 | 20.6 | 21.2 | 1.52 |
| 16 | 8 | 152 | 32.7 | 33.4 | 3.13 |
| 16 | 4 | 76 | 18.7 | 19.1 | 1.76 |

- **Memory goes by the frames of a batch**: 4.5 GB and 0.184 GB a frame gives every
  row within 0.4 GB, from views of 2 frames to 16. Attention over a longer clip costs
  no more memory a frame.
- **Time goes up a little faster than the frames**: 0.050, 0.079, 0.109, 0.149 and
  0.34 s an example at 2, 4, 6, 8 and 16 frames (0.010 to 0.018 s a frame), and about
  0.35 s an update that does not go by the batch.
- **No waiting for frames** with 32 workers (0.00 s in every row; with 8 workers a
  run of D5 waited 2.5 s an update). Twelve updates after the workers had the time
  the model took to load: a longer run has to confirm it.
- **No video gave way to another** at any length: 0 too short and 0 unreadable in
  1,008 examples of views of 4 to 16 frames. On these videos a long view is not of
  narrower gaps than was drawn for.
- **The regulariser as logged goes by the size of the batch**: 3.01, 1.51, 0.76 and
  0.39 at batches of 32, 16, 8 and 4, whatever the length. Its weight is by the
  example of the batch.
- What was done with it, before any update of D10: §11, 2026-12-24, night, later,
  "The batch".

### The screen of D10 (run 2), scored 2026-12-26 at update 2,500 (server, commit `4890679`, `r26-screen.log`, `r27-read2500.log`)

D10 from D9's weights at update 9,000, 3,000 updates, batch 32 for two-frame views,
32 workers; begun 13:20 IST. Readings on RoboTAP by the run itself (40 videos, every
12th frame), pasted by the user. The server went down on 2026-12-25 in the reading at
update 2,500, just after the weights of that update were saved; the reading was made on
2026-12-26 from those weights by the same command and the same code (exit 0; only 4 and 6
frames apart were printed). Updates 2,500 to 3,000 were not trained. Share at 1, 2, 4 and
6 frames apart:

| Update | Lone token | End of a clip of 4 frames |
|---|---|---|
| 0 | 0.36, 0.40, 0.36, 0.33 | 0.31, 0.46, 0.75, 0.77 |
| 500 | 0.38, 0.40, 0.39, 0.39 | 0.33, 0.42, 0.59, 0.62 |
| 1,000 | 0.23, 0.32, 0.33, 0.30 | 0.22, 0.28, 0.43, 0.44 |
| 1,500 | 0.22, 0.32, 0.36, 0.36 | 0.23, 0.30, 0.47, 0.50 |
| 2,000 | 0.25, 0.35, 0.37, 0.35 | 0.25, 0.30, 0.44, 0.45 |
| 2,500 | -, -, 0.37, 0.35 | -, -, 0.46, 0.47 |

**124: met, read at 2,500 and not at 3,000.** At the end of a clip the share at 4 and 6
frames apart is under that at update 0 by 0.29 and 0.30 (0.20 or more was asked), and the
lone token's is over it by 0.01 and 0.02 (0.10 at most). The prediction names update
3,000, which there is not; that it is read earlier was decided before the reading at 2,500
was seen, and the readings at 1,000, 1,500 and 2,000 meet both lines too. **By the rule run
3 is begun.** What the screen does not say: it began from D9, which already had the
two-frame behaviour; run 3 begins from the released model. And the fall was over by update
1,000: 0.43 and 0.44 there, 0.46 and 0.47 at 2,500.

- Sensitivity is as at update 0 up to update 2,000 (that at 2,500 was not pasted): alone 0.49, 0.57, 0.72, 0.80; in a clip
  0.65, 0.80, 0.77, 0.78 (update 0: 0.50, 0.58, 0.72, 0.80 and 0.65, 0.82, 0.77, 0.75).
- At update 2,000, by frames of the view, rate / prediction / regulariser (updates in
  the last 50): 2 frames 0.0092 / 0.0482 / 0.3558 (8); 3: 0.0097 / 0.0557 / 0.3929
  (13); 4: 0.0135 / 0.0606 / 0.4416 (10); 6: 0.0171 / 0.0629 / 0.5379 (8); 8: 0.0202 /
  0.0738 / 0.5891 (11). The regulariser goes as 0.175 + 5.8 / B over the batches of
  32, 26, 22, 17 and 14: what a small batch leaves (the caveat of §11, "The batch";
  worked out in the design notes, §25).
- GPU: 34.3 GB in use, 47.0 held at most (of 48), with five shapes of batch.
- Readings took 758, 751, 759 and 757 s; the fifth 1,690 s while another user's ten
  processes were on the GPU. The log's 3.29 s an update at update 2,000 has three
  readings in it; without them 2.16 s (worked out from the log, not printed by it).

### Pictures of V-JEPA 2.1 and `w14`, 2026-12-28 (server, commit `566d941`, `r51-pictures.log`, on the CPU; RoboTAP and DAVIS)

Rules and what was expected: §11, 2026-12-28. Measured motion with ADJACENT frames over the true one, medians of a scene:

| Scenes drawn with seed 0 | V-JEPA 2.1 | `w14` |
|---|---|---|
| RoboTAP, 1 to 6 | 0.37, 0.24, 0.39, 0.24, 0.17, 0.37 | 1.07, 0.21, 1.51, 1.04, 0.83, 1.29 |
| DAVIS, 1 to 6 | 0.22, 0.53, 0.27, 0.47, 0.36, 0.25 | 1.05, 1.84, 1.67, 2.25, 1.73, 1.71 |

- `w14` fails on the second scene of RoboTAP as V-JEPA 2.1 does, and goes too far on five of six of DAVIS. The parkour scene that
  stood in the first figure is the best of the six for us; it is taken out.
- **What was expected of the clouds FAILED for V-JEPA 2.1.** Its cloud is 0.80, 0.87, 0.95 and 1 wide at gaps of 1, 2, 4 and 6 on
  RoboTAP and 0.81, 0.88, 0.95, 1 on DAVIS, where about the distance (0.17, 0.33, 0.67, 1) was expected. For `w14` it is met: 0.99,
  1.04, 1.05, 1 and 1.08, 1.12, 1.11, 1. The two directions of most variance hold 6 to 10%, and hardly any of the motion.
  So most of what sets a token apart from its still twin is not the motion of its point. **That picture is not used.**
- **Changed after seeing this, and said as such.** In place of it, `course`: the same points where a linear probe puts them that is
  fitted at 6 frames apart on other videos (direction, and the log of 1 and the pixels). It is the test's own way of asking, so it
  cannot show anything the scores do not; it is a picture of them. A straight line cannot give the logarithm of a length, so
  no pixels are read off it: the ring drawn is each encoder's own median at 6 frames, and what is said is how far out the points
  lie over that. Expected, from the scores: V-JEPA 2.1's points go to the
  middle as the gap shrinks, and `w14`'s do not.
- **The main figure** is all six scenes of RoboTAP in place of one of each set. The frames of DAVIS are not shown, since no page
  found names a licence for them; their six numbers are, in the appendix.

### Where a linear probe puts the points (`course`), 2026-12-28 (server, commit `c33a786`, `r54-pictures.log`)

Points of the 3,000 drawn that go 8 px or more: 2,099 in 264 videos of RoboTAP, 2,209 in 30 of DAVIS. At gaps of 1, 2, 4, 6:

| | V-JEPA 2.1 | `w14` |
|---|---|---|
| RoboTAP, distance from the middle over that at 6 (median) | 0.82, 0.88, 0.96, 1 | 0.92, 0.98, 1.04, 1 |
| RoboTAP, the part along the true direction over that at 6 | 0.70, 0.80, 0.93, 1 | 0.80, 0.89, 1.01, 1 |
| DAVIS, the part along the true direction over that at 6 | 0.79, 0.90, 1.01, 1 | 0.87, 0.93, 1.03, 1 |
| RoboTAP, direction off by (median, degrees) | 28, 24, 20, 19 | 19, 17, 14, 14 |
| DAVIS, direction off by | 44, 40, 35, 35 | 29, 26, 23, 26 |

- **What was expected FAILED.** V-JEPA 2.1's points were to go to the middle as the gap shrinks. They go to 0.70 with the scatter
  taken out, where a distance would give 0.48. So the picture is no picture of the scores, as I had written that it would be.
  A reason that fits, not tested: this probe reads mostly which way a point goes, and that does not hang on the gap.
- **Not expected, found by looking:** `w14` reads the direction better at every gap. The 95% intervals over videos are apart at
  all four gaps on RoboTAP, and on DAVIS at 1, 2 and 4. It goes into the appendix as that, and not as a sign of speed.

### D11 without covers, the final model, 2026-12-29 (server, commit `072f1ef`, `r45-d11full.log`, `r49-eval.log`; seeds 0 and 1, 9,000 updates; RoboTAP 265 videos and DAVIS 30, pairs that end at the label)

Share at 2, 4 and 6 frames apart (1 a distance, 0 a speed):

| | alone | end of 4 | end of 6 | end of 8 |
|---|---|---|---|---|
| RoboTAP, seed 0 | 0.32, 0.35, 0.33 | 0.27, 0.31, 0.28 | 0.25, 0.31, 0.30 | 0.27, 0.31, 0.29 |
| RoboTAP, seed 1 | 0.33, 0.34, 0.33 | 0.30, 0.34, 0.31 | 0.29, 0.34, 0.33 | 0.30, 0.33, 0.32 |
| DAVIS, seed 0 | 0.28, 0.32, 0.33 | 0.23, 0.25, 0.20 | 0.27, 0.24, 0.21 | 0.25, 0.23, 0.21 |
| DAVIS, seed 1 | 0.27, 0.32, 0.31 | 0.24, 0.24, 0.21 | 0.27, 0.25, 0.24 | 0.24, 0.24, 0.22 |

Tracking 61.5 on both seeds (released 57.7, D10 53.3 and 52.9).

- **153: FAILED.** Alone the mean of the seeds is that of D10 (0.33 and 0.33), where 0.05 under it was asked, and at the end of 4
  frames, probe of 2, it is 0.10 over D10's. **The readings on the way (40 videos) had D11 well under D10 at update 8,000 (0.21,
  0.28, 0.22 against 0.36, 0.36, 0.32), and I said that D11 was clearly ahead. Over all 265 videos it is not.** Why the two
  differ is not known yet; the 40 against the others is read next.
- What is better than D10: it no longer grows with the clip (0.25 to 0.35 on RoboTAP, D10 0.14 to 0.48), the seeds are within
  0.04 (D10 0.12), and tracking.
- What is worse: less motion can be read. Sensitivity is under the released model's by 0.08 at the most on RoboTAP and by **0.22** on
  DAVIS (end of 4 frames, probe of 2: 0.54 against 0.76), where D10's most was 0.14.
- **155:** tracking met (56.5 asked); its other half, following on RoboTAP, not scored.
- Not scored: 154 (gaps of 9 and 12, uneven against even), 156 (the arm has no covers).

**Where a point goes next, the LeVJEPA pair** (RoboTAP, pairs, network fitted at a gap of 4). Skill at 1, 2, 4, 6 and drawn:

| | `one` | `told` |
|---|---|---|
| released | 0.123, 0.243, 0.319, 0.230, 0.226 | 0.355, 0.352, 0.314, 0.270, 0.321 |
| D11 seed 0 | 0.206, 0.248, 0.238, 0.201, 0.220 | 0.285, 0.279, 0.236, 0.207, 0.250 |
| D11 seed 1 | 0.201, 0.245, 0.241, 0.202, 0.220 | 0.288, 0.279, 0.240, 0.210, 0.253 |

- **159: met** (`still` -0.04 on all).
- **160: met for this pair on both seeds.** The cost is lower on D11 by 0.152 [0.139, 0.165] and 0.145 [0.132, 0.157] at a gap of
  1, and by 0.034 [0.027, 0.041] and 0.033 [0.026, 0.040] at 6.
- **161: met on seed 0** (uneven clips: +0.174, +0.030, drawn +0.074 [0.066, 0.083]). Seed 1 not in.
- **162: FAILED.** `one` on D11 less `told` on the released model: -0.149 and -0.154 at 1, -0.070 and -0.068 at 6. Somebody who
  knows the gap does better with the released model, at every gap.
- **163: FAILED.** At the gap it was fitted at D11 is 0.081 and 0.077 under the released model, where 0.05 was allowed.
- DAVIS, seed 0: D11 -0.08 to -0.11 and the released model -0.03 to +0.07; the cost does not go D11's way there.

**By the rule** 160 holds on both seeds, so the section stays, with 162 and 163 in it. What it says: view agreement makes a
predictor lose less at a gap it was not fitted at, and costs skill at the one it was. A lower cost is in part that there is
less to lose.

### The 40 videos read during training against the other 225, D11, 2026-12-29 (server, `r55-d11points.log`, saved rows; RoboTAP)

Share at 2, 4 and 6 frames apart:

| | the 40 | the other 225 |
|---|---|---|
| seed 0, alone | 0.28, 0.29, 0.25 | 0.34, 0.38, 0.36 |
| seed 1, alone | 0.27, 0.25, 0.23 | 0.36, 0.38, 0.36 |
| seed 0, end of 4 | 0.17, 0.23, 0.20 | 0.31, 0.34, 0.32 |
| seed 1, end of 4 | 0.18, 0.23, 0.20 | 0.35, 0.38, 0.35 |

**The 40 flatter D11, by 0.06 to 0.17, the intervals apart in every row.** That is why the readings on the way had it well under D10,
where 147 had found no more than 0.08 for D10. No model is trained on these videos, but D11's parts and weights were settled while
looking at them, and the 40 are the first by name, so of a few kinds of scene. Which of the two it is cannot be told from this. What
follows: readings on the way are used to see whether a run is sound, and no longer to say that one model is over another; the paper
gives both numbers; and Perception Test, on which nothing was settled, weighs more.

**By how far a point goes** (probe of 6, alone): the answer changes by 1.8 and 1.9 times over gaps of 1 to 6 for points of 8 to 16 px and
by 2.0 and 2.0 for 16 to 32 (D10 1.6 and 1.8; a speed 1, a distance 6). At the end of 4 frames 1.6 to 1.9.

### The 40 videos against the other 225, every encoder, 2026-12-29 (server, `r60-review.log`, saved rows; RoboTAP)

Share, mean over the probes at 2, 4 and 6 and over pairs and the end of clips of 4:

| | V-JEPA 2.1 | `w14` | LeVJEPA | D10, seeds 0 and 1 | D11, seeds 0 and 1 |
|---|---|---|---|---|---|
| the 40 | 0.88 | -0.06 | 0.88 | 0.29, 0.30 | 0.24, 0.23 |
| the others | 0.91 | -0.11 | 0.98 | 0.27, 0.34 | 0.34, 0.36 |
| others less the 40 | +0.04 | -0.05 | +0.10 | -0.02, +0.04 | +0.10, +0.14 |

- **179: FAILED.** D11's difference (0.12) is over LeVJEPA's (0.10) by 0.03, where 0.05 was asked. By the rule: the 40 are an easier part.
- **Two things the rule does not see.** D10 has no such difference (0.01), so it is not so for every encoder, and that our choices for D11
  lean to those videos is not excluded. And 0.10 is a tenth of LeVJEPA's share and 0.12 a third of D11's. The paper says both.

### One probe for all gaps, and where the skill is lost, first part, 2026-12-29 (server, `r60-review.log`, `r49-eval.log`; RoboTAP, every 12th frame, pairs that end at the label)

Error in octaves, mean over gaps of 1, 2, 4 and 6 (interval over videos); the share at 2, 4 and 6 beside it:

| | pairs, not told | pairs, told | uneven clips of 4, not told | told the last gap | share on uneven clips |
|---|---|---|---|---|---|
| V-JEPA 2.1 | 0.705 [0.684, 0.726] | 0.593 [0.574, 0.611] | not yet | not yet | |
| `w14` | 0.579 [0.558, 0.598] | 0.570 | not yet | not yet | |
| LeVJEPA | 0.668 [0.647, 0.687] | 0.547 [0.527, 0.566] | 0.562 [0.544, 0.578] | 0.496 [0.478, 0.512] | 0.59, 0.76, 0.87 |
| D11 seed 0 | 0.595 [0.574, 0.616] | 0.589 | 0.527 [0.508, 0.546] | 0.526 | 0.12, 0.19, 0.21 |
| D11 seed 1 | 0.594 [0.573, 0.615] | 0.587 | 0.524 [0.505, 0.544] | 0.523 | 0.12, 0.19, 0.21 |

- **180: met on both seeds**, with room: 0.21 at the most where 0.45 was allowed. Uneven clips are where D11's share is lowest.
- **181: met on both:** 0.035 and 0.038 under LeVJEPA, not told either.
- **182: FAILED:** 0.031 and 0.028 over LeVJEPA told the last gap, where 0.02 was allowed. By the rule: on uneven clips too, telling the probe the last gap is better,
  and D11 gives no advantage there but that the user need not know the times.
- `w14` not told is under V-JEPA 2.1 told by 0.014, the intervals over each other. On the older pairs that start at the label it was 0.60 against 0.61.

**Skill at prediction, D10 seed 0** (seed 1 and D5, D9 not in):

| | gap of 1 | 2 | 4 (fitted) | 6 | drawn | drawn, told |
|---|---|---|---|---|---|---|
| LeVJEPA | 0.123 | 0.243 | 0.319 | 0.230 | 0.226 | 0.321 |
| D10 seed 0 | 0.228 | 0.285 | 0.285 | 0.235 | 0.256 | 0.305 |
| D11, mean of seeds | 0.204 | 0.247 | 0.240 | 0.202 | 0.220 | 0.252 |

- **187 fails on this seed:** D10 is 0.046 over D11 at a gap of 4, where 0.03 was allowed. So a good part of the skill goes at D11's own changes (looks held, agreement of raw
  tokens, longer uneven gaps), and not at the agreement that D10 has too. I had named agreement as the first suspect.
- *Not predicted:* D10 not told is over LeVJEPA not told at 1, 2, 6 and drawn, and told it is 0.016 under LeVJEPA told.

### Direction and looks of D11, D10 at prediction, 2026-12-29 (server, `r52-pictures.log`, `r49-eval.log`, both ended)

**Direction read off by, median degrees**, points of 8 px or more of the 3,000 drawn, gaps of 1, 2, 4, 6:

| | V-JEPA 2.1 | `w14` | LeVJEPA | D11 seed 0 |
|---|---|---|---|---|
| RoboTAP | 28, 24, 20, 19 | 19, 17, 14, 14 | 18, 14, 11, 11 | 26, 21, 17, 16 |
| DAVIS | 44, 40, 35, 35 | 29, 26, 23, 26 | 26, 24, 22, 21 | 51, 51, 50, 46 |

- **188: met.** D11 is off by 5 degrees more than LeVJEPA at 6 frames on RoboTAP ([15, 17] against [10, 11]) and by 25 more on DAVIS ([39, 56]
  against [17, 25]). **So what D11 lost is which way things go**, and neither the share nor the sensitivity sees that: both are of the length alone.
- **187: FAILED, both seeds.** D10 has 0.285 and 0.288 at a gap of 4, 0.047 over D11 (0.03 allowed); drawn, not told, 0.256 and 0.259 against LeVJEPA's 0.226. LeVJEPA to D10
  costs 0.03 and D10 to D11 0.05. By the rule both steps are named.
- *Seen in the pictures, no prediction:* the still tokens of D11 tell things apart far more clearly than LeVJEPA's (first three directions, 512 px; made alike for both). It goes with
  its tracking, 61.5 against 57.7. Better at things, worse at which way they go.
- Hidden test, D11 without covers at 3,000: margins 0.005 to 0.015, as the released model.

**Direction, step by step** (`r64-direction.log`; every point of 8 px or more, 28,109 of RoboTAP; saved tokens; degrees at gaps of 1, 2, 4, 6):

| LeVJEPA | D10 seed 0 | D10 seed 1 | D11 seed 0 | D11 seed 1 |
|---|---|---|---|---|
| 16.0, 12.2, 10.0, 9.7 | 17.2, 14.3, 12.9, 12.8 | 16.8, 13.5, 12.4, 12.5 | 22.4, 18.1, 16.0, 15.2 | 22.0, 18.1, 16.0, 15.4 |

At a gap of 6 it goes in two like steps, 3.0 to D10 and 2.7 more to D11; at 1 frame nearly all of it goes at D11 (1.0 and 5.2). The intervals of the three are apart at 2, 4 and 6.
D5 and D9 are not in yet. Direction is read for every model from here on, beside the share and the sensitivity.

## 12. Order and cost

| Step | GPU time | Needs |
|---|---|---|
| R1 and R2 | minutes per model (§11) | nothing new: DAVIS and the saved models |
| C0, V0, S1, S2 (§11, 2026-12-12) | minutes per model and condition | harness change; `ffmpeg` and one SA-V file inspected |
| S3 | under 1 h for all models | two downloads (AoT-CF, COCOCHAOS; CC BY-NC 4.0) |
| `w16` (proposed) | about 5 h, plus scoring | agreement; sampler change |
| R3 | about 1 h per model | one download (TAP-Vid-DAVIS) |
| B | about 1 h per model and condition | new renderers |
| Seeds for `w12`, `w9` | about 17 h and 10 h, plus scoring | – |
| ViT-L | unknown until the preflight | – |

### What moving alone is worth on real video, scored 2026-12-27 (server, commit `117e0f2`, `pointtrack-ahead --every 1 --tag davis`, on the CPU; nothing trained)

Predictions and the rule: §11, 2026-12-24, night, and "Built 2026-12-26" in it. DAVIS, 30
videos; the three at exit 0. The velocity from the 4 frames before t, up to 6 frames ahead.

| | Meta ViT-B | `w14` epoch 90 | LeVJEPA ViT-L |
|---|---|---|---|
| **Points that go 1 to 2 patches** (9,752 rows, 28 videos) | | | |
| `true`, `on` (114: 0.80) | 0.64 [0.56, 0.72] | the same | the same |
| `both`, `on` (115: 0.60) | 0.57 [0.47, 0.65] | 0.57 [0.48, 0.66] | not asked |
| `both`, `gets` (116, 131: 0.50) | 0.36 [0.21, 0.48] | 0.36 [0.21, 0.48] | 0.33 [0.18, 0.46] |
| `true`, `gets` (132: 0.70) | 0.44 [0.30, 0.56] | 0.43 [0.30, 0.56] | not asked |
| **Every point** (76,576 rows, 30 videos) | | | |
| `both` over `stays` (133: over 0) | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.03] | 0.00 [-0.01, 0.02] |
| `true` over `stays` | 0.02 [0.00, 0.04] | 0.02 [0.00, 0.04] | 0.01 [0.00, 0.03] |
| to be had | 0.08 [0.06, 0.11] | 0.08 [0.06, 0.11] | 0.06 [0.04, 0.08] |

117, `true` at 24 frames ahead, points that go 2 patches or more: `on` 0.06 [0.02, 0.12].

**117 met; 114, 115, 116, 131, 132 and 133 failed.** 115 is 0.03 under its mark, with the
mark inside its interval. The sizes say the same without the marks: over every point what
moving gains is about nothing, and with the tracks' own velocity a quarter of what there is.

**By the rule: 114 fails on DAVIS, which decides, so no step that carries by a constant
velocity is built.** 133 says so by itself.

- **It is not that the velocity cannot be found.** The one that is found gets 0.36 where the
  tracks' own gets 0.44.
- Points that move do gain (0.33 to 0.36, over 0 in the interval); it is lost again on those
  that hardly move, which are most: the middle one goes 5.7 px, and 0.81 are within a patch
  of where they were.
- The three encoders do not differ in it.
- **`true` with g of 2, as said before the run:** at 1 to 2 patches `on` 0.70 [0.63, 0.77] and
  `gets` 0.50 [0.38, 0.62] (g of 4: 0.64 and 0.44). Better, and under the marks still. A
  velocity from two frames before is over that from four at every distance ahead, so it is
  not the hand of who drew the tracks that is in the way: things change how they go.
- 117 beside the others: at 24 ahead `pixels` 0.05 and `both` 0.05. It is not the drawing.

**By how many frames ahead** (not asked beforehand; read off the saved rows on the same day; it
suggests and shows nothing). Points that go a patch or more, `gets`, g of 2, V-JEPA 2.1:

| Frames ahead | 1 | 2 | 4 | 6 |
|---|---|---|---|---|
| rows | 195 | 2,201 | 5,619 | 7,741 |
| share of all points | 0.01 | 0.10 | 0.28 | 0.42 |
| `true` | 0.73 | 0.79 [0.64, 0.90] | 0.60 [0.43, 0.71] | 0.40 [0.23, 0.52] |
| `both` | 0.50 | 0.70 [0.47, 0.85] | 0.50 [0.30, 0.65] | 0.32 [0.14, 0.46] |

`w14` the same within 0.02; LeVJEPA's `both` 0.67, 0.46 and 0.30 at 2, 4 and 6. So what moves is
foreseen well for a tenth of a second, half of it is left at a sixth, a third at a quarter.
Over every point `both` is over `stays` by 0.01 to 0.02 at 2 and 4 frames ahead with 0 inside
the interval, `true` by 0.03 to 0.05 above it (V-JEPA 2.1 and `w14`). What is asked next: §11,
2026-12-27.

### The common test by how far a point moves, scored 2026-12-27 (server, commit `a47fbdc`, `pointtrack-distance`, `r30-bydistance.log`; saved rows of RoboTAP, no encoder)

Predictions 125 to 130 and the rule: §11, 2026-12-25. Meta's V-JEPA 2.1 and the released
LeVJEPA as controls; `w14` at epoch 90; D9 at update 9,000, its lone token and the end of a
clip of 4 frames. Readout fitted at 6 frames. D10 is not in it yet (130).

**What the code says: nothing of what any of them goes by.** For all five "what it goes by is
not read", since the two controls differ in their own trends by more than was allowed: lone
token, by the point +0.09 and -0.01, by the gap +0.15 and +0.01. By the rule nothing is trained
on it, and it stays open whether D9's 0.28 to 0.38 is part way for every point.

- **125: half met.** From 8 px the controls are a distance at both steps (Meta 0.79 to 1.14,
  LeVJEPA 0.90 to 1.14). They do not agree on their trends (near 5 in 10 was given), which is
  what stops the rest.
- **126: failed.** The fastest part is under the slowest and not over it: -0.18 [-0.28, -0.10]
  and -0.40 [-0.49, -0.30].
- **127: met by its letter, and the letter was wrong.** `w14`, place 0.25 or under from 8 px at
  both steps: 0.11 to 0.21 from 2 to 4 frames, and **-0.69 to -1.00 from 4 to 6**. I asked for no
  more than 0.25 and set no lower end. It is no speed for every point there: it corrects too
  far by about as much as there was to correct.
- **128: none of (a), (b), (c) is said**; "not read" was near 4 in 10.
- **129: met.** At the end of a clip D9 is over its lone token by 0.27 to 0.48 in every part from
  8 px at both steps, no two intervals meeting: the return to a distance is at every speed.

**The same numbers as factors** (worked out from the places above, and so rough): how much the
answer for one point changes when only the frames between change, 1 to 6, the largest over the
smallest. A perfect speed 1; a perfect distance 6.

| Points that go, in 0.25 s | LeVJEPA | Meta | D9, end of a clip | D9, lone | `w14`, lone | `w14`, end of a clip |
|---|---|---|---|---|---|---|
| 8 to 16 px | 4.9 | 3.8 | 4.2 | 1.6 | 1.5 | 1.2 |
| 16 to 32 px | 6.4 | 5.5 | 4.7 | 1.9 | 1.5 | 1.3 |

- **`w14`'s share near 0 is in part two errors that cancel.** Its answer rises by 1.4 to 1.5
  times from 1 to 4 frames apart and falls back by 6. So a mean share near 0 does not say that
  the answer is even, and this factor is given beside the share from here on, D10's first.
- Not written beforehand, and no line is drawn on it.

### D10 in full (run 3), scored 2026-12-27 (server, commit `a47fbdc`, `r32-score.log`; two seeds, 9,000 updates; RoboTAP, every 12th frame, pairs that end at the label; tracking on DAVIS)

Predictions 118 to 123 and the rule: §11, D10. Share: 1 a distance, 0 a speed.

| | alone: 2, 4, 6 apart | end of 4 frames | end of 6 | end of 8 |
|---|---|---|---|---|
| D10, seed 0 | 0.36, 0.33, 0.27 | 0.14, 0.21, 0.33 | 0.18, 0.33, 0.42 | 0.23, 0.34, 0.39 |
| D10, seed 1 | 0.40, 0.38, 0.26 | 0.24, 0.30, 0.36 | 0.30, 0.43, 0.48 | 0.35, 0.44, 0.44 |
| released LeVJEPA | 0.98, 0.89, 0.89 | 0.94, 0.99, 0.97 | 0.92, 0.99, 0.98 | 0.92, 1.00, 1.00 |

Sensitivity of D10: 0.57, 0.71, 0.79 alone (seed 1: 0.57, 0.71, 0.80) and 0.76 to 0.80 at the end of
clips; the released model 0.59, 0.75, 0.83 and 0.77 to 0.84.

- **118: met on both seeds**, with little to spare on seed 1 (0.48 [0.46, 0.49] at 6 apart, end of 6
  frames, against 0.50). D9 was 0.76 to 0.80 there.
- **119: met on both.**
- **120: met on seed 0 (0.15 at the most), failed on seed 1**: at 6 frames apart 0.48 and 0.44 at the
  end of 6 and 8 frames against 0.26 alone.
- **121: met on both.** The motion is not dropped.
- **122: failed, by little.** Tracking 53.3 and 52.9 (D9 53.5, released 57.7).
- **123: failed, by little.** The seeds are up to 0.12 apart (2 frames apart, clips of 6 and 8).

**By the rule** 118, 119 and 121 hold on both seeds: the model without a teacher holds the speed at
the end of a clip. Two things are not to be read into it. The share is higher in clips of 6 and 8
frames than in clips of 4, on both seeds at 4 and 6 apart. And it is not the same as `w14`'s near 0,
which is in part two errors that cancel. It is RoboTAP alone until 144 to 146 are in.

**147: met** (saved rows, the same day). On the 225 videos that no reading on the way used the share is
within 0.08 of that on the 40 that they did, lone and at the end of 4 frames, at 4 and 6 apart. The
largest is seed 1's lone token at 6 apart, 0.28 against 0.20; the 40 made it look better there.

**130: its numbers met, its other half not told** (`pointtrack-distance`, `r36-d10points.log`; the two
controls as before). At the end of a clip of 4 frames the place from 8 px up is 0.41 and 0.44 at the
most (0.60 asked). Whether points are alike is "not told", and what the token goes by is "not read",
since the controls differ. How many times the answer changes over gaps of 1 to 6 (rough; 1 a speed, 6 a
distance):

| Points that go, in 0.25 s | D10 lone, seeds 0 and 1 | D10, end of a clip | D9 lone | D9, end of a clip | `w14`, end of a clip | LeVJEPA lone |
|---|---|---|---|---|---|---|
| 8 to 16 px | 1.6, 1.6 | 1.8, 1.9 | 1.6 | 4.2 | 1.2 | 4.9 |
| 16 to 32 px | 1.8, 1.8 | 1.9, 2.0 | 1.9 | 4.7 | 1.3 | 6.4 |
| 32 px and more | 1.5, 1.5 | 1.3, 1.4 | | | | |

No speed of point is left at a distance. From 8 to 32 px none is a whole speed either: the answer still
changes by up to twice where a speed would not change.

**D11 keeps the frozen copy** (`--looks released`): D10's tracking is under 57 on both seeds, which is
what was to decide it (`D11_DESIGN.md`, change 4).

### D10 on DAVIS, scored 2026-12-27 (server, commit `a47fbdc`, `r33-davis.log`; nine runs, all at exit 0; the common test, every frame)

Predictions 144 to 146 and the rule: §11, 2026-12-27, later. Share at 2, 4 and 6 frames apart:

| | alone | end of 4 frames | end of 6 | end of 8 |
|---|---|---|---|---|
| D10, seed 0 | 0.27, 0.27, 0.25 | 0.14, 0.22, 0.35 | 0.14, 0.28, 0.37 | 0.14, 0.27, 0.29 |
| D10, seed 1 | 0.31, 0.31, 0.32 | 0.19, 0.28, 0.38 | 0.24, 0.37, 0.43 | 0.23, 0.35, 0.35 |
| released LeVJEPA | 1.17, 1.13, 1.08 | 0.99, 1.10, 1.18 | 0.95, 1.07, 1.10 | 0.89, 0.96, 1.00 |

18,189 labels alone, 13,839, 10,046 and 6,523 at the end of clips, in 30, 30, 30 and 24 videos. The
intervals are wider than on RoboTAP: the widest of D10 that matters is 0.43 [0.37, 0.57].

- **144, 145 and 146: met on both seeds.** 146 with little to spare on seed 0 (at the end of 4 frames, 2
  apart, 0.62 against 0.76: 0.14 of the 0.15 allowed).
- **By the rule** 118, 119 and 121 hold on RoboTAP and these on DAVIS: that D10 holds the speed at the end of
  a clip is said of both sets. It is not said of video in general; for that is Perception Test, sealed.

### The cost check of D11, 2026-12-27 (server, commit `f3fabf1`, `r35-d11check.log`; 12 updates, `--freeze 0 --ramp 0`, exit 0)

- **It fits**: 37.1 GB in use at the most, 46.9 held, of 47.3. **An update takes 2.1 to 2.3 s** by the difference
  of the log's means, those with a save or a reading of the pulls aside (D10: 2.7 to 2.8 over a run).
  Tracking runs on the way. The encoder in training mode is itself in evaluation: nothing is dropped at random.
- `nan` in the log is an update of still clips by itself, for which these terms do not exist (`--log-every 1`);
  a term that is not a number ends a run.
- **Two new terms pulled over the limit** of three times D10's together (the sum of its terms in the same batch):
  what is filled in 4.3 times at the first update (1.6 and 1.8 later); looks 4.7, 4.7 and 3.5 times in still
  clips. By the rule their weights come down, **0.5 to 0.3 and 1 to 0.6**, which makes them 2.6 and 2.8 at the
  most. Raw agreement 2.4 at the most: as it was. No share, no tracking of a trained D11 has been seen.
- *Seen after, in the trial itself (update 900, 2026-12-28):* there the same terms pull far less beside D10's,
  what is filled in 0.43 times and looks 0.42 (at the old weights 0.72 and 0.70). At the released weights with a
  new head D10's own terms are small, so the check made the new ones look heavier than they are in a run. The
  weights stay as they are for this run; if tracking fails (149), the weight of looks is the first thing asked.
- **M3, the size of motion, fell to 0.64, 0.52 and 0.50 of its first in 4, 8 and 12 updates** (over the spread
  of the tokens 0.70, 0.63, 0.62). This is not the rule's reading: with 12 updates the learning rate is at its
  height at once and nothing comes in slowly, where the run has 900 updates before the encoder is trained and
  405 more to its full rate. But it is the way the review said it could go, so D10's saved weights were read by
  the same check on the same examples (`app/rate_views/motion.py`, `r40-motion-d10.log`).

**D10 loses motion too, and reads the speed well all the same.** Size of motion, 1.80 before training:

| Update | 1,000 | 2,000 | 3,000 | 5,000 | 7,000 | 9,000 |
|---|---|---|---|---|---|---|
| D10, seed 0 | 1.40 | 1.02 | 1.25 | 1.24 | 1.18 | 1.17 |
| D10, seed 1 | 1.37 | 0.99 | 1.04 | 1.23 | 1.20 | 1.15 |

It is lowest at 2,000 (0.55 of the first) and ends at 0.64. So a fall as such is not the flaw of the review, and
D11's 0.50 in the check is near what D10 comes to. **What 152 asks of D11, half of the mean of D10's seeds:
0.69 at 1,000, 0.50 at 2,000 and 0.57 at 3,000.** Under it the run is stopped and the floor is built. The
line was written before D10 was read, and it is not moved: D11 may keep half of what D10 keeps.

### Claim B asked again, scored 2026-12-28 (server, commit `57e3be0`, `r37`, `r38` and `r39-claimb-*.log`; twelve runs, nothing trained; the loops on DAVIS with `--max-videos 30`, all of its videos)

Predictions 134 to 143 and the rule: §11, 2026-12-27. RoboTAP decides 134 to 137 and 142; the others are
claimed only where both sets agree.

**Where a thing goes can be foreseen from the path it took** (2 to 4 frames ahead):

| | V-JEPA 2.1 | LeVJEPA | `w14` |
|---|---|---|---|
| 135, `gets`, points that go a patch or more: RoboTAP | 0.58 [0.54, 0.62] | 0.58 [0.54, 0.62] | 0.59 [0.54, 0.63] |
| the same, DAVIS | 0.64 [0.50, 0.76] | 0.63 [0.47, 0.74] | 0.65 [0.50, 0.76] |
| 134, over staying, every point: RoboTAP, DAVIS | +0.01, +0.04 | +0.01, +0.03 | +0.01, +0.04 |

134, 135, 136, 137 and 142 are met on all three encoders and on both sets. Over every point the gain is
small because most points do not move.

**In the simplest memory it is worth little.** `followed`, points a patch or more from where they were given,
a look every 6 frames:

| | V-JEPA 2.1: DAVIS, RoboTAP | LeVJEPA | `w14` |
|---|---|---|---|
| 138, `path` over `mirror` | +0.027, +0.002 | +0.019, -0.001 | +0.031, 0.000 |
| 139, the same where it leaps | +0.058, +0.068 | +0.014, +0.025 | +0.058, +0.042 |
| 141, `path` over `wide` | -0.027, -0.032 | -0.019, -0.023 | -0.019, -0.035 |
| 143, `wide` over plain | +0.060, +0.045 | +0.046, +0.031 | +0.054, +0.045 |

- **138: failed.** Met on DAVIS for V-JEPA 2.1 and `w14`, on RoboTAP for none. **139:** met on both sets for
  V-JEPA 2.1 alone. **140: met everywhere** (a look at every frame: foreseeing adds nothing). **141: failed
  everywhere. 143: met everywhere.**
- **By the rule.** 134 and 135 hold on V-JEPA 2.1 and on LeVJEPA, so with a teacher and without: the trained
  step (design, section 23) is built, for 2 to 4 frames ahead, with `path` as the plain rival it has to
  beat. 138 fails: no velocity is put in the memory by hand; it looks further around instead (143).
- *Not asked beforehand, and shows nothing by itself:* with a look every 12 frames (half a second) `path` is
  over `mirror` on RoboTAP on all three, +0.029, +0.014 and +0.024, no interval at 0. If foreseeing is worth
  something to a memory it is where looks are far apart.

### The screen of D11, scored 2026-12-28 (server, commit `eecc4bb`, `r41` to `r44`; seed 0, 3,000 of 9,000 updates)

Predictions 148 to 152 and the rule: §11, 2026-12-27, night.

- **149: met, 60.8** (56 asked; the released model 57.7, D10 53.3 and 52.9 at 9,000 updates). One seed, a third
  of a run: whether it lasts is not known.
- **152: met.** 1.40, 1.08, 1.10 at 1,000, 2,000 and 3,000 updates (0.69, 0.50, 0.57 asked).
- **150: met, with room.** Gaps of 9 and 12 frames 0.31 and 0.29 (0.55 asked). At the end of uneven clips 0.22 and
  0.24, under even ones (0.37, 0.34).
- **148: failed as the check was written, by less than 0.01.** Alone 0.34, 0.36, 0.34; at the end of 4 frames 0.31,
  0.37, 0.35. The check held D11's unrounded numbers against limits rounded to two places. Read next with both
  unrounded (`d11_next.py`): the line, 0.10 over the mean of D10's seeds at 3,000, is not moved.
- **151: failed, and it is under 0**: `margin` of 8 frames over 2 -0.018, 80% [-0.024, -0.013]; `shift` -0.026. A
  longer clip does not help with what is covered. (What `covers` did teach is below.)

**By the rule** 151 takes `covers` out before a full run. The fallback was that arm: tracking 60.7, motion 1.35 at
2,000 and 1.06 at 3,000. Its speed at 3,000 is held against the same exact line; if 148, 149 and 152 hold for it, it
goes on to 9,000, seed 0 and then seed 1. Written before its speed was seen. 150 is read on it again afterwards.

**148 with both sides unrounded** (`d11_next.py`): D11 is over the line by 0.006 (alone at 6 apart 0.341 against 0.336; at
the end of 4 frames at 2 apart 0.314 against 0.308): **failed.** Without `covers` it is under it everywhere, by 0.030 at the
least (0.299, 0.353, 0.304 alone; 0.278, 0.349, 0.341 at the end of 4 frames), tracking 60.7, motion 1.32, 1.35, 1.06:
148, 149 and 152 met. It goes on to 9,000 updates, two seeds (`r45`).

**What `covers` did teach** (read off M5 after the fact; 151 did not ask it). `margin` with the last frame covered, the
clip of 2 frames, 685 rows of moving points and 228 of still ones:

| | released | D10, seeds 0 and 1 | D11 | copying the last clear frame |
|---|---|---|---|---|
| moving | 0.012 | 0.017, 0.027 | **0.134 [0.110, 0.162]** | 0.124 |
| still | 0.024 | -0.001, 0.012 | **0.311 [0.207, 0.374]** | 0.572 |

With the last two frames covered, clips of 3: moving 0.106 against 0.012 and 0.025 for D10. So the token of a covered place
holds what was there when it was last clear, which neither the released model's nor D10's does. For moving points it is
what copying gives, and it says where the thing was and not where it went (`shift` at or under 0). It comes from the last
clear frame: more frames add nothing, which is what 151 asked for and why it fails.

- So "covers has not taught memory" is too much: it has taught to keep what is hidden, at its old place, and no more.
- By the rule the arm that goes on is the one without `covers`. **Beside it, and not in its stead,** the paused D11 goes on
  to 9,000 on seed 0 after the two full runs (`r48`), as the arm that shows what `covers` is worth. It is named as that
  wherever it is given.
- *Before it is read:* the arm without `covers` at 3,000 on the same rows (`r46`). If the margin is due to `covers` and not to
  the other four changes, it is 0.05 or under for moving points and 0.10 or under for still ones. (9 in 10.)

### V-JEPA 2.1 and `w14` on DAVIS by the common test, 2026-12-28 (server, commit `a47fbdc`, `r47-davis-*.log`, on the CPU)

No prediction was written: these are for the paper's table. Share at 2, 4 and 6 frames apart:

| | alone | end of 4 frames | end of 6 | end of 8 |
|---|---|---|---|---|
| V-JEPA 2.1 | 0.97, 0.93, 0.86 | 0.94, 0.92, 0.86 | 0.88, 0.93, 0.89 | 0.87, 0.91, 0.73 |
| `w14`, epoch 90 | -0.48, -0.42, -0.24 | -0.50, -0.40, -0.16 | -0.53, -0.44, -0.20 | -0.52, -0.44, -0.20 |

Every interval of `w14` ends at -0.12 or under. **On DAVIS the model with a teacher corrects too far at every pair, by up
to about half**, where on RoboTAP it was near 0 at 6 frames apart. As far from a speed as D10 is, on the other side. The
abstract of the draft said "at most 0.08", which hid it; changed the same day. Sensitivity is under V-JEPA 2.1's by 0.08 at
the most.

### Where a point goes next: V-JEPA 2.1 and `w14`, scored 2026-12-28 (server, commit `072f1ef`, `pointtrack-future`, `r50-future-*.log`, on the CPU; five starts)

Predictions 158 to 163 and the rule: §11, 2026-12-28. The LeVJEPA pair decides the paper's section and is not in yet.
RoboTAP, pairs, network fitted at a gap of 4 frames. Skill (0: no better than standing still):

| | 1 | 2 | 4 | 6 | drawn |
|---|---|---|---|---|---|
| V-JEPA 2.1, `one` | 0.123 | 0.174 | 0.205 | 0.154 | 0.162 |
| V-JEPA 2.1, `told` | 0.201 | 0.215 | 0.214 | 0.189 | 0.203 |
| `w14`, `one` | 0.310 | 0.318 | 0.302 | 0.172 | 0.275 |
| `w14`, `told` | 0.342 | 0.342 | 0.313 | 0.228 | 0.306 |
| cost, V-JEPA 2.1 | 0.079 | 0.041 | 0.008 | 0.035 | 0.040 |
| cost, `w14` | 0.033 | 0.024 | 0.011 | 0.056 | 0.031 |
| cost, V-JEPA 2.1 less `w14` | +0.046 [0.037, 0.054] | +0.017 | -0.002 | **-0.021 [-0.032, -0.009]** | +0.009 [0.005, 0.014] |
| `w14` `one` less V-JEPA 2.1 `told` | +0.108 [0.094, 0.121] | +0.103 | +0.089 | -0.017 [-0.026, -0.009] | +0.072 [0.062, 0.081] |

The last quarter second carried on gives 0.299. `still` -0.05 on both.

- **159: met** on both (`one` over `still` by 0.26 and 0.35).
- **160 for this pair: FAILED.** The cost is lower on `w14` at a gap of 1 frame and higher at 6. Both were asked.
- **162** is on D11. For this pair the difference is not within 0.05 but +0.108 at 1 and -0.017 at 6.
- *Not predicted:* **`w14` has more skill than V-JEPA 2.1 at every gap**, by 0.19, 0.14, 0.10 and 0.02, and at 1, 2, 4 and
  the drawn gap more than V-JEPA 2.1 whose network is told the gap. That is not a smaller cost; it is a better state for
  this question, at the gap it was fitted at as well.
- **A reason that fits, and is there by design:** V-JEPA's token spans two frames, 0.25 s apart at the 4 frames a second it was
  trained at, and the teacher was given that pair. So the target of a token is the teacher's feature of
  its first frame and the frame 0.25 s after that one (`app/vjepa_3/canonical.py`). For a pair k frames apart that second frame is 6 - k frames
  after the last frame the token sees. So `w14` was taught, at short gaps, to say what comes. At a gap of 6 frames
  nothing of it lies ahead, and there the lead is gone (0.172 against 0.189 told). Not tested by itself. The view
  agreement arms foretell the tokens of a later frame in another way; whether they gain is read tomorrow.
- **DAVIS decides nothing and shows little:** V-JEPA 2.1 is under 0 at every gap and `w14` between -0.02 and +0.07. `w14` is over
  V-JEPA 2.1 by 0.05 to 0.11 in every way of reading; the cost goes the other way at 1, 2 and 4.

### The trial of D13, scored 2026-12-29 (server, commit `2f53ad3`, `r63-trial.log`; seed 0, 3,000 of 9,000 updates)

RoboTAP every 12th frame and DAVIS every frame, the token last; LeVJEPA and D11 (seed 0, 9,000 updates) as scored before.

| Gap dependence, probe at 2, 4, 6 | LeVJEPA | D11 | D13 |
|---|---|---|---|
| RoboTAP, 2 frames | .98 .89 .89 | .32 .35 .33 | **.28 .26 .28** |
| RoboTAP, 4 frames | .94 .99 .97 | .27 .31 .28 | **.23 .15 .19** |
| DAVIS, 2 frames | 1.17 1.13 1.08 | .28 .32 .33 | **.24 .27 .28** |
| DAVIS, 4 frames | .99 1.10 1.18 | .23 .25 .20 | .21 .21 .26 |

| Sensitivity, the same | LeVJEPA | D11 | D13 |
|---|---|---|---|
| RoboTAP, 2 frames | .59 .75 .83 | .56 .70 .78 | .59 .75 .82 |
| RoboTAP, 4 frames | .84 .81 .79 | .76 .76 .77 | .79 .79 .79 |
| DAVIS, 2 frames | .54 .66 .68 | .44 .53 .59 | .53 .63 .65 |
| DAVIS, 4 frames | .76 .67 .63 | .54 .59 .55 | .64 .66 .63 |

| RoboTAP, pairs | 1 | 2 | 4 (fitted) | 6 | drawn |
|---|---|---|---|---|---|
| Skill, `one`: LeVJEPA | .123 | .243 | .319 | .230 | .226 |
| D11 | .206 | .248 | .238 | .201 | .220 |
| D13 | **.250** | **.311** | .319 | **.267** | **.285** |
| Skill, `told`: LeVJEPA | .355 | .352 | .314 | .270 | .321 |
| D11 | .285 | .279 | .236 | .207 | .250 |
| D13 | .341 | .344 | .315 | .272 | .317 |
| Direction off by, degrees: LeVJEPA | 16.0 | 12.2 | 10.0 | 9.7 | |
| D11 | 22.2 | 18.1 | 16.0 | 15.3 | |
| D13 | **14.3** | **11.4** | 9.7 | 9.7 | |

Tracking on DAVIS 59.6 (LeVJEPA 57.7, D11 61.5). Motion in the raw tokens at 0.90 of its first size (D11 0.65).

- **189 met** (0.273), **190 met** (0.319), **191 met** (0.605), **192 met** (lowest +0.244), **193 met** (9.7 and 14.3 degrees).
- **By the rule D13 goes on:** seed 0 from here to 9,000, seed 1 from the start, scored as D11 was. **D14 is not run**: it was for the case that D13 did not pass in full. 194 and 195 are not asked.
- Told nothing, its predictor has more skill than LeVJEPA's at gaps of 1, 2 and 6 and the same at the gap it was fitted at. Told the gap, the two are within 0.015 at every gap:
  what D11 lost is not lost here.
- What is lost: sensitivity at the end of clips of 4 frames, most with the probe fitted at 2 (0.84 to 0.79 on RoboTAP, 0.76 to 0.64 on DAVIS).
- The 40 videos read during training flatter it as they did D11: 0.15 there, 0.27 on all 265.
- One seed, a third of the updates. Nothing of it is in the paper until the two full runs are scored.
