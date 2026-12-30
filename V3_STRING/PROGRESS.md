# V-JEPA 3: progress record

Last updated: 2026-12-13.

**Name.** The method and the paper are called τ-JEPA ("tau-jepa"), decided
2026-12-09. The code keeps its `vjepa_3` paths.

This file says where the project stands, what has been measured, and what
comes next. It was reorganised on 2026-12-08; the earlier, longer record is
in git history (commit `41007a6`).

Related documents:

| File | Holds |
|---|---|
| [README.md](README.md) | how the code works, every flag, every tool |
| [G0_DESIGN.md](G0_DESIGN.md) | design of the input-format study |
| [CANONICAL_TARGETS_DESIGN.md](CANONICAL_TARGETS_DESIGN.md) | design of the next build |
| [RESEARCH_MAP.mmd](RESEARCH_MAP.mmd) | one-page map of directions and findings |
| [LADDER_AUDIT.md](LADDER_AUDIT.md) | audit of the first ladder, by finding ID |

---

## 1. Where we stand

Status on 2026-12-13. Every number is in `EVAL_PROTOCOL.md` §11a with its
line and its prediction; the paper (`paper/`) carries the same numbers.

**Goal.** Make V-JEPA 2.1 understand and encode time better. Tracking is a
secondary check, not the measure of success.

**The finding.** Meta's model sees an ordered list of frames and is never told
how far apart in time they are. It therefore encodes how far things moved
between frames (displacement), not how fast they move (velocity).

**The method (`w14`, τ-JEPA).** Time supplied; the target is a frozen copy
of Meta's encoder on two frames a fixed 0.25 s apart; a frame fed twice
keeps a one-frame target.

**What is established.**

| Claim | Test | Result | Runs |
|---|---|---|---|
| Meta's model is a displacement code | rendered speed test; R1 on real video | slope 0.71 to 0.80; R1 0.86 | 1 model |
| Time alone is not enough | `w9`: rendered; R1; R2 | 0.30 to 0.37; 0.81; 0.07 | 1 run |
| The target without time fails, as predicted | `w12`: rendered; R1 | 0.70 to 0.83; 0.71 | 1 run |
| `w14` is a speed code on rendered motion | rendered speed test | −0.16 to 0.10 over three seeds | 3 seeds |
| `w14` keeps per-frame features | tracking, three formats | mean 0.5 to 0.7 below Meta; line (1.0) passes | 3 seeds |
| `w14` is a speed code on rendered motion from one token alone | rendered speed test on two-frame clips | −0.17 to 0.09 (Meta 0.66 to 0.76; `w9` 0.52 to 0.74) | 1 run, two epochs |
| On real video a token alone is rescaled about halfway, and only with time and the canonical target together | R1 with each token fed alone | `w14` 0.58, 0.57, 0.54 (epoch 30, three seeds), 0.50 (epoch 60), 0.47 (epoch 90); Meta 1.00, `w12` 0.99, `w9` 0.99 | 1 run per model |
| The effect is the same on video played backward | V0 | slope differs by at most 0.01 | 1 run per model |
| The real-video result does not rest on the undocumented frame rate | R1, R2 on the 17 DAVIS-2016 test videos | every slope within 0.03 of all 24 videos | all 11 scored models |

**What is partial or failed (pre-registered lines).**

| Test | Line | `w14` at epoch 30 (three seeds) | At epoch 60 (one run) | At epoch 90 (same run) | Verdict |
|---|---|---|---|---|---|
| R1, conversion on real video | slope ≤ 0.20 and median reading 0.25 s at every pair | 0.24, 0.25, 0.25; median 0.167 s at three of four pairs | 0.14; median 0.167 s at two of four | 0.09; median 0.167 s at one of four | fails (slope part passes from epoch 40) |
| R2, follows a false clock | 0.80 to 1.20 | 0.52, 0.52, 0.52 | 0.64 | 0.69 | fails; flattening (gain per ten epochs +0.05, +0.03, +0.04, +0.02, +0.02, +0.01) |
| S2, decreasing clock | predicted: no change | conversion stops: slope 0.86 against 0.24 | not scored | not scored | prediction wrong; claim holds for increasing clocks only |

Tracking and the rendered test at epoch 60 are unchanged from epoch 30.
Tracking at epoch 90 is 68.5 / 68.7 / 68.7 (Meta 68.9 / 69.1 / 69.3),
inside the one point allowed. The rendered test at epoch 90, pan: slope
−0.09 to 0.01; object: −0.14 to 0.09. Unchanged.

**The curve is flattening at epoch 90** (scored 2026-12-13; protocol
§11a). R1 0.12, 0.10, 0.09 and R2 0.66, 0.68, 0.69 at epochs 70, 80,
90. What still moves is the part that uses other frames; what a token
carries by itself has nearly stopped (alone 0.58, 0.50, 0.47; clock
slope alone 0.23, 0.24, 0.25). More training of this recipe is not
expected to reach either line (our reading).

**What the real-video effect is (found 2026-12-13, no GPU).** Scored by
the place of a token in its clip, most of it is not a conversion. In the
test clip tokens start 0.25 s apart, so the frame a token needs is the
first frame of the next token, for every token but the last.

| `w14` | First token | Middle tokens | Last token (no later token) |
|---|---|---|---|
| R1 at epoch 30 (three seeds) | 0.21, 0.22, 0.21 | 0.21, 0.22, 0.22 | 0.51, 0.52, 0.52 |
| R1 at epoch 60 | 0.08 | 0.10 | 0.48 |
| R1 at epoch 90 | 0.03 | 0.06 | 0.46 |
| R2 at epoch 30 / 60 / 90 | 0.57 / 0.70 / 0.79 | 0.54 / 0.67 / 0.73 | 0.27 / 0.26 / 0.27 |

Meta shows no effect of place (0.86, 0.86, 0.88). The last token has not
moved since epoch 30: all the gain from longer training is in tokens that
can find the later frame. We had predicted a gap of 0.03 to 0.15 and it
is 0.30 to 0.38, so by the rule written beforehand the word "conversion"
is withdrawn for R1 and the claim is "the feature uses the scale of
time". The last token's 0.5 is an upper bound on rescaling proper (it
can still extrapolate from earlier tokens). `w12`'s "0.15 below Meta" is
mostly the same thing (0.70 with a later token, 0.82 without). Protocol
§11a; paper Table 3 and `sec/real.tex`.

**How much of it is rescaling (run 2026-12-13, GPU).** Each token fed
alone, two frames and their two times, so that there is nothing to look
up:

| | Meta | `w12` | `w9` | `w14` epoch 30 | `w14` epoch 60 | `w14` epoch 90 |
|---|---|---|---|---|---|---|
| Real video, R1 alone | 1.00 | 0.99 | 0.99 | 0.58 | 0.50 | 0.47 |
| Real video, R2 alone | – | – | 0.00 | 0.23 | 0.24 | 0.25 |
| Rendered slope, two frames | 0.66 to 0.76 | – | 0.52 to 0.74 | −0.17 to 0.03 | −0.12 to 0.09 | not run |

So: on rendered translation `w14` rescales fully from one token (our
prediction of 0.2 to 0.6 was wrong, in its favour). On real video a lone
token gets about halfway, which no control does at all, and which matches
the last token of a clip. The in-clip numbers (0.24, 0.14) are about half
rescaling and half a frame found in another token. "Conversion" stands
for the half that survives alone. `w9`'s rendered 0.30 to 0.37 mostly
needed the other frames. Why real video stops halfway is not explained.

Batch of 2026-12-14 (protocol §11a): the lone-token number is stable
across the three seeds at epoch 30 (0.58, 0.57, 0.54); with tokens 1/3 s
apart at epoch 90 the slope is 0.14 (`w16` 0.12); on two rendered frames
at epoch 90 the slope stays near 0 for both models (−0.11 to 0.11).

What the clip adds to a lone token (0.50 to 0.14) does not need the
exact frame: with tokens 1/3 s apart, so that no frame lies 0.25 s after
a token's first, the slope is 0.17 (0.14 with the frame, same 16
videos). It needs a frame after the wanted moment: the last token, with
only earlier frames, is no better than a token alone. So the model
interpolates between frames it can place in time and does not
extrapolate. Inside the same clips the by-place gap is unchanged, and
fed alone every place reads the same.

**Where the paper stands with a reviewer (2026-12-13).** An independent
hostile review of the draft recommended rejection, 2 of 6. Its reasons,
in its order, with what was done:

| # | Objection | State |
|---|---|---|
| 1 | The real-video claim fails our own lines, the run is unfinished, and no ceiling says whether the lines can be reached | true; e90 done 2026-12-13 (R1 0.09, R2 0.69, flattening, lines still missed); floor test not built |
| 2 | R1 is the training loss on held-out video, with the teacher as reference and as the judge of which tokens move | true; now said in the paper; only R3 answers it |
| 3 | The model may look the later frame up in the next token instead of converting | **answered 2026-12-13: it does both.** Fed alone, a token reaches R1 0.50 to 0.58 (controls 0.99 to 1.00), so about half is rescaling; the rest of the in-clip effect is the other frames. On rendered motion a lone token is rescaled fully. Reported in the paper |
| 4 | The rendered headline is narrow: untimed rows cannot pass by Prop. 1, intervals are trained ones, translation only, slope not calibrated | true; now said; B and an oracle calibration not built |
| 5 | Title, abstract and conclusion claimed more than shown | fixed in the text (below) |
| 6 | "Pre-registered" is our own editable file; later tests were written after the first results | wording fixed; the failed `w9` clock prediction (0.68 against 0.07) now reported |
| 7 | No task gains, and "released features plus log δ at the readout" does the same with no training | true; a stated limitation. **The readout half built 2026-12-21, not run**: the interval told to the readout and not to the encoder, four ways (the logarithm of the interval taken off the answer; that times a coefficient measured on other videos with no labels; one readout fitted on all four intervals with the logarithm as a free input; a readout per interval), on moving points and against still ones; `run pointtrack-told` reads the answers every run already saved (no GPU), `run pointtrack-still --joint` needs an encoder pass; predictions 17 to 24 and the rule for what the paper then says are in protocol §11; found while building: a share near 0 for the fitted offset or the told readout is arithmetic and is not counted. **The half that needs no encoder scored 2026-12-21 (§11a): on RoboTAP the released encoder with one coefficient ties `w14`.** Error in octaves at 1, 2, 4, 6 frames with the 6-frame readout: Meta as scored 1.64, 1.21, 0.66, 0.43; after the logarithm of the interval is taken off 1.16, 0.79, 0.53, 0.43; after that times a coefficient from other videos with no labels (0.63 to 0.64, leaving ±0.01 in a fold) 0.82, 0.71, 0.53, 0.43; `w14` at epoch 90 with nothing told 0.82, 0.71, 0.56, 0.41, and its three other runs 0.85 to 0.91, 0.82 to 0.87, 0.66 to 0.69. Predictions 17, 18, 19 met; 20 (Meta at least 0.05 worse than `w14` at 1 frame) failed. On DAVIS (30 videos) `w14` is 0.10 better at 1 frame, level at 2, 0.06 worse at 4. Not predicted: `w14`'s one readout is 0.07 to 0.10 octaves worse than a readout per interval at 1 to 4 frames at epoch 90 on RoboTAP (0.14 to 0.23 in the other runs), which the share does not show. **Moving against still by the readout, scored the same day:** shown 1 frame apart, a readout fitted at 1 frame separates moving from still by 0.60 octaves for Meta (0.56 with the 6-frame readout; moving ranked above still 0.75 with either), against 1.60 and 0.88 for `w14` with its 6-frame readout and nothing told; prediction 21 failed on its range (0.7 to 1.4 written), on the side against the baseline. Not predicted: `w14`'s own readout fitted at 1 frame separates by 0.46 and ranks 0.70, worse than its 6-frame readout, so what `w14` adds on still points is that a readout fitted at a long interval carries over to a short one, not something a readout can find from labels at the short one. By the rule so far: told the interval, a readout on the released encoder matches `w14` on points that move and does not tell moving from still at a short interval as `w14` does. **The joint readouts scored 2026-12-22 (§11a; Meta's ViT-B and `w14` at epoch 90, RoboTAP): the rule's third line applies and the paper is changed.** One readout fitted on the four intervals together, error at 1, 2, 4, 6 frames: not told the interval, Meta 0.86, 0.73, 0.62, 0.64 (share 0.56) and `w14` 0.73, 0.64, 0.52, 0.50 (share 0.07); told it, Meta 0.76, 0.67, 0.53, 0.48 (coefficient −0.55 to −0.49) and `w14` 0.72, 0.64, 0.52, 0.49 (−0.16 to −0.09). Moving less still shown 1 apart: Meta 0.38 not told and 0.55 told, `w14` 0.69 and 0.67. 23 met; 22 failed in one part of four (Meta not told is 0.10 worse than told at 1 frame, 0.2 written); 24 met against `w14`'s 6-frame readout (1.60) and not met against `w14`'s own told readout (0.12 under where 0.2 was written), the wording not having said which. By the rule: Meta after the fitted offset is within 0.03 of `w14` on moving points at every interval, and the best of its readouts shown 1 apart separates by 0.60 against 1.60, so both are given. Not predicted, and in the paper: `w14`'s lead on still points belongs to its 6-frame readout (its joint readouts 0.67 to 0.69 at 1 apart and 0.76 to 0.90 at 6 apart, its 1-frame readout 0.46); with nobody told the interval one readout on `w14` is 0.09 to 0.14 better than on Meta at every interval, and `w14` gains 0.01 from being told where Meta gains 0.06 to 0.16. Paper: a table of the baseline beside the point-track table, the moving-against-still paragraph names the readout, the abstract and introduction say what a told readout does, and "not compared" has left the limitations. Not run: the joint readouts on DAVIS, the controls and the other seeds. No task yet: needs U |
| 8 | Controls are single runs; seeds share initial weights; one dataset; one backbone | true |
| 9 | Missing arms: teacher shown the student's own pair; λ = 0; another δ*; flow baseline | not run |
| 10 | The conversion is a switch on the interval input, not a function of time | S2 says so for negative clocks in `w14`; **`w16` (2026-12-14) follows a decreasing clock: 80 to 87% of tokens read the scene as filmed, line met**; clocks beyond the range not run |

The same day an audit of about 367 numbers in the paper against the
records found no mistranscribed number and ten wrong statements on correct
numbers (for example "less than half of the way" for 0.75 → 0.33, and
"both miss the lines (0.20 and 0.80)" beside a slope of 0.14). All ten are
corrected. A search for prior work found nothing that makes the
identifiability argument or uses a fixed-interval target; four works are
now positioned in related work (DINO-world, RAR, Seeing Fast and Slow,
The Pulse of Motion).

**What would change the verdict, in order of value per GPU hour.**

| # | Experiment | Trains? | Cost | Built? |
|---|---|---|---|---|
| 1 | R1 and R2 by place in the clip (conversion or lookup) | no | minutes, no GPU | **done 2026-12-13: mostly lookup** |
| 2 | R1 on the DAVIS-2016 videos alone (documented frame rate) | no | minutes, no GPU | **done 2026-12-13: within 0.03** |
| 2a | R1 and R2 with each token fed alone (no other frame to use): how much is rescaling | no | minutes per model, GPU | **done 2026-12-13: about half (0.50 to 0.58)** |
| 2a′ | The rendered speed test on two-frame clips: does the rendered headline need other frames | no | minutes per model, GPU | **done 2026-12-13: no (−0.17 to 0.09)** |
| 2a″ | R1 with tokens 1/3 s apart: can the frame be interpolated | no | minutes per model, GPU | **yes** (`realvideo --stride 8`), not run |
| 2b | A training arm in which the canonical frame is never another frame of the clip | yes | about 5 h | no; after the count below, less promising: training already withheld the frame for two thirds of the tokens |
| 3 | R3: TAP-Vid-DAVIS point tracks, readout fitted at one interval and used at others | no | about 1 h per model; 1.7 GB download | no |
| 4 | A task where the unit of time matters, against Meta and against Meta plus log δ at the readout | probes only | hours to days | not designed |
| 5 | Floor: best prediction of the 0.25 s teacher feature from frozen Meta features with time | small head | hours | no |
| 6 | Rendered boundary: untrained intervals, rotation, zoom, two motions, blur; oracle calibration of the slope | no | hours | no |
| 7 | Prior check for R2: references taken from another token | no | minutes per model | no |
| 8 | C0; V0, S1, S2 at epoch 60 and 90 | no | minutes per model | yes |
| 9 | `w16` (signed spacing) | yes | about 5 h | **done 2026-12-14: its lines are met** |
| 10 | Arms: teacher on the student's own pair; λ = 0; δ* other than 0.25 s | yes | about 5 h each | no |
| 11 | Seeds for `w9` and `w12`; ViT-L | yes | days | configs exist |
| 12 | R1 and R2 on video with a known frame rate that is not DAVIS (GoPro 240 fps, every tenth frame) | no | 38 GB download; minutes per model | no |

**Compute** (protocol §11a, read 2026-12-13). `w14` takes under 10% more
wall time per update than the unchanged recipe (1.91 to 1.96 s against
1.72 to 1.89 s; 4.9 h for 9,000 updates) and the same time on the GPU.
`w11` and `w12` were about 60% slower and this is not explained; their
times are used in no claim. In the paper (`sec/time.tex`, Compute).

**Not shown.**

- Tracking is kept, not improved: no run beats Meta on it.
- That the encoder rescales real motion fully. A token fed alone gets
  halfway (R1 0.50); the rest of the in-clip effect is a frame found in a
  neighbouring token by its time.
- No task is shown to benefit from a code of speed.
- The real-video test uses the teacher's features as its reference. A
  test against labels neither we nor the teacher made (R3) is not built;
  its point-track file was read on 2026-12-14 (30 videos, 23,515 labels
  0.25 s apart).
- Compression added at test time changes nothing (C0, 2026-12-14: R1
  within 0.02 on five H.264 copies). What the source footage of DAVIS
  went through at capture, and what training on compressed video taught
  the model (S3), are not measured.
- `w12` and `w9` are one run each. Only ViT-B has been trained.
- Training from random weights, without Meta's teacher, is untried.

**Finished and scored 2026-12-13.** `w14-warm-canonical-instant-e90`:
the epoch-60 run continued unchanged to epoch 90. R1 0.09 (predicted
0.10 to 0.12), R2 0.69 (predicted 0.70 to 0.76; under 0.70 was to be
read as flattening), neither line met as predicted. By place: last token
R1 0.46, R2 0.27 (predicted 0.46 to 0.50, 0.24 to 0.28); middle tokens
R1 0.06, R2 0.73 (predicted 0.07 to 0.09, 0.69 to 0.74). Alone: R1 0.47,
R2 0.25 (predicted 0.44 to 0.50, 0.22 to 0.27). Tracking within 0.6 of
Meta.

**`w16-warm-canonical-signed-e90`, finished and scored 2026-12-14**
(protocol §11a). The epoch-60 weights continued to epoch 90 with half of
the free clips shown backward with their true times. Control: the run
above.

| At epoch 90 | `w16` | Control (`w14`) | Line |
|---|---|---|---|
| Backward clock: tokens reading the scene as filmed, four pairs | 87, 86, 84, 80% | 5, 23, 6, 2% (slope as shown 0.87) | ≥ 80% at every pair: **met** |
| Slope among those | −0.03 | – | ≤ 0.20: **met** |
| R1, R2 (forward clock, in a clip) | 0.08, 0.71 | 0.09, 0.69 | R1 within 0.03: **met** |
| Tracking F0 / F3 / F5 | 68.4 / 69.1 / 69.3 | 68.5 / 68.7 / 68.7 | within 1 point: **met** |
| Token fed alone, R1, R2 | 0.52, 0.14 | 0.47, 0.25 | none; R2 predicted 0.22 to 0.27, **wrong** |
| Rendered slope, pan; object | −0.06 to 0.02; −0.07 to 0.12 | −0.09 to 0.01; −0.14 to 0.09 | none |

I predicted the backward-clock line would not be met and R1 would be
0.12 to 0.15; both wrong, in the run's favour. The cost is in what a
token carries by itself (clock slope alone 0.25 to 0.14). The test cannot
tell the sign inside a token from the sign of the spacing between tokens.
One run. The control scored at the same epoch still fails under a
backward clock, so the difference is the reversed clips. Nothing is
training now.

**Tests, by state.**

| Test | What it answers | State | Needs |
|---|---|---|---|
| R1, R2 at epochs 70, 80, 90 | does the curve flatten; does the last token stay at 0.5 | waiting for the run | scoring, minutes, then `reanalyse` (places are saved by new runs) |
| `w16`, signed spacing | does the code hold for a clock of either sign | built and independently reviewed 2026-12-13 (protocol §11; README §9.17): no defect in the sampler or the loss; the first launch recipe was wrong and is replaced; 13 test gaps closed. **Run 2026-12-13/14: all four lines met at epoch 90** (direction share under a decreasing clock 87, 86, 84, 80%; R1 0.08 against 0.09; tracking 68.4 / 69.1 / 69.3). Alone, R2 falls to 0.14 (control 0.25). The pass shows the direction of the clock across the clip, not the sign inside a token | – |
| V0, S1, S2 at epoch 60 | is the sign result the same after more training | not run | minutes |
| C0, compression control | does R1 change on frames that went through a video codec | **done 2026-12-14**: five H.264 copies, five models; every R1 within 0.02 and every R2 within 0.01 of the image files; forward and backward coding within 0.01 | about 25 GB of disk, minutes per model |
| S3, forward against backward probes | does the method add or remove a direction cue | built, not run | two downloads (AoT-CF, COCOCHAOS) |
| R1, R2 by place in the clip | does the model convert, or look the frame up in the next token | **run 2026-12-13 on all 11 models: mostly lookup** (above; protocol §11a) | – |
| R1 on DAVIS-2016 videos only | does the result rest on the 24 fps assumption | **run 2026-12-13: no; every slope within 0.03** | – |
| T1: R1, R2 with each token fed alone | how much of the effect is rescaling of what the token shows | **run 2026-12-13: about half** (above; protocol §11a). The same at every place in the clip (0.60, 0.57, 0.57; 0.54, 0.50, 0.50) | – |
| T2: R1 with tokens 1/3 s apart | can the model interpolate a frame it is not shown | **run 2026-12-13: mostly yes.** `w14` 0.30 and 0.17 against 0.25 and 0.14 with the frame present, same 16 videos (Meta 0.86 both; `w12` 0.60 against 0.71). Exact readings of 0.25 s fall from 24 to 29% to 17 to 18% | – |
| T3: rendered speed test on two frames | does the rendered headline hold for one token | **run 2026-12-13: yes** | – |
| T4: places inside the clips that have a last token | is the by-place gap an effect of which clips are scored | **run 2026-12-13: no; middle tokens within 0.01 inside the same clips** | – |
| T5: how often training offered the frame | did training let the model look the frame up | **run locally 2026-12-13: for 33% of the tokens of free clips that need one; 10% more can interpolate; 57% cannot** | – |
| R3, human point tracks | the same claim against labels the teacher did not make | built 2026-12-14 (`run pointtrack`) and changed after an independent review (the slope is reported with the readout's sensitivity and their ratio; readouts per place; first-frame feature subtracted); design and predictions in protocol §11. **Meta scored 2026-12-14**: readable (18,184 labels; error 0.63 against 1.09 for the mean); a lone token is a displacement code (share 0.84 to 1.03); in a clip its share is 0.25 to 0.45, so the clip layout is inconclusive for every model. **All six scored 2026-12-14**: lone-token share −0.34 to −0.15 for `w14` (epoch 30 and 90) and `w16`, against 0.72 to 1.03 for Meta, `w12`, `w9`, at the same sensitivity and error; predicted 0.20 to 0.60. Both checks done: the readouts hold at the other pairs (`w14` 0.76 with the 6-frame readout at 1 frame, 0.73 with its own; Meta 1.41 and 0.84), and the references read off the annotations put a perfect displacement code at 0.98 to 1.17 and a perfect rescaler at −0.02, so `w14` sits at −0.26 to −0.13 on a scale where Meta is at 0.86 to 0.91. Three seeds at epoch 30 (−0.41 to −0.15) and epochs 30, 60, 90 of one seed agree. Unexplained: the overshoot below 0, present in every run; `w16` loses direction at short pairs. **False clock on lone tokens** (same frames, times multiplied by a dial), scored 2026-12-15: clock share of `w14` at epoch 90 is 0.99, 1.05, 1.60, 2.00 at pairs of 1, 2, 4, 6 frames (`w9` 0.04 to 0.32), so a lone token converts by its clock; the reading of that run (too strong near 0.25 s; the frames a displacement code and nothing else) is corrected by the next. **Every time from 1 to 6 frames told to every pair, scored 2026-12-15** on six models (`w14` epoch 90 and 30, seeds 1239 and 2239, `w16`, `w9`; results in §11a): over all six times the clock share of `w14` is 0.99 to 1.31 (four runs), of `w9` 0.16 to 0.22, so the conversion by the clock stands over the whole range. It is not exact and depends on the frames shown: the pair of 1 frame follows the logarithm of the time (0.97 to 1.19 per step at epoch 90), the pair of 6 frames moves about evenly per frame told (0.60 of exact from 1 to 2 frames, 2.9 times from 5 to 6). No jump at 0.25 s: the answer told 5 frames lies 0.47 to 0.56 of the way from 4 to 6. Exact split of the pair share: frames 0.68 to 1.03 minus clock 0.99 to 1.31; the other order gives frames 0.82 to 1.08; the two differ by −0.37 at the pair of 1 frame (interval leaves out 0), so the sentence on rebuilt slopes is withdrawn from the paper. `w16` with a direction readout of its own is at chance at 1 and 2 frames (93, 94 degrees): the direction is gone there. Over 10 other partitions the pair share of `w14` is at most −0.11 everywhere; frame shares at short pairs range up to 0.24 wide (0.27 for `w16`), and the partition scored is at an end of the range in several numbers. Predictions failed: one response whatever the pair (wrong), frame share 0.85 to 1.20 at every pair (fails at 1 frame one way, at 6 the other), `w16` direction 35 to 55 degrees (wrong). Open: why the response depends on the frames; why `w16` loses direction. **Three checks after a second outside review (2026-12-15, designs and predictions in §11, none run):** (1) built, no GPU: the response to the clock split by how far the point moves, from the rows the grid saved (`run pointtrack-rows`), the fastest third less the slowest taken inside folds; (2) built: a clip that ends at the token, 8 frames at an even rate of 24 / k frames per second, nothing later than the token's second frame and no spacing fixed at 0.25 s (`run pointtrack --layouts past`), which replaces the clip with real spacing that was to be agreed; (3) not built: the lone-token test on RoboTAP (265 real robot videos, same file format, frame rate not stated at the source), which starts with a download and a description of the file. The review's two claims about V-JEPA-LM and V-JEPA 2.1 are not in those papers (both read); V-JEPA-LM is cited in related work for what it does measure. **Check 1 scored 2026-12-15 (§11a):** inside a pair, where the readout is one, the response differs between slow and fast points at every pair in all four runs of `w14` (fastest less slowest over all times at epoch 90: +0.73, +0.41, −0.12, −0.48; I had predicted above 0 everywhere). Arranged by the move between the two frames shown (after the run), the twelve cells lie near one curve whichever pair they come from: 0.64 at 1 px, about exact at 2 px, 1.23 to 1.39 from 4 to 11 px, 0.84 at 34 px; cells of different pairs showing the same move agree within 0.08. So the dependence on the pair is a dependence on the displacement shown; why is not known. **Check 2 scored 2026-12-15 (§11a):** the token last in a clip of 8 frames at an even rate, nothing later than its second frame, 6,526 labels in 24 videos. Share at 1, 2, 4, 6 frames: Meta 0.77, 0.90, 0.80, 0.69; `w14` epoch 90 −0.50, −0.47, −0.43, −0.16 (three other runs and `w16` −0.46 to −0.40 and −0.14 to −0.12); every interval of `w14` and `w16` below −0.09, ten other partitions the same. By the rule written before the run the token of `w14` is not a displacement code in a clip either. My range for `w14` (−0.40 to +0.30) is missed at 1, 2, 4 frames on the stronger side. Not predicted: the controls fall between (`w12` 0.37 to 0.62, `w9` 0.12 to 0.52, where alone they were 0.72 to 0.86); no false clock has been told in this layout, so why is not known. `w16` keeps the direction in this clip (35, 33 degrees). Check 3 (RoboTAP, 265 robot videos): downloaded and described 2026-12-15; frame rate not stated anywhere, so it is run in frames at a nominal 24 a second; unpacking and a label stride built; first step is the two references that no model enters, with predictions on record. **References scored 2026-12-15:** 39,903 labels in 265 videos at every 12th frame; a perfect displacement code scores 1.35, 1.14, 1.01, 1.05 and a perfect rescaling 0.04 to 0.06, so the test separates the two on these videos; the pair of 1 frame is outside the bound I set (1.30) and will be reported but not counted. **Check 3 scored 2026-12-16 (§11a): the DAVIS result holds on RoboTAP.** Lone token, share at 2, 4, 6 frames: Meta 0.98, 0.84, 0.81; `w12` 0.90, 0.79, 0.74; `w9` 0.77, 0.68, 0.67; `w14` epoch 90 −0.17, −0.10, +0.10 (three other runs −0.25 to −0.01; `w16` −0.15 to +0.08); intervals apart by 0.54 or more. At the end of a clip: Meta 1.02, 0.91, 0.85; `w14` −0.20 to +0.02. Of the controls only the timed one falls in a clip here (`w9` 0.55 to 0.62; `w12` 0.76 to 0.91), which corrects the DAVIS reading. The predictions for this step were written before the run and pushed only with its results. False clock on RoboTAP not run. **Figure, 2026-12-16:** one frame of each set of videos drawn by seed 0 (`run pointtrack-figure`; DAVIS `parkour` frame 58, RoboTAP `shoe_black-sawyer_camera2` frame 180): the annotated points, the two inputs overlaid, and on every patch the readout's answer from frames 1 apart over its answer from 6 apart; at the points Meta 0.31 and 0.34, `w14` 1.35 and 1.09; in the paper as `fig:tracks`; an illustration, one frame per set; the data files with the frames are not in the repository. **Check 4, moving against still (built and scored 2026-12-16, §11a): all six predictions met and the rule for the claim holds on RoboTAP.** `run pointtrack-still`; the test's readouts, fitted at 6 frames on moving points only, also answer 56,705 points that do not move (under 0.5 px in every frame shown) and every token with its first frame twice. Separation of moving from still, octaves, shown 6 apart: 1.75 to 1.86 for every model. Shown 1 apart: Meta 0.56 (change −1.23 [−1.26, −1.20]), `w12` 0.57, `w9` 0.68; `w14` epoch 90 1.60 (−0.26 [−0.29, −0.22]), seed 1239 1.78 (−0.05). Moving ranked above still at 1 apart: Meta 0.75, `w14` 0.88 and 0.89; at 6 apart 0.94 for all. With the first frame twice the separation is 0.01 to 0.06 for every model, so it is not the look of the patch. Inside the 2,098 points that both move and rest the change is −1.03 for Meta and −0.40, −0.31 for `w14`: 60 to 70% of the dependence gone, not all. Both controls stand with Meta. DAVIS has still points in 7 videos only, under the 10 the rule asks: given, not read. In the paper as the paragraph "Moving against still". **Two other released encoders, scored 2026-12-17** (predictions pushed first; five of six met, the missed one being that LeVJEPA would be read less well): Meta's ViT-L is as ViT-B (share 0.82 to 0.98 alone on RoboTAP, 0.81 to 0.93 on DAVIS), and LeVJEPA's ViT-L, trained without a teacher, is a displacement code alone and in a clip on both sets (0.91 to 1.17) and loses all of its moving-against-still separation at 1 frame apart (0.05 of 1.69 octaves). In the paper as two rows of the point-track table and the paragraph "Two other released encoders". **Paper, 2026-12-15:** after a third outside review (form, not content) the main paper was cut from about 15,700 to about 6,800 words for the 8-page limit, with one definition of the slopes, the split as an identity, and tables for the reading against the teacher and for the point-track test; the long text is kept verbatim in `paper/supp/` as the supplement. Not compiled. Still to decide: a frozen probe on SSv2 at several frame spacings | one download (TAP-Vid-DAVIS, 1.7 GB, a pickle: needs a restricted loader); readout |
| Floor test (linear readout from Meta's features to the 0.25 s target) | how much of the shortfall is information the clip does not hold | proposed, not built | agreement |
| B, where it stops working (rendered) | boundary of the claim | not built | new renderers |
| Seeds for `w12`, `w9` | controls replicated | not run | about 27 h |
| ViT-L | scale | not run | memory check first |
| U, usefulness | a task that gains | not designed | – |

**Paper** (`paper/`, ICCV style, not compiled here: no LaTeX on this
machine). Sections: introduction, related work, method and rendered
results (`sec/time.tex`), real video (`sec/real.tex`), limitations and
conclusion. No blank numbers. Checked on 2026-12-13 by four independent
passes:

- Bibliography: every entry against a source page (five corrected); ten
  entries added the same day, each read on its arXiv page. 28 entries.
- Statements about cited work: three substantive errors corrected (the
  two probes of the arrow-of-time paper; DAVIS's frame rate, which is
  documented for its 2016 sequences only; "free of the compression
  shortcut", which does not hold for DAVIS).
- Numbers: about 367 against the records; ten wrong statements corrected.
- Hostile review: title changed ("the scale of time", not "absolute
  time"); abstract, introduction and conclusion cut back; Prop. 1 stated
  for c ≠ 0 with its limits on real video; Prop. 2 given its missing
  assumptions and presented as a reason, not a prediction; the anchor term
  and the training settings added; nine limitations added (the test is
  the training objective; conversion or lookup (answered the same day:
  mostly lookup, now Table 3 and two paragraphs of `sec/real.tex`, and
  in the abstract, introduction and conclusion); a prior for the clock
  test; the rendered test is narrow; speed is in pixels; the readout
  baseline; frames fed twice; ceiling unknown; sample leans to slow
  video).

Done 2026-12-13: the figure of R1 and R2 over training
(`paper/fig/training.pdf`, made by `make_fig_training.py`). Done
2026-12-14 (`make_fig_tests.py`): `tests.pdf` (what is tested: the speed
test, the reading, what a token can see), `clocks.pdf` (true, false and
backward clock), `readings.pdf` (share of tokens per reading at epoch
90; protocol §11a). A 55-second animation of the problem and the method:
`media/tau_jepa_explainer.mp4`, made by `media/make_explainer.py`
(schematic; its last card carries the numbers of 2026-12-14 and has to
be re-rendered when they change). Open in the
paper: a figure of the method; the hit rate as a column of Table 2; the results
of the tests above as they come; Perazzi et al. 2016 to be opened to
confirm it states 24 fps; ECCV 2026 volume and pages for two entries.

**Standing rule.** A result goes into the protocol, this file and the
paper in the same pass.

**Later, not started.** Training from random weights with time as an
input and without Meta's teacher (section 6.1); architecture changes
(second paper).

---

## 2. The path here

| Phase | Question | Outcome |
|---|---|---|
| First ladder (Nov 24 to 27) | Do architecture changes help, from scratch? | Nothing established. The from-scratch screen is too weak (35 against Meta's 69). |
| Time-focused masking (Nov 27 to Dec 4) | Does changing what is hidden help? | Nothing established. Weighted targets repaired a problem of their own making and did not beat the control. |
| Validity review (Nov 29) | Can our tests see what we want? | No. One seed pair cannot rank arms, frame-mode tracking cannot see time, clip mode was a defective format. |
| G0 (Dec 4 to 7) | What does Meta's model do with time? | It encodes displacement, cannot tell the frame spacing, and the clip-mode tracking loss was caused by the test. |
| G1 (Dec 7 to 8) | Does supplying time change the code? | Yes, more than half-way to a velocity code, with tracking largely kept. |
| G1b (Dec 8 to 11) | Can the loss be made to need absolute time? | Yes. `w11` reached a velocity code and lost tracking; `w14` keeps both. |

---

## 3. Results that matter now

### 3.1 G1: time as an input

Arms, all starting from Meta's ViT-B, 9,000 updates.

| Arm | Frame spacing | Time supplied | Anchor |
|---|---|---|---|
| `w10-warm-anchored` | fixed | no | yes |
| `w8-warm-varied` | varied | no | yes |
| `w9-warm-varied-timed` | varied | yes | yes |

**Velocity test** (`velocity`, 40 test scenes). A readout of log2 speed is
fitted at one frame spacing and used at the others. The slope of its error
against the change of spacing is 0 for a velocity code and 1 for a
displacement code. Always answering the mean is off by 1.50 octaves.

| Model | Slope, pan | Slope, object | Error at the fitted spacing | Fitted at 1/4 s, used at 1/24 s | Fitted at 1/24 s, used at 1/4 s |
|---|---|---|---|---|---|
| Meta ViT-B | 0.72 to 0.79 | 0.71 to 0.80 | 0.30 to 0.49 | 1.89 | 2.11 |
| `w10-warm-anchored` | 0.72 to 0.79 | 0.70 to 0.80 | 0.30 to 0.49 | 1.89 | 2.11 |
| `w9-warm-varied-timed` | 0.30 to 0.34 | 0.30 to 0.37 | 0.28 to 0.41 | 0.95 | 0.92 |
| `w8-warm-varied` | 0.73 to 0.79 | 0.69 to 0.80 | 0.30 to 0.48 | 1.90 | 2.09 |
| `x1-timed-positions-only` | 0.34 to 0.36 | 0.38 to 0.45 | 0.30 to 0.41 | 1.02 | 1.03 |
| `x2-timed-embedding-only` | 0.73 to 0.75 | 0.66 to 0.72 | 0.30 to 0.46 | 1.89 | 2.02 |
| `x3-timed-whole-steps` | 0.31 to 0.35 | 0.32 to 0.34 | 0.27 to 0.38 | 0.91 | 0.88 |
| `w11-warm-canonical-timed` | −0.03 to 0.06 | 0.02 to 0.18 | 0.31 to 0.36 | 0.51 | 0.47 |
| `w12-warm-canonical` | 0.70 to 0.83 | 0.74 to 0.81 | 0.34 to 0.60 | 1.82 | 2.20 |
| `w13-warm-canonical-fixed` | 0.73 to 0.83 | 0.74 to 0.81 | 0.31 to 0.47 | 1.90 | 2.25 |
| `w14-warm-canonical-instant` | −0.14 to −0.01 | −0.07 to 0.10 | 0.31 to 0.35 | 0.43 | 0.45 |

Errors are in octaves (1 octave is a factor of 2), pan family. A pure reader
of displacement would be off by 2.58 at the extremes. Each slope's interval
over scenes is about ±0.01.

**Tracking** (DAVIS 2017 val, J&F). F0 is one frame at a time; F3 and F5 give
the model several frames in the corrected format (section 3.2).

| Model | F0 | F3 | F5 |
|---|---|---|---|
| Meta ViT-B | 68.9 | 69.1 | 69.3 |
| `w0-warm-control` (no anchor) | 66.0 | – | – |
| `w10-warm-anchored` | 68.9 | 69.2 | 69.0 |
| `w9-warm-varied-timed` | 67.8 | 67.5 | 67.6 |
| `w8-warm-varied` | 68.4 | 68.9 | 69.1 |
| `x1-timed-positions-only` | 67.4 | 67.8 | 67.9 |
| `x2-timed-embedding-only` | 68.2 | 68.1 | 68.3 |
| `x3-timed-whole-steps` | 66.2 | 66.2 | 66.2 |
| `w11-warm-canonical-timed` | 62.5 | 50.0 | 54.4 |
| `w12-warm-canonical` | 67.2 | 67.2 | 67.2 |
| `w13-warm-canonical-fixed` | 68.7 | 68.5 | 68.7 |
| `w14-warm-canonical-instant` | 68.4 | 68.3 | 68.7 |

**Reading (2026-12-10, all runs).**

- `w11` is a velocity code by the standing test: slope near 0 for every
  fitted spacing in both directions, and the error at the fitted spacing
  (0.31 to 0.36) equals Meta's. Fitted at 1/4 s and used at 1/24 s it is off
  by 0.51 octaves, against 1.89 for Meta and 0.95 for `w9`. The object family
  is not fully there (up to 0.18).
- `w12` shows the supplied time is necessary: same targets, no time, slope
  0.70 to 0.83. Its error at the fitted spacing is a little worse (up to
  0.60), as averaging the target over unknown spacings would give.
- `w13` shows the target alone changes nothing on Meta's own frames: slope
  and tracking both stay at Meta's.
- Which input did the work (`x1`, `x2`): the token times in the rotary
  encoding. Alone they give 0.34 to 0.36 (pan) and 0.38 to 0.45 (object);
  the interval embedding alone gives 0.73 to 0.75, no change. Both together
  (`w9`) are a little better than times alone on the object family.
- Hiding whole moments (`x3`) does not lower the slope (0.31 to 0.35) and
  costs 1.6 points of tracking against `w9`.
- Tracking: see section 5.1.

**Reading (earlier runs).**

- Supplying time moved the encoder most of the way to a velocity code: slope
  0.75 to 0.32, in both test families, for every fitted spacing, in both
  directions. The cross-spacing error halves; the error at the fitted spacing
  is unchanged.
- The frame spacing can be read from `w9`'s tokens (0.5 octave against 1.4
  for the mean, at 1/24 s) and not from Meta's.
- Displacement itself is slightly less readable in `w9` (0.47 against 0.40
  octave at 1/4 s), as a move from displacement toward velocity would give.
- It is not complete: 0.32, not 0. The training task needs only ratios of
  intervals (section 4.1).
- Meta's slope is 0.75, not 1, because the readout's answers are compressed
  toward the mean. 0.75 is what a displacement code measures on this test.
- The anchor holds the model: `w10` scores 68.9 and equals Meta's model on
  every velocity number. With fixed spacing every clip is anchored, so the
  anchor nearly pins the encoder; this shows the slide can be stopped, not
  that the model can learn freely under it. `w9`, anchored on a quarter of
  its clips, both changed and kept most of its tracking.
- Cost in tracking for `w9`: 1.1 to 1.7 points.

**Limits.** One training run per arm. The test uses rendered translations
without motion blur. `w8` settles where the gain comes from: with varied
spacing but no supplied time its slope is 0.69 to 0.80, the same as Meta's
model, so the whole drop to 0.30 to 0.37 in `w9` comes from supplying time.

### 3.2 G0: what Meta's model does with time

Meta's released ViT-B, nothing trained. Design: `G0_DESIGN.md`.

**A. The tubelet** (a token made of two frames). A token is
`Ws(xa + xb) + Wd(xa − xb)`: an average of the two frames plus their
difference.

| Quantity | Value |
|---|---|
| Size of the difference filter against the average filter | 0.69 (per channel 0.56 / 0.69 / 0.79) |
| Cosine between the two frames' filters | 0.44 |
| Variance of the difference term against the average term, real video | 0.20 at 24 fps, 0.34, 0.47, 0.68 at the trained spacing, 0.90 at twice that |
| Same, for one frame fed twice | exactly 0 |
| Image tokenizer against the video one on a still frame | cosine 0.71, norm ratio 0.70 |

**B. Is motion readable from one token?** Direction error in degrees, chance
90. "Real pairs" are consecutive frames; "duplicated pairs" feed each frame
twice, which removes the within-token difference.

| Displacement, px per frame | Pan, real | Pan, duplicated | Object, real | Object, duplicated |
|---|---|---|---|---|
| 0.25 | 41.7 | 76.1 | 32.0 | 73.7 |
| 0.5 | 28.3 | 52.3 | 23.8 | 51.0 |
| 1 | 20.7 | 30.9 | 20.4 | 33.7 |
| 2 | 16.8 | 21.9 | 18.7 | 24.1 |
| 4 | 13.1 | 16.4 | 15.5 | 21.3 |
| 8 | 10.7 | 14.7 | 12.7 | 18.8 |
| 16 | 9.3 | 13.0 | 10.0 | 15.6 |
| 32 | 8.7 | 11.4 | 10.4 | 17.1 |

- Direction is readable over the whole range, with no upper limit found.
  Reversing the clip turns the answer by 180°.
- Size of the displacement: readable to 0.37 to 0.76 octaves. Moving or
  still: AUC 0.96 at 0.25 px, at least 0.99 from 0.5 px.
- Below about 1 px the within-token difference carries the signal; above
  2 px, attention between tokens does.
- At the patch-embedding output nothing is readable linearly.

**C1. Can the model tell the frame spacing?** 200 training videos sampled at
five strides; chance is 20%.

| Features | Accuracy | Error in log2 stride, octaves |
|---|---|---|
| raw pixel differences | 37.3% [32.0, 43.0] | 0.88 |
| frames encoded one by one | 20.7% [18.3, 23.0] | 1.07 (mean: 1.07) |
| each frame fed twice | 42.3% [36.7, 48.3] | 0.78 |
| clip as sampled | 44.0% [39.0, 49.0] | 0.76 |

No better than raw pixel differences. The spacing has to be supplied.

**C2. Tracking under different ways of feeding the same frames.**

| Format | ViT-B | ViT-L | Fed as |
|---|---|---|---|
| F0 | 68.9 | 70.8 | one frame, fed twice (frame mode) |
| F1 | 68.9 | – | one frame through the image tokenizer |
| F2 | 62.3 | 63.6 | 16 consecutive frames, real pairs (the old clip mode) |
| F3 | 69.1 | 71.6 | 8 consecutive frames, each fed twice |
| F4 | 67.6 | – | F3, temporal positions rescaled |
| F5 | 69.3 | 71.2 | 8 frames around each frame, each fed twice |
| F6 | 68.5 | – | F5, temporal positions rescaled |
| F7 | 38.0 | – | tokens 0.5 s apart, real pairs 0.25 s apart |
| F8 | 68.1 | – | tokens 0.5 s apart, each frame fed twice |

| Contrast | ViT-B [95% over videos] | ViT-L |
|---|---|---|
| F3 − F2: one feature per frame against one per two frames | +6.8 [+4.4, +9.6] | +7.9 [+5.9, +10.1] |
| F5 − F3: window per frame against block windows | +0.2 [−1.7, +1.9] | −0.3 [−1.4, +0.6] |
| F4 − F3 and F6 − F5: rescaled positions | −1.5 [−4.0, +0.7], −0.7 [−2.0, +0.6] | – |
| F8 − F5: context at the trained spacing | −1.2 [−2.5, +0.1] | – |
| F7 − F8: a real pair at the trained spacing | −30.1 [−34.4, −26.4] | – |
| F1 − F0: image tokenizer | +0.0 [−0.7, +0.8] | – |
| Best with several frames − F0 | +0.4 [−0.8, +1.6] | +0.7 [−0.8, +2.4] |

- The whole clip-mode loss is one feature standing for two frames. Feeding
  each frame twice recovers it. **Clip-mode tracking now means F3.**
- A token of two frames 0.25 s apart is useless as a per-frame feature (38.0).
- Several frames, fed properly, do not help tracking. Tracking by label
  propagation cannot measure how well a model uses time.

**D. A lone frame pair** (pre-check for section 5; 2-frame clips, direction
error at the encoder output).

| Displacement, px | Pan | Object |
|---|---|---|
| 0.25 | 71.9 | 68.1 |
| 0.5 | 44.7 | 36.4 |
| 1 | 34.2 | 23.4 |
| 2 | 30.1 | 22.0 |
| 4 | 26.7 | 21.5 |
| 8 | 23.0 | 20.6 |
| 16 | 20.1 | 20.3 |
| 32 | 16.6 | 26.6 |

Size readable to 0.46 to 0.62 octaves from 1 to 32 px; moving or still, AUC
at least 0.96 from 0.5 px. A lone pair's feature carries motion from about
0.5 px to 32 px, more weakly than with a full clip around it.

**A fact about Meta's loader.** It spreads 16 points over 96 frames and
truncates, so frames are 6 or 7 apart (6.4 on average). On 24 fps video its
tokens are 0.533 s apart, not 0.5 s.

### 3.3 Reference scores of released models

DAVIS 2017 val, J&F. "Old clip mode" is format F2, kept for the record only.

| Model | Frame mode | Small / medium / large | Old clip mode |
|---|---|---|---|
| V-JEPA 2.1 ViT-L (Meta) | 70.8 | 49.4 / 72.6 / 81.0 | 63.6 |
| V-JEPA 2.1 ViT-B (Meta) | 68.9 (paper: 67.0) | 47.3 / 71.2 / 78.7 | 62.3 |
| LeVJEPA 1.5 ViT-L, 480 px | 57.7 | 35.7 / 58.4 / 69.4 | 53.3 (8-frame windows) |
| LeVJEPA 1.5 ViT-L, 224 px | 41.5 | 22.3 / 40.8 / 53.1 | – |
| Untrained ViT-B | 28.1 | – | – |

---

## 4. Decisions, and why

### 4.1 The reasoning behind G1 and G1b

1. **Velocity cannot be identified from frames alone.** A speed v sampled at
   spacing D shows a displacement d = v·D. Every (v, D) with the same product
   is the same input.
2. **Two changes are needed together.** Token times in seconds, and spacing
   that varies in training. With one fixed spacing, seconds are the token
   index rescaled, which changes nothing. Varied spacing that is not supplied
   is unexplained variation.
3. **Two intervals, drawn separately.** The interval inside a token and the
   spacing between tokens. Reading one feature per frame needs a frame fed
   twice with real time between tokens (formats F3, F5), which the tied
   scheme of 2.1 never produces.
4. **Access is not enough.** Predicting hidden tokens inside one clip is
   unchanged if every time is multiplied by a constant. The task needs ratios
   of intervals, never seconds. So a model can use the supplied time and keep
   a displacement code. G1 gives access; G1b makes the target depend on
   absolute time.

### 4.2 What was built for G1

| Piece | What it does |
|---|---|
| Token time in seconds | replaces the integer position in the rotary encoding |
| Interval and spacing embedding | added to each token, in encoder and predictor; starts as a no-op |
| Interval sampler | per clip: Meta's own frames (25%), each frame fed twice (25%), or free intervals (50%) |
| Anchor loss | on Meta-style clips, holds the encoder to a frozen copy of Meta's weights |
| Velocity test | section 3.1 |

A timed model on an evenly spaced clip computes exactly what the plain model
computes, so training starts from Meta's function. Details: `README.md` §9.13.

### 4.3 Three outside reviews (2026-12-07)

| Suggestion | Decision | Reason |
|---|---|---|
| Embed the spacing between tokens | built | the rotary encoding cannot resolve it at fine spacing: 2 of 10 temporal frequency pairs move at 1/24 s |
| Anchor to the initial model | built | Meta's ViT-B was distilled from ViT-G; continued with its own average as teacher it slides |
| Test the readout in both directions; a slope number | built | one direction left a gap |
| New parameters at the full learning rate | already so | own optimizer groups; still inside the start-up freeze |
| Predictor receives times and intervals | already so | context and target tokens |
| Frozen teacher for the next build | adopted | section 5 |
| A gain on the within-token difference | rejected | right only for sub-pixel motion; amplifies noise |
| "Static pairs should be static videos" | rejected | a static pair is a frame fed twice on a moving video, the format per-frame readout needs |
| "Replaying the native task removes the drift" | rejected | our control is 100% native and drifts |
| A loss that makes two frame rates agree | rejected | a model that drops motion satisfies it perfectly |
| One token per frame through the image tokenizer | not needed | static-pair clips already give that at no cost |
| Symplectic position encoding (SyPE) in place of RoPE | not adopted | it is RoPE with learnable frequencies; its learned clock solves a problem we do not have, since our timestamps are known |
| A fourth arm with whole moments hidden | deferred, then run as `x3` | needs an untimed twin to attribute |
| LoRA | deferred | the anchor keeps full capacity; if built, attention and MLP |
| Structured predictors (ODE step, warping) | deferred | large change; revisit if a slope remains |

### 4.4 Standing choices

- **Tracking format:** F0 and F3. F2 is retired.
- **Evidence for a velocity code:** only a readout fitted at one spacing and
  tested at another. A readout fitted on all spacings can subtract the
  spacing itself and proves nothing. Slope 0 counts only with a low error,
  because a model with no motion information also has slope 0.
- **Seeds:** repeat runs are deferred until the work is written up.
- **Regularisers (SIGReg, VISReg):** not combined with runs that start from
  Meta's weights; they would pull against the anchor.
- **Before an arm trains (added 2026-12-10, after `w11`):** for each input an
  evaluation feeds, name the kind of training clip it matches and the target
  that kind gets, and look up the score of that target itself on that
  evaluation. `w11` failed this: the tracking formats feed frames fed twice,
  and their target was a feature of a quarter of a second (closest number on
  record: 38.0).
- **During a run (added 2026-12-10):** tracking F0 and F3 are scored on
  `latest.pth.tar` after epoch 6. A fall of more than 3 points against the
  arm it was built from stops the run.

---

## 5. Canonical-interval targets (G1b): run 2026-12-09

Full design: `CANONICAL_TARGETS_DESIGN.md`. Where each piece is: `README.md`
§9.14. Built and tested 2026-12-08; trained and scored 2026-12-09 to 10.

| Element | Choice |
|---|---|
| Target for a token at time τ | the frozen Meta model's feature of the frames at τ and τ + 0.25 s, whatever spacing the student saw |
| Why | the target then contains a fixed duration, so the loss depends on seconds |
| Teacher | Meta's released ViT-B, frozen; fed the pair alone (pre-check passed, section 3.2 D) |
| Second loss term | each visible token's own encoder feature is tied to the target, so the encoder, not only the predictor, has to convert |
| Arms | `w11-warm-canonical-timed` (the test); `w12-warm-canonical` (untimed, must fail); `w13-warm-canonical-fixed` (effect of the new target alone) |
| New per-run file | `canonical_r0.csv`: predictor loss, encoder term, and the encoder term per kind of clip |

Reading the three runs:

| Outcome | Meaning |
|---|---|
| `w11` slope near 0, low error on the diagonal; `w12` near `w8` | the objective forces a velocity code and needs the supplied time: the result |
| `w11` and `w12` both near 0 | the model reads time off the content; supplied time is not what does it |
| `w11` no better than `w9` (0.32) | the conversion is not happening in the encoder; look at the encoder term per kind of clip, then at the rotary resolution limit (section 6) |
| `w13` tracking below `w10` (68.9) | the lone-pair target costs tracking by itself; lower the encoder term's weight |

### 5.1 Outcome (2026-12-10)

The first row of the table above: `w11` near 0 with a low error, `w12` near
`w8`. The objective forces a velocity code and needs the supplied time.

Tracking of `w11` fell: F0 62.5, F3 50.0, F5 54.4. `w13` (same targets, same
encoder term, Meta's own frames, no time) holds 68.7, so the target and the
encoder term are not the cause by themselves.

**Likely cause (not yet tested; revised after an independent audit of the
code, 2026-12-10).** Every token the tracking formats feed is a frame fed
twice: interval 0, real spacing between tokens (1/24 s on DAVIS). In `w11`
such tokens were trained, on a quarter of the clips, toward the teacher's
feature of the frames at τ and τ + 0.25 s. Two things are needed for the
damage, and `w11` is the only run with both:

- the target of an instant token describes a quarter of a second ahead;
- the model is told the spacing, so it can find the content 0.25 s ahead
  among its neighbours (6 tokens away at 1/24 s) and build that feature.

`w12` has the same targets and clips but is not told the spacing, so it
cannot place "0.25 s ahead" and stays at 67.2. `w13` never trains on such
tokens and stays at 68.7.

| Number | Explained? |
|---|---|
| F3 50.0, F5 54.4 | yes: features of real future content, misaligned with the frame |
| F3 below F5 | partly: in F3 the first tokens of a block contain the frame 6 ahead and the last do not, so features change across a block; in F5 every read-out token has the same context |
| F0 62.5 | not well: one token has no neighbours. Candidates: instant tokens pushed toward pair-like features whatever the context; or the spacing of 0 a lone token gets, which training never showed |
| `w12` 67.2, `w13` 68.7 | yes |

The closest earlier measurement, 38.0 (section 3.2), is a clip of real
pairs 0.25 s apart read as per-frame features; it stands in for the target
and is not a measurement of it.

**Check without training** (15 minutes, on the saved `w11`): score F3 with
the evaluation told the frames are 1/4 s apart (`--fps 4`). The model then
looks one token ahead, not six, and tracking should recover. If it stays
near 50, the cause above is wrong and `w14` should not be trained.

Result (2026-12-10): F3 rises from 50.0 to 63.1. The cause holds; the
remaining 6 points to Meta's 69.1 are not explained by it.

### 5.2 Arm `w14-warm-canonical-instant` (run 2026-12-10, scored 2026-12-11)

Switch `loss.canonical_instant`; `README.md` §9.14, design doc §14.

`w14`: `w11` with one change. A token whose own interval is 0 gets the
teacher's feature of that one frame fed twice, not of the 0.25 s pair. A
token with a real interval keeps the canonical target. Interval 0 then
means "describe this instant" and a real interval means "describe the
motion in fixed units". Expected: tracking back near 67 to 68 (its formats
use interval-0 tokens), slope unchanged (the velocity test uses real
pairs). If tracking does not return, the cause above is wrong.

Risks named by the audit: F0 may stay partly low if the lone token's
spacing of 0 is its cause; static-pair clips no longer teach the conversion
of time, so the slope may rise; the encoder term holds a linear map of the
feature, and evaluation reads the feature itself.

Readings during the run (2026-12-10):

| Check | Result |
|---|---|
| Preflight | pass. Its numbers equal `w11`'s, so its batch held no frame fed twice and it did not exercise the new target |
| New target active | yes: the encoder term on static clips starts at 0.187 (`w11`: 0.304) |
| Tracking at epoch 10 (`e9.pth.tar`) | F0 68.8, F3 68.1; above the stop line (`w9`: 67.8, 67.5) |

The epoch-10 reading has no `w11` counterpart: `w11` was not scored at
epoch 10, so it is not known how early its loss appeared. The encoder
trains only from epoch 4, at a tenth of the rate.

**Outcome (2026-12-11).**

| Measure | `w11` | `w14` | Meta |
|---|---|---|---|
| Slope, pan | −0.03 to 0.06 | −0.14 to −0.01 | 0.72 to 0.79 |
| Slope, object | 0.02 to 0.18 | −0.07 to 0.10 | 0.71 to 0.80 |
| Error at the fitted spacing, pan | 0.31 to 0.36 | 0.31 to 0.35 | 0.30 to 0.49 |
| Error at the fitted spacing, object | – | 0.32 to 0.36 | – |
| Fitted at 1/4 s, used at 1/24 s (pan) | 0.51 | 0.43 | 1.89 |
| Tracking F0 / F3 / F5 | 62.5 / 50.0 / 54.4 | 68.4 / 68.3 / 68.7 | 68.9 / 69.1 / 69.3 |
| Encoder term, last epoch: reference / static / free | 0.128 / 0.173 / 0.148 (epoch 22) | 0.126 / 0.089 / 0.149 | – |

- Tracking returned in all three formats, F0 included. The cause in
  section 5.1 is confirmed by the intervention, and the audit's worry about
  the lone token's spacing of 0 did not materialise.
- The slope did not rise. Static clips are not needed to teach the
  conversion of time.
- On pan the slope is slightly below 0 for two fitted spacings (−0.09 and
  −0.14, intervals of ±0.01): a small over-correction, at most 0.36 octaves
  over the full range of spacings against 2.58 for a displacement reader.
- Tracking is 0.5 to 0.8 points under Meta's. With one run this cannot be
  told apart from no cost; it is not an improvement.

### 5.3 Tests on real video, R1 and R2 (built and run 2026-12-11)

Why: the velocity test is rendered, has one kind of motion, and reads speed
through a fitted readout. `EVAL_PROTOCOL.md` lists the weaknesses and fixes
the predictions and pass lines in advance.

What the test does, on DAVIS (fit on train, test on val, 256 px):

- The model gets a clip of 8 tokens 1/4 s apart; each token is a pair of
  real frames δ apart (1/24 to 1/4 s).
- The frozen released encoder gives, for the same place and time, its
  feature of the pair Δ apart fed alone, for seven Δ from 1/24 to 1/2 s.
- One linear map per model, fitted only where model and teacher see the same
  0.25 s pair, takes the model's feature to the teacher's space. The reading
  is the Δ whose teacher feature is nearest.
- R1: slope of the reading against δ under the true clock (speed code 0,
  displacement code 1). R2: every time given to the model is multiplied by
  c; slope of the reading against 1/c (follows the clock 1, the content 0).

Code: `evals/input_format_study/realvideo.py`, subcommand `realvideo` of
`run.py`; 33 tests in `tests/probes/test_realvideo.py`, with stand-in
encoders of known answer (displacement code, speed code, timed model that
ignores its clock).

Independent review (Opus, 2026-12-11): no bug that changes a number. Token
order, feature level, times and the teacher's input were checked against the
real model code on CPU, under float32, float16 and bfloat16. 47 deliberate
breakages: 37 caught, 4 equivalent, 6 real gaps; the 6 are now caught.
What the review changed, all recorded in the protocol's section 11 before
any run:

- Four of the 15 clock cells claim half-frame times, which training never
  produced. R2 is judged on the other 11; both slopes are reported.
- A validity gate: at the cell the map was fitted on, at least half of the
  moving tokens must read 0.25 s, or the model's R1 and R2 are void. Noise
  flattens both slopes, and a flat R1 is the pass direction.
- The per-token readings are saved beside the JSON, so any reanalysis needs
  no GPU.
- Videos under 49 frames are skipped: 24 of the 30 val videos remain.

**Result (2026-12-11, one run per model). `w14` fails both pass lines; the
controls pass.** 62,592 moving tokens of 125,184 scored; the validity gate
passed for every model (81 to 88% read 0.25 s at the fitted cell).

| Model | R1 slope (0 speed, 1 displacement) | R2 slope (1 clock, 0 content) | Line | Verdict |
|---|---|---|---|---|
| Meta ViT-B | 0.86 [0.82, 0.90] | – | R1 ≥ 0.60 | pass |
| `w12` | 0.71 [0.67, 0.76] | – | R1 ≥ 0.60 | pass |
| `w9` | 0.81 [0.76, 0.84] | 0.07 [0.06, 0.07] | reported | prediction (R2 near 0.68) wrong |
| `w14` | 0.24 [0.22, 0.27] | 0.52 [0.49, 0.54] | R1 ≤ 0.20 and median 0.25 s; R2 in [0.80, 1.20] | **fail, fail** |

R2 over all 15 cells: `w9` 0.07, `w14` 0.54.

What `w14` reads (median, in seconds; should be 0.25 under the true clock):
0.167, 0.167, 0.167, 0.25 for pairs of 1/24, 1/12, 1/6, 1/4 s. Meta reads
the pair it was shown in every row (79 to 83% of tokens).

Facts:

- The direction is as predicted and far from every control: R1 falls from
  0.86 to 0.24, and only `w14` moves with the clock at all.
- The size falls short. R1 misses its line by 0.04 and the median reading
  is one candidate short of 0.25 s. R2 is half of what a clock-follower
  gives.
- Wherever a conversion is needed, `w14`'s readings are spread out: 14 to
  25% of tokens at the expected candidate (chance 14%), margins 0.11 to
  0.17. They are sharp (88%, margin 0.45 to 0.48) only in the two cells
  where the claimed interval is 0.25 s, where no conversion is needed.
- `w9`, which converts a third of the way on the rendered test, shows
  nothing here: displacement under the true clock, no response to the
  clock. The rendered test reads speed through a fitted readout, which can
  use time information lying anywhere in the feature; this test only sees
  the part of the feature that lines up with the teacher's.
- (Corrected 2026-12-13: most of this 0.15 is the next token's frame, not
  a guess from content; §1 and protocol §11a.)
- `w12` (same targets, no time) sits 0.15 below Meta: some conversion is
  possible from the content alone.

Reading of this (mine, not tested): in training the claimed time always
equals the true time, so how far things moved and the interval the model is
told are correlated, and the model can estimate the interval from either.
R1 measures both sources together (conversion 1 − 0.24/0.86 ≈ 0.7); R2
removes the content's help and leaves the clock alone (0.52); `w12` shows
the content alone (1 − 0.71/0.86 ≈ 0.2). The numbers fit a model that
leans on the clock for about half and on the content for the rest. If so,
the fix is to break the correlation in training: tell the model c times
the true time and give it the teacher's pair 0.25/c s apart, which exists
in the video. Not yet agreed; the spread of the readings must be
understood first (per-cell histograms are in the saved JSON).

**Histograms (same day, from the saved JSON).** They correct the reading
above: the clock-against-content account is not the whole story.

- The readings of `w14` are one broad hump, not two groups: it is not a
  mix of converted and unconverted tokens. Every cell undershoots.
- Measured in octaves (mean log2 reading against the pair shown), `w14`
  achieves about 0.6 of the conversion each cell requires (0.67 without
  the three cells whose answer is the largest candidate).
- The share achieved falls with the pair actually shown: 0.61 to 0.87 at
  1/24 s, 0.32 to 0.68 at 1/12 s, 0.22 to 0.32 at 1/6 s, 0.09 to 0.15 at
  1/4 s (wrong clocks only). The response to the clock falls the same way:
  0.9, 0.6, 0.35, 0.12 octaves of reading per octave of clock.
- This includes a cell inside the training distribution: a 1/6 s pair
  under the true clock should read 0.25 s and reads 4.4 frames (57% of
  tokens read the pair shown). On rendered translations the same
  conversion is complete. So the shortfall at long pairs is not only a
  conflict between clock and content.
- Open: whether the shortfall comes from fast, hard-to-extrapolate motion
  (it would then vanish on slow tokens) or from the loss, which rewards a
  small conversion very little because the teacher's features of a 1/6 s
  and a 1/4 s pair are close. The saved per-token files can separate the
  two without the GPU.
- 54 of 60 fit videos and 24 of 30 test videos were long enough.

**Per-token files (same day).** Neither explanation holds as stated.

- By motion level (eight equal groups of test tokens): `w14`'s mean
  reading is flat from the second to the fastest group in every cell (a
  1/6 s pair under the true clock: 4.5 to 4.3 frames). The shortfall does
  not vanish on slower tokens. Caveat: the motion measure spans only a
  factor of 2 over those groups.
- Mean squared distance to the teacher's candidates (768 dimensions; the
  floor, a pair seen directly, is 58 for `w14` and 90 for Meta):

| Pair shown, true clock | To the pair shown | To 0.25 s | Meta, to 0.25 s |
|---|---|---|---|
| 1/6 s | 82 | 119 | 179 |
| 1/24 s | 137 | 137 (129 to 137 for every candidate up to 0.25 s) | 228 |

- So the feature of `w14` lies between the candidates, off the teacher's
  path: about 0.3 of the way from the 1/6 s pair to the 0.25 s pair, and
  for a 1/24 s pair equally far from every candidate up to 0.25 s. That is
  what a squared-error loss gives when the model cannot pin the answer
  down: an average of plausible answers.
- The loss left to gain is large (119 against a floor near 58), so the
  reward is not small; it is unspent. Either training was too short (9,000
  updates, the encoder trained for 26 of 30 epochs at a tenth of the
  rate) or the answer cannot be inferred. The checkpoints of epochs 10 and
  20 (`e9`, `e19`) show which: if R1 is still falling and R2 rising at
  epoch 30, longer training is the first thing to try.

**Over training (same day; `e9`, `e19`, `latest`).**

| `w14` at epoch | R1 | R2 |
|---|---|---|
| 10 | 0.80 [0.76, 0.82] | 0.12 [0.11, 0.13] |
| 20 | 0.39 [0.37, 0.42] | 0.42 [0.40, 0.44] |
| 30 | 0.24 [0.22, 0.27] | 0.52 [0.49, 0.54] |

- The conversion is learned gradually and was still improving when the run
  stopped. The learning rate is constant (2e-5 for the encoder), so the
  slowing is not the schedule. The scored model is the EMA encoder, which
  trails the trained one by about 1,300 updates (4.4 epochs).
- Each ten epochs gained about a third of the ten before. Continued at
  that rate (three points, a rough guide only) R1 ends near 0.15 and R2
  near 0.57: longer training alone would pass R1 and not R2.
- R2 is weakest at long pairs under a short clock, where the right answer
  is the teacher's feature of a pair longer than 0.25 s of real time. No
  training clip ever had such a target, because the claimed time always
  equalled the true time.

Agreed 2026-12-11: continue `w14` from epoch 30 to epoch 60 in two arms.
(a) `w14-warm-canonical-instant-e60`, nothing changed: what more training
gives. (b) `w15-warm-canonical-clock-e60`, clock rescaling: a free clip
may report every time multiplied by c and takes its target from the
teacher's pair 0.25/c s apart (Prop. 1 used as a training rule; no extra
cost per step; `README.md` §9.15). Both scored at epochs 40, 50, 60.
Predictions, the stop rule and how `w15` is judged are in
`EVAL_PROTOCOL.md` §11, written before the runs: with (b), R2 no longer
tests something unseen in training, so a clock outside the trained range
(R2x) and R3 are the independent checks.

**Withdrawn the same day, before any run: arm (b).** Objection from the
project owner: rescaling the clock trains on pairings of content and clock
that never occur, and teaches the model to discard what the content says
about time. It buys unit conversion at the price of time perception. Only
(a) is planned, after the jobs now on the server finish. R2 stays a
diagnostic; the claim narrows to the true clock (R1, R3). The code stays,
off by default.

Built and independently reviewed (Opus) the same day. No bug that changes
a training number; with the switch off the sampler draws the clips of
commit `3ac5419` bit for bit (checked against that commit's code on 58,800
draws). A continued run restores student, EMA encoder, head, optimizer and
scaler, rebuilds Meta's encoder as the teacher, and keeps the learning
rate, weight decay and EMA where `w14` ended. Of 22 deliberate breakages
the tests caught 17; one was equivalent and the other four are now caught.
Known limits: real and reported interval stay correlated (0.88), 43% of
the free clips end up rescaled, and no log separates the loss on rescaled
clips.

The pass lines stay where they were. The claim "`w14` encodes speed" holds
on rendered translations and does not hold, as stated, on real video.

---

## 6. Open risks

| Risk | State |
|---|---|
| One training run per arm | accepted for now; replication at write-up |
| The velocity test is synthetic: translations, no blur | a real-video test (SSv2 at several playback speeds) is due after a pass |
| Timestamps are playback time, not capture time (slow motion, time-lapse) | not addressed |
| Fine time resolution of the rotary encoding | spacing is embedded as a workaround |
| The anchor weight (1.0) is untuned and nearly pins a fully anchored model | `w9` shows learning under a partial anchor |
| Tracking cost of about 1 point in `w9` | to watch in every later arm |
| Tracking cost of 6 to 19 points in `w11` | closed: `w14` tracks at 68.4 / 68.3 / 68.7 with the same slope |
| The predictor may do the conversion instead of the encoder | the reason for the second loss term in G1b |
| Share of static clips in a 24-clip sample was 11, expected 6 | to verify from `w9`'s `timing_r0.csv` |

### 6.1 Ideas for later versions (not planned)

| Idea | Note |
|---|---|
| Depth as an input (LiDAR or RGB-D), for robotics | Pixel speed is metric speed divided by depth, so time in seconds fixes only one of two ambiguities. Open points: the frozen teacher is RGB only, so canonical targets cannot supervise depth features as they are; the training videos carry no depth; missing depth returns need their own handling. Not before the RGB result is settled. |
| An action-conditioned predictor on the timed encoder, trained at one frame rate and tested at another | The direct test of a robotics benefit; large (robot data, a new training loop). Until then the robotics argument is a hypothesis. Designed on 2026-12-30: `PREDICTOR_DESIGN.md`, steps 2 and 4. |
| A switch in the velocity test that withholds times from a timed model | Small; due before the write-up. |

---

## 7. Every run

Tracking is DAVIS J&F. "Clip" for from-scratch runs is the old format F2.

### 7.1 From scratch (ViT-B, 9,000 iterations, 7,376 videos)

| Run | Change | Frame | Clip | Note |
|---|---|---|---|---|
| `a0-control` | none | 34.9 | 35.0 | |
| `a0-control-s2` | none, other seed | 32.3 | 32.4 | 2.6 below the first control |
| `p1-theta100` | RoPE base 100, all axes | 34.2 | 34.5 | |
| `p2-theta-temporal` | RoPE base 100, time only | 35.2 | 35.9 | |
| `p3-string` | learned basis (STRING) | 33.5 | 34.1 | adds no capacity (audit S-01) |
| `f1-swiglu` | SwiGLU feed-forward | 33.9 | 33.1 | |
| `f2-relu2` | squared-ReLU feed-forward | 36.2 | 35.5 | |
| `n1-dyt` | DyT in place of LayerNorm | 18.7 | 17.7 | collapsed |
| `n2-derf` | Derf in place of LayerNorm | – | – | stopped at epoch 4 |
| `s1-sigreg` | SIGReg added | 37.2 | 35.9 | ranks 1 and 2 of 14 with `s2` |
| `s2-visreg` | VISReg added | 37.5 | 36.4 | |
| `t1-future` | context from the first half only | 34.3 | 33.3 | |
| `t2-fps12` | 12 fps | 33.0 | 33.6 | |
| `t3-frames` | whole moments hidden | 33.1 | 31.2 | |
| `t4-whole-clip` | whole clip used evenly | 36.6 | 34.6 | |
| `t5-frames-weighted` | `t3` plus weighted targets | 33.6 | 33.9 | between the two controls |
| `n3-dyt-sigreg`, `n4-derf-sigreg` | norm-free plus SIGReg | – | – | not run |

No arm is established against the control. The two controls differ by 2.6,
and that is one pair.

### 7.2 From Meta's ViT-B (9,000 updates)

| Run | Change | F0 | Other | State |
|---|---|---|---|---|
| `w0-warm-control` | none | 66.0 | old clip 60.5; 68.3 after 10 epochs | done |
| `w0-warm-control-seed1239` | none, other seed | 66.3 | old clip 60.4 | done |
| `w5-warm-frames` | whole moments hidden | 66.0 | old clip 59.8 | done |
| `w10-warm-anchored` | anchor | 68.9 | F3 69.2, F5 69.0 | done |
| `w9-warm-varied-timed` | varied spacing, time supplied, anchor | 67.8 | F3 67.5, F5 67.6 | done |
| `w8-warm-varied` | varied spacing, anchor | 68.4 | F3 68.9, F5 69.1 | done; velocity slope 0.73 to 0.79 (pan), 0.69 to 0.80 (object) |
| `x1-timed-positions-only` | `w9` with token times only | 67.4 | F3 67.8, F5 67.9 | done; slope 0.34 to 0.36 (pan), 0.38 to 0.45 (object) |
| `x2-timed-embedding-only` | `w9` with intervals only | 68.2 | F3 68.1, F5 68.3 | done; slope 0.73 to 0.75 (pan), 0.66 to 0.72 (object) |
| `x3-timed-whole-steps` | `w9` with whole moments hidden | 66.2 | F3 66.2, F5 66.2 | done; slope 0.31 to 0.35 (pan), 0.32 to 0.34 (object) |
| `w11-warm-canonical-timed` | `w9` with canonical targets and the encoder term | 62.5 | F3 50.0, F5 54.4 | done; slope −0.03 to 0.06 (pan), 0.02 to 0.18 (object); at epoch 22 the encoder term was 0.149 (reference 0.128, static 0.173, free 0.148), from 0.257 |
| `w12-warm-canonical` | `w11` without supplied time | 67.2 | F3 67.2, F5 67.2 | done; slope 0.70 to 0.83 (pan), 0.74 to 0.81 (object) |
| `w13-warm-canonical-fixed` | canonical targets on Meta's own frames | 68.7 | F3 68.5, F5 68.7 | done; slope 0.73 to 0.83 (pan), 0.74 to 0.81 (object) |
| `w14-warm-canonical-instant` | `w11`; a frame fed twice gets the feature of that frame as its target | 68.4 | F3 68.3, F5 68.7 | done; slope −0.14 to −0.01 (pan), −0.07 to 0.10 (object) |
| `w2`, `w3`, `w4`, `w6`, `w7` | earlier time-focused arms on Meta's weights | – | – | not run |

`x1` to `x3` exist as local config files on the server only.

---

## 8. Earlier work, condensed

### 8.1 First ladder and the validity review

- Seven of eight runs finished; the audit found no implementation bug.
- Nothing separated from the control except `n1-dyt`, which collapsed:
  removing LayerNorm removes the starting scale the model relies on.
- The review of 2026-11-29 withdrew three earlier statements: the rule
  "beats the control by 2.6" (one seed pair; the video bootstrap carries no
  seed variance), "`t3-frames` is clearly worse", and "from-scratch models do
  not use time" (the clip mode it rested on was defective).
- Continuing Meta's encoder with the plain recipe slides it from 68.9 to 68.3
  after 10 epochs and 66.0 after 30.

### 8.2 Masking by content (parked)

- Idea: a hidden patch that looks the same as a shown patch at the same
  place can be copied and teaches nothing. Weight each hidden patch by how
  much the shown frames fail to explain it, after undoing the motion most of
  the frame shares (`app/vjepa_3/change.py`, `README.md` §9.11).
- Measured (`scripts/measure_change.py`, threshold 0.012):

| | DAVIS val (30 videos) | Training videos (200) |
|---|---|---|
| Patches changed at 0.25 s | background 72%, object 96% | 61% |
| After undoing the shared motion | background 40%, object 95% | 43% |
| Changed at one frame, after undoing | background 17%, object 72% | 20% |
| Median shared shift at 0.25 s | 22 px | 4 px |
| Videos: still / explained / partly / not | 1 / 1 / 18 / 10 | 30 / 32 / 110 / 28 |

- On DAVIS, objects are 30% of patches and receive 46 to 58% of the weight.
  There is no natural threshold between changed and unchanged.
- Result: `t5-frames-weighted` is +0.5 (frame) and +2.7 (clip) over
  `t3-frames` and not above the control. The weights repair what hiding
  whole moments costs; V-JEPA's own masks never have that problem.
- A finding about Meta's mask generator: about a quarter of all tokens are
  neither shown nor asked for, nearly all in the last two of eight
  time-steps, because token lists are cut from the end. `t4-whole-clip` cuts
  at random instead.

### 8.3 Regularisers

`s1-sigreg` and `s2-visreg` rank first and second of 14 from-scratch runs
(37.2 and 37.5 against 34.9). One seed each: a lead, not a result. Meta's
features are far from the shape SIGReg pushes toward (isotropy reading about
1,800 against a floor of 1.06).

### 8.4 LeVJEPA

- LeVJEPA (arXiv 2608.27395) trains a video encoder without teacher,
  predictor or masks: crops of the same 16 frames must agree on a summary
  token, plus SIGReg. It reports 5.6 to 20.8 times less compute than V-JEPA 2
  at matched epochs, and a 12-hour single-GPU run reaching 25% on ImageNet.
- At equal compute it leads on ImageNet (61.0 against 51.6) and trails on
  the motion benchmark SSv2 (40.4 against 42.5).
- Our tracking score for its released ViT-L is 57.7 (section 3.3), to our
  knowledge the first; its authors list dense tasks as not evaluated.
- Its loss has no term that depends on time, so supplying time would be an
  unused input there. It needs a temporal task first.
- **Read again against the paper and the code, 2026-12-16.**
  - All views of a clip share the same 16 frames and differ only in crop
    and colour; the loss is the squared distance between summary tokens
    plus SIGReg, with gradients through both sides. Tokens are per frame
    (no tubelet), attention is causal across frames, position is a rotary
    encoding over (time, row, column) by index. The released model takes
    16 frames at about 7.5 a second. Nothing states the frame rate. So
    the line above stands, and the rotary time coordinate is where
    seconds would go.
  - **The 12-hour single-GPU run is a ViT-Tiny** on eight walking videos
    (ImageNet 8.9% at start, 25.2% after). It does not show that a ViT-B
    worth testing trains in 12 hours. The paper's ViT-B is 240 epochs on
    a fifth of Kinetics-710, 4.8 exaFLOPs; not converted to hours on our
    GPU.
  - The code is public (github.com/MLO-lab/LeVJEPA, MIT; the weights
    CC BY-NC 4.0) and is a second version: a sliding causal window and a
    readout token at the last frame. It has a recipe on public data
    (Walking Tours, 10 videos, about 25 GB to download).
  - Its authors name motion as the weakest axis and say dense tasks are
    not evaluated. Later preprints in the same line say single-encoder
    objectives under-keep what changes (MotionJEPA, arXiv 2609.23881;
    arXiv 2612.16728) or keep the backbone low-rank (λ-JEPA, arXiv
    2609.35288); read through a summary only. None gives the encoder a
    frame rate or a time.
  - Our teacher is frozen, not a moving average. The nearest published
    form is a frozen teacher (SALT, ICLR 2026; title seen, not read).
  - **Built 2026-12-16:** the point-track commands (`pointtrack`,
    `pointtrack-still`, `pointtrack-figure`) take `--levjepa`. The later
    frame's token of each pair is read, at the patch of the first frame;
    whether the first frame sees the second is measured and written into
    the report. The reading against the teacher (R1, R2) does not apply:
    it needs the teacher the run started from.
  - **Scored 2026-12-17 (protocol §11a; predictions pushed first, five
    of six met).** The released LeVJEPA ViT-L is a displacement code by
    the point-track test, on both sets of videos, alone and at the end
    of a clip: share 0.91 to 1.05 (RoboTAP, 2, 4, 6 frames) and 0.99 to
    1.15 (DAVIS) alone, 0.94 to 1.10 and 1.00 to 1.17 in a clip, at the
    displacement reference. Its first-frame tokens do not change at all
    when the later frame is replaced. It is read as well as Meta's
    ViT-L (sensitivity 0.56 to 0.82 on RoboTAP against 0.51 to 0.82); I
    had predicted worse. One frame apart its readout no longer tells
    moving from still (separation 0.05 of 1.69 octaves; Meta's ViT-L
    keeps 0.57 of 1.86). **So removing the teacher does not give a code
    of motion per unit of time, in the one released model tested.**
    Nothing was trained: whether a fixed interval can be taught without
    a teacher is open.
  - **Meta's ViT-L, same run:** as ViT-B (share 0.82 to 0.98 alone on
    RoboTAP against 0.81 to 0.98; change of the separation −1.29 against
    −1.23). The finding on the released model does not rest on its size.

**What an encoder must give to be tested here** (so that V-JEPA,
LeVJEPA and, later, CleanJepa go through the same code):

| | V-JEPA 2.1 and our runs | LeVJEPA | CleanJepa (later) |
|---|---|---|---|
| loaded by | `tracking.load_probe_encoder` (`--released`, `--run`) | `external.load_levjepa` (`--levjepa`) | needs a loader that returns the same two things |
| call | `encoder(clip [B, 3, T, H, W])`, plus `frame_times` if it has `takes_frame_times` | the same, no times | the same |
| output | `[B, tokens, D]` in (time, row, column) order | the same, summary token removed | the same |
| geometry | patches of 16 px, tokens of 2 frames | patches of 16 px, tokens of 1 frame | either |
| token read for a pair of frames | the pair's own | the later frame's | by the same rule |
| time, if trained with it | rotary position in seconds and the interval embedding | not built: its rotary time coordinate is by index, which is where seconds would go | not looked at |
| target at a fixed interval | a frozen copy of the released encoder | not built: no teacher exists, and agreeing across intervals alone can be met by dropping motion | not looked at |

The tests are the part that works with both today. The training side
for an encoder without a teacher is not designed.

### 8.5 Papers and code read

| Source | What we took |
|---|---|
| V-JEPA (masking study, section E.4) | "trivial" was treated as a property of the mask, not of each patch |
| SyPE / StretchTime (ICML 2026) | index-based RoPE can only represent evenly spaced time |
| MV-JEPA (arXiv 2611.25172) | 9,000 updates can move a released encoder; held-out-view prediction; replay |
| LeVJEPA | section 8.4 |
| CleanJepa (github.com/HappyFox001/CleanJepa) | small worlds with known state as a cheap test bench; same mask-trimming quirk noted; no time input either |
| 2611.24778, 2610.39302 | set aside: not about tracking, masking or frame rate |
| Bader et al., arXiv 2612.17284 (arrow of time and compression) | compression traces let probes tell forward from backward (0.97 with, 0.54 to 0.58 without); our tests read uncompressed frames, our training does not; the sign of the clock is the c = −1 case of Proposition 1; data AoT-CF and COCOCHAOS are public (CC BY-NC 4.0). Cites "Seeing fast and slow" (ECCV 2026): not read yet, closest by title |

---

### 8.6 G2: a fixed interval without a teacher (design, stage A, and what is built after it)

- **Design** (`TEACHER_FREE_DESIGN.md`): the frozen teacher gives the
  target its fixed interval, keeps motion in the target and stops
  collapse. Three terms on one network do the same jobs with no second
  network and no stop-gradient: the tokens of one moment at the drawn
  gap and at a reference gap agree; a later single frame is predicted
  over a horizon in seconds by a predictor that is not told the gap;
  SIGReg across frames and inside a frame. Stages: A rendered motion on
  the laptop, B gates on released models, C our loop without the
  teacher (`w17`), D LeVJEPA ViT-L, E CleanJepa.
- **Stage A built** (`app/rate_views/`, tests `tests/rate_views/`):
  rendered world with known speeds, the three terms as functions of
  tokens, a small encoder of each kind (token per frame as LeVJEPA,
  tokens of two frames as V-JEPA and CleanJepa), seven arms, and a
  reading that hands rendered rows to the point-track test's own
  analysis.
- **Pilots (seed 100, arm A1 only; protocol §11, 2026-12-17).** From
  random weights the three terms put no motion in the tokens in 3,000
  and 2,000 updates (sensitivity 0.00) though the losses fell and the
  tokens stayed about their patch. From a small displacement code
  (share 0.94 to 1.24) the same arm reached share 0.14 to 0.20 with
  sensitivity 0.58 to 0.81 and clock share 0.52 to 0.86 in 1,500
  updates. **So an arm now begins from a displacement code made with
  labels, as stages C and D begin from released encoders; stage A asks
  what the terms do to such a code, not whether they make motion from
  nothing** (design file, F10).
- **Stage A scored 2026-12-18** (protocol §11a; 3 starts and 13 arms on
  the laptop, all exited 0). On a token per frame, A1 turns the
  displacement code into a speed code on both seeds with no teacher and
  no stop-gradient: share 0.03 to 0.13 (from 0.94 to 1.29), sensitivity
  0.58 to 0.86. **Missed: A1's clock share** (0.58 to 0.80 against 0.7
  to 1.3, both seeds), **A5's lowest share** (0.695 against 0.7, at one
  pair of four), **A6's sensitivity** (0.55 against A1's 0.74) and
  **A1 on tokens of two frames** (share 0.27 to 0.39, stopped there).
  Met: A2 (no clock: share 0.90 to 1.02), A3 (no prediction term:
  motion gone on both seeds), A4 (no rate term: share 0.29 to 0.74,
  still falling), A7 (regulariser on frame means only: tokens of a
  frame draw together, motion gone), `A1r` (from random weights: no
  motion). By the rule the sentence is said without "it is the clock
  that does it", with A5's reading beside it. All three terms, both
  parts of the regulariser and the absence of a stop-gradient are kept.
  The design goes on to stage B.
- **Stage B built for LeVJEPA** (run and scored since, 2026-12-18; protocol §11, 2026-12-17,
  later; begun once A1 had met share and sensitivity on both seeds).
  B1: the point-track test with pairs that END at the label
  (`--anchor last`), the reading that matches what term 1 compares for
  a causal encoder. B2: how far a token moves when only the pair
  changes, on moving and on still points (`between_pairs`, in the still
  command's report); on still points it is the floor of term 1. B3: one
  update of the three terms on the encoder itself, timed per batch size
  (`app/rate_views/preflight.py`). Ten predictions and what each gate
  decides are on record before any of it is run.
- **Gate B3, first run 2026-12-18** (protocol §11): with another
  program on the GPU, 0.66, 1.02, 1.54 s an update at batches of 4, 8,
  16 (9,000 updates in 1.6, 2.5, 3.9 hours); a batch of 32 does not
  fit. A defect in its reading of gradients under 16-bit floats was
  fixed; that reading is taken again on a second run.
- **Stage B scored 2026-12-18 (protocol §11a): gate B1 passes, gate B2
  does not.** Of ten predictions eight are met and two failed. The
  second preflight run (GPU empty): 0.42 to 1.80 s an update at
  batches of 4 to 32, a batch of 32 fits (33.8 GB, 9,000 updates in
  4.5 hours), every term's gradient reaches the encoder and only the
  summary token is reached by none; the corrected gradient reading no
  longer falls with the batch. B1: with pairs that end at the label
  and the token read at the point's own patch, the released LeVJEPA is
  readable (sensitivity 0.59, 0.75, 0.83 at 2, 4, 6 frames on RoboTAP)
  and a displacement code alone and at the end of a clip on both sets
  (share 0.78 to 1.17), and loses its separation of moving from still
  at 1 frame apart (1.73 octaves to 0.15). **B2: when only the earlier
  frame changes, the token of a still point moves as far as that of a
  moving point** (0.164 against 0.136 of the distance between videos, 2
  against 4 frames; under half was predicted; moving less still is not
  above 0 at any of six pairs). So most of what term 1 starts from on
  this model is not the motion the test reads. By the rule written,
  term 1 is looked at again and nothing of stage D is trained before
  that. Not known: whether the larger part is shared by every token of
  a frame or belongs to each patch.
- **Stage D, first scores, 2026-12-21** (protocol §11a; RoboTAP, all
  265 videos, lone token, 2, 4, 6 frames; the scoring chain is at
  step 4 of 23). Share: the baseline D5 1.00, 0.90, 0.89; D9 0.38,
  0.31, 0.28 with the motion kept (sensitivity 0.56 to 0.79 against
  the released model's 0.59 to 0.83); D1, stopped at 2,000, 0.49,
  0.39, 0.32 with motion lost (0.44 to 0.65). Predictions 5, 9, 10
  met; 1 failed for D1 and holds for D9; 2 met on RoboTAP, its DAVIS
  half not run. So far the rule points to the claim for four terms,
  with D1's loss of motion beside it, and with this said: the share
  stops at 0.28 to 0.38, not near 0; at the end of a clip D9 is at
  0.68 to 0.80; nothing is said of the clock until the false clock is
  read. **Through the map (predictions 13 to 16):** D9 through its
  own map 0.18, 0.19, 0.21; through a random map 0.38, 0.34, 0.32;
  D5 through its map 0.90 to 1.04; D1's map holds less motion (0.42
  against 0.63). 14, 15, 16 met; 13 failed by the letter (0.21 at 6
  frames, 0.2 asked). By the rule the map is not where the change
  stopped and the arm without a map is not built on this. The rest
  of the chain is the bullet above.
- **An outside review of the theory, 2026-12-22, and what was done.**
  Five points. (1) What fixes the scale of time: Proposition S3 added
  (supplement, three sentences in the main text): a fixed-interval
  target or agreement of two intervals leaves only a function of
  velocity; no known duration and no composition rule is needed. (2)
  Unsteady motion as a ceiling: already measured on 2026-12-14 (a
  perfect rescaling is off by 0.61 octaves from 1 frame to 6 on DAVIS,
  `w14` by 0.76), now in the supplement; whether it explains the uneven
  response to the clock: **scored 2026-12-22, not on DAVIS and half on
  RoboTAP** (protocol §11a; 40, 41, 43 to 46 met, 42 failed). A perfect
  reading of the annotated move, converted as real tracks teach, does not
  give the rise at 1 and 2 frames on either set (fastest less slowest
  −0.19 to −0.13 on DAVIS and −0.42 to +0.11 on RoboTAP, against +0.41 to
  +0.73 for `w14`); at 6 frames it gives 0.44 of the fall on DAVIS, under
  the half asked, and all of it on RoboTAP. Why the response is weak on
  moves of 1 to 2 px is not known. (3) Still points: both losses
  already ask for one feature at every interval; no term added. (4)
  Splitting look from motion: first set aside as a new method, which was
  wrong (gate B2 and stage D already pointed to it); **designed, see the
  next bullet**. (5) When the encoder
  has to know the time: only where whoever reads its features does not;
  the wording of the mixed-frame-rate entry was corrected for this
  before any of its results was seen (two of the released encoder's
  label-free ways need the rate of each clip). World models: nothing
  measured, so nothing said in the paper; a test is designed.
- **Direction, 2026-12-24, night (the user's).** The paper is not the aim for now: the
  idea has to work first, in the model with a teacher and in the one without, and
  everything is written down as it goes. **One test for every model**: `w14` and D9 had
  been read with pairs aligned differently and at different lengths of clip; the
  command that reads them all the same way is in protocol §11 (2026-12-24, night) and is
  what every trained model is read by from here on. Most urgent, of what was measured
  on the run without a teacher: it was shown two frames and never more, and it is one
  seed whose loss of tracking is not understood (D1 lost 0.1, D9 4.2, the baseline D5
  11.5). Order agreed: the step on real video; a memory that is trained; the model
  without a teacher trained again; a stream. A size written before a run is a guide: a
  miss by a hair is given as its figure and not as a failed idea.
- **One test for every model, scored 2026-12-25** (protocol §11a; server, commit
  `609b170`; nothing trained). Read the same way, at clips of 2, 4, 6 and 8 frames:
  Meta's model 0.80 to 0.98 and the released LeVJEPA 0.89 to 1.00 (a distance), `w14`
  -0.36 to +0.08 (a speed) at every length, as expected. **`w14` does not lose it in a
  longer clip and D9 does** (0.76 to 0.80 from 4 frames on): that is now from one test.
  **New, and not written beforehand: `w14` corrects too far, the more the longer the
  clip** (at 2 frames apart -0.20 alone, -0.36 at the end of 8 frames), and is at 0
  only at the 0.25 s its target was fixed at. An open end of the model with a teacher.
- **While the screen of D10 runs, 2026-12-25, laptop, nothing pushed** (the user: what
  holes are there to mend). (1) **The common test by how far the point moves**
  (`run pointtrack-distance`; protocol §11, 2026-12-25; predictions 125 to 130 before
  any output): a share of 0.3 can be every point part way or some points a speed and
  the rest a distance, and what a token does when the pair changes may go by how far
  the point is shown to move (under a patch or over it) and not by the time. It reads
  the rows every run already saved and the tracks, with no encoder, so D10 needs no
  second run. **Built four times.** A review of the first form, before it was run on any
  model's rows, found no fault in the arithmetic and that its numbers would mislead:
  real points do not move evenly, so read against an even speed a perfect code of the
  distance is not at 1 in every part (0.94 to 1.26 on tracks made up with stops), and
  its rule could not tell "by the move shown" from "by the point's own speed". As it
  stands, every row is placed between two perfect codes read off the tracks (a
  distance, 1; a speed, 0). A second review found the arithmetic right and two of the
  four conclusions not: it could not tell "by the point's speed" from "by the move
  shown", said "every point alike" of a mix of distances and speeds, and a readout that
  bends made a difference between slow and fast points out of none. So the questions
  are now answered by numbers of their own: how the place changes per octave of the
  point's speed and of the gap, with and without what looks can do, as answered and
  with the readout's own bend taken out; and a covariance that is 0 if every point is
  alike and m (1 - m) if each is wholly a distance or a speed. A third check found
  the rule in words still wrong in three cases, so the rule is now in the code
  (`what_it_goes_by`) and its sentence is printed. **An outside review the user brought**
  read that code and found three faults, each repeated here before it was mended: with an
  error of the annotation of 0.5 px no token could be said to have no trend; a distance
  for every point whose gains differ was called a mix; and intervals of differences were
  wider than they are. Now what two models held to be a distance agree on is taken off,
  resampled with the token's, and is not read where they differ. On 76 cases drawn anew
  it says what each is or that it cannot tell. The predictions were written again before
  any output; the protocol says what changed. 34 tests, 310 planted faults, all caught;
  additions only, no other command changed. (2) **The
  regulariser in a small batch** (design notes §25; paper and a toy): what it leaves
  on Gaussian tokens is 1.06 / N a part and has no gradient; what does pull is that
  its lowest point is a Gaussian narrower than unit, variance 0.86 at a batch of 14
  and 0.94 at 32, so D10's batches of long views ask for tokens about 8% narrower
  than its batches of short ones. A form without either is worked out and checked.
  Small, and not why D9 falls short; nothing is changed for run 3. (3) **A reading
  across tokens for `w14`** (design notes §26): read from the code before building.
  `w14` was trained on frames fed twice (a quarter of its clips) and taught that such
  a token describes the instant, not the motion; `w11`, which asked it for the
  motion, lost tracking. So the reading's result can be said beforehand, and the two
  families differ in kind: LeVJEPA has only tokens of an instant and D9 asks them for
  the speed, as `w11` did. A lead for D9's loss of tracking; what to build of it is
  the user's to say. (4) The user's question on geometry and a mixture of manifolds
  is written down (design notes §24).
- **A run that is cut off can go on: `--resume` in stage D, 2026-12-25, laptop, not
  run on the server.** The server went offline with the screen of D10 on it (it was cut
  off in the reading at update 2,500 of 3,000). Read from the code then: only weights were
  saved, not the optimiser nor where the run was, so a run that was cut off had to
  begin again, and a cut during a save could leave half a file under the file's own
  name. Now, at every `--save-every` updates and before the reading, all a run needs is
  written to `continue.pt` (over the one before; about 3.6 GB for the ViT-L, worked
  out, and as much again while it is written, so allow 7.3 GB beside the weights kept);
  every file is written beside its name and then given it; and the same command with
  `--resume` goes on from the last save. It refuses if any setting but `--workers` differs, or a constant in the code, begins
  where there is nothing to go on from, and leaves a run that has ended alone, so that
  run 3's command can carry `--resume` from the start and be given again as it is. One
  run at a time works in a folder: a second start is refused while the first, or a
  reading it began, is still at work. An independent review cut toy runs at 122 points,
  and 150 twice, and found every one the run it would have been; and two faults around
  that, both mended: a run that had ended was taken for this one whatever its settings,
  and nothing kept a second start out of a live run's folder. The outside review found
  that all 216 tensors of the optimiser still pointed into the old file, and that it was
  open when the 32 workers were begun, so it would have stayed on the disk to the end; it
  is now read after they are begun and nothing is left of it. Also since that review: the
  random state is saved, half a file left by a cut is cleared away, and a worker that hangs
  no longer keeps the lock of a run that was killed. On rendered frames a run that
  was cut is the run it would have been, to the last bit; on videos it is shown the
  same videos and lengths and other moments. Without `--resume` nothing is trained
  otherwise: D1, D5, D8, D9 and D10 give every loss and every saved weight of commit
  `4890679`, to the last bit, on rendered frames and through the loader of a list.
  92 planted faults, all caught; 125 tests of stage D pass. A second look by the same
  reviewer found nothing that stands in the way of a run and asked for three small
  things, done. Not checked: a GPU
  (the laptop has none of that kind), and the time a save takes there. The screen itself
  was begun before this and could not be gone on with.
- **The screen of D10 says go, 2026-12-26** (protocol §11a). Read at update 2,500, from the
  weights saved before the server went down: at the end of a clip of 4 frames the share
  is 0.46 and 0.47 at 4 and 6 frames apart, from 0.75 and 0.77; the lone token's 0.37 and
  0.35, from 0.36 and 0.33. Prediction 124 is met but for the update it names (3,000). So
  clips of several lengths, shown to a model that already had the two-frame behaviour,
  mend most of the return to a distance in a longer clip and cost the lone token nothing.
  **Run 3 is begun, 2026-12-26** (commit `a47fbdc`): D10 from the released model, seeds 0
  and 1, 9,000 updates, a reading and the weights kept every 1,000, with `--resume`.
  Before it, on the server: `--resume` on the GPU (16-bit, 32 workers; killed after update
  25 of 60, went on from 20, ended at exit 0; 40.7 GB held at most; a save about 20 s, from
  the log); and `decord` gives the same frames in and out of order as played straight
  through (20 of 20 videos of the training list, 6 frames each), so that the change of
  order between D9 and D10 is no difference between them.
- **What moving alone is worth on real video: `pointtrack-ahead` built, tested and reviewed
  2026-12-26, run 2026-12-27** (`evals/input_format_study/ahead.py`; protocol §11, 2026-12-24,
  night, and "Built 2026-12-26" in it; predictions 114 to 117 as written then, 131 to 133
  new and before any run). Is a thing where its velocity says it will be, 1 to 24 frames
  later, and is its look there? Nothing is trained. An outside review proposed one
  mechanism for everything (a look and a velocity, moved, and a memory foretold and put
  right); all of it rests on this. A review of the code found the arithmetic right and that
  the lines could all be met while moving costs more than staying, over all the points of a
  picture: that is now asked too (133). A second review from outside: a miss as a share of the
  way was wrong where a patch is not 16 px of 256 (no model to be read is so), a share of
  what may be nothing is no longer given, and the edge of the picture, the mean over videos
  and the largest video are printed with every reading; its two questions of other files are
  answered by a test (a look is of its own frame alone, shown twice) and by the code (a look
  between patches has length 1). 18 tests; 79 planted faults, all caught.
  **Scored 2026-12-27 on DAVIS (§11a): it does not hold.** Up to a quarter of a second ahead
  what is moved along its velocity is hardly nearer to what comes than what is left where it
  was (0.01 of 0.08 over every point; with the tracks' own velocity 0.02), and only 0.64 of
  the points that go one to two patches are where that velocity says. By the rule no step
  that carries by a constant velocity is built. The odds I had given were 7 in 10 for it.
- **Claim B asked again where it can be answered, built 2026-12-27, not run** (the user holds to
  claim B and asked for the flaws; protocol §11, 2026-12-27, with predictions 134 to 143 and
  the rule). The flaws: the memory was tested looking at every frame, between which 0.9 in
  100 points go a patch; the velocity was two frames gone on with at full strength; the
  test foretold and never looked again; and 133 had hardly any room. New: `foresee.py`
  (where a thing will be from all the places it was last found at, trusted as far as such
  paths go on, learned from other videos), read in `pointtrack-ahead` as `path`; and
  `pointtrack-loop` (foretell, compare, put right, a look every 1 to 12 frames, against the
  same with what is foreseen turned the other way, and against a wider window). A review
  before any run found the comparison in the loop unfair to foreseeing as first written;
  mended. RoboTAP decides the first; if it fails there it is not tried a third time.
  48 tests in the three files (257 in all that this touches pass); 160 planted faults, all
  caught. What was read before gives the same numbers to the last bit. A review from
  outside, before any run: the rule now says that it is read encoder by encoder, and what
  follows if 137 alone fails.
- **By how far a point moves, scored 2026-12-27 (§11a).** What D9 goes by is not read: the two
  controls differ too much in their own trends. D9's return to a distance at the end of a
  clip is at every speed (129 met). **`w14`'s share near 0 is in part two errors that cancel**:
  its answer for one point rises 1.5 times from 1 to 4 frames apart and falls back by 6
  (D9's lone token 1.6 to 1.9, Meta's 3.8 to 5.5, a perfect distance 6). That factor is
  given beside the share from here on.
- **D11, the next version, built 2026-12-27, not run** (`D11_DESIGN.md`; protocol §11, 2026-12-27,
  night, predictions 148 to 157 and the rules). D10 and five changes, each with a switch: speed
  asked of the raw tokens too, longer and uneven gaps, blocks covered and filled in from older
  frames, looks held on still pictures, moving patches first. Its screen is the first 3,000
  updates of the full run, which pauses there. New tests for every model: gaps to half a second,
  uneven clips, a point behind a cover (M5), the size of motion in the tokens (M3); each video's
  own frame rate; and a reader for Perception Test, which is sealed until the last weights of
  D11 are fixed. A review before any run found that a failed tracking would have ended a
  run for good, that the first form of a prediction would have stopped a run for being better
  than D10, and that a model which only copies could have passed M5; mended, and what a pass may
  be called is fixed beforehand. Not run yet.
- **Claim B asked again, scored 2026-12-28 (§11a).** Where a thing goes 2 to 4 frames ahead can be foreseen
  from its path, on all three encoders and both sets (134 to 137 met; 0.58 of what can be had on RoboTAP).
  Put into the simplest memory it is worth little: to look further around does better (138 and 141 failed,
  143 met). So the trained step is built next, against that path as its rival, and no velocity is put in the
  memory by hand.
- **D10 in full, scored 2026-12-27 (§11a): it holds the speed at the end of a clip on both seeds**
  (118, 119 and 121 met; share 0.21 to 0.48 at 4 and 6 frames apart at the end of clips of 4, 6 and 8
  frames, where D9 had 0.76 to 0.80 and the released model has 0.97 to 1.00). Not as good: on seed 1 it
  is higher in clips of 6 and 8 frames than alone by up to 0.22 (120 failed), the seeds are up to 0.12
  apart (123 failed), and tracking is 53.3 and 52.9 against the released 57.7 (122 failed). So D11 keeps
  the frozen copy for still pictures.
- **Is D10 good on one dataset only?** (the user, 2026-12-27; protocol §11, 2026-12-27, later.)
  Not known: it has been read on RoboTAP alone, which was looked at while it was designed.
  Queued on DAVIS (144 to 146); a set nobody has looked at is still to be found.
- **Two claims, kept apart from here on** (the user, 2026-12-26; design notes §28). A: the
  token holds the speed, so that its reader need not be told the time (the encoder is
  told). B: what a place holds is moved along its velocity, had by dividing in the open,
  and a memory is foretold, compared and put right. A result counts for one of them.
- **`pointtrack-distance` compares like with like**: a control read at the end of a clip of
  another length, at other labels or another size is no control for that reading, and it
  is said. Found when D9's rows (a clip of 8 frames) were to be set against the controls'
  (4 frames); nothing had been read with it.
- **To be run when the server is back, in this order** (nothing of it needs training but
  the last): (1) what is left of the screen of D10, read by prediction 124 (done); (2, done) does
  `decord` give the same frames in whatever order they are asked for: D9 was trained
  before they were asked for in order and D10 after; (3, done) a run of a few updates on the GPU,
  killed and gone on with; (4) `pointtrack-distance` on the rows of the common test, with
  the two controls; (5) tracking on the weights D9 kept, 0 to 9,000 (design notes §26); (6)
  run 3, if 124 allows it, with `--resume` in its command.
- **D10's cost, first try, 2026-12-25** (protocol §11a): a batch of 32 with a view of 8
  frames does not fit the 48 GB GPU while the encoder is trained; the run said so at
  its first update and nothing was trained. A reading of both layouts takes 12.6
  minutes (measured). Then measured, seven short runs: what an update holds goes by
  the frames of its batch (4.5 GB and 0.184 GB a frame, from views of 2 frames to 16),
  no video gave way to another at any length, and with 32 workers nothing waits for
  frames. **Set from it, before any update of D10**: a batch of longer views has
  fewer examples, so that it has no more frames than D9's batch (32, 26, 22, 17, 14
  for 2, 3, 4, 6, 8 frames), and the regulariser is weighed as in a batch of 32
  whatever the batch has. D1, D5, D8 and D9 are as they were.
- **The model without a teacher shown clips of several lengths (D10), built 2026-12-24,
  not run** (protocol §11, 2026-12-24, night, later; predictions 118 to 124). The first
  of the two urgent gaps. D9 with the drawn view made 2, 3, 4, 6 or 8 frames, evenly
  spaced, that end at the anchor frame, which are the clips the common test feeds;
  nothing else changed, and D1, D5, D8, D9 give the numbers they gave, to the last bit.
  The second gap (one seed) is met by running it on two. **The user's point on
  tubelets is on record there**: in every reading of Meta's model and of `w14` the
  pair measured lay inside one token, where LeVJEPA gets its motion by attention in
  every reading; a reading of `w14` across two tokens is not built. Order of runs: the
  cost of views of 8 and 16 frames; a screen of 3,000 updates from D9's weights; two
  seeds from the released model.
  Two reviews before any run (one independent, one the user brought) found no fault in
  what is trained on and mended what could have cost a run: a folder of weights written
  over, memory still held when a reading begins, a reading that is not a number
  passing the stop rule. **What D10 cannot show**: that more than the last two frames
  are used; the same token whatever came before is got most cheaply by looking at the
  frame before alone.
- **Following things through real video, DAVIS and RoboTAP, 2026-12-24** (protocol §11a;
  server, commit `609b170`; nothing trained). The two sets agree on every line; the
  figures here are DAVIS's. On RoboTAP **`w14` follows things as well as the model it began
  from** (0.60 of the moved frames against 0.59) and **D9 worse than the released
  LeVJEPA** (0.33 against 0.44). **The look of a thing goes with
  it** in the released V-JEPA 2.1 and LeVJEPA (`closer` 0.90 and 0.86 at 1 to 2 patches;
  107 met), and V-JEPA 2.1's tokens say which way it went once it has gone half a patch
  (0.89 and 0.91 at 1 to 2 and 2 to 4; 109 met). **The pixels do not on real video past
  half a patch** (0.58 and 0.52 where 0.92 and 0.80 were asked; 108 failed), which the
  rendered world had not shown. Going back tells a wrong match (0.96; 110 met). **The
  memory:** one never changed is on the point in 0.69 of the frames, one replaced by the
  latest look in 0.41, several views held to the first in 0.72. Where the thing looks
  least as at first the three best memories fall to 0.30 to 0.38 from 0.86 to 0.89, and
  several views get back 0.05 of that: **111 failed by the size asked** (+0.048 and +0.045 on
  the two sets where 0.05 was asked; the interval above 0 on both). The user's ruling: the
  size was chosen by judgement, the gain is small and holds on both sets, and the memory
  stays in the long-term design as a part to be trained. The
  velocity adds nothing to a memory (113 failed), and a memory that changes cannot tell
  that it has left the thing. By the rule: the step that moves content is designed for
  real video on V-JEPA 2.1, its velocity from pixels under half a patch and tokens over;
  foreseeing is left out of the memory. **Next, designed and not built:** what is
  foreseen by carrying (`pointtrack-ahead`, predictions 114 to 117; design, section 23).
- **What a step stands on, 2026-12-24** (protocol §11 and §11a; design, sections 19 to
  22). *Server.* On the trained S10 (`leaks.py`) the true velocity with a step that moves
  content reaches 0.67 where either alone reaches 0.33 to 0.47 and neither 0.30: 101, 102,
  105 met, 103, 104, 106 failed. By the rule S11 is not run in the rendered world and the
  step that moves content goes to real video. The trained LeVJEPA reads distance again as
  soon as it is shown four frames: it was trained on two. *Laptop, no claim.* At a fixed
  place the look of a moving thing turns back on itself within half a patch; along the
  thing it hardly changes. A velocity found by matching the pixels of two frames, with
  nothing learned but from foretelling frames, gives the step 0.54 where the model's own
  gives 0.21 and the true one 0.61. A thing that turns is lost by a memory that is not
  kept up to date. **Built and not run:** `pointtrack-follow`, which asks all three on real
  video; predictions 107 to 113 written.
- **Four questions on S10, 2026-12-24: two answered on the server, one put off, one
  screened out** (protocol §11 and §11a, 2026-12-24; design, section 17).
  **LeVJEPA holds which way a point went far past a patch** (way 0.92 at 1 to 2 patches,
  0.80 at 2 to 4, over a control of 0.12 and 0.16), so the wall at a patch is that of
  the small start. **S12**, time taken off by a formula, reads gaps never trained on
  (off by 0.14 to 0.17 of an octave, S10 0.47 to 0.65) with a step as good as S10's, but
  misses one line on one seed (degree 0.79 where 0.80 was asked): S10 stays. **S10 from
  random weights fails**: it learns the way along one line only. **With the step S10 has a
  better velocity buys little**: for how fast it reaches a quarter in all three, though
  S10r's speed is off by twice as much as the others'. On the laptop a better step buys
  nothing by itself either; the two together do. Whether that is so on the trained S10
  is the next run, `leaks.py`, predictions 101 to 106 and the rule written (protocol §11,
  2026-12-24, evening). S11, a step that carries content, waits for it; S13, the reversed
  view at short gaps only, did not pass its screen.
- **S10, scored 2026-12-23: the state splits into a look and a velocity**, in a
  rendered world, for moves of up to a patch between the frames shown, with no
  teacher and no label in the training that splits it; the encoder it began from
  had been taught displacement with labels (protocol §11a; design, section 16). Predictions 84 to 90
  all met on both seeds. The motion part is three numbers, a way and the logarithm
  of a speed; near, its share is 0.03 and -0.01 and its degree 0.85 to 0.93; still
  patches are at 0.09 of moving ones at most; the tokens keep the start's motion.
  Past a patch there is no velocity, and the step still reaches a quarter of what
  it could. Next by the rule: the step test, on S10. Not on LeVJEPA, not in the
  paper.
- **The split repaired, scored 2026-12-23: half of it. S8's motion part holds
  which way and not how fast, so no split is claimed** (protocol §11a; design,
  section 15). Met: 73, 74, 76, 77, 78. Failed: 75, 79, 80. The way is in m alone
  (directions 0.92 to 0.98) and the look holds no motion, but m goes with about the
  0.1 power of the speed, and the tokens lost motion (0.67 and 0.47 of the start's
  0.86 and 0.88). The leak test shows that S1's step took the way from the look
  and how fast from m. Next, if agreed: m as a way and a logarithm of the speed.
  *Before the run* (protocol §11, 2026-12-23; design, section 14).
  Read from the reports of the 18 arms: m is **one** number in every arm
  (1.00 to 1.02 of 8 directions). The repair, S8: the same frames with the
  motion the other way (m changes sign), and told c times the gap (m becomes
  m / c); two numbers, of which only the part that changes sign counts as
  spread; the look from one frame alone. On tokens made by hand, where S1's
  loss fails as on the server, m comes to 2.00 directions and a degree of 1.07 in
  speed on three seeds; the later look is guessed no better than before. To
  run: a leak test on the saved models (`whichway.py`, nothing trained) and S8
  from the two starts (`several.py --set repair`). Four arms that ask which part
  of the loss keeps motion are built and left for later. Three reviews before any
  run changed the loss, the test and the rule. `several.py` now refuses a second
  copy on the same folder, and `train.py` saves the model before it is read. A1
  to A11 and S1 to S5 give the same numbers as before, to the last bit.
- **A state split into look and motion, and a step in seconds,
  scored 2026-12-23: the state did not split** (protocol §11a; 18 arms in
  the rendered world with a flicker). Of predictions 47 to 56, 62 and 64
  only 47, 51 and 53 are met. The motion part m is 0 where nothing moves,
  holds no look, and says how fast but hardly which way; the look part a
  holds the motion as well (velocity gain 0.46 to 1.19 where under 0.25
  was asked). By the rule it is called neither a velocity nor a split and
  does not go to LeVJEPA. Seen, not predicted: as whole tokens S1 to S5
  keep the start's motion on both seeds with a share near 0 (sensitivity
  0.83 to 0.87; A8 0.84 and 0.67, A1 0.72 and 0.47), and S3 without a
  still view does too. A first look at why, with states made by hand
  (design, section 12; one seed, no encoder): the step works nearly as well
  with the way hidden in a (error 0.64) as in m (0.62; 0.72 if it is
  nowhere), because its network is told all of a. Likely the reason, not
  shown on the arms. The step test (step 3) is not built.
  *Before the run, 2026-12-22:* gate W passed on seeds 100, 0 and 1 (hold
  2, memory 0.0625 s, strength 0.5, the only setting of nine that passes
  both lines), by little: lowest ratio 0.81 for 0.8 asked, highest share 1.28 for 1.3
  allowed. Prediction 47 met. Step 2 is the arms S1 to S5 (`split.py`),
  what their two parts hold (`state.py`) and one command for the 18 runs
  (`several.py --set split`). One term was added while building: motion
  has to agree outside the still block, or an encoder that only knows an
  edited frame would pass for one that knows rest. **A review of the code,
  2026-12-22, before any arm ran**, found that a rule of place still met
  that term (it missed 8% of what is read; now 100%), and that a velocity
  hidden in the look could be used past the motion part; both closed, the
  second by a linear fading term and not by the patch-local network
  proposed, which left most of it open
  (`STATE_AND_STEP_DESIGN.md`; protocol §11,
  2026-12-22, last, and §11a). It serves the end goal, a JEPA that can move its state forward
  by any length of time, and not the present paper. Found while
  designing: the point-track readout gives sensitivity 0.000 on a
  perfect linear velocity code, so a reading of the velocity vector is
  added for the motion part; the rendered world does not hold the
  problem LeVJEPA has, so it is put in and checked by a gate before any
  arm; merging states made at different gaps is not an advantage of a
  speed code (displacements averaged and read with the average gap are
  right) and is not claimed. **Revised the same day after a review**,
  each claim checked by simulation first. Taken: a still view that cannot
  be recognised by two equal frames, look compared across real pairs, the
  spread defined, a two-step arm. Withdrawn: that a product of motion and
  time proves a velocity (a "moving" number undoes it), so whether m is
  linear in speed is measured. Not taken: detaching the spread, which
  lets m shrink to 0. My flicker fits LeVJEPA's still points on three
  pairs of gaps and misses the other three, so it is not called a model
  of them and gate W reads all six. Two faults would have passed every
  reading planned (a motion part with one direction only; texture hidden
  in it), so two readings were added as conditions. **Step 1, built and
  tested:** the flicker (`world.draw_flicker`), a start whose tokens hold
  it (`start.py --flicker`), the readings of the velocity vector
  (`vector.py`) and gate W with the command that chooses its setting
  (`gate.py`). The flicker was changed while building: as first written it
  would have had to be as strong as the picture. **A fault of mine found
  by the first real start:** the vector share as I had defined it (the
  slope alone) called that start, a displacement code, free of the gap.
  It is now the slope over the degree, with a floor, and predictions 49
  and 50 were changed for it before any arm exists. With the new options
  off, starts, arms and readings are the same numbers as before.
- **Is the clock followed less on small moves when the move is exact?
  Scored 2026-12-23: the two runs of `w14` differ, so by the rule no cause
  is named and "we do not know its cause" stays** (`run clockcurve`;
  protocol §11, evening and night, and §11a). The weak response is there on
  exact, steady motion too (0.40 and 0.45 at 1 px, 0.96 to 1.20 at 4 and
  8). Under the readout of 1 frame a small move is itself answered as
  weakly (ratio 1.02 and 1.14); under those of 4 and 6 frames the clock is
  followed a little less than the move (0.80 to 0.91), which at epoch 90
  touches the line. 65 to 68 and 71 met, 69 and 70 failed, 72 not decided.
  Paper: one sentence in the main text, a paragraph and a table in the
  supplement. What it was: Still images moved by an exact
  number of pixels, told 1 to 6 frames. It separates a clock that is not
  followed on small moves from a readout that answers little to small moves
  however they come about, by dividing the clock's effect by what the same
  change of the move does. It can sharpen one limitation and touches no
  claim; no training follows from it.
  *Changed the same night, before any output was read:* an outside review
  showed that the readout of 1 frame alone can take a failing clock for a
  weak answer to small moves. The verdict now asks all four readouts
  (protocol §11, night; prediction 72 added).
- **The mixed-frame-rate task, scored 2026-12-22: no gain is claimed,
  and by the rule no new training arm is run for this submission**
  (protocol §11a; `acrossrates.py`; five encoders on RoboTAP; a probe on
  the test's own point tracks, not a downstream benchmark). Six of
  eleven predictions met (29 to 33, 37), five failed (34, 35, 36, 38,
  39). *Moving or still*, a classifier fitted at 6 frames and used at 1:
  inside one point 0.84 for the released encoder and 0.84 for `w14`;
  balanced accuracy 0.89 and 0.92, but 0.92 for both controls too, and
  0.93 for the released encoder with no label once its tokens are
  translated. *Retrieval* across intervals: `w14` is off by 0.86 octaves
  shown 1 apart from a gallery at 6, the released encoder by 1.26, and
  by 0.89 once told the interval. The rule asked for both. **It corrects
  the paper:** `w14`'s lead on still points (1.60 octaves against 0.60)
  belongs to readouts fitted on moving points only; a classifier fitted
  on both kinds ranks 0.97 on the released encoder.
- **Where each readout puts moving and still points, read 2026-12-22**
  (protocol §11a; no prediction). `w14`'s readouts fitted on all four
  intervals state moving points rightly and put still points 0.8 to
  1.1 octaves above where its 6-frame readout puts them, at every
  interval: the smaller separation is still points raised. Those
  readouts are fitted on moving rows only.
- **The false clock on RoboTAP, scored 2026-12-22: `w14` follows it on
  the second set too** (protocol §11a). Clock share at 2, 4, 6 frames:
  epoch 90 1.03, 1.02, 0.78; seed 1239 1.06, 1.10, 0.93; the timed
  control 0.19, 0.16, 0.15; at 1 frame, given and not counted, 0.69,
  0.69, 0.23. Predictions 25, 26, 27 met, 28 failed (the runs are 0.15
  apart at 6 frames), so both runs are given and no single range.
  Prediction 46 met: how far the point moves orders the response as on
  DAVIS (fastest less slowest +0.58, +0.50, −0.01, −0.42).
- **Stage D, the rest of the scores, 2026-12-22** (protocol §11a;
  the chain ended with all 23 steps at exit 0). **By the rules the
  claim is the one for four terms** (D9: the three and the timed
  difference term), one seed and one model, with D1's loss of motion
  beside it. Lone-token share on DAVIS at 1, 2, 4, 6 frames: released
  1.04 to 1.17, D5 0.91 to 1.14, D1 0.49 to 0.61, D8 0.84 to 0.94, D9
  0.19 to 0.23. D8 on RoboTAP 0.68, 0.59, 0.54 with motion lost (0.44
  to 0.66). False clock, lone token, 2, 4, 6 frames: D9 0.58 to 0.60
  on RoboTAP and 0.72 to 0.83 on DAVIS; D1 0.42 to 0.47 and 0.35 to
  0.43; D8 0.22 to 0.25 and 0.13 to 0.17. Moving less still shown 1
  apart (6-frame readout): released 0.15, D5 0.05, D1 0.40, D8 0.45,
  D9 0.77; from 6 apart D9 loses 0.88 where the released model loses
  1.57. Tracking: released 57.7, D1 57.6, D8 55.8, D9 53.5, D5 46.2.
  Predictions: 3 and 7 met for D1 by the letter; the DAVIS half of 2
  failed for D1 at one pair (0.61 where under 0.6 was written) and
  holds for D9; 4 failed (0.57 of the released model's loss, under
  half written); 6 failed (D8 falls 0.60 of D1's way, under half
  written) and D8 does not do as D1. Said with the claim: the share
  stops at 0.28 to 0.38 (RoboTAP) and 0.19 to 0.23 (DAVIS); at the
  end of a clip D9 is at 0.68 to 0.80 and 0.45 to 0.71; it follows
  its clock by 0.6 to 0.8, not 1; tracking is 4.2 under the released
  model. Not predicted: the baseline D5 loses 11.5 points of
  tracking, more than D9, so the 4.2 cannot be put down to the four
  terms; why is not known. The rate term (11, 12, both met): it
  fell to a twentieth in both parts in D1 and D9 and rose to 1.42 of
  itself in D5; it ends near 0 at the map while the share does not. Not compared: D9 with
  `w14` (pairs aligned differently). Paper: the supplement has the
  run; the limitation that nothing was trained on video without a
  teacher is replaced by what one run showed.
- **Stage D trained 2026-12-20 and 21** (protocol
  §11, 2026-12-21; server, commit `2e9b63e`). Readings on the way, 40
  videos: D1 stopped by the rule at update 2,000 (sensitivity 0.73 to
  0.55); D5 ran 9,000 and did not change; D9 ran 9,000, kept the
  motion (0.70) and ended at a share of 0.40, 0.36, 0.33, nearly all
  of that change before the released weights were trained; D8 stopped
  at 3,000 (0.57). A run of 9,000 took 12.6 hours, not the 6.6 quoted
  (8 workers decode too slowly). The scoring is running. The paper is
  not changed until it is read.
- **The reading after the map, built 2026-12-21, scored above** (protocol
  §11, 2026-12-21). The terms act on a linear map of the tokens
  (1,024 to 256) and the test reads the tokens, so the rate term can
  be met at the map with the tokens left as they were. `run pointtrack
  --through-map saved` reads every token through the run's saved map;
  `--through-map random` is the control; both record the map's
  singular values. Four predictions on record (D9 after its map is a
  speed code; a random map does not do it; D5's map does not; D1's
  map lost the motion) and the rule for what is said. 24 planted
  faults, all caught.
- **The difference term scored 2026-12-19 (protocol §11a): in the
  rendered world the timed form removes F10.** From random weights,
  no teacher and no label, both seeds: `A8r` is a speed code (share
  −0.14 to 0.06, sensitivity 0.39 to 0.68; clock share 0.55 to 1.88),
  where `A1r` holds no motion (0.00) and the baseline a little (0.18
  at most). Four of five predictions met (the one on `A8r` was put
  near even odds). **Failed: the published form on the baseline
  (`A9r`) was to bring motion in as a displacement code and brought
  none** (sensitivity 0.11 at most). The laptop's stage A is
  reproduced on the server (A1: share 0.00 to 0.15, sensitivity 0.58
  to 0.85). From the displacement code A8 is read a little better
  than A1 (0.68 to 0.91). By the rule a difference arm is added to
  stage D, predictions first. Not shown: that it is the timing of the
  term (the design with the published form was not run).
- **Stage D revised 2026-12-19** (run and scored since, 2026-12-21 and 22; protocol §11, 2026-12-19,
  last). Term 1 unsplit; batch 32 by gate B3's rule (24 or 16 only if
  the 20-update check does not fit); a fourth arm D9 = D1 plus the
  timed difference term, as the guard against F1; four new predictions
  (D9 keeps motion as well as D1; D9 is a code at a fixed interval;
  both parts of the rate term fall in D1; it does not fall in D5).
  Order: 20 updates of D9, then D1, D5, D9, D8.
- **What gate B2's floor is made of, scored 2026-12-19 (protocol
  §11a): it is of each patch, not of the frame.** The part every token
  of a frame shares holds 0.18 of the still rows' distance at 2 against
  4 frames (0.11 to 0.27 over six pairs): predicted half or more,
  **failed**. With it taken off, moving less still is above 0 at two
  pairs of six and below 0 at three: predicted above 0 at all,
  **failed**. The gate's line is still not met by what is left (0.146
  against 0.134): predicted, met. Not explained. Term 1 stays unsplit.
- **What gate B2's floor is made of, as built 2026-12-19**
  (protocol §11, 2026-12-19, later). `run pointtrack-still
  --frame-means` splits the distance between pairs into the part every
  token of a frame shares (the mean over its patches) and the rest.
  Three predictions on record (most of the floor is shared; what is
  left follows motion; the gate's line is still not met by what is
  left). Decided before the run: term 1 stays on every patch token,
  unsplit, and every stage D run reports the rate term in the same two
  parts, so which part falls can be seen.
- **The two other combinations scored 2026-12-19 (protocol §11a):
  neither lets motion in.** `A10r` (the design with the published
  form): sensitivity 0.02 at most, as predicted. `A11r` (the baseline
  with the term over its own horizon): 0.03 at most, **predicted to
  hold motion as a displacement code: failed.** So from random weights
  motion enters in one cell of six: the design with the difference of
  a later frame predicted from one moment's tokens. Neither half alone
  does it. Not known: which of the clock, the rate term and a horizon
  in seconds the term needs beside it. Not made: "the term brings
  motion in and the clock decides which code".
- **The two other combinations, as built 2026-12-19** (protocol
  §11, 2026-12-19): A10 (the design plus the published form) and A11
  (the baseline plus the term over its own horizon), from random
  weights, two seeds, by `several.py --set attribution`. Three
  predictions on record: A10 holds no motion, A11 holds it, as a
  displacement code.
- **A term against F10, as built 2026-12-18** (protocol §11,
  2026-12-18, later). MotionJEPA (arXiv 2609.23881) adds a term that
  predicts the embedding of the difference of two frames; it is given
  no time. Two arms of stage A: A8 (the design plus the term in a
  timed form: difference over a horizon, predictor told the horizon)
  and A9 (the baseline plus the term as published). Fourteen runs by
  one command (`app/rate_views/several.py --set difference`), from a
  displacement code and from random weights, two seeds. Five
  predictions on record; if A8 from random weights holds motion as a
  speed code, a difference arm goes into stage D. 28 tests, 47 planted
  faults all caught (one after a test was added).
- **Stage D built** (run and scored since, 2026-12-21 and 22; protocol §11, 2026-12-18, later;
  `app/rate_views/stage_d.py`, `timed.py`, `video.py`). The released
  LeVJEPA ViT-L trained with the three terms and no teacher on the
  videos `w14` used, by `w14`'s recipe (9,000 updates, batch 16). Time
  enters as a vector added to the patch embeddings of later frames,
  zero at the start; the rotary position is left as the frame index.
  Arms D1 (the design), D5 (baseline), D8 (the terms on the summary
  token only). The point-track test's own command reads the saved
  weights every 500 updates and a fall of sensitivity of 0.15 stops
  the run. Saved weights load into every evaluation with
  `--levjepa-weights`. Eight predictions and the rule for the claim on
  record. Built for the case that gates B1 and B2 pass; **B2 did not,
  so it is on hold** (above). 51 tests, 77
  planted faults all caught (9 after tests were added or made
  stricter).
- **CleanJepa** (read at commit `19b705d`, not run): same call and
  token order as V-JEPA, no time input, a recipe without a teacher in
  the family of stage C. The terms need tensors only. Design file §11.

## 9. Corrections on record

Statements made during the project that turned out wrong.

| Statement | Correction |
|---|---|
| "An arm counts if it beats the control by 2.6" | one seed pair; not a valid rule |
| "From-scratch models do not use time" | rested on a defective clip mode |
| "LeVJEPA needs about 28 times less compute" | the paper says 5.6 to 20.8 times at matched epochs and data; the code's readme says about 28.5 times for the released ViT-L against V-JEPA 2 as released. Two different comparisons |
| "LeVJEPA trains on one GPU in 12 hours" (2026-12-16) | that run is a ViT-Tiny on eight videos; no cost for a ViT-B on one GPU is on record |
| "LeVJEPA's patch tokens, with no loss of their own, will be read less well than V-JEPA's" (prediction of 2026-12-16) | they are read as well as Meta's ViT-L and a little better than ViT-B; the ViT-B range quoted in that prediction was its DAVIS reading, written against RoboTAP |
| "Predicting across varied gaps forces a velocity code" | the task needs only ratios of intervals |
| "Draw the two intervals tied first" | G0 showed they must be drawn separately |
| "Direction is readable at the patch embedding for small motion" | it is not linear at that depth |
| "`w9` will land nearer 1 than 0" | it landed at 0.32 |
| The first launch of `w8` and `w9` | the new loader refused dataset weights, which every config sets; fixed in `41007a6` |
| A training log read as `w9` | it was `w10`; the new loader had not yet run |
| "A1's clock share will be 0.7 to 1.3" (stage A, 2026-12-17) | 0.58 to 0.80 on two seeds; the code is a speed code by its share, and a false clock moves the readout by less than a true one would |
| "A6, with the targets detached, will read as A1" | share as A1's, sensitivity 0.55 against 0.74 and direction mostly lost |
| "With tokens of two frames A1 will read as with a token per frame" | share 0.27 to 0.39 against 0.03 to 0.13, one seed |
| "The baseline A5 will keep a share of 0.7 or more" | 0.695 at one pair of four; its share falls slowly through the run with no clock, not explained |
| "Stage A takes about 20 minutes an arm" (1.5 to 3 hours in all) | 58 to 61 minutes an arm with three running together, 4 hours 15 minutes in all; it should have been offered to the server |

---

## 10. Server reference

| Item | Value |
|---|---|
| Machine | one Quadro RTX 8000 (48 GB), 96 cores, conda env `modeldeploy` |
| Repo | `/home/user/Documents/dhvanil/RnD/vjepa2` |
| Runs | `/home/user/Documents/dhvanil/RnD/runs/pretrain_3/ladder/<arm>` |
| Study results | `/home/user/Documents/dhvanil/RnD/runs/g0/<model>`; per run in `<arm>/g1` |
| DAVIS | `/home/user/Documents/dhvanil/RnD/datasets/DAVIS` |
| Training videos | `/home/user/Documents/dhvanil/RnD/datasets/sav/train_paths.csv` |
| Checkpoints | `/home/user/Documents/dhvanil/RnD/checkpoints/` (Meta ViT-B, ViT-L, LeVJEPA) |
| Local configs | `configs/train_3/local/` (written by `make_ladder_configs.py --local`) |
| One training run | 9,000 iterations, about 5 h, about 1.9 s per iteration |
| Per-run files | `log_r0.csv`, `diag_r0.csv`, `timing_r0.csv` (interval sampling), `anchor_r0.csv` (anchor), `canonical_r0.csv` (canonical targets), `e9/e19/e29.pth.tar`, `latest.pth.tar` |
| Logs in the repo folder | `<arm>.log`, `g1-velocity-<arm>.log`, `g1-tracking-<arm>.log` |

Scoring one finished run:

    python -m evals.input_format_study.run tracking --run <run folder> --out <run folder>/g1 --davis <DAVIS> --formats F0,F3,F5
    python -m evals.input_format_study.run velocity --run <run folder> --out <run folder>/g1 --davis <DAVIS>
