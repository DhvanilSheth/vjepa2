# V-JEPA 3: progress record

Last updated: 2026-11-27.

This file tracks what has been done, what it showed, and what comes next.
Details live elsewhere: [README.md](README.md) explains the code and every
flag, and [LADDER_AUDIT.md](LADDER_AUDIT.md) lists every audit finding by ID.

## 1. Goal

Find out which changes to V-JEPA 2.1 measurably improve how well it
understands motion and tracks objects, with evidence we can trust, on one GPU.

What this can and cannot show:

- It **can** show "change X improves tracking over a matched, unchanged model".
- It **cannot** show "better than Meta's published model": that model trained
  for 135,000 iterations on far more data and hardware.

The plan has four steps:

1. Screen changes one at a time against a control (the "ladder").
2. Score every run on object tracking.
3. Rank the changes against the measured noise and combine the winners.
4. Confirm the combination with one long run.

## 2. Status

| Step | State |
|---|---|
| Code for the first eight arms, behind flags, tested | done (commits `139fc76` to `1b8271f`) |
| First ladder: eight 5-hour runs on the server | 7 finished; `n2-derf` stopped at epoch 3 on evidence |
| Tracking scores, single-frame mode | done for the 7 finished runs |
| Audit of theory against implementation | done; no implementation bug in any arm |
| Second control run (training noise) | done 2026-11-27 (`a0-control-s2`, seed 1239): **32.3**, which is 2.6 points below `a0-control` |
| Meta's released ViT-B scored with our test | done 2026-11-27: **68.9** (paper: 67.0) |
| Tracking scores, 16-frame mode | done 2026-11-27 for the 7 healthy runs; it fits in memory |
| Ranking against noise | done 2026-11-27: no change is separable from training noise; `n1-dyt` is clearly worse (section 4) |
| Second round built: regularisers, released-encoder start, tools, fixes | done, pushed (`cbd11a0`) |
| Time-focused arms (future prediction, 12 fps, whole-frame masks, whole-clip use), from scratch and on the released encoder | done, pushed; 259 tests pass |
| Second round run | not started |
| Combination and long confirming run | not started |

## 3. Timeline

| Date | What happened |
|---|---|
| 2026-07 | Papers collected; analysis of V-JEPA 2.1 (`V2_1_ANALYSIS/`). |
| 2026-11-16 | Fork `app/vjepa_3` with RoPE frequency control, Cayley-STRING, FFN and norm flags, the isotropy reading, a clustering probe, and the ladder generator. Every flag defaults to 2.1 behaviour. |
| 2026-11-24 | Screening recipe fixed for one Quadro RTX 8000 (float16, batch 16, 9,000 iterations, about 5 h a run). Tracking probe on DAVIS 2017 added. |
| 2026-11-24 to 26 | First ladder on the server. The machine rebooted on 2026-11-25 17:01 during `p3-string`; that run was resumed from its epoch-14 checkpoint. |
| 2026-11-25 | First tracking scores (`a0`, `p1`, `p2`). |
| 2026-11-26 | Six-reviewer audit of all eight arms (`LADDER_AUDIT.md`). Server checks 1–4 run. `n1-dyt` found collapsed; `n2-derf` stopped. Remaining arms scored. Second control started. Second round built (section 7). |

## 4. Results of the first ladder

DAVIS 2017 val, 61 objects in 30 videos, single-frame mode, epoch 30. The
range is the 95% range of the difference to the control when the 30 videos
are resampled. It covers test-set noise only.

| Run | What changed | J&F | vs control | 95% range | Objects better / worse | Reading |
|---|---|---|---|---|---|---|
| `f2-relu2` | squared-ReLU feed-forward | 36.2 | +1.4 | +0.1 to +2.9 | 32 / 29 | weak positive; a few objects carry it |
| `p2-theta-temporal` | RoPE base 100 on time only | 35.2 | +0.3 | −0.6 to +1.2 | 31 / 30 | not tested yet: this mode cannot see time |
| **`a0-control`** | nothing | **34.9** | – | – | – | – |
| `p1-theta100` | RoPE base 100 on all axes | 34.2 | −0.6 | −1.6 to +0.5 | 25 / 36 | no evidence of a gain |
| `f1-swiglu` | SwiGLU feed-forward | 33.9 | −1.0 | −2.1 to +0.3 | 19 / 42 | no evidence of a gain; different start from the control |
| `p3-string` | Cayley-STRING learned basis | 33.5 | −1.4 | −2.6 to −0.4 | 24 / 37 | worse; and adds no capacity (audit S-01) |
| untrained encoder | – | 28.1 | −6.8 | – | – | the floor of this test |
| Meta's released ViT-B, as released | – | 68.9 | +34.0 | – | – | the ceiling we can see; paper reports 67.0 |
| `n1-dyt` | Dynamic Tanh for LayerNorm | 18.7 | −16.2 | −20.3 to −12.4 | 3 / 58 | collapsed |
| `n2-derf` | Dynamic erf for LayerNorm | – | – | – | – | stopped at epoch 3 with `n1-dyt`'s early signature |

Meta's released ViT-B (2026-11-27, single-frame mode): J&F 68.9 (J 66.0, F
71.9); small objects 47.3, medium 71.2, large 78.7. Our from-scratch control
scores about 10 / 30 / 50 on the same three groups. Two things follow: our
test agrees with the paper to within 2 points, so it can be trusted as a
yardstick; and the loader for released files works on a real file.

### Ranking against training noise (2026-11-27)

The second control, same config with seed 1239, scored 32.3 in single-frame
mode and 32.4 in 16-frame mode. The gap between the two controls is 2.6
points in both modes. This is one pair of runs, so 2.6 is itself a rough
estimate. `scripts/compare_tracking.py` verdicts, each arm against
`a0-control`:

| Run | Single-frame | vs control | 16-frame | vs control | 95% range (16-frame) | Verdict |
|---|---|---|---|---|---|---|
| `p2-theta-temporal` | 35.2 | +0.3 | 35.9 | +0.9 | −0.1 to +2.0 | not separable |
| `f2-relu2` | 36.2 | +1.4 | 35.5 | +0.5 | −0.8 to +1.7 | inside training noise |
| **`a0-control`** | **34.9** | – | **35.0** | – | – | – |
| `p1-theta100` | 34.2 | −0.6 | 34.5 | −0.5 | −1.9 to +0.8 | not separable |
| `p3-string` | 33.5 | −1.4 | 34.1 | −0.9 | −2.1 to +0.0 | inside training noise |
| `f1-swiglu` | 33.9 | −1.0 | 33.1 | −1.9 | −3.4 to −0.4 | inside training noise |
| `a0-control-s2` | 32.3 | −2.6 | 32.4 | −2.6 | – | the noise yardstick |
| `n1-dyt` | 18.7 | −16.2 | not run | – | – | clear: worse |

Two readings:

- **No change in the first ladder is kept or dropped on its score.** Every
  healthy arm sits inside the gap between two runs of the unchanged model.
  `n1-dyt` and `n2-derf` are dropped because they collapse.
- **Showing the model 16 frames instead of one does not help it track.** Every
  run scores the same in both modes to within a point. These from-scratch
  models make no visible use of time, which is the gap the time-focused arms
  (section 8) are aimed at.

Health of the runs (server checks, `LADDER_AUDIT.md` section 4):

- Six runs show the exact float16 scale trajectory of a run with no skipped
  step, no NaN, and configs that differ from the control only in the declared
  keys.
- `n1-dyt` lost 8–9 steps to float16 overflow, its loss fell to 0.17 (control
  0.51) and its isotropy reading stayed above 800 (control 34).

Isotropy reading at the end of training against the tracking score: the
reading separates the collapsed run from the healthy ones, and shows no
relation to the score among the six healthy runs.

## 5. What we have learnt

1. **The setup works.** Training is stable in float16, the audit found no
   implementation bug, and the tracking test separates a trained model from an
   untrained one by 6.8 points.
2. **Removing LayerNorm breaks this model as it stands.** LayerNorm sets the
   starting scale the initialisation relies on, keeps gradients inside
   float16's range, and gives every token a centred, fixed-size output, which
   is one of the conditions that keep a JEPA from collapsing. The published
   DyT and Derf results all have a target anchored from outside (labels,
   pixels, or explicit centring); ours is the model's own output.
3. **STRING, as built, cannot add anything.** With frozen frequencies its
   learned basis folds exactly into the attention weights. It tested
   optimisation only, and came out slightly worse.
4. **The screen catches breakages but cannot rank small gains.** Two runs of
   the unchanged model differ by 2.6 points, so a single run per arm can only
   show effects of about 3 points or more. Published gains for these changes
   are about 0.5 points on image classification.
5. **Most of the first ladder was not aimed at the goal.** Five of seven
   changes are generic network tweaks. Only the two RoPE changes touch time,
   and single-frame mode cannot see time.
6. **`f2-relu2` did not hold up.** Its +1.4 in single-frame mode is inside
   training noise and falls to +0.5 in 16-frame mode. No second seed is
   planned for it.
7. **The from-scratch models do not use time.** 16-frame mode scores the same
   as single-frame mode for every run (section 4).

## 6. Known limits of the screen

These apply to every number in section 4.

| Limit | Consequence | What addresses it |
|---|---|---|
| One run per arm; two runs of the same config are not identical (audit L-06) | Training noise measured once: 2.6 points between two controls | More seeds with `--seed` before believing any gap under about 3 points |
| 30 test videos; single videos swing by 20 points between runs | A 1-point gap can come from one or two videos | `scripts/compare_tracking.py` resamples by video |
| The same 30 videos are used to choose between changes | Choices can fit this test set rather than tracking in general | Few comparisons; a second seed before believing a win; a held-out benchmark before any claim (not chosen yet) |
| 7,376 training videos, seen about 20 times each | The screen measures learning from little data; a ranking may not hold at scale | The long confirming run; the released-encoder family (section 7) |
| ViT-B from scratch, 9,000 iterations, batch 16 (audit C-10) | Scores are far below the paper's 67; this is "2.1's code on a small recipe", not V-JEPA 2.1 | Same for every arm, so comparisons stay valid |
| Single-frame mode gives every token time position 0 (audit R-07) | It cannot judge a change to the time axis | 16-frame mode |

## 7. What was built on 2026-11-26 (second round)

Everything is behind flags that default to 2.1 behaviour. With all of them at
the default, the training loop still produces the same checkpoint as Meta's
2.1 loop, bit for bit. Nothing here has run on the GPU.

**New experiments**

| Arm | What it tests | Compare with |
|---|---|---|
| `s1-sigreg` | SIGReg (LeJEPA) added to the loss, on the encoder's patch tokens | `a0-control` |
| `s2-visreg` | VISReg added the same way | `a0-control` |
| `n3-dyt-sigreg`, `n4-derf-sigreg` | `n1-dyt` / `n2-derf` with SIGReg (added 2026-11-27) | `a0-control`, `n1-dyt` |
| `t1-future` | Future prediction: for one of the two masks, the encoder sees only the first half of the clip | `a0-control` |
| `t2-fps12` | Frames 12 per second instead of 4 (smaller movements between frames) | `a0-control` |
| `t3-frames` | Whole moments hidden instead of regions: 6 of 8 time-steps hidden and predicted from the other 2 | `a0-control` |
| `t4-whole-clip` | The whole clip is used evenly, instead of mostly its first three quarters | `a0-control` |
| `w0-warm-control` | Encoder started from Meta's released ViT-B; nothing else changed | – (it is a control) |
| `w2-warm-theta-temporal` | Time-axis RoPE change on top of the released encoder | `w0-warm-control` |
| `w3-warm-future` | `t1-future` on top of the released encoder | `w0-warm-control` |
| `w4-warm-fps12` | `t2-fps12` on top of the released encoder | `w0-warm-control` |
| `w5-warm-frames` | `t3-frames` on top of the released encoder | `w0-warm-control` |
| `w6-warm-whole-clip` | `t4-whole-clip` on top of the released encoder | `w0-warm-control` |

Points to keep in mind:

- **Regularisers.** They are added next to the EMA teacher, not in place of
  it, and act on patch tokens because 16 clips are too few to shape a
  distribution. Both choices differ from the papers. The weights (0.1 and
  0.05) are first guesses, set so each adds about a third of the main loss's
  gradient on the encoder at the first step.
- **Released encoder.** Only the encoder can be carried over. Meta's ViT-B was
  made by distillation and its predictor does not fit this training loop, so
  the predictor starts untrained. Two guards protect the encoder from it: no
  encoder update for the first 900 iterations, then a tenth of the learning
  rate. Both are first guesses. The encoder's architecture matches ours
  exactly (158 of 158 weight tensors).

**Tools**

| Tool | What it does |
|---|---|
| `scripts/preflight_arm.py` | One real training step of an arm against the control, on a laptop, in seconds. It flags both norm arms and passes the rest. Run it before any new arm goes to the GPU. |
| `scripts/compare_tracking.py` | Scores against a control with the 95% range, and the gap between two controls as the noise yardstick. |
| `make_ladder_configs.py --local` | Writes configs with the server's real paths into a folder git ignores, so tracked files are never edited by hand. `--seed N` writes repeat runs. |
| Tracking probe `--released` | Scores one of Meta's released encoders with our test. |

**Fixes from the audit**

| Finding | Fix |
|---|---|
| L-20, C-17: `persistent_workers` was never read; workers respawned 19 times a run (about 35 minutes) | The key is read. Kept `false` in the screening recipe so new arms stay comparable with the first ladder. |
| L-10: checkpoints written in place; a failed save only logged | Written to a temporary file and renamed. A failed final save stops the run. |
| L-10: a crashed run did not stop a shell loop | The launcher exits non-zero when a run fails. |
| L-25: server configs were hand-edited copies | `--local` (above). |
| N-22: nothing would have caught the DyT failure early | `preflight_arm.py`. |
| C-22, L-26: no test ran the training loop | `tests/train/`: the real loop, end to end, on CPU. |
| Section 3 of the audit: eight documentation errors | Corrected in the README and code comments. |
| C-04: no gradient clipping | `optimization.clip_grad` (off by default). |

**Verification**

- 259 tests pass, 4 skipped (3 need a GPU, 1 needs Faiss).
- 31 deliberate breakages of the new code were each caught by a test.
- Not verified: anything on the GPU or in float16 for the new paths; loading a
  real released file; `persistent_workers: true` on the server.

**Listed by the audit, not built**

| Item | Why not |
|---|---|
| Learnable RoPE frequencies in place of STRING | New positional design; needs its own review. STRING's result was negative. |
| A norm-free arm that can train | Needs a new initialisation, not a rerun. Parked until the ladder is ranked. |
| SwiGLU with a matched initialisation | Needs a second control with the same initialisation; no sign of a gain so far. |
| Spatial-only RoPE base (`[10000, 100, 100]`) | Config-only; `p1` and `p2` already imply its result. Add it to `ARMS` if wanted. |
| Exact resume (saving RNG state) | A resumed run differs only at the level of a different seed. |
| Recipe changes for the long run (later context-loss ramp, EMA ramp; audit C-11, C-12) | Config-only (`lambda_warmup_frac`, `ema`); to be set when the long run is planned. |

## 8. Back to first principles (2026-11-26)

What tracking needs from the encoder, against what training does today:

| Need | Today | Gap |
|---|---|---|
| Features that separate objects | From scratch on 7,376 videos | Comes mostly from scale: we score 35, Meta's ViT-B 67 |
| The same point keeps its feature over time | The same region is hidden in every frame | Nothing in the task requires following anything through time |
| Small movements | Frames 0.25 s apart, two frames per token | The tracking test runs at 24 fps |
| Small objects | 256 px, 16 px patches | Small objects score about 10, large about 50 |
| A score that sees time | Single-frame mode | It measures still-image features |

**A finding about how clips are fed** (README §9.10, measured on the real mask
generator): the end of every clip is largely unused. About a quarter of all
tokens are neither shown to the encoder nor asked about, nearly all in the
last two of eight time-steps, because Meta's generator cuts each batch's token
lists to the shortest one and always cuts from the end. In the last time-step
the encoder sees 3% of the tokens and is asked about 7%. This is upstream
behaviour, not something we introduced. `t4-whole-clip` changes it: it cuts
at random instead of from the end, so every time-step gets the same share.

**The continuous-time idea** (2026-11-26). A video is a set of samples of a
continuous world, so the model should be asked for moments it was not given:
hide whole frames and predict them from the frames around them, until it can
describe any moment, including ones between recorded frames. `t3-frames` is
the settings-only half of this (whole time-steps hidden). `t1-future` is the
forward-only version. The other half is not built: time positions in seconds
instead of frame counts, and several frame rates per video. It is worth
building only if `t3-frames` or `t1-future` shows a gain in the 16-frame
score. The model predicts features, not pixels; turning those into images
would need a separate decoder.

**Papers checked and set aside**

| Paper | Why it does not apply |
|---|---|
| 2611.24778, Counterfactual World Models | Encoders are frozen; only a small action-conditioned predictor is trained, and the correction is applied at inference. Its "disturbance" is a hidden physical force, not noise in the video. No tracking, masking or frame-rate content. (Main body read; appendices not.) |
| 2610.39302, Platonic Representation Hypothesis with JEPAs | Text and image alignment theory. Abstract only read. |

**Not built: mixed frame rates and a real clock.** Sampling each video at
several frame rates needs an addition to the data loader (one rate per run
today), and it only makes sense with time positions in seconds: positions are
frame counts today, so at mixed rates the same gap would mean different
amounts of real time.

### 8.1 Masking by content, with real time (design in progress, 2026-11-27)

Nothing in this subsection is built. It records the logic agreed so far.

**Aim.** One masking rule that is correct for an image and for video at any
frame rate, with difficulty rising over training. Time understanding is the
aim; tracking is the yardstick.

**Three kinds of hidden patch**, by where its content can be found:

| Kind | Where its content is | What the model must do | Value |
|---|---|---|---|
| Copy | same place, another time, unchanged | nothing | none; with an absolute-error loss (`loss_exp: 1.0`) it pushes as hard as a hard patch, so it adds noise |
| Follow | another time, a different place | find the same thing and carry it over | this is tracking |
| Imagine | nowhere visible | infer it from the surroundings | teaches what objects are |

V-JEPA's mask (same region for the whole clip) has no Copy, is mostly
Imagine, and has Follow only where something crosses the mask's edge.

**The rule.** Never ask for a patch that looks the same as a patch that is
shown at the same place. Stated on pairs (shown patch, asked patch), so slow
drift needs no grouping. Copy is then impossible for any amount of masking.
A still place costs one shown patch however many frames sampled it, so extra
frames from a high frame rate add nothing to ask about.

**One description for every input.** A sample is a set of frames with real
times in seconds; a patch is (time, place). An image is one frame: all time
differences are zero, so the time axis has no effect, and every hidden patch
is Imagine. Each frame is turned into tokens on its own.

**Two dials, both scheduled over training progress.** `rho`: share hidden
completely (Imagine), in large blocks; active for images and video. `G`: the
longest time in seconds between a hidden changing patch and the nearest
moment shown (Follow); no effect on images.

**Earlier formulation, superseded.** A per-time-step hide fraction drawn from
a Beta distribution and shuffled over time was checked numerically. Its
"leak" (share of hidden patches whose place is visible at another time) was
0.48 to 0.90 with the first-guess settings, against 0 for V-JEPA. That
measure counted places, not content, and the design did not remove Copy.

**Open items.** (1) Deciding "unchanged": in progress, see below. (2) A gap
in seconds is not the whole difficulty; speed matters too. (3) Every clip in
a batch must show the same number of tokens. (4) The one-GPU loop cannot mix
images and video. (5) Single-frame tokens change the input layer for video.
(6) DAVIS alone cannot judge time understanding; a direct test is needed.

**Item 1, the change signal.** `scripts/measure_change.py` compares two
frames patch by patch after three steps, each needed on synthetic scenes with
a known answer: low-pass (noise), per-patch mean removal and gain fit
(brightness), smallest difference over shifts of up to `tol` pixels (camera
shake). Raw pixel difference fails: a 1-pixel shake (0.052) reads as more
change than a real 8-pixel pan (0.039). Dividing by each patch's contrast
also fails, because it amplifies noise in flat patches. On the synthetic
scenes the working signal separates the two groups by a factor of about 2,
which is too narrow to fix a threshold without real video.

**Measured on DAVIS val (2026-11-27, 30 videos, shift tolerance 1 px).**

- *No natural threshold.* At a 0.25 s gap the sizes of change form one
  spread-out group, not two. "Unchanged" is a matter of degree.
- *The signal lands on objects.* At 0.25 s and threshold 0.012, 28% of
  background patches read as unchanged against 4% of object patches. In the 6
  videos with a still camera (background changed in 1% to 30% of patches),
  objects read as changed in 95% to 100%.
- *Most DAVIS videos have a moving camera.* In 19 of 30, at least 75% of the
  background reads as changed. The signal cannot tell camera motion from
  object motion.
- *Copy is a smaller share than assumed at our time scale.* About 19% of all
  patches fall below 0.0105 at 0.25 s. At 1/24 s it is far larger: 50% of
  background and 27% of object patches at threshold 0.012. So the rule
  matters most at high frame rates.

The earlier assumption "most of a video is still" does not hold on DAVIS.

Re-run with a 3-pixel tolerance: the picture does not change. Background
unchanged at 0.25 s rises only from 28% to 35%, and the same 19 videos stay at
70% or more changed. So it is real camera motion, not hand-held drift.

**Decision (2026-11-27): camera motion is not a target.** Mapping a camera's
motion is a solved problem elsewhere (SLAM, 3D reconstruction), so the model's
effort should go to things that move on their own. The rule becomes: never ask
for a patch that looks the same as a shown patch at the same place *after
undoing the camera's motion*. A still camera is the case of zero motion, so
Copy and "explained by the camera" are one class. The kinds are then:
explained by the camera (not asked), Follow (moves on its own), Imagine.

**When both the camera and the object move.** Exact separation is not always
possible from pixels: an object that fills the frame, an object moving along
the camera's path, and a camera moving through depth are each ambiguous. The
rule does not need the separation. It needs to know what is trivial to
predict. So the definition adopted on 2026-11-27 is:

- *Question asked of each patch:* is it explained by the one motion most of
  the frame shares? If yes, it is not asked for.
- *Soft, not yes or no:* a patch is asked for with a weight between 0 and 1,
  in proportion to how much the shared motion fails to explain it. DAVIS
  showed no natural threshold.

| Case | Explained | Asked |
|---|---|---|
| Camera pans, small object moves | background | the object |
| Object fills the frame, camera follows | the object's body | background, and parts that move differently |
| Object moves along the camera's path | far background | the object and near still things |
| Camera moves through depth | almost nothing | almost everything (today's behaviour) |
| Water, leaves, crowds | nothing | all of it |

Nothing trivial is ever asked, and the worst case equals today. What is not
promised: that the asked patches are always the object. That needs depth.

`scripts/measure_change.py` estimates the shared motion as one shift for the
whole frame (`shared_shift`: coarse on the low-pass frames, then exact to the
pixel; decided by the median) and measures change again after undoing it. It
reports how many videos fall in each case, and on DAVIS whether the weight
(`unexplained_weight`) lands on the annotated objects. A `--videos` mode
samples the training videos, which have no masks. A single shift does not
describe zoom, rotation or depth.

**Measured with the shared motion undone (2026-11-27, threshold 0.012).**

| | DAVIS val (30 videos) | Training videos (200 of 7,376) |
|---|---|---|
| Patches changed at 0.25 s, as measured | background 72%, object 96% | 61% |
| ... after undoing the shared motion | background 40%, object 95% | 43% |
| Patches changed at one frame, after undoing | background 17%, object 72% | 20% |
| Median shared shift at 0.25 s | 22 px | 4 px |
| Videos: still / explained / partly / not explained | 1 / 1 / 18 / 10 | 30 / 32 / 110 / 28 |

- *The rule points at objects, modestly.* On DAVIS objects are 30% of the
  patches. Their share of the weight rises from 34-39% as measured to 46-58%
  after undoing the shared motion. About half the weight still lands on
  background.
- *Undoing the shared motion removes background, not objects.* Background
  changed falls from 72% to 40%; object changed stays at 95%.
- *Training videos are calmer than DAVIS.* At a 0.25 s gap 57% of their
  patches are explained by the shared motion, and 80% at a one-frame gap. A
  mask that hides whole moments would spend that share of its targets on
  trivial patches.
- *One shift is too crude for a third of DAVIS and a seventh of the training
  videos* ("not explained"); over half of both are only partly explained.
- *Still no two groups* after undoing the shared motion. The soft weight
  stands.
- The training-video reader works on real files (0 of 200 unreadable).

### 8.2 Continuing from Meta's encoder: `w0-warm-control` (scored 2026-11-28)

Meta's ViT-B encoder, our training loop unchanged, 30 epochs of the screening
recipe (`freeze_encoder_iters: 900`, `encoder_lr_scale: 0.1`).

| Checkpoint | Single-frame J&F | Small / medium / large | 16-frame J&F |
|---|---|---|---|
| Meta, as released | 68.9 | 47.3 / 71.2 / 78.7 | 62.3 |
| after 10 epochs | 68.3 | 47.0 / 70.1 / 78.4 | not measured |
| after 30 epochs | 66.0 | 44.7 / 67.6 / 76.2 | 60.5 |

- The encoder is not wrecked, but it erodes: 0.6 points after a third of the
  run, 2.9 by the end. The recipe pulls a strong encoder towards what this
  small recipe can support (about 35 from scratch).
- Arms on this track are compared with 66.0, not 68.9. Training noise on this
  track is not measured.
- 16-frame mode is 5.5 points below single-frame for this model. Meta's own
  model shows the same drop (68.9 to 62.3), so it is not caused by our
  training. The losses are largest on fast-motion videos. Two candidate
  causes, not yet separated: the test feeds frames 1/24 s apart to a model
  trained on wider spacing, and each token covers two frames, so one feature
  map has to serve two frames in which a fast object sits in two places.
  Until that is checked, 16-frame mode is safe for comparing runs with each
  other and not for judging how well a model uses time.
- In 16-frame mode the erosion from our training is 1.8 points (62.3 to 60.5).

`w0-warm-control` started on the server at 12:14 on 2026-11-27; its log
confirms the encoder was initialised from Meta's file.

### 8.3 The four plain time-focused runs (scored 2026-11-28)

From scratch, screening recipe, epoch 30. The two controls set the band.

| Run | What it changes | Single-frame | 16-frame |
|---|---|---|---|
| `t4-whole-clip` | uses the whole clip evenly | 36.6 | 34.6 |
| `a0-control` | nothing | 34.9 | 35.0 |
| `t1-future` | context from the first half only | 34.3 | 33.3 |
| `t2-fps12` | 12 frames per second instead of 4 | 33.0 | 33.6 |
| `t3-frames` | hides whole moments | 33.1 | 31.2 |
| `a0-control-s2` | nothing, second seed | 32.3 | 32.4 |

- None beats the control by the 3 points the screen can resolve.
- `t3-frames` is the lowest, and in 16-frame mode it is below both controls.
  That fits the measurement in 8.1 (over half of its targets are trivial in
  the training videos), but one run inside the noise does not prove it.
- `t2-fps12` is the only run that scores higher with 16 frames than with one
  (+0.6); the others lose 1 to 2 points. Too small to read alone.

Verdicts from `compare_tracking.py` against `a0-control` (noise 2.6):

| Run | Single-frame | 95% range | 16-frame | 95% range | Verdict |
|---|---|---|---|---|---|
| `t4-whole-clip` | +1.7 | +0.8 to +2.8 | −0.4 | −2.4 to +1.9 | inside noise |
| `t1-future` | −0.6 | −1.6 to +0.5 | −1.7 | −2.7 to −0.8 | inside noise |
| `t2-fps12` | −1.9 | −3.5 to −0.6 | −1.4 | −2.9 to +0.0 | inside noise |
| `t3-frames` | −1.8 | −3.7 to −0.3 | −3.8 | −5.8 to −1.2 | clear: worse (16-frame); 13 objects better, 48 worse |

`t3-frames` is the baseline the content-based rule of 8.1 has to beat.

### 8.4 The research gap, and the first build against it (2026-11-28)

**The gap in V-JEPA's masking study** (its section E.4, 26 runs on a ViT-B,
all judged on action classification): shortening the mask in time made scores
worse, the task was called trivial, and the mask was extended over the whole
clip. Three things were left open:

1. Trivial is a property of each patch, not of the mask. Covering the whole
   clip removes the copyable patches and, with them, the patches where
   something moved.
2. Every hidden patch counts the same in the loss, and with an absolute-error
   loss each pushes equally hard.
3. The camera is ignored; and nothing was scored on a per-patch task.

Their observation holds in our hands: `t3-frames` is clearly worse than the
control. What is new is the explanation (57% of its targets can be copied)
and a way to test it. LeJEPA does not use this masking at all: it compares
crops of an image.

**Built** (`README.md` §9.11): `app/vjepa_3/change.py` and
`target_weight: unexplained` on a mask entry. Each hidden token of a
whole-time-step mask is weighted by how much the shown time-steps fail to
explain it once the shared motion is undone. Arms `t5-frames-weighted`
(against `t3-frames`) and `w7-warm-frames-weighted` (against
`w5-warm-frames`). 320 tests pass; 22 deliberate breakages each caught; the
default path is still bit-for-bit V-JEPA 2.1; the pre-flight passes.

**Not verified:** nothing has run on the GPU. The weights cost about 0.6 s of
one data-loading worker per clip; whether training slows down is unknown.

### 8.5 LeVJEPA: a video model trained the LeJEPA way (noted 2026-11-28)

LeJEPA (images, 2025) is not built on V-JEPA: it has no teacher, no
predictor and no masks; it pulls the summaries of several crops of one image
together and uses SIGReg against collapse. LeVJEPA (Kuhn, Maes, Serra, Le
Lidec, LeCun, Balestriero, Buettner; arXiv 2608.27395, August 2026) does the
same for video. Read from its README and the paper's text:

- One encoder and a small projector. Views: one 224 px view and four 96 px
  crops of the SAME 16 frames. 95% of patch tokens dropped at random. Loss:
  the crops' summary tokens match the full view's, plus 0.02 x SIGReg. Only
  the summary token is trained; patch tokens get no loss of their own.
- Hiding the same region in every frame HURTS there (ImageNet 50.7 to 39.6):
  nothing hidden is asked for, so there is nothing to copy and a tube only
  blocks the view. This agrees with 8.4.
- Reported: about 28x less compute than V-JEPA 2; 7 video benchmarks 68.9
  against 74.6. At equal compute, 40.4 against 42.5 on the motion benchmark.
- Stated as open by the authors: motion under heavy dropping; dropping schemes
  that keep motion; dense tasks (not evaluated); scale beyond ViT-L.
- Released: training code (MIT) and one ViT-L (303M parameters,
  `galilai-group/LeVJEPA-1.5-Large`, CC BY-NC 4.0). No ViT-B.

Our per-token weight has no place there (nothing hidden is asked for). Two
pieces could carry over: choosing which tokens to keep by unexplained change,
and views taken at different moments.

**Built:** `--levjepa` in the tracking probe (`external.py`), with a check of
the model's code before it is run. The like-for-like comparison is Meta's
V-JEPA 2.1 ViT-L (`vjepa2_1_vitl_dist_vitG_384.pt`), which `--released`
already loads. Not like for like in training: Meta's ViT-L was distilled
from ViT-G at 384 px with a per-patch loss.

**Scored 2026-11-28** (DAVIS 2017 val, single-frame mode; several-frame mode
below). The adapter ran on the real model at the first attempt.

| Model | Input short side | J&F | Small / medium / large |
|---|---|---|---|
| V-JEPA 2.1 ViT-L (Meta) | 480 | 70.8 | 49.4 / 72.6 / 81.0 |
| V-JEPA 2.1 ViT-B (Meta) | 480 | 68.9 | 47.3 / 71.2 / 78.7 |
| LeVJEPA 1.5 ViT-L | 480 | 57.7 | 35.7 / 58.4 / 69.4 |
| LeVJEPA 1.5 ViT-L | 224 | 41.5 | 22.3 / 40.8 / 53.1 |
| our from-scratch control (ViT-B) | 480 | 34.9 | about 10 / 30 / 50 |

- LeVJEPA's patch features track, although they were never trained directly:
  57.7, far above our from-scratch runs and 13 below Meta's ViT-L.
- It matches Meta on videos with one large, slow object (`blackswan` 92.0 and
  92.0, `dog` 90.9 and 90.4) and falls behind on fast motion and several
  objects (`drift-straight` 54.0 against 86.3, `shooting` 56.4 against 82.7)
  and on small objects (35.7 against 49.4).
- It works better at 480 px than at the 224 px it was trained on, so its
  position encoding carries over to a larger picture. Meta's model has not
  been scored at 224, so the 224 row has nothing to be compared with yet.
- As far as we know this is the first tracking score for LeVJEPA; its authors
  list dense tasks as not evaluated.

**Several frames at once** (clip mode, short side 480, scored 2026-11-28).
Meta's models see 16-frame windows; LeVJEPA sees 8-frame windows
(`--frames-per-clip 8`) so that both handle the same number of tokens.

| Model | One frame | Several frames | Change | Small / medium / large (several frames) |
|---|---|---|---|---|
| V-JEPA 2.1 ViT-L (Meta) | 70.8 | 63.6 | -7.2 | 43.8 / 64.0 / 74.5 |
| V-JEPA 2.1 ViT-B (Meta) | 68.9 | 62.3 | -6.6 | not noted |
| LeVJEPA 1.5 ViT-L | 57.7 | 53.3 | -4.4 | 34.1 / 51.5 / 66.1 |

- Every released model tracks worse when it sees several frames together.
  None gets better. Seeing more of the video ought to help tracking.
- LeVJEPA loses less (4.4 against 7.2), so the gap to Meta's ViT-L narrows
  from 13.1 to 10.3. In this mode it is ahead of Meta's ViT-L on 7 of 30
  videos (`dog` 89.2 against 72.2, `drift-chicane` 78.4 against 57.5,
  `libby` 75.4 against 58.8, `parkour` 79.7 against 65.0, `breakdance` 73.5
  against 63.4, `horsejump-high`, `kite-surf`).
- Of the four videos compared per video in both modes, Meta's ViT-L falls
  sharply on three: `drift-straight` 86.3 to 60.3, `dog` 90.4 to 72.2,
  `shooting` 82.7 to 67.8 (`blackswan` holds, 92.0 to 91.5). LeVJEPA on the
  same four: `drift-straight` 54.0 to 42.7, `dog` 90.9 to 89.2, `shooting`
  56.4 to 57.2, `blackswan` 92.0 to 90.5. The full per-video comparison
  has not been made.
- LeVJEPA keeps one feature per frame, so "one feature has to stand for two
  frames" cannot explain its drop. That cause exists only in Meta's models
  and would fit their larger overall fall. It is not proven: the two rows
  also differ in window length (8 and 16 frames), in attention (LeVJEPA's
  frames see only earlier frames) and in training.
- Still not separated: how much of each drop comes from the test feeding
  24 fps frames to models trained on slower video.

### 8.6 Second chain scored; validity review; two papers (2026-11-29)

**Scores** (DAVIS 2017 val, J&F, frame / clip):

| Run | Frame | Clip | Reference |
|---|---|---|---|
| `s1-sigreg` | 37.2 | 35.9 | `a0-control` 34.9 / 35.0, `-s2` 32.3 / 32.4 |
| `s2-visreg` | 37.5 | 36.4 | same |
| `w0-warm-control-seed1239` | 66.3 | 60.4 | `w0-warm-control` 66.0 / 60.5 |
| `w5-warm-frames` | 66.0 | 59.8 | the two warm controls |
| `n1-dyt` | 18.7 | 17.7 | broken run |
| `t5-frames-weighted` (scored 2026-12-04) | 33.6 | 33.9 | `t3-frames` 33.1 / 31.2; `a0-control` 34.9 / 35.0, `-s2` 32.3 / 32.4 |

- The two regulariser runs hold ranks 1 and 2 of the 13 healthy from-scratch
  frame scores (rank 1 and tied 2 in clip). Under exchangeability of the 13
  runs that has probability 1/78; the pair was one of about four predefined
  families, so roughly 5% after that. One seed each: a lead, not a result.
- The warm controls differ by 0.3 (frame) and 0.1 (clip): one pair, so the
  variance is still not estimated, but the gap is an order of magnitude
  below the from-scratch pair's 2.6.
- `w5-warm-frames` is inside the control pair in frame mode and 0.6 to 0.7
  below both in clip mode: the same sign as `t3-frames` from scratch.
- `t5-frames-weighted` is +0.5 (frame) and +2.7 (clip) on `t3-frames`, and lies
  between the two controls in both modes. The clip gain has the size of the
  gap between the two identical control runs (2.6), from one run per arm, so
  it is not established. It is the direction expected if the weights undo
  what whole-time-step masking costs; it is not above `a0-control`, so it
  gives no support to weighting over V-JEPA's own masks.
  `w7-warm-frames-weighted` had not been run as of 2026-12-04.

**Validity review.** Statements made earlier in this file that do not hold:

- "Beats the control by more than 2.6" is not a valid decision rule. 2.6 is
  one replicate pair; the seed variance is unknown, and the bootstrap in
  `compare_tracking.py` resamples videos for two fixed checkpoints, so it
  carries no seed variance. No method-level conclusion exists for any arm
  except `n1-dyt`; "`t3-frames` clear: worse" was overstated.
- Frame-mode J&F depends only on the encoder restricted to clips of
  identical frames, so it is invariant to temporal modelling by construction.
- Clip mode is confounded: token spacing 1/12 s against 1/2 s in training;
  one feature per two frames; features depend on the window and the position
  in it while label propagation mixes windows; padding of the last window.
- Warm track: the control drifts down (68.9, 68.3, 66.0), so an arm that
  moves the weights less scores higher without learning more. Read scores
  against drift, or against 68.9.
- `t5-frames-weighted` against `t3-frames` tests whether weights repair
  whole-time-step masking, which itself creates the same-place-other-time
  targets; the 2.1 tube masks have none. The thesis needs `t5` above
  `a0-control`. The weight also rises on parallax, stochastic texture and
  disocclusion, and its correlation with per-token error is not measured.

**Input handling, as coded.** Training: 16 frames at stride ceil(fps)//4
(0.25 s at 24 fps, 0.233 s at 30), tubelet 2, temporal position = token
index. Probe frame mode: one frame duplicated into a tubelet. Probe clip
mode: non-overlapping 16-frame windows at 1/24 s. With patch-embedding
weights W0 = Ws + Wd and W1 = Ws - Wd, a token is Ws(xa + xb) + Wd(xa - xb);
the Wd term is zero in frame mode and about six times smaller than in
training at 24 fps.

**Papers read** (`papers/SyPE.pdf`, `papers/MV-JEPA.pdf`):

- SyPE (StretchTime, ICML 2026, time-series forecasting). Theorem 3.1:
  index-based RoPE can represent only affine sampling of time. Remedy: a
  per-token clock tau in the rotary phase, learned from content. Its
  Sp(2,R) flow is S(t) = K^(-1/2) R(wt) K^(1/2), so with free query and key
  projections it is RoPE with a learnable frequency per band; the new part
  is tau. Its theory assumes one token per time step and its authors list
  patch tokens as open.
- MV-JEPA (arXiv 2611.25172). 9,000 post-training updates of V-JEPA 2-L /
  2.1-g: views encoded independently, a joint predictor predicts masked
  context tokens and every token of a held-out view; 148 of 300 updates per
  epoch replay the original objective on ImageNet, K700 and SSv2. Its
  single-view post-training control does not improve on the released model
  (as our `w0-warm-control` does not). Held-out-view prediction carries the
  gain. No seeds, no dense-correspondence evaluation.

**Built, not yet run on a real model:** G0, the input-format study
(`evals/input_format_study/`, design in `G0_DESIGN.md`, usage in `README.md`
§9.12). Four parts: the tubelet embedding in weight space; motion probes on
rendered clips, real against duplicated tubelets; stride decoding on real
video; DAVIS tracking under nine input formats.

**Agreed direction (2026-11-29).** Time is not an input of the model: only
the displacement d = v·D reaches it. Two changes are needed together, and
neither does anything alone: token times in seconds in the rotary phase, and
a sampling interval that varies in training, supplied per token (midpoint
time, and the within-tubelet interval as an embedding). Tubelet size stays 2.
Masking and loss stay V-JEPA 2.1's until the input is right. Order: G0
(measure the released model), G1 (9,000 updates from Meta's ViT-B, three
arms: fixed interval; varied, not supplied; varied and supplied), G2
(tracking in a corrected clip format, and retention), G3 (masking).

### 8.7 G0 on Meta's ViT-B (run 2026-12-04, read 2026-12-07)

Checkpoint `vjepa2_1_vitb_dist_vitG_384.pt`. Design and reading guide:
`G0_DESIGN.md`. F0 and F2 reproduce the probe's 68.9 and 62.3, as required.

**A. The tubelet embedding.** ||Wd|| / ||Ws|| = 0.69 (per channel
0.56 / 0.69 / 0.79); cosine between the two frames' filters 0.44. On real
SA-V frame pairs the variance of the difference term against the average
term is 0.20 at stride 1 (24 fps), 0.34, 0.47, 0.68 at stride 6 (the trained
interval) and 0.90 at stride 12. The tubelet is not a temporal average; the
composition of a token changes by a factor of 3.4 between 24 fps and the
trained interval, and the difference term is exactly zero in frame mode.
Image tokenizer against 2 Ws: cosine 0.71, norm ratio 0.70.

**B. Motion probes on rendered clips** (80 test scenes; direction error in
degrees, chance 90; R real pairs, U duplicated pairs).

| d px/frame | pan R | pan U | object R | object U |
|---|---|---|---|---|
| 0.25 | 41.7 | 76.1 | 32.0 | 73.7 |
| 0.5 | 28.3 | 52.3 | 23.8 | 51.0 |
| 1 | 20.7 | 30.9 | 20.4 | 33.7 |
| 2 | 16.8 | 21.9 | 18.7 | 24.1 |
| 4 | 13.1 | 16.4 | 15.5 | 21.3 |
| 8 | 10.7 | 14.7 | 12.7 | 18.8 |
| 16 | 9.3 | 13.0 | 10.0 | 15.6 |
| 32 | 8.7 | 11.4 | 10.4 | 17.1 |

- At the encoder output a single token linearly encodes the direction of
  motion over the whole range tested, 0.25 to 32 px per frame, with no upper
  limit found. Reversing the clip turns the decoded direction by 180 degrees
  (errors against the turned target equal the R column).
- Displacement magnitude decodes to 0.37 to 0.76 octaves (training-mean
  baseline 0.5 to 3.5). Moving against static: AUC 0.96 at 0.25 px, at least
  0.99 from 0.5 px.
- R against U: the within-tubelet difference carries most of the signal
  below about 1 px per frame; from 2 px up, attention between tokens carries
  it and the two formats are within 3 to 7 degrees.
- At the patch-embedding output nothing decodes linearly (pan at chance).
  The prediction that direction would decode there for small d was wrong:
  Wd(xa - xb) is about -d . Wd grad(x), bilinear in displacement and image
  gradient, so direction is not a linear function of one token at that depth.

**C1. Stride from real video** (200 SA-V videos, 5 strides, chance 20%).

| Features | Accuracy | log2-stride error, octaves |
|---|---|---|
| pixel statistics | 37.3% [32.0, 43.0] | 0.88 |
| frames encoded one by one | 20.7% [18.3, 23.0] | 1.07 (training mean: 1.07) |
| duplicated pairs | 42.3% [36.7, 48.3] | 0.78 |
| clip as sampled | 44.0% [39.0, 49.0] | 0.76 |

The encoder knows the sampling interval about as well as raw frame
differences do, and single frames carry nothing. The interval is not
recoverable from content; it has to be supplied.

**C2. Tracking under nine input formats** (DAVIS 2017 val, J&F).

| Format | J&F | Fed as |
|---|---|---|
| F0 | 68.9 | one frame, duplicated into a tubelet (frame mode) |
| F1 | 68.9 | one frame through the image tokenizer |
| F2 | 62.3 | block windows of 16 consecutive frames, real pairs (clip mode) |
| F3 | 69.1 | block windows of 8 frames, each fed twice |
| F4 | 67.6 | F3, temporal positions rescaled to trained units |
| F5 | 69.3 | 8 frames around t, each fed twice |
| F6 | 68.5 | F5, temporal positions rescaled |
| F7 | 38.0 | 4 tokens at 0.5 s spacing, real pairs 0.25 s apart |
| F8 | 68.1 | 4 tokens at 0.5 s spacing, each frame fed twice |

| Contrast | Difference [95% over videos] |
|---|---|
| F3 - F2 | +6.8 [+4.4, +9.6] |
| F5 - F3 | +0.2 [-1.7, +1.9] |
| F4 - F3 | -1.5 [-4.0, +0.7] |
| F6 - F5 | -0.7 [-2.0, +0.6] |
| F8 - F5 | -1.2 [-2.5, +0.1] |
| F7 - F8 | -30.1 [-34.4, -26.4] |
| F1 - F0 | +0.0 [-0.7, +0.8] |
| F5 - F0 | +0.4 [-0.8, +1.6] |

- The whole clip-mode loss comes from real frame pairs inside a tubelet: one
  feature for two frames. Feeding each frame twice in the same windows
  recovers it (F3). Window placement, the frame-rate mismatch of the context
  and the units of temporal position do not matter measurably.
- At the trained interval a token is useless as a per-frame feature (F7,
  38.0): it describes two instants 0.25 s apart.
- Temporal context, fed so that it does no harm, does not help tracking
  either (F5 - F0 = +0.4 [-0.8, +1.6]). Label-propagation tracking is
  insensitive to this model's temporal input.
- **From now on clip-mode tracking means F3**; F2 is retired as a defective
  format.

**What G0 settles for G1.**

1. Supply the within-tubelet interval from the first version: Wd is a real
   displacement sensor.
2. No upper limit on the interval comes from decodability; use the native
   interval up to 0.5 s.
3. Decouple the two intervals. Per-frame readout needs a within-tubelet
   interval of zero with real time between tokens (F3, F5); coupled sampling
   (token spacing = twice the within-tubelet interval) never produces that
   input, so it would be out of distribution in G2. This replaces the earlier
   recommendation of coupled sampling first.

**The clip-mode finding holds for ViT-L** (scored 2026-12-07,
`vjepa2_1_vitl_dist_vitG_384.pt`): F0 70.8, F2 63.6 (both reproduce the
probe), F3 71.6, F5 71.2. F3 - F2 = +7.9 [+5.9, +10.1]; F5 - F3 = -0.3
[-1.4, +0.6]; F3 - F0 = +0.7 [-0.8, +2.4]. Same three conclusions as for
ViT-B: the loss is one feature for two frames, window placement does not
matter, temporal context gives no measurable gain.

**Limits.** Parts A, B and C1 on one checkpoint (ViT-B). Translations without
blur. Intervals of C1's rows are unpaired. The object-against-background AUC
is in the JSON and has not been read. LeVJEPA has not been run through G0.

### 8.8 G1 built (2026-12-07): time as an input

Code: `app/vjepa_3/models/utils/timing.py`, `intervals.py`, `data.py`; the
encoder, predictor, wrappers and `train.py` pass frame times through; arms
`w8-warm-varied` and `w9-warm-varied-timed`; the `velocity` subcommand of the
input-format study. Description and reading guide: `README.md` §9.13.

Verified locally (CPU, untrained and stand-in models): defaults remain
bit-identical to V-JEPA 2.1; a timed model on a reference clip equals the
plain model exactly; the varied-only arm equals the default run bit for bit
when the clips do not depend on the drawn times (so times do not leak into an
untimed model); the velocity study separates a stand-in that is told the
interval from one that is not (transfer error at 1/24 s: 0.36 against 2.1
octaves).

Not verified: decoding real files through `TimedVideoDataset`; training speed
with interval sampling (static clips decode 8 frames, the others 16); anything
on the GPU.

**First launch, 2026-12-07.** `w9` and `w8` stopped at startup:
`init_timed_data` refused `datasets_weights`, which every shipped config sets
(to `[1.0]`). The training-loop tests replace that function with a stand-in,
so nothing had called it. Fixed: the timed loader now takes the weights and
uses the weighted sampler exactly as V-JEPA 2.1's loader does, and a test
builds it from the real arm configs. `w10-warm-anchored`, which uses the 2.1
loader, started normally (1.94 s per iteration, loss 0.413 after one epoch).
The timed loader has still not decoded a real file.

**Plan** (revised in 8.9). Preflight, then run `w9-warm-varied-timed`,
`w8-warm-varied` and `w10-warm-anchored`; score each with `velocity`, with
tracking in formats F0, F3 and F5, and with `timescale`. One seed per arm
first: the transfer slope is an effect of order 1, not of tenths.

**Read alongside: CleanJepa** (github.com/HappyFox001/CleanJepa, MIT, created
2026-11-30). Plain-PyTorch reimplementations of JEPAs and latent world models
(LeWM, LpWM, DINO-WM, VICReg, token, V-JEPA 2-AC, I-JEPA, V-JEPA, LeWAM, SADL,
INTACT, DSReg, SplitJEPA) and Grid9, a six-level planning benchmark that
trains in minutes on one consumer GPU. Relevant to us: (a) its V-JEPA recipe
notes the same loader quirk we found, that the official code cuts masks to a
common length by keeping the first k indices; (b) time enters as a fixed
`--frameskip` and integer positions, as in V-JEPA: no time input there either;
(c) its small worlds with known state are the cheap, many-seed test bench our
5-hour runs lack: interval conditioning could be tried there in minutes.

### 8.9 Two outside reviews of G1, and what changed (2026-12-07)

**The point that matters most.** A prediction task inside one clip is
invariant to rescaling time: with evenly spaced tokens, interpolating or
extrapolating a hidden token needs index ratios only. The earlier claim, that
predicting across varied gaps forces a velocity code in physical units, was
too strong. G1 as built gives ACCESS to time and requires RATIOS of intervals;
`w9` may use the supplied time and still fail the speed-constancy test.

**Accepted and built.**

- Token spacing is embedded next to the within-tubelet interval (the rotary
  encoding cannot resolve it at fine spacing).
- Anchor loss to the frozen initial encoder on natively sampled clips, and
  `w10-warm-anchored` to test it alone. It replaces LoRA as the first control
  of drift: it keeps the full capacity of the model.
- Velocity probe: transfer between every pair of intervals, in both
  directions, and the slope metric. The joint fit is reported and explicitly
  not evidence.
- Preflight reports the gradient reaching the new parameters.

**Checked and found already true.** The predictor receives token times and
intervals for context and target tokens. New parameters sit in their own
optimizer groups at the full learning rate and stay still during the encoder
freeze. The rotary rotation is computed in float32 in every precision.

**Rejected, with the reason.**

- A gain on the tubelet's difference term: right only for sub-pixel motion,
  amplifies noise; with all weights trainable the network can learn the
  content-dependent version.
- "Static pairs should be static videos": a static pair is a frame fed twice
  on a moving video, the input per-frame readout needs (G0: 69.1 against 62.3).
- "Replay of the native objective removes the drift": our control is 100%
  native and drifts; the distilled ViT-B's own objective cannot be replayed.
- Probe leaks through the frame boundary or one texture: the pan stimulus is
  an infinite reflected plane, readouts are per token, sources are natural
  frames split by sequence.

**Deferred.** A fourth arm with whole time-steps hidden (needs an untimed
twin to attribute anything). LoRA (if built: attention and MLP). A probe
variant with motion blur at a FIXED exposure, which is the physically right
model for strided sampling and gives a real cue to velocity.

**Open risk.** Fine-scale temporal resolution of the rotary encoding (two
useful frequency pairs at 1/24 s spacing).

**Designed, not built: canonical-interval targets.** To force absolute units,
make the target independent of how the context was sampled. The student sees
a clip with whatever intervals were drawn. For every token time, the teacher
sees a frame pair at one fixed reference interval (0.2667 s) starting at that
time. The target's difference term is then v x reference interval, so to
predict it from a context whose own interval was D the predictor has to
divide by D, which it is given. This is MV-JEPA's held-out view applied to
time. Cost: the loader decodes a second set of frames per clip (up to 16
more), the same crop and flip must be applied to both sets, and the teacher's
forward runs on the second set. To be written up for review before coding.

## 9. Next steps, in order

Steps done on 2026-11-27: second control scored, 16-frame mode run on every
healthy run, first ladder ranked (section 4), Meta's ViT-B scored.

1. **Server:** score Meta's ViT-B in 16-frame mode, if not done.
   Also run `python scripts/measure_change.py --davis <DAVIS>` (CPU only,
   a few minutes) and send the output; it settles item 1 of section 8.1.
2. **Server:** write local configs with `--pretrained`, then run this chain
   (about 5 h each): `w0-warm-control`, `t4-whole-clip`, `t3-frames`,
   `t1-future`, `t2-fps12`.
3. **Server:** score `w0-warm-control` at `e9.pth.tar` and at the end. If it
   stays near Meta's 68.9, run the arms on the released encoder:
   `w6-warm-whole-clip`, `w5-warm-frames`, `w3-warm-future`, `w4-warm-fps12`,
   `w2-warm-theta-temporal`. If it drops, tune `freeze_encoder_iters` and
   `encoder_lr_scale` first.
4. **Here:** read the time-focused arms in 16-frame mode against both
   controls. An arm counts only if it beats `a0-control` by more than the 2.6
   point gap; anything that does gets a second seed.
5. **Server, next:** `t5-frames-weighted` (about 5 h, possibly more: watch
   the iteration time). Compare with `t3-frames` in both modes; check
   `weight_r0.csv` after the first epoch.
6. **Server, later:** `s1-sigreg` and `s2-visreg`. Check `reg_r0.csv` after
   the first epoch.
   Then `n3-dyt-sigreg`, only if `s1-sigreg` is healthy. Pre-flight on
   2026-11-27 (one step, float32, synthetic clips): SIGReg lifts the encoder
   gradient of the DyT model from 0.019x to 0.21x of the control's, but the
   predictor gradient stays at 0.0002x, because SIGReg acts on the encoder
   output only. The predictor's starting scale is a separate problem that
   SIGReg does not address.
6. Combine the winners (`PRESET` in `make_ladder_configs.py`) and do one long
   confirming run.

## 10. Server reference

| Item | Value |
|---|---|
| Machine | one Quadro RTX 8000 (48 GB), 96 cores, conda env `modeldeploy` |
| Repo | `/home/user/Documents/dhvanil/RnD/vjepa2` |
| Runs | `/home/user/Documents/dhvanil/RnD/runs/pretrain_3/ladder/<arm>` |
| DAVIS | `/home/user/Documents/dhvanil/RnD/datasets/DAVIS` |
| Logs | `<arm>.log`, `tracking-<arm>.log`, `tracking-clip-<arm>.log` in the repo folder |
| One run | 9,000 iterations, about 5 h |
| Per-run files | `log_r0.csv` (loss), `diag_r0.csv` (isotropy), `reg_r0.csv` (regulariser arms only), `e9/e19/e29.pth.tar`, `latest.pth.tar` |
