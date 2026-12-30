# A state with a velocity in it, and a step in seconds (design)

Written 2026-12-22 and revised the same day after a review (section 11
says what was taken and what was not). **Steps 1 and 2 of section
9 are built, gate W has passed, and the 18 arms have run: the state did not
split (section 12).** Predictions and the rules for what is said:
`EVAL_PROTOCOL.md` §11, 2026-12-22, last. It follows `TEACHER_FREE_DESIGN.md` (terms 1 to 3,
arms A1 to A11 and D1 to D9) and uses its names.

## 1. What this is for

The end goal is a JEPA that runs on a stream: it holds a state of the
scene and can move that state forward by any length of time. It needs

1. **a state** z = (a, m): what is there (the *look*, a) and how it moves
   (the *motion*, m), with m in units per second;
2. **a step** Φ_h(a, m): the state h seconds later, for any h.

What we have shown so far is that a speed can be read from a token. No
run of ours has moved a state forward. The present paper does not depend
on this file and is not changed by it.

## 2. Why the loss we have is not enough

The rate term asks the whole token to be the same at every frame gap.
Measured on the released LeVJEPA (§11a, 2026-12-18 and 19):

- Shown 4 frames apart instead of 1, the tokens of still points change
  as much as those of moving points (0.256 against 0.248 of the distance
  between videos). So most of what the term starts from is not motion.
- Stage D: D9's rate term went to 0.0085 and its share stopped at 0.38,
  0.31, 0.28. D1 lost motion (sensitivity 0.73 to 0.55) and was stopped.

Both fit a term that is mostly about something else, and that can be
lowered by making motion smaller. **That is a reading and not a proof.**
Section 5 is built so that it can come out wrong.

## 3. The state and its loss (arm S1)

Two linear maps of a token, neither told any time: `a = A z` (32 numbers,
as the map now) and `m = M z` (8 numbers).

Four views of each scene, all ending on the anchor frame s but the third:

| View | Frames | Told |
|---|---|---|
| drawn | s − Δ, s | Δ |
| reference | s − Δ_ref, s | Δ_ref |
| later | s + h − Δ_ref, s + h | Δ_ref |
| **partly still** | **s − Δ with a block of it replaced by the same block of s, then disturbed; s** | **Δ** |

**The partly still view** says what "no motion" is, with no label. Inside
the block nothing has moved; outside it the scene moves as it did. The
earlier frame is then disturbed: a faint frame of another clip is mixed
in, at a strength drawn anew each time. All of this can be done to real
video. It replaces a plain (s, s), which an encoder can recognise by "the
two frames are equal everywhere" and treat as a case of its own. Its
terms are read on patches inside the block, a patch away from its edge.
In half of the scenes it is turned round: all but the block is held still
and the block moves ("Settled while building", below).

| Term | Formula | Opposes |
|---|---|---|
| Motion agrees across gaps | ‖m(drawn) − m(reference)‖² / V | a gap left in the motion part |
| Rest is zero | ‖m(partly still)‖² / V, inside the block | look, or a change of look, filling m |
| Look holds no motion | ‖a(drawn) − a(reference)‖² + ‖a(drawn) − a(partly still)‖², the second inside the block | motion, or the gap, left in a |
| **Step** | ‖Φ_h(a, m) − (a, m)(later)‖², the m part over V | motion dropped (F1); this is term 2 with the motion of the later moment added |
| Difference | as arm A8: the pixels of s + h less those of s, embedded, predicted from (a, m·h) and, apart, from (a, h) | motion never entering (F10) |
| Spread of m held | (√V − 1)² | m shrinking to nothing |
| SIGReg on a and on the difference embedding | as now | collapse (F2, F3) |

No teacher, no moving average, no stop-gradient, no label. The first
three are brought in over the first updates, as the rate term is now
(F9).

**V, exactly.** The variance of m about its mean, over all scenes and
patches of the batch together, averaged over the 8 numbers and over the
drawn and the reference view. One number a batch.
- **Gradients go through V.** With V in the graph the ratio does not
  change when m is scaled, so shrinking m gains nothing. With V detached
  the pull to shrink comes back: at equal weights the scale of m settles
  at 0.89 when the two views disagree by a tenth of the spread, and falls
  to 0 when they disagree by three tenths, spread term and all.
- **The total is held, not each number.** Velocity in 2 of the 8 numbers
  and nothing in the rest then costs nothing.
- V does not stop m from using one direction only (one number copied
  eight times passes). The step has to stop that, and *both directions*
  (section 5) says whether it did.
- V in the graph leaves one way to cheat: fill m with something that is
  the same at every gap and is not motion. V grows and the difference
  does not. Simulated, texture added to a velocity takes the agreement
  term from 0.108 to 0.029. The *look swap* (section 5) shows it.

**The step.**
Φ_h(a, m) = (a, m) + [F(a, m·h) − F(a, 0)] + [G(a, h) − G(a, 0)].

- F is told the product m·h and nothing else of time. It carries
  everything that depends on motion.
- **G never sees m, and changes only a.** It is what a look does with
  time when nothing moves: fade, drift. It is linear in a, one patch at a
  time ("Settled while building"). Without it the only way to know h
  is through m, and knowing h lowers the error on a still, flickering
  patch (0.82 to 0.76 of the spread, simulated). That is a reason to put
  a constant into m, and G takes it away.
- At h = 0 the step changes nothing, by construction. With no motion it
  gives G alone.
- It gives m as well as a, because content that moves takes its motion
  with it to the next patch. Without that it cannot be applied twice.

**What the product fixes, and what it does not.** Two moments of one look
with the same m·h get the same F, so if the step is right they have moved
equally far. Velocity is then some function of m that doubles when m
doubles. It need not be a *linear* one. Counter-example: m = (1 when
moving, √speed). Then m·h holds h itself, and the network can square the
second number, divide by the first and get speed × h. Simulated: the move
is found from m·h with R² 0.90 for √speed alone and 0.997 with the
"moving" number beside it. So the product **leans** towards a velocity
and does not prove one. Whether m is linear in speed is measured
(section 5, *degree*).

**No SIGReg on m.** SIGReg asks for a Gaussian. Most patches of a video
are at rest, so m has a heap at 0 and is not one.

**Settled while building (2026-12-22, before any arm has run).** In
`app/rate_views/split.py`.

- **A term was added: motion agrees outside the block.**
  ‖m(partly still) − m(drawn)‖² / V, on patches a patch or more outside the
  block, brought in with the first three. Without it an encoder that knows
  an edited frame when it sees one, by the rim of the block or the faint
  second picture, can give m = 0 all over it and pay nothing: the term
  inside the block is then 0 and says nothing about rest. This is the same
  escape the partly still view was made to close for (s, s). Both views
  show the same scene over the same gap there, so it asks for nothing new.
  S3 has no still view and S5 nothing outside a block, so neither has it.
- **The still part is the block in half of the scenes and all but the block
  in the others** (after a review of the code). With the block always the
  still part, 28 of the 64 patches, the rim of the picture, are never read
  as still and the middle hardly ever as moving. The rule "in an edited
  frame: 0 in the middle, m at the rim" then met both terms: the best rule
  of place misses 8% of what the term on rest reads. Turned round in half,
  it misses 100%, and every patch is read both ways alike, in 5 to 28% of
  the scenes.
- **G is linear in a** (after the same review): a matrix and an offset that
  h alone sets, the same for every patch, and so is its twin in the
  difference term. Both begin at 0, nothing fading. As first built both
  were networks like F. They are told
  h outright, so a velocity hidden in a could be used there, past the
  product m·h. Measured, with a the look of a patch and its true velocity
  beside it or not, no m, the error of the later look (1.367 if nothing
  changes; 500 updates, one seed):

  | G | look alone | velocity beside it |
  |---|---|---|
  | a network over the picture (as first built) | 0.880 | 0.711 |
  | a network for one patch (the review's proposal) | 0.883 | 0.760 |
  | **linear, one patch** | 0.885 | **0.885** |

  One patch alone can still use a speed to tell that what it held has gone.
  Linear, it cannot, and it fades a look as well as the network did.
  What stays open: a could hold how its look is changing (velocity times
  the slope of the picture), which a linear G can use. The term that
  compares a with the still view is what stands against that.
- 1e-6 is added to V, whose square root has no gradient at 0.
- The block has sides of 32 to 48 of the 64 pixels, drawn apart and at any
  pixel, so every block has at least one patch that is a patch away from
  its rim. The other scene's frame is mixed in at a share of 0 to 0.3.
- S5 shows (s, s), with nothing mixed in, and its terms are read on the
  same patches as S1's. It differs from S1 in the view and in the term
  above, which it cannot have.
- F and its twin in the difference term are two small networks of the kind
  the arms have. G is told log2(1 + h / (1/16 s)),
  which is 0 at h = 0, because S4 takes steps of any length down to 0.
  In S2, F is told h on that same scale, and m as it is.
- Every ‖·‖² is a mean over the numbers and not a sum, so the 32 numbers of
  a weigh as much as the 8 of m.
- S4 has the step term and the two-step term at a half each, so stepping
  weighs what it does in S1 and only how it steps differs.
- Every other term has weight 1 but SIGReg, which has the weight of A1 to A11.
  SIGReg is on a of the drawn, reference and later views, not of the still.
- S1 to S5 of one seed are shown the same scenes, flicker, gaps, horizons
  and blocks, whether they use them or not. A1 and A8 share theirs with
  each other and not with these: they draw other things in another order.

## 4. Traps found before building

Checked by hand or on simulated codes and rendered frames, 2026-12-22.

1. **Our readout cannot see a clean velocity.** The point-track test fits
   a linear readout of the *logarithm* of length. A state linear in
   velocity is odd in it and the logarithm is even: sensitivity 0.000 on
   a perfect code. S1 would have been scored as holding no motion. For
   m a second reading is added: a linear readout of the velocity
   *vector*, fitted at one gap and used at the others. Its *gain* is the
   mean of (predicted move along the true direction / true length); the
   slope of log2(gain) against log2(gap) is on the scale of the share.
   On simulated codes: speed −0.001, displacement +1.000, half-way
   +0.501. The tokens are still read by the present test, unchanged.
2. **The rendered world does not hold the problem.** Its still ground is
   the same pixels in both frames, and A1 and A8 already reach a share
   near 0 in it. A split could only look good there. Section 5.
3. **The easy split fails.** Token less the token of the frame shown
   twice: on LeVJEPA the repeated frame is 0.48 of the distance between
   videos away from every real pair, for still points too. The still
   view has to be trained, not subtracted.
4. **Agreement alone would be met by look.** The look of s is the same in
   every view, so m = look agrees perfectly. The still view rules that
   out, except for look that is switched on whenever something moves.
   That is measured: how well a patch's colour is read from m.
5. **Prediction error is a poor score.** A sharp picture moved at one
   sixth of the true speed has 0.98 of the error of "nothing moves", at
   two thirds 0.74, at the true speed 0. So the first number of the step
   test is the speed of the predicted world, not its error.
6. **A change of look at a steady rate is an amount per second too.** For
   a flicker that turns at a rate, knowing its change per second lowers
   the error of the later look from 0.50 to 0.34 of the spread. The step
   and the difference term would both pull that rate into m. It would
   agree at every gap, so the share would not show it: still points would
   just look as if they moved. For a flicker with no memory it gains
   nothing (0.757 and 0.757). Section 5 uses that kind first.
7. **Merging states is not an advantage of a speed code.** I had
   expected it to be. Displacement states averaged, and read with the
   average of their gaps, give the right velocity exactly. It is not
   tested and not claimed.

## 5. The rendered world with the problem put in

Added to `world.py`, off unless asked for:

- **A flicker with no velocity and no memory** (`world.draw_flicker`).
  Over the whole picture lies a fine texture that is forgotten at a fixed
  rate: what it will be depends on what it is and not on how it was
  changing. A still patch then changes with the gap though nothing in it
  moves, and there is no rate to learn (trap 6). It has no colour, stays
  where it is whatever moves under it, and holds only detail finer than
  any texture of the scene (0.26 to 0.45 cycles a pixel; a scene ends
  below that).
- **A start that holds look** (`start.py --flicker`). Today's start is
  fitted to give displacement from labels only. The new one also gives,
  by a second linear map, the picture of its own patch in the anchor
  frame and the flicker on that patch in the **other** frame.
- **Changed while building.** The first text had a faint second texture
  added to each texture, and a start fitted to the pixels of both frames.
  A moving patch's pixels change with the gap by the whole texture and a
  still one's by the flicker alone, so still patches could only have
  matched moving ones with a flicker as strong as the picture, which
  hides the motion. A flicker in a band of its own can be held apart from
  the picture, and the start is asked for the other frame's flicker only.

**Gate W, before any arm.** On the new start, for **each of the six pairs
of gaps**, still patches change by 0.8 to 1.4 of what moving ones do
(LeVJEPA: 1.05, 1.03, 1.06, 1.21, 1.17, 1.27). The strength of the flicker
is fixed at 0.5, where a texture has 0.8. The two knobs are the weight on
holding the other frame's flicker and how fast it is forgotten, tried on
seed 100 by one command (`gate.py`) and then fixed by the rule in the
protocol. If nothing does it, the world cannot test the split; we stop
and say so.
- **What passing means.** The start is told to hold the flicker, so a
  pass is made and not found: with enough weight every token is mostly
  flicker, still and moving alike, and the ratio goes to 1. It shows that
  the world now holds the problem, and nothing about released models. Two
  things keep it from being empty: the start must still be a displacement
  code (prediction 47), and the smallest weight that passes is taken.
- Why six and not one: such a flicker, with a scale and a constant, fits
  LeVJEPA's still points within 0.003 for 1 against 2, 4 and 6 frames.
  On the three pairs left out it fails (4 against 6: 0.197 for a measured
  0.109). So it is **not** a model of what LeVJEPA's tokens do, and is
  not called one.

| Arm | What | Begins from |
|---|---|---|
| A1, A8 | the loss we have, without and with the difference term | the new start |
| **S1** | section 3 | the new start |
| S2 | S1, with F told m and h apart instead of m·h | the new start |
| S3 | S1 without the partly still view (its terms dropped) | the new start |
| S4 | S1 and a two-step term: h cut in two at random, Φ applied twice, the same target | the new start |
| S5 | S1 with a plain (s, s) as the still view | the new start |
| A8r, S1r | A8 and S1 | random weights |

Seeds 0 and 1: 2 starts and 18 arms. One encoder kind, a token per frame.

**Read on every arm.**
- The point-track test on the tokens, as now.
- The vector reading on m. Its **share** is the slope of log2(gain) on
  log2(gap) over the degree (next line). A gain or a degree under 0.25
  **at the gap it was fitted at** is not readable. At the other gaps
  there is no such floor for the gain: a displacement code has a gain of
  0.13 at 1 frame, and that is the failure to be seen. A gain whose
  interval holds 0 has no logarithm; the share is then not given and the
  line counts as missed.
- **Changed while building: the slope alone was wrong.** On the new
  start, a displacement code, it gave -0.10 to -0.13, which reads as free
  of the gap. The start holds the way and the logarithm of the
  displacement apart; the way does not change with the gap, and is all a
  linear readout of the move can use. Its degree is near 0, so dividing
  by it, with a floor, refuses the reading. On the tokens the vector
  share is given but not judged: they are compared by the point-track
  test (prediction 50).
- **Degree**: the same readout, at the gap fitted at, the rows in six
  equal groups by speed: the slope of log2(mean answer along the true
  way) on log2(mean speed). By groups, because one row's answer can be
  under 0 and has no logarithm. 1 for a velocity, 0.50 for its square
  root, with or without the "moving" number beside it.
- **m at still patches that flicker**, in scenes where something moves,
  against m at moving ones. No split is claimed without it.
- **Both directions**: the 2 × 2 map from the true velocity to the one
  read from m; its weaker direction over its stronger. 1 for a velocity,
  0 if m holds one direction only. Needed because such a state passes
  everything else: gain 0.50, degree 0.95, no slope with the gap.
- **Look swap**: the same scene with the same motion, drawn again with
  other textures and colours. The part of m's spread at moving patches
  that changes: 0 for motion alone, 1 for look alone. Needed because
  colour is one look among many: a state with texture in it reads colour
  with R² 0.00 and changes by 0.74 here.
- Colour from m and from a; speed from a, and **the velocity vector from
  a** (added after the review of the code). The first is read as a
  logarithm and gives 0 on a velocity held as such (trap 1), which is the
  form in which a would most likely hold one.
- How many directions m uses; how well a constant is read from m at
  moving patches (1.00 with a "moving" number, 0.00 for a velocity, but
  0.68 if m also holds speed, which is no fault: described, not judged).
- The gain at object and at ground patches apart. With no stop-gradient
  the two sides of the step could settle on smooth motion, and an object
  against its ground is where that shows. A stop-gradient is not added:
  arm A6 had one, and less motion was read and its direction mostly lost.

## 6. The step test

It asks a frozen encoder: *does what you hold let a small network move
the scene forward by h seconds, at a frame gap it was not trained at?*

- **The network P** is the same for every encoder. It is given the pixels
  of the anchor frame, the encoder's tokens, and h, and gives the pixels
  h later (flicker held still). Every encoder is given the look, so all
  it can add is how things move. P is a measuring device, trained on
  rendered truth, and is no part of the method.
- **Trained at a gap of 6 frames, used at 1, 2, 4 and 6.**

| Way | P is trained at | P is told the gap |
|---|---|---|
| one gap | 6 frames | no |
| all gaps | 1, 2, 4, 6 | no |
| **told** | 1, 2, 4, 6 | **yes** |

The start has all three, the arms the first. **Told, on the start, is the
baseline most likely to tie:** a user who knows the gap can correct for
it, as the readout test found (§11a, joint readouts).

Two references: P with no tokens (motion unknown) and P given the true
velocity.

**What is read.**
1. **Speed of the predicted world.** Which factor c makes the scene,
   rendered at c times its true velocities, closest to the predicted
   picture. 1 is right. A displacement code read at 1 frame should run
   at 1/6. On rendered pictures blurred by half with noise added, c is
   given back within an eighth of an octave in every scene, for moves of
   6, 12 and 24 px. Its slope in log2 against log2(gap) is on the scale
   of the share.
2. **Skill.** 0 is P with no tokens, 1 is P with the true velocity. Only
   patches whose content was in view at s.
3. **Several steps.** The own Φ of S1 and S4, applied 1, 2 and 4 times to
   cover the same time; and one step of h against two of h/2. S1 is
   trained on single steps only, so it may well fail here; S4 says
   whether two in the loss are enough.

**Gate T.** On the start, at the gap it was trained at, c is 0.8 to 1.25
and skill 0.3 or more. If not, the test cannot see motion and is changed
before any arm is read.

## 7. Real video, after that

None of these is run before the rendered world is scored. Each gets its
own predictions first, once the settings are known.

- **The step test on frozen encoders** (no encoder training): released
  ViT-B, `w14`, released LeVJEPA, D9, and both released models told the
  gap. Pixels are replaced by the released model's features of the single
  frame, for the input look and for the target. Trained on the videos
  `w14` was trained on, scored at the annotated points of RoboTAP. The
  speed of the predicted world is read from where a point's look is found
  in the predicted frame, which a 16-pixel patch limits; whether that is
  fine enough is checked first on frames whose move is known.
- **S1 again in a rendered world whose flicker turns at a rate** (trap 6),
  before any video: real light does change predictably. If m then holds
  the rate, m is "change per second" and not velocity, and is named so.
- **S1 on LeVJEPA** (stage D's trainer, D9's recipe), only if S1 meets
  its lines. It encodes 8 frames an example where A1 and D1 encode 5.
  Open before it: V from 32 clips is noisy (standard deviation 0.38 of
  its mean if a fifth of the patches move, 0.71 if a twentieth;
  simulated; 0.11 in the rendered world), so it has to be gathered over
  more clips than a batch.

## 8. What it costs

Measured: a pair of rendered arms took 11 to 15 minutes on the server,
two at a time, with 5 frames encoded a scene. Twenty runs are ten pairs,
so 1.8 to 2.5 hours **if** they took as long. S1 to S5 encode 8 frames and
the world draws more textures, so it will be longer. **Measured on the
server with S1 and S4 side by side (commit `2f98c6d`, seed 100, 200
updates, from the start):** 0.5 s an update and 375 s of readings a run, so
27 minutes for a pair of 2,500 updates and about 4 hours for the nine
pairs, if A1 and A8 take no longer. **They took less:** 889 to 973 s a pair
when nothing else ran. The step test is not measured.

## 9. Order of work, each reviewed before the next

1. The vector reading, the flicker, the new start. Gate W. **Built
   2026-12-22 and tested (`vector.py`, `gate.py`); gate W
   read the same day and passed on seeds 100, 0 and 1 with hold 2, memory
   0.0625 s, strength 0.5, by little (protocol §11a).** The
   readings that need m (still patches, object against ground) come with
   step 2.
2. Arms S1 to S5 and their readings. **Built 2026-12-22, run and scored
   2026-12-23 (section 12; protocol §11a)** (`split.py`; `state.py` for what m and a hold; `train.py
   --flicker`; `several.py --set split`, which begins only from starts
   that pass gate W and the line of prediction 47).
3. The step test. Gate T.
4. Predictions pushed, then the server runs.

Files it will touch: `app/rate_views/` (`world.py`, `start.py`,
`arms.py`, `train.py`, `readings.py`, `several.py`, new
`vector.py`, `gate.py`, `split.py`, `state.py` and `step.py`) and `tests/rate_views/`. Every new option is off by default,
and a test holds that A1 to A11 give the numbers they give today.

## 10. What this cannot show

- Steady, rigid motion only. A change of velocity is outside the state.
- What comes into view cannot be predicted by any state of this kind.
- The step test on rendered scenes gives every encoder the look. It says
  nothing about whether an encoder's own look is good enough to run on.
- The flicker is not what moves LeVJEPA's still tokens as far as we know
  (gate W). The gate makes still patches change as much as moving ones,
  which is the fact the split is for; the cause on LeVJEPA stays open.
- Splitting content from motion and stepping a state by a velocity are
  old ideas, and the papers on them have not been searched for this
  design. That search comes before anything is called new.

## 11. The review of 2026-12-22, point by point

Each claim that arithmetic can settle was checked before the text was
changed (simulated codes, no encoder).

| Claim | Found | Done |
|---|---|---|
| 1. A plain (s, s) can be recognised and treated apart | right | partly still view; S5 keeps the plain one to measure the harm |
| 1. Use a still scene with real flicker instead | not to be had on real video | a disturbance that can be made on video; the flicker stays out of it, so it is a test |
| 1. a is compared with a made-up view only | right | a(drawn) against a(reference) added |
| 2. The difference term pulls flicker into m | right for a flicker with a rate; the step term does it too | a flicker with no memory first, G for the rest, m at still patches read as a condition |
| 2. This is gate B2's failure again | no: a rate agrees at every gap | named as what it is, still points that seem to move |
| 2. Take the change left after the frame's shared shift (`change.py`) | that keeps the flicker and removes camera motion, which m has to hold | not taken |
| 3. A "moving" number hands h to F and undoes the argument | right | the claim is withdrawn; *degree* is measured |
| 3. Check whether h is read from m·h | it also fires on a sound state that holds speed (R² 0.43) | described; *degree* judges |
| 4. The spread term lets m be one number copied | right | *both directions* is read and is a condition |
| 4. It contradicts "two of the eight may do" | no: velocity turned over all 8 costs 0 | the total is held all the same, which is simpler |
| 4. Detach V, or the ratio drives the spread up | the other way round: detached, m can shrink to 0 | V stays in the graph |
| 4. Say what V is taken over | right, and noisy on video | said; open point for video |
| 5. Several steps are not in the loss | right | arm S4 |
| 5. Both sides of the step can settle on smooth motion | possible | object and ground read apart |
| 5. log2 of a gain at or under 0 | right | rule above; the floor holds at the fitted gap only |
| 5. Only the drawn view feeds the step | true and harmless: drawn gaps cover Δ_ref, one function gives both | unchanged, as in A1 and A8 |

**Second round, the same day.** The reviewer withdrew the points on the
gradient of V, `change.py`, h from m·h, and two of the eight. Two things
were said to be caught by the readings already planned. Simulated, they
are not:

| Said | Found | Done |
|---|---|---|
| The vector readout shows at once if m falls to one direction | no: gain 0.50, degree 0.95, slope 0, all inside the lines | *both directions* added, a condition |
| Colour read from m shows a nuisance that fills V | only if it is colour: texture gives R² 0.00 | *look swap* added, a condition |

**Third round, on the code of step 2, the same day and before any arm has
run.** Each point was measured or read in the code first.

| Said | Found | Done |
|---|---|---|
| Still and moving patches of the edited view hardly share a place, so the added term can be met by a rule of place | right: 28 patches never still, 16 of 64 read both ways in 1% of scenes or more | turned round in half of the scenes |
| G and its twin let a carry a velocity past m·h | right (table in section 3) | both made linear in a |
| G was not in this design | no: section 3, with its reason | – |
| Make G patch-local, or drop it | patch-local leaves 0.12 of the 0.17; dropping it brings back the reason for a constant in m | linear instead |
| The flicker's rate is drawn per scene, so G cannot learn it | no: one memory for all scenes, 0.0625 s | – |
| The speed read from a misses a velocity held as such | right, my own trap 1 again | the velocity vector is read from a, and 52 asks for it |
| V can be 0 | right: no gradient there | 1e-6 added, not a floor by clamping, which would cut the pull back up |
| Two steps against one: a weighs four times m | right | each part over its own spread, equal say, and given apart |
| Take `readable` for the present test on m | it also asks that the interval of the sensitivity is above 0, so it would excuse a gap that the prediction (0.25 or more) asks about | not taken |
| S4: half the weight on each step term | right, or S4 differs in two things | done |

## 12. What the 18 arms gave, and a first look at why (2026-12-23)

Scores: `EVAL_PROTOCOL.md` §11a. The state did not split: m holds how fast
and hardly which way, and a holds the look and the motion as well.

**A first look at why, with states made by hand and no encoder.** The step
term alone, on a: F of the size the arms have is trained to give the look of
every patch h later, from a state whose content is known. 45,000 scenes
without a flicker, batches of 128 and 2,500 updates as in an arm, at a fixed
rate, one seed; read on 3,000 other scenes. If nothing is done the error is
1.38. If every patch were filled by the first frame moved by its true
velocity, it would be 0.35 (on 1,000 scenes; it takes the velocity from the
later moment, so it is a little better than a state can do).

| Where the velocity is | 625 updates | 2,500 updates |
|---|---|---|
| m holds the velocity, as designed | 0.76 | **0.62** |
| how fast in m, **the way hidden in a** at a fifth of the look's size | 0.73 | **0.64** |
| how fast in m, the way nowhere | 0.73 | 0.72 |
| the velocity hidden in a, m only says "moving" | 0.77 | 0.75 |

- **The step hardly minds where the way is kept.** Kept in a it gains 0.075 of
  the 0.097 that it gains in m. F is told all of a, so it can take the way from
  there and how far from m·h. This is what the arms hold: how fast in m, the
  way in a.
- **It is the same leak as the one closed in G, left open in F.** The review
  of the code found it for G and its twin; that F sees a as well was not
  looked at by either side. A velocity wholly in a does not work as well, so
  what leaks is the way and not the speed.
- Of the terms on a only the one against the still view opposes this, in the
  raw size of a, so a way kept small in a costs little and a linear readout
  still finds it.
- F uses the way late: at a quarter of the updates it gains nothing from it
  yet, and at the end it is far from 0.35.
- **What this is not:** a test on the arms. No flicker, no encoder, one seed,
  and one of the terms. That the arms do this for this reason is likely and
  not shown.

**What follows, to be reviewed before any code.** Section 3's claim that F's
only news of motion is m·h is wrong as built. The way out to look at first: F
may use a as what is moved and not to say where to, for example a shift of the
look set by m·h alone. The step test needs a network that learns to move
content as well, or gate T will fail; how well one does in the updates given
is to be measured first.

## 13. The review of the result (2026-12-23), point by point

An outside review of section 12, the code and the scores. It could not open
the two entries on stage D and says so. Each claim was read in the code or
measured before it was taken; states made by hand as in section 12, one seed,
no encoder, no flicker. What was built on it is section 14.

**The step it proposes, given the true velocity.** A patch's token is spread
over the cells around where it lands, by a Gaussian, with the same weight for
every number of the token. Nothing is trained:

| | error of the later look |
|---|---|
| its best width, as proposed | 0.90 |
| its best width, shrunk as well as can be by horizon, size of the move and weight received (fitted on the scenes read) | 0.73 |
| today's F, trained, not told the way at all | 0.72 |
| today's F, trained, velocity in m | 0.62 |

So it cannot carry this look: a token holds what is where inside 8 x 8 pixels,
and a move of 3 pixels is another token and not a share of two. The line the
review sets for it, under 0.45, is out of its reach. At the width it names for
the end, 0.55 patches, it also changes a scene in which nothing moves by 0.23.

**A step that can.** As theirs, but how much of each number goes into each
other number is also set by where the cell lies from where the patch lands,
and by nothing else: linear in a, the way and the distance from m h alone,
zero at h = 0 by subtraction (`carry`, 24 fixed matrices, weights smooth in
the distance).

| Where the velocity is | today's F, 2,500 updates | this step, 750 | 1,500 |
|---|---|---|---|
| m holds it | 0.62 | **0.49** | **0.45** |
| how fast in m, the way hidden in a | 0.64 | **0.76** | not run on |
| how fast in m, the way nowhere | 0.72 | 0.76 | not run on |
| how fast in m, the change per second of the look in a | not run | 0.74 | not run on |
| the same, with the review's fade (each number by itself) | | 0.74 | not run on |

It uses the way from the start (0.56 at 375 updates) and gives nothing for a
way hidden in a. It was begun at the right scale between m and patches; whether
it finds that scale, and whether it works from random weights, is not known.

| Said | Found | Done |
|---|---|---|
| The difference term's network has the same leak | right: 0.63 with the way in a, 0.72 with it nowhere | to be closed together with F |
| It is worse than F's, for want of a subtraction at h = 0 | no: 0.63 there and 0.64 in F | - |
| F learns the way late, so m can lose it early | the first half right (section 12); the second is likely and not shown | read from the runs: the weights at the start and the end are saved, those between are not |
| One total spread lets m fall to one number | **right**: read from the reports the same day, m uses 1.00 to 1.02 of its 8 directions in every arm | section 14 |
| Hold two numbers of m at a spread of 1 each **and** let the shift be m h itself | the two contradict each other: the true velocity has a spread of 3.3 patches a second here | a scale has to be learned between them |
| The faster patch is in front | no: in a quarter of the scenes with an object it is slower than its ground, and on video with a moving camera | not taken |
| A fade for each number by itself closes what a rate in a can give | hardly: 0.74 with it, 0.74 without | not needed yet; the leak is small beside the other |
| 62 showed that a plain still view does as well | on one seed; on the other it left twice as much. It failed as a prediction | the rule stands, the claim is not made |
| Show the leak on the trained S1 by giving F the look of (s, s) told 0 s | S1 never saw that view, so any harm could be its strangeness | instead: the same scene with every velocity turned round has the same anchor frame; give F the a of one and the m of the other and see which of the two later frames it predicts |
| S3 differs from A8 in three things | more: its step also begins from "nothing changes", and it **still has A8's plain rate term, on a** | a fifth arm |
| S3 does better than A8 on both seeds | clearly on one (0.86 against 0.84, 0.87 against 0.67); from random weights S1 does on both | more seeds, random weights first |
| Whatever single term gives that is to be put on LeVJEPA at once | what S3 gains is motion kept. D9 already keeps it (0.70 against 0.73); what it lacks is a share below 0.3, which A8 reaches in the rendered world | not before a reading says why D9's share stops |

## 14. The repair (2026-12-23): built, not run

Two faults to mend: m fell to one number, and the look kept the way.

**A bench first.** Tokens made by hand that hold a look, the way, the
logarithm of the speed, a "moving" number and a flicker, as the tokens of the
starts do; a small network on them for an encoder that goes on learning; the
two linear maps, the step and the loss of the arms, but for the difference
term. No pictures. S1's loss fails on it as it did on the server, so a repair
can be tried there in minutes. m is read at moving patches; its degree is the
power of the speed its size goes with, 1 for a velocity.

| Loss | seeds, updates | directions of m | degree | way from the look |
|---|---|---|---|---|
| S1 | 1, 1,500 | 1.14 | not read | 0.58 |
| look of one frame alone, m of 2 that must each vary | 1, 750 | 1.06 | not read | not read |
| back view, m of 8 with one spread | 1, 1,000 | 1.06 | not read | 0.07 |
| back view, m of 2 that must each vary, look alone | seed 0 of 2, 1,000 | 2.00 | 0.31 | 0.00 |
| the same, no still view | seed 1 of 2, 500 | **stuck**: a flag and one number | not read | 0.00 |
| the same, spread of the part that changes sign | seed 1, 750 | 2.00 | 0.22 | 0.00 |
| **the same and the told gap: S8** | **3, 2,500** | **2.00, 1.99, 1.99** | **1.08, 1.07, 1.07** | **0.00** |
| S8 with 0.01 and not 0.0001 added to C | 2, 312 | **1.00, 1.00** | 0.03, 0.08 | 0.00 |
| S7, S8 without the look alone | 1, 750 | 2.00 | 0.37 | 0.06 |

- **Numbers that must each vary are not enough.** One of the two became a
  "moving" flag, which varies, agrees and is easy to foretell.
- **The back view alone is not enough** either: one odd number is left.
- **Both, with a plain covariance, can stay stuck.** A flag still has a spread
  and is paid for it. So only the part of m that changes sign counts.
- **None of these asks how fast.** A bare direction meets every one of them. The
  told gap does: the same two frames told c times the gap are a scene c times
  slower. Found by the review of this section; without it the degree on
  the bench was 0.06 to 0.45.
- **The floor under C was not harmless.** It was raised to 0.01 for safety while
  building, and a number of m that shrinks then pays less in every term: m
  fell to one. `held` was (sqrt C - 1)^2 then, which asks 0.5 at most of a number
  that dies. A third review showed on paper that a dead number is then always
  a place to rest, and gave (trace C - 2 - log det C) / 2, which grows without
  bound. With the floor at 0.01 it keeps two directions on both seeds where the
  other falls to one. It is what S8 has now; the rows above were made with the
  other. The floor is back at 0.0001.
- **S7's look keeps the speed** (R² 0.89 on its logarithm), which the reversed
  twin of the leak test cannot see. Hence S8 only, and three twins.
- The step is **not** better for it: it guesses the later look as well as
  S1's loss and no better (error 0.90 to 0.95 against 0.84). What a part holds is
  mended, not how well the step works. A step that carries content by m h gave
  0.94 at 1,500 updates, costs twice as much, and is left for the step test.

**Why these views.** Each shows a pair of frames for which the true velocity is
known relative to the drawn one, with no label: the same, its opposite, a c-th
of it. Agreement, change of sign and scaling with the clock together leave m
little to be but a velocity. The back view needs the frame after the anchor in
training only, and is as true on video as motion is steady over the gap.

**What the bench cannot say.** Its tokens were made to hold what is needed; a
real encoder may not get there. Nothing here is a result.

**What three reviews found (2026-12-23), before any run.**

| Found | Done |
|---|---|
| Nothing in the loss holds how fast | the told gap |
| One seed on the bench stuck at a flag | the spread is of the part that changes sign |
| S7 could pass while its look keeps the speed | S7 not run; twins at another speed and turned |
| The leak test's line was in absolute terms where a step can reach only what its look holds | held against that |
| The present test cannot see a velocity, so "motion is kept" could fail for a success | the line has a second half |
| The rule contradicted itself in two places and left five outcomes open | rewritten |
| A13, A8 with a predictor of the change, is not the step of the split arms | dropped; S9 in its place |
| That part feeds no decision | built, not run |
| A reading that fails after training loses the model (older than this change) | the model is saved first |
| Three faults planted by the reviewer went unseen by the tests | three tests more |
| (Third review, of the code as above) `held` has a bound, so a number of m may die | the log det. From random weights and from two starts m came up by itself under either, 0.02 at the lowest: the errors fall too, which the argument on paper holds fixed |
| (Third) The told gaps ask for a wide range, and the encoder ends in a LayerNorm | tried on the bench with one, and with gaps within 4 times: no difference (degree 0.58 and 0.58 at 500 updates); left as it is |
| (Third) *From the look* is 0 for S8 whatever it learned | so the protocol said; the code says it too |
| (Third) One token for both parts is claimed and not read | read beside, not judged |
| (Third) A single frame told a time could give it away | it cannot: the encoder is told times apart only, and gives the same tokens |
| No wrong index, sign, term or gradient in the new arms; A1 to A11 and S1 to S5 the same to the last bit | - |

## 15. What S8 gave, and what is proposed (2026-12-23)

Scores: protocol §11a. The way is mended: it is in m, in both axes, and in no
look. How fast is lost.

**What was tried on the bench to see why, one or two seeds.**
- *That a squared error punishes a code whose large values are the least sure.*
  With an error that grows with the distance moved the loss of S8 still learns
  the speed (degree 0.42 at 800 updates), and an error taken relative to the size
  of m does worse (0.03 at 400 against 0.15). **Not the reason.**
- *That the bench gave the speed ready-made.* It did: its tokens held the
  logarithm of the speed. Holding only what the starts hold, the way and the
  logarithm of the **distance**, with the told gap beside it, m first learns to
  shrink with the gap it is told (power -0.33 at 400 updates) and hardly to grow
  with the distance (0.07). That is the server's picture. It goes on learning
  there, to 0.30 at 800, and on the server it did not, so this is a likely part
  of the reason and not shown to be all of it.

**Proposed: m as a way and a logarithm.** Three numbers: the way (two, which
change sign, as in S8) and the logarithm of the speed (one, which does not, and
has to fall by log c when the gap is told c times longer). The velocity is made
from them by a formula, way x 2^(logarithm), and that times h is what the step
is told. The case for it is in the server's own runs and not on the bench: S1's
single number of m was a logarithm of the speed free of the gap (sensitivity
0.65 to 0.87, share within 0.02 on both seeds), and S8's two are the way. Each half
has been learned by this encoder; they were never asked for together. On the
bench it learns faster at first (0.20 against 0.02 at 200 updates) and ends no
better (0.26 against 0.30 at 800), so the bench does not speak for it.
Built since: section 16.

## 16. S10: a way and the logarithm of the speed (2026-12-23, night)

**What is asked.** m = (way, pace), velocity = way x 2^pace, and the four terms
on the logarithm of its length: the same at two gaps, the same with the motion
the other way, less by log2 c under a clock c times slower, foretold by the
step. The told gap sets the size of an octave, so nothing has to hold its spread,
and a pace that follows the told gap alone, S8's way out, pays in the first of
them. Text of the code: `split.py`, "THE WAY AND THE PACE".

**A better bench.** Tokens made by hand could not tell S8 from S10 (degree 0.54
and 0.60 at 900 updates), so both were run with the encoder and the pictures of
the server, on its schedule, for the first 400 updates of batch 48 from a start of
300 updates: 4 to 6 minutes on the laptop. S8 fails there as it did on the
server, and at once. The table is in the protocol, §11, 2026-12-23, night.

- **First form.** The pace learned the speed (0.72 with the distance at 300) and
  the velocity did not follow: a way is short where it is not sure, by 0.44 of an
  octave for each of the distance. So the four terms are on the velocity.
- **Their weight.** At 1 they were learned fast and still patches stayed nearly as
  long as moving ones: one encoder serves both, and flicker began to be read as
  motion. Counting a patch as moving from a quarter of the usual length was tried
  with it, on two seeds, and dropped: no better, and still patches count then.
- **Their price.** At a low weight the speed of patches that move further than
  their size is learned last: sensitivity at 6 frames 0.46 at weight 1, 0.19 at
  0.2 and 0.02 at 0.07.

**What the review before the run found (2026-12-23, night).**

| Found | Done |
|---|---|
| No speed at all could have met the lines of a velocity at 4 and 6 frames: past a patch the way is not in the tokens | read on moves of a patch at most, beside all speeds and their ceiling; checked again here, S8 fails there too |
| Patches that move further than 8 px carry 1.6 of 100 of the weight of the four terms | said, not mended: a weight by the longer way of two views was proposed and not tried |
| The rule contradicted itself and left outcomes open | rewritten as a list in order |
| The table's slope of the length was called a degree and is not the field's | the field's own numbers are in the table |
| The row at weight 1 was of the dropped count of moving patches | the right run is in its place |
| The pace has no zero, and at 6 octaves the clamp cut the fastest | 10 |
| The terms do train the drawn way, through what the step is told | said |
| Nine faults of the reviewer's went unseen by the tests | tests for each |
| No wrong index, sign or term; A1 to A12 and S1 to S9 as before to the last bit, in loss, gradients and readings | - |

**What can still go wrong.** The runs were short and from one start. The step does
little with the speed yet. Nothing here is a result.

**What it gave** (server, two seeds; protocol §11a): every line met. Near, m is a
velocity. What the short runs left open closed with length: the degree went from
0.53 to 1.02 over the seeds to 0.85 to 0.93, still patches from 0.4 to under 0.1, and
the step's reach from 0.03 to 0.25. What they showed as not mended stayed so:
nothing is a velocity past a patch.

**Next.** The step is what is weak now, at a quarter of what it could, and it is
what a model on a stream stands on. Section 6 and predictions 57 to 63 were
written for S1 and have to be written again for S10, with the step that carries
content (section 13) as the one to beat.

## 17. Four questions on S10 (2026-12-24)

S10 met its lines. Before it is taken further: does its step have to be so weak,
does its clock have to be learned, does it need motion steady over half a second,
and does it need a start that was taught displacement? One arm each, S10 with one
thing changed, so that each answer is of that thing. Predictions and rule:
protocol, §11, 2026-12-24.

**S11: a step that carries.** *Why.* S10's step reaches 0.25 of what it could. That
is not for want of a velocity: a step without fault, moving each patch by a
velocity as unsure as S10's is on moves of a patch at most (way off by 11 to 20
degrees, speed by a quarter to a third of an octave), would reach 0.63 to 0.77
(ground alone, pictures); with the errors S10 has at each distance moved, 0.57 and
0.52, since the fastest have no way. The network F has to find out by itself that content moves; on states made
by hand it came to an error of 0.62 where a step built to move content came to 0.45
(section 13). *What.*

    move = W v h                         patches; W two by two, learned, no offset
    a'   = a + Carry(a, move) - Carry(a, 0) + G(a, h) - G(a, 0)
    m'   = m + Carry'(m, move) - Carry'(m, 0)

  Carry puts what a patch holds into the 16 cells about where it lands, through 24
  fixed matrices whose weights are smooth in the distance between the cell and the
  landing point: linear in what is carried, which way and how far from v h alone.
  Carry' is another of the same make for the three numbers of m. G as in S10. The
  difference term keeps its network, so S11 differs from S10 in the step alone.
  *What can go wrong.* The size of v is free (its pace has no zero), W has to find
  it, and on states made by hand it was begun at the right size. If W does not find
  it from the identity, two more ways are tried on the laptop and listed here: a
  higher rate for W, and W begun from a fit of v to the way content is seen to move
  between the reference view's two frames (no label). No third.
  *What was found, and done.* The size is no trouble: the pace finds it. **The hand
  is.** No term says whether the two numbers of the way are across and down or their
  mirror image; it hangs on the random map. A mirrored way needs a W of negative
  determinant, W begins at the identity and does not get there: a mirrored start
  reached half as much, and a rate 20 and 100 times higher did not help (the review's
  runs). So the second way: while the terms on views come in, every fifth update, W is
  set to the fit of the velocity to how each patch of the anchor is seen to have moved
  since the frame 1/8 s before, by where in that frame it is best found again. Four
  numbers, no label, no gradient to anything but W. After that W is trained.

**S12: time by a formula.** *Why.* S10 is off by about half an octave at gaps it was
never told, and by nothing much at speeds it never saw: what does not go further is
the clock it learned. For a state read from two frames the clock can be written
down. *What.* The encoder is told no time. m is read from its token as a way and the
logarithm of a **distance**, and

    pace = that logarithm - log2(gap told)

  The clock's view then asks nothing (same frames, same token, the logarithm of c
  exactly less), so it and its terms go: one view fewer. All else is S10's. Agree now
  says that the distance read has to double when the gap does. *What it puts in
  question.* If it does as well, the network's own clock added nothing **for a state
  read from two frames**, and that is said, though it is against our interest: it is
  what "told at the readout" showed on real video (§11a, joint readouts). The
  learned clock would then be needed only where one token sees several gaps at once
  and there is no one number to divide by. *What it does not give.* The token stays a
  displacement code; the state is free of the gap and the token is not.

**S13: the reversed view at short gaps only.** *Why.* `back` takes motion to be steady
from a gap before the anchor to a gap after, half a second at the widest. In this
world it is; in video it is not. *What.* The terms that use the back view
(`back`, `back_pace`, `look_back`) and C are counted over the scenes whose drawn gap
is 1/16 s at most (44 of 100), where the span is an eighth of a second. The weight
that says where something moves is then read from the mean of the way at the drawn and
the reference gap, for every scene. Agree and the clock's terms stay over all gaps
and carry the change of sign to the long ones, since m has to be the same there.
*What it can show.* That the split does not need the long ones. It cannot show the
gain, for motion here is steady; a world where it is not would have to be built.

**S10r: from random weights.** S10 as it is, with no start. *Why.* The start was
taught displacement with labels. S1 from random weights learned no way. Nothing is
changed for it: if it fails, "from an encoder that holds displacement" stays in the
claim, which is the case that matters for a released encoder.

**First on the laptop, with pictures.** S11, S12 and S13 for the first 400 updates from
the local start, on the server's schedule, beside S10's three runs there. Seed 0 may
be looked at to mend what is broken; seed 2 is read once at the end. An arm goes to
the server only if on seed 2: *S11* reaches 0.06 or more on *reversed*, twice S10's
0.03 there, and its near share is within 0.2; *S12* and *S13* have a near share within
0.2 and a lowest near degree no more than 0.15 under S10's 0.59. S10r is not screened:
400 updates from nothing say nothing.

**The screen, as it came out (2026-12-24).** 400 updates, laptop, pictures. The seed
an arm is judged on was read once, after its last change. S11 was changed after the
review (W set), so its judge is a seed not used before, 3.

| | seed | near: share | near: lowest degree | still over moving | two half steps | *reversed* reaches | *speed* reaches | speed off at 1/3 s, 1/64 s |
|---|---|---|---|---|---|---|---|---|
| S10 | 0 | 0.08 to 0.13 | 0.62 | 0.21 to 0.34 | 0.53 | 0.036 | 0.053 | 0.73, 0.83 |
| S10 | 2 | 0.02 to 0.03 | 0.59 | 0.24 to 0.36 | 0.56 | 0.034 | 0.055 | 0.75, 0.83 |
| S11, W from the identity | 0 | -0.01 | 0.50 | 0.34 to 0.49 | 0.79 | 0.118 | 0.050 | 0.67, 0.79 |
| the same | 2 | -0.03 to -0.02 | 0.52 | 0.37 to 0.56 | 0.71 | 0.133 | 0.063 | 0.70, 0.88 |
| S11, W set | 0 | 0.08 to 0.15 | 0.56 | 0.24 to 0.37 | 0.86 | 0.124 | 0.066 | 0.72, 0.84 |
| the same, begun mirrored | 0 | 0.08 to 0.16 | 0.55 | 0.24 to 0.37 | 0.83 | 0.120 | 0.061 | 0.74, 0.90 |
| **S11, W set** | **3** | 0.02 to 0.04 | 0.57 | 0.22 to 0.35 | 0.70 | **0.123** | 0.062 | 0.68, 0.86 |
| S12 | 0 | -0.08 to -0.05 | 0.69 | 0.29 to 0.46 | 0.56 | 0.015 | 0.047 | 0.35, 0.23 |
| **S12** | **2** | -0.03 to -0.02 | **0.69** | 0.31 to 0.43 | 0.47 | 0.021 | 0.045 | 0.33, 0.22 |
| S13 | 0 | not given | 0.14 | 0.30 to 0.46 | 0.63 | 0.021 | 0.036 | 0.82, 0.74 |
| **S13** | **2** | **not given** | **0.01** | 0.32 to 0.46 | 0.73 | 0.024 | 0.041 | 0.76, 0.74 |

- **S11 passes.** Its step reaches three to four times S10's of *reversed*, and about as
  much as S10's of *speed*. Seed 3 came out mirrored by itself (determinant of W
  below 0), so the trap was not only on paper. Its two half steps are further from
  one step than S10's.
- **S12 passes.** At gaps never told its speed is off by about what it is at the others
  (0.27 to 0.29). Its step is behind S10's so early, at 0.4 to 0.6 of it for
  *reversed*, and 96 asks for 0.9: the screen had no mark for that.
- **S13 does not, and is not run.** What it loses is the speed at the longest gap; the
  way changes sign there all the same. A likely part of the reason, not shown: C is
  set by the short gaps alone, and nothing holds the length of the way at the long
  ones. A miss at 400 updates is not a miss at 2,500, and another form of the same idea
  is not judged by it.

**To be built with them.** (1) The readings of 2026-12-23 by pixels moved and outside
the range trained on, made on the server by hand, become a module with tests. (2) A
state that is told a gap: the readings now take m from a token alone, and S12's needs
the gap beside it. (3) The set of runs. S1 to S10 have to give the same numbers as
before to the last bit.

**Beside them, no training: how far a point can move before LeVJEPA loses it.** The
wall at a patch is this small encoder's. For the released LeVJEPA it is not known,
and it decides whether S10 has anything to stand on there. On RoboTAP's tracks: a
linear readout of the way and of the logarithm of the distance from the token, by how
far the point moved in patches, on videos it was not fitted on. No model is changed.

**What came of it (server, 2026-12-24; protocol §11a).** LeVJEPA holds the way past a
patch: 0.92 at 1 to 2 of its patches and 0.80 at 2 to 4, on videos not fitted on. S12
meets 95 and 96 and misses 94 by one gap on one seed (near degree 0.79), so S10 stays;
what the formula gives is gaps never trained on. S10r learned the way along one line
and nothing across it. In S10, S12 and S10r alike the step reaches a quarter of what it
could for *speed*, though S10r's speed is off by more than twice as much: with that
step a better velocity buys little. On the laptop a better step bought nothing by
itself either, and the two together a great deal; the trained S10 is read next
(`leaks.py`; protocol, §11, 2026-12-24, evening).

**What is put off, and why.** The step test of section 6 was to come next by S10's
rule. It asks a network P what a frozen encoder's tokens allow, and P has to learn to
move content, which is what S11 tries out. So it follows S11, and predictions 57 to 63
are written again then. A sharper weight against still patches (they make up 0.21 to
0.23 of what the clock's term still misses) is not taken up: rest is met.

## 18. What an outside review's mathematics holds, checked (2026-12-24)

Five threads were offered. No arm is built from them yet. Checked by hand-made maps
and by the spectrum of rendered scenes; no encoder.

- **What S10's terms leave open: right, and it explains S10r.** At a fixed look they
  allow any map that is odd and grows with the speed, and that map may hang on the
  look. One of them takes both numbers from the motion along one line. It meets the
  terms exactly and looks like S10r (protocol, §11a).
- **"Asking m to turn with the picture forces it to be linear": wrong as stated.**
  Turning the picture turns the look too. So a velocity stretched along the way a
  patch's stripes face meets every turn, mirror, reversal and change of speed exactly,
  and is off by 16 degrees in the middle case. It is the old aperture problem.
- **What turning does give.** It rules out the one-line map (off by 1.4 of its size at a
  quarter turn) and a mirrored hand, with no label: the turn is ours. Quarter turns and
  mirrors are exact on the grid here. On real video only left-right mirrors look like
  video; they would tell across from down and leave the hand to them. *A candidate for one
  arm, S10 from random weights with a turned view.* It would be a new reason in the
  sense of the rule of 2026-12-24.
- **What ties the scale to the look is a step that moves content**, where the content
  says how far it moved. On a flat patch or along a stripe nothing does.
- **"The clock cannot help on two frames": right for a velocity that has to scale
  exactly, not for the best guess.** Where the frames leave doubt the best guess leans
  to usual speeds, and that lean hangs on the gap. On RoboTAP the coefficient of the
  logarithm of the interval, fitted, is -0.55 to -0.49 on the released encoder and not
  -1 (§11a, joint readouts; part of that is the readout's own sensitivity, under 1).
- **An exact semigroup and the best mean-square answer do not go together** where the
  velocity is unsure: the damping goes with the square of the horizon, so two half
  steps are damped less than one whole. A state would have to carry how unsure it is.
  Here it is a small matter: 0.11 to 0.13 of the way gone, for errors of 15 to 35
  hundredths of the speed, where S10 has 0.47 and 0.44. So that does not excuse S10,
  and the line of 0.30 can be met.
- **Predict, then correct with the next frame: the right shape for a stream**, and what
  the step is for. Two of its reasons are not ours. A window does not have to lose the
  velocity: `w14` holds it at the end of a clip of 8 frames, where D9 does not. And a filter that sees one frame at
  a time gives up what LeVJEPA reads from two (the way out to 2 to 4 patches), while its
  correction, being linear, reaches about a patch. So the first form should correct
  with a two-frame reading. It needs a step that works first.

## 19. The path a moving thing takes in the look, and what SIGReg does to it (2026-12-24)

The user's point: speed, way and step are one thing seen from several sides, SIGReg
pulls on them, and the shape of the path a moving thing takes in latent space is where
to look for why it fails. MotionJEPA (arXiv 2609.23881) measures that path, which our
notes on it had left out: its length over the distance between its ends is 1 for a
straight one. In its three small games a model with SIGReg along time bends it most (10
to 39), SIGReg over the batch, the kind used here, bends it less (4.8 to 8.5), and a
model with no such term is nearly straight in two of the three. Read here on the laptop: S10 of 400 updates, one
seed, SIGReg at 0.3, 1 and 3 times its weight. No claim.

**The path of one patch of the grid while the picture slides over it.** Ground alone,
even speed, no flicker.

| slid by, patches | 1/8 | 1/4 | 1/2 | 1 | 2 |
|---|---|---|---|---|---|
| like the look at the start (correlation) | 0.98 | 0.92 | 0.80 | 0.64 | 0.55 |
| the same, read where the content has gone | | | | 0.99 | 0.99 |
| turn from one stretch to the next, degrees | 47 | 71 | 95 | 112 | 127 |
| going straight on, share of the change it gets | 0.31 | -0.39 | -1.17 | -1.74 | -2.21 |
| length over reach | | 1.12 | 1.39 | 2.09 | 3.82 |

- **At a place the path turns back on itself within half a patch**, and from a quarter
  on going straight on is worse than standing still. **Followed with the content it
  hardly changes at all.** So the shape is bent by where it is looked at from: the grid
  stays and the thing moves. That is one reason under several failures: a step that
  works at a place has to learn a path that turns, and a velocity is of use only to a
  step that follows (section 17; `leaks.py`).

**What SIGReg does.** It is on the look and on the difference, not on m; it acts on m
through the encoder they share.

| SIGReg | length over reach at 2 patches | near degree | speed off, near (octaves) | *reversed*, *speed* reach |
|---|---|---|---|---|
| 0.3 | 3.59 | 0.61 to 0.90 | 0.29 | 0.006, 0.047 |
| 1 | 3.82 | 0.59 to 0.94 | 0.35 | 0.034, 0.055 |
| 3 | 4.14 | 0.14 to 0.68 | 0.51 | 0.030, 0.031 |

- After 400 updates its pull on the encoder is against the step's (cosine -0.64, of
  about the same size) and hardly against the speed's or the way's (0.11, 0.03). Terms
  in balance pull against each other, so this alone shows no harm.
- The more of it, the more the path bends and the worse the speed is read, in order
  over the three. The step does not follow: with less of it, it does worse. **So it is
  part of the trade and not the one cause, and its weight alone mends nothing.**

**What follows.** The path along a tracked point, against the path at a fixed patch, is
to be read on the released LeVJEPA, D9 and `w14` before a step is made for real video:
it says whether there too the look goes with the content. Not built.

## 20. Motion measured by matching and not encoded: a proposal, and what was tried of it (2026-12-24)

**Proposed from outside.** Leave the encoder on one frame at a time. Find where what a
patch held has gone by comparing the patches of two frames; divide by the time between
them; move the content by that and compare with a third frame. No terms on speed, way,
clock or reversal, no SIGReg on what moves; on a stream, predict and correct.

**Tried on the laptop** (S10 of 400 updates, one seed, the step that moves content
trained for 1,000 updates on 4,000 scenes; `leaks.py` with the velocity swapped). No
label in any matching. No claim.

| velocity given to the step | of the true one, within a patch | past a patch | *reversed* / *speed* reach |
|---|---|---|---|
| the model's own | 0.75 | 0.04 | 0.18 / 0.10 |
| pixels matched, every whole move up to 25 px tried | 0.30 | **0.76** | **0.45 / 0.42** |
| pixels matched, every second pixel and then finer | -1.13 | 0.59 | 0.43 / 0.43 |
| that one past 3/4 of a patch, the model's own under it | -1.22 | 0.59 | 0.30 / 0.34 |
| looks of single frames matched as they are | -6.39 | -1.27 | 0.02 / 0.11 |
| the true one (section 17; 6,000 scenes) | 1 | 1 | 0.57 / 0.56 |

- **Matching gives the velocity past a patch, where the model has none**, and takes the
  step most of the way to what the true velocity gives. It fixes the hand, the axes and
  the scale by itself, being in patches of the grid.
- **It makes gross mistakes on small moves** (a wrong match, over a short time, is a
  great speed). Putting the two together by the size of the move alone did worse than
  matching by itself. It needs to say how sure it is.
- This small encoder's looks cannot be matched as they are. A released encoder's can:
  that is what the tracking score measures.
- This world is kind to matching: rigid and textured, on a grid of 8 patches by 8.

**What does not hold in the reasons given.**
- *That SIGReg bends the paths.* The pixels' own path is more bent (length over reach
  5.9 at 2 patches) than the look's (3.6 to 4.1 at any weight): the encoder unbends it.
  What bends it is the place it is read from (section 19).
- *That many small steps make the step exact.* They make it agree with itself and blur
  it: with weights that add to one, a move of a patch keeps all of a rough picture in
  one step, half of it in two and 0.4 of it in eight. One step for the whole time.
- *That the speed score would then go from 0.24 to 0.85.* It would go to 1 whatever was
  matched: a distance divided by its time has a share of 0 by arithmetic. Such a
  velocity has to be judged by how far off it is, against tracks.
- *That it is new.* MC-JEPA (arXiv 2307.12698, 2023) learns optical flow and content
  in one JEPA encoder. What it does not have, as far as its abstract says, is time in
  seconds, a step of any length and a state on a stream. To be read in full before
  anything is claimed.

**What it changes.** It answers another question than the paper's. There the encoder is
to hold speed; here speed is worked out beside it. It serves the end goal.

**Next, if agreed: read, not trained.** On RoboTAP, for the released V-JEPA 2.1, the
released LeVJEPA, D9 and `w14`: (1) the path of the token along a tracked point against
the path at a fixed patch (section 19); (2) where matching the tokens of single frames
says a point went, against its track, by how far it moved, beside what the linear
readout says. One pass over the videos serves both.

**Tried again the same day, and learned.** Section 20's matching was made by hand. Now each
patch, in a window of 16 pixels, is looked for in the earlier frame at every whole move
up to 25 pixels, how far off it is being taken over the patch's own spread, and the best
place found to a part of a pixel. What is learned, **from nothing but how well the later
and the earlier frame's looks are foretold**: how sharply to trust a match, how likely
each speed is (so that the moves thought likely shrink with the time between the
frames), and which neighbours a patch believes. No label, no term on speed, way, clock
or reversal, no SIGReg. Encoder frozen (S10 of 400 updates). 4,000 scenes, 1,500 updates,
laptop, no claim.

| velocity | of the true one, within a patch / past | way, by pixels moved: 2 to 4, 8 to 12, 16 to 25 | *reversed* / *speed* reach |
|---|---|---|---|
| the model's own | 0.75 / -0.06 | 0.95, 0.45, -0.24 | 0.21 / 0.13 |
| matched, nothing learned yet | 0.89 / 0.89 | 0.98, 0.96, 0.93 | |
| **matched, learned, seed 0** | **0.94 / 0.94** | 1.00, 0.99, 0.97 | **0.54 / 0.54** |
| the same after 500 updates, seeds 0 and 1 | 0.93 / 0.96; 0.90 / 0.63 | 1.00, 0.99, 0.98; 1.00, 0.95, 0.87 | 0.52 / 0.52; 0.51 / 0.51 |
| the same after 1,500, seed 1 | 0.92 / 0.71 | 1.00, 0.96, 0.89 | 0.54 / 0.54 |
| the same without the use of the time between the frames, 1,500, seed 0 | 0.94 / 0.97 | 1.00, 1.00, 0.99 | 0.55 / 0.54 |
| the true one | 1 / 1 | 1 | 0.61 / 0.59 |

- **What did it is the matching on fine pixels.** Weighing moves by the speed they would
  mean made no difference to the step and helped only moves under 2 pixels (0.5 of an
  octave off against 0.95). Learning adds little to the velocity (0.89 to 0.94).

- Distances from 2 pixels on are right to 0.01 to 0.04 of an octave (S10 on the server:
  0.15 to 1.0). Under 2 pixels they are off by 0.5, where S10's own is better.
- A first form that compared the encoder's tokens and learned the matching from nothing did
  not work: after 750 updates it had no way for small moves (0.05). A patch is too coarse.
- **Spoiled on purpose** (second frame, nothing trained again): holds under noise of a
  quarter of the picture's spread, blur, a shadow, contrast at 0.6, a wobble of 1 pixel
  (way 0.97 or more). Breaks under noise as great as the spread, contrast at 0.3 and a
  wobble of 3 pixels. Shown another picture altogether it still names a velocity: **it
  does not say when it does not know**, and has to before it is used on real video.

## 21. What others have done near this, read 2026-12-24

Read through a tool that fetches pages: MC-JEPA in full; of the others the main text and
summaries of the rest. To be read again at the source before any of it is cited.

| Work | What it has | What it has not |
|---|---|---|
| FloWM (arXiv 2601.01075) and the flow-equivariant RNN under it (2507.14793) | a memory that moves with the content, each of a set of velocities in a channel of its own; no labels; without the moving memory its error over 150 frames is 0.033 where with it it is 0.002 | velocities are whole cells a step from a small set, never measured; no seconds, no uneven times; encoder trained with it; made-up worlds (KTH, 32 by 32, in the older one); constant velocity, no occlusion |
| MC-JEPA (2307.12698) | flow and content in one encoder, features warped by the flow and compared, no labels in the losses it lists | neighbouring frames only: no time, no velocity, no later frame foretold, no stream; training blew up without care |
| DINO-world (2507.19468) | a frozen encoder of single frames, the time of every frame in seconds, any later time asked for | no velocity, no matching, nothing moved: attention has to find it; blurs towards 1 s |
| Tracking by contrastive random walks (2409.16288) | matching learned from video without labels, better than earlier ones without | no time, no foretelling; on DAVIS its score falls from 41.8 to 23.5 when matching goes from every pixel to every fourth |
| Frozen image encoders on point tracks (2408.13575) | matching their tokens as they are works, and better the finer the grid: 24.9 on 16 by 16, 48.5 on 64 by 64 | no video encoder tried |
| SD-JEPA (2605.31111) | SIGReg kept off one part of the state | a term that straightens paths, added to SIGReg, made its planning worse |

**What this says for us.**
- That content should be followed and not watched from a place is not our idea alone, and
  has worked where the world is made up. FloWM's own ablation is the same finding as
  section 19 by another road.
- What none of them has together: a velocity in **patches a second**, measured, from
  uneven times; a step over **any** time by it; on a **released encoder** and real
  video. That is the room there is.
- Matching has to be **fine**. A token of 16 pixels is too coarse for slow motion.
- Straightening paths by a term of its own is not taken up.
- DINO-world is the baseline a step on real video has to beat: a frozen encoder, told
  seconds, and no motion made explicit.

## 22. A memory of a thing that is kept up to date (the user's idea, 2026-12-24)

**The idea.** Following a thing through a video needs a memory of it that is always being
updated. A truck that turns is the same truck seen from another side; that it moved
there is what tells the model so.

**A first look, by hand** (pixels; a textured disc over a textured ground with noise, 60
frames, 20 films a case; written and set once by hand, no claim). Found again in each
frame by likeness to the memory; "followed" is within 6 pixels at the last frame.

| memory | goes straight | turns 6 degrees a frame, a full circle |
|---|---|---|
| the first look, never changed; with its velocity | 100% | 5% |
| the latest look only; with its velocity | 100% | 15% |
| one look, a little of the new mixed in; with its velocity | 100% | 40% |
| **every look unlike those known, kept as one more view; with its velocity** | 100% | **60%** |
| the same without its velocity | 100% | 0% |

- A memory that is not updated loses a thing that turns, at once. One that is replaced
  drifts off it. Keeping the views, and foreseeing where it goes, does best, and neither
  without the other.
- Hidden for 8 of the 60 frames, none holds (25% at best). To go on by the velocity alone
  is not enough on a bend.

**What it asks of the state.** Three parts that change at three rates: what it is (hardly
at all), how it looks from here (as it turns), how it moves (at any time); and how sure
each is, so that nothing is written into the memory when it is not seen. The link
between the views needs no label: it is the path itself. That is also the only part of
this that teaches an encoder that two looks are one thing.

**Built the same day, not run:** `evals/input_format_study/follow.py` (`run
pointtrack-follow`), which asks on real video, on the people's tracks and with nothing
trained, whether the look goes with the thing (section 19), whether matching finds where
it went and knows its mistakes (section 20), and which memory stays on a thing that has
moved and looks otherwise (this section). Predictions 107 to 113 and the rule: protocol,
§11, 2026-12-24, last.

## 23. The step on real video: what moving alone is worth, then a step that learns (2026-12-24, night)

**What real video said today** (protocol §11a; DAVIS and RoboTAP, nothing trained, the two
agree). The look of a thing goes with it in the released encoders. Tokens say which way
it went once it has gone half a patch, pixels under that, and going back tells a wrong
match. A memory replaced by the latest look drifts off the thing; several views held to
the first gain 0.05 where it looks otherwise, a hair under the size written before the
run and on both sets, so the memory of section 22 is **a part to be trained** and not
one that frozen tokens give; this step is built without it. The velocity adds nothing to a
memory. Matching by pixels alone, which served in the rendered world (section 20),
fails on real video past half a patch.

**So one thing is left of sections 19 to 22 to build on: the look goes with the thing.**
A step that foretells the next frame by moving what each place holds to where it is
going is the part of the idea that this supports. It is taken in two parts, the cheap
one first.

**First, nothing trained: `pointtrack-ahead`.** For points people tracked: where two
frames say a point is going, is it there a little later, and is its look there? With
the true velocity that says how steady real motion is; with the measured one, whether it
can be found. Predictions 114 to 117 and the rule: protocol §11, 2026-12-24, night. If
moving alone gets little, no step is built on it.

**Then, if it holds: a step that learns, against one that moves nothing.** Not specified
further until the first part is read. What is fixed now:
- **Seen:** the frozen encoder's tokens of two frames, each frame alone. **Asked:** its
  tokens of a later frame. The times are told in seconds. The targets are frozen, so
  there is nothing to collapse.
- **Four ways.** `stays`: the last frame's tokens. `carried`: every place's token moved
  to where its measured velocity puts it, weights that land on one place made to sum to
  one, a place nothing lands on keeping what it had; nothing learned. `told`: a small
  network over the tokens of both frames with the times, nothing moved by hand, which is
  DINO-world's kind. `carried, then put right`: the same network, given the carried
  tokens as well.
- **Trained** on real video with no labels, the list `w14` was trained on. **Scored** on
  the rows of the first part, people's tracks, never seen in training: `gets`, and
  whether the thing is found where it truly is in the frame foretold.
- **What would be claimed:** `carried, then put right` over `told` and over `carried`,
  by sizes written after the first part is read and before anything is trained. If it
  does not beat both, moving content by hand is not a contribution on real video.
- **Not in it:** the memory of section 22, foreseeing inside a memory, and training the
  encoder. `w14` is read beside V-JEPA 2.1: it follows things as well (0.60 against 0.59
  of the moved frames on RoboTAP).

## 24. Is the geometry in the way? (the user's question, 2026-12-25; on paper, nothing run)

The user asked, while the screen of D10 ran: the encoder and the predictor pull against
each other; is the manifold learned from the data good enough for time at all; and is
there a mixture of manifolds, as there is a mixture of experts? What was said, kept here
so that it is not only in a conversation. None of it is a result.

- **Two terms of one loss, not two players.** The prediction term is lowest when a token
  says little; the regulariser forbids saying nothing; the rate term asks for the same
  token from two gaps. There is one set of weights and one sum. What looks like a fight
  is a sum whose terms have different lowest points.
- **What the shape can and cannot hold.** A distance is in the pixels of two frames; a
  speed is that distance over a time the pixels do not hold. So time is not a place on
  the manifold of pictures: it is a rule for how a gap that is told acts on the token.
  Time in seconds cannot be got from pixels alone, by any geometry.
- **Two straight coordinates that do not agree.** Motions add in plain velocity (which is
  what a step that carries content needs). A change of the unit of time is a shift in
  the logarithm of the speed (which is what the rate term and the common test read). One
  linear code cannot be straight for both; S10 (a way and a logarithm) was built on
  this.
- **A token sees a motion two ways.** A move under a patch stays inside the token: the
  token holds where in the patch the content is, and that wraps at a patch. A move over
  a patch takes the content to another token, and the motion is then between tokens. On
  S10 the wall was at one patch (section 17; `limits.py`).
- **Manifolds and experts.** A mixture of manifolds is a statement about the data (it
  lies on several pieces); a mixture of experts is one about the function (several maps,
  each for a part). They meet where each expert is the map of one piece, as the pages of
  an atlas. So the question is whether the data has pieces that one map serves badly.
- **A guess that can be tested.** Three pieces: nothing moves; a move under a patch; a
  move over a patch. Changing the gap moves a point from one piece to another, which no
  change of the gap does to a still point. If that is what limits the model without a
  teacher, what its token does when the pair changes goes by how far the point is shown
  to move, not by the time between the frames.
- **What decides it.** (1) The screen of D10: if clips of several lengths alone bring
  the share down, it was what the run was shown and not the geometry. (2) The common
  test by how far the point moves (`pointtrack-distance`; protocol §11, 2026-12-25,
  predictions 125 to 130), from rows already saved. (3) One readout against a readout
  for each range of speed: not built.

## 25. The regulariser in a small batch: what it leaves, where its lowest point is (2026-12-25; paper and a toy)

D10's batches have 14 to 32 examples, and SIGReg is taken over the examples of a batch
(`terms.token_regulariser`: the mean token of each frame, and tokens at 8 places, each
over the B frames). On the server its logged value went as 0.175 + 5.8 / B (protocol
§11a). Worked out, and checked on Gaussian samples on the laptop (64 dimensions, 256
directions, the code's own function; 200 to 400 draws).

- **What it is.** For a direction and a frequency t the code takes the squared distance
  between the mean of exp(i t x) over the N samples and the Gaussian's. The square of a
  mean of N terms holds N pairs of a sample with itself, each equal to 1 whatever the
  sample is. So its mean over samples is the true distance plus (1 - |phi_x(t)|^2) / N.
- **What it leaves.** On tokens that are Gaussian already: 1.0594 / N a part (the
  integral of (1 - phi^2) phi; on the code's grid the same to four places). Toy: 0.0761
  at 14, 0.0333 at 32, against 0.0757 and 0.0331. Two parts, three views and a weight of
  3.2 give 6.8 / B as logged, where the server's tokens gave 5.8 / B.
- **It has no gradient.** The pairs of a sample with itself are constants. So what is
  left is a number in the log, not a pull.
- **What does pull, and is new here.** Without those pairs the term on the samples
  themselves is (N - 1) / N of what it should be beside the term that pulls toward the
  Gaussian. The lowest point of the regulariser, as a batch of N sees it, is therefore
  not the unit Gaussian but a narrower one. Among Gaussians its variance is
  (2k - 1) / (2 - k) with k = (1 - 1/N)^(2/3):

  | Examples in the batch | 14 | 17 | 22 | 26 | 32 |
  |---|---|---|---|---|---|
  | Variance at the lowest point, worked out | 0.862 | 0.886 | 0.911 | 0.925 | 0.938 |
  | Found on the toy | 0.861 | 0.887 | 0.910 | 0.922 | 0.942 |

  So in D10 a batch of views of 8 frames asks for tokens about 8% narrower than a batch
  of views of two, and every run at a batch of 32 (D1 to D9) for tokens 6% narrower than
  the released model's, which was trained at a batch of hundreds.
- **A form without either.** Put (N |phi_N|^2 - 1) / (N - 1) in the place of |phi_N|^2:
  the pairs of a sample with itself are taken out. Its mean over samples is the true
  distance at any N of 2 or more. Toy: 0.000 on Gaussian samples at every N from 4 to
  256 (within 0.002), lowest at a variance of 0.998 to 1.004 at every N from 14 to 32.
  Its gradient at N = 14 has a cosine of 0.975 with the present one. It can be under 0
  on a sample.
- **How much it matters.** Little: a few per cent of the spread, and no direction of
  motion is favoured by it. It is not why D9 falls short. What it is worth: the
  regulariser then asks the same of a batch of any size, which D10 with its five sizes
  does not have, and its log reads 0 where there is nothing to mend.
- **Not changed.** D10 and run 3 keep the regulariser as it is: 118 to 124 were written
  for it and the released model was trained with it. If used later it is an arm of its
  own, behind a flag that is off unless given.
- **Read by an outside reviewer** (2026-12-25), who worked the lowest point out again from
  the integrals and got the table to every digit. Two things to keep: at N = 14 the
  larger matter is that 14 samples span 13 directions of 256 in a batch, which the form
  without a bias does not mend; and that form can be under 0 on a batch, so it is not to be
  cut off at 0 nor put under a root.

## 26. A reading across tokens for the model with a teacher: what such a token was taught (2026-12-25; read from the code, nothing run)

The user's point (protocol §11, 2026-12-24, night, later): in every reading of Meta's
model and of `w14` the pair measured lies inside one token of two frames; LeVJEPA has a
token a frame and gets its motion by attention. A reading that puts the pair across two
tokens was to be built: each frame shown twice, so that the first token is the earlier
frame and the second the later. Before building it, what `w14` is told and was taught
for such a token was read (`timing.py`, `intervals.py`, the run's settings).

- **What it is told.** Per token: the time inside the token (last frame less first) and
  the time to the token beside it; the rotary position goes by the token's own time. A
  frame shown twice at its true time gives 0 inside the token and the true gap between
  tokens. Nothing has to be made up.
- **It was trained on this input.** A quarter of `w14`'s clips are "static pairs": every
  token one frame fed twice, real time between tokens.
- **And taught to say nothing of motion there.** `w14` is `w11` with one change
  (PROGRESS §5.2): a token whose own interval is 0 is given the teacher's feature of
  that one frame, not of the pair 0.25 s apart. "Interval 0 means describe this
  instant; a real interval means describe the motion in fixed units." It was made so
  because `w11`, which asked such a token for the motion, lost tracking (62.5, 50.0,
  54.4 against 68.9), and `w14` got it back (68.4, 68.3, 68.7).
- **So the result can be said before it is run.** Across two tokens `w14` should hold
  little of the motion: not because it failed to learn a speed but because it was
  taught that a token of one instant describes the instant. The reading would measure
  that teaching; it would not say whether `w14` holds a speed, which the common test
  already does.
- **What it does show, without a run.** The two families differ in kind here. In the
  model with a teacher a token is either an instant or an interval, and the speed lives
  in the interval. In LeVJEPA every token is an instant; D9 and D10 ask the instant for
  the speed. That is what `w11` did, and `w11` paid in tracking; D9 lost 4.2 points of
  tracking and why is not known. This is a lead for that loss, not a finding.
- **Open, for the user.** (a) Build the reading anyway, each frame twice at its true
  time, the later token read, on Meta's model, `w14` and both LeVJEPA, with the
  prediction above written first: it turns the difference in kind into a number. (b)
  Read `w11` the same way beside it: the one model with a teacher that was taught to
  carry motion across tokens, and so the nearest thing to D9 on that side. (c) Leave
  it, and say in the record that the pair inside a token is what a token of two frames
  is.
- **Where the likeness to `w11` ends** (an outside review the user brought, 2026-12-25;
  checked against the code). `w11` asked a token that had seen a still image twice for a
  motion that was not in it. D9's views are of two frames that differ, so its later token
  is asked for a motion it can see. What `w14` has and D9 has not is a still case that is
  held to what the released model gives. (D9 does see frames alone: the later frame of
  every example is fed by itself (`stage_d._parts_on_patches`, `target`), but nothing holds
  its tokens to the released model's.) And training without the rate term lost more: D5,
  46.2. So plain drift from the released model is as likely a cause as motion crowding out
  looks.
- **The cheapest test, nothing trained.** Tracking on the weights D9 kept: the run saved
  every 500 updates and kept every 1,500, so 0, 1,500, 3,000 and on to 9,000. (The review
  asked for 900 and 2,000, which are not there. The released weights begin to move at 900,
  so 0 and 1,500 lie on either side of it, and 1,500 has 600 updates of them.) If tracking
  falls step by step after 1,500 it is drift. If it has all gone by 1,500, a run of 900
  updates, with the released weights never moved, says whether the clock's embedding alone
  does it.
- **Then, only if that says drift**, one arm with a still case: 15 to 25% of examples one
  frame twice, no time between, held to the released model's own tokens. Not designed.

## 27. What the loss can be met by without a speed (an outside review, 2026-12-25; on paper, nothing run)

Read by the reviewer from a description, not from the code of the loss; what follows is
what stands after it was read against the code.

- **By shrinking what moves.** The rate term is a distance, and is less if the directions
  the motion lies in are small after the map. SIGReg asks every direction to have a spread
  of 1, but it is over many directions that still looks fill, and the difference term's
  predictor is a layer that can blow a small motion up again. So the map could make motion
  small, which meets the rate term, and nothing would say so. **What would show it**: the
  spread of the map's output along the direction the speed is read from, against that of
  other directions, by update, on the weights kept. Nothing trained. The reading through
  the map is built (`--levjepa-weights`, protocol §11, the reading at the readout of the
  map); this number is not.
- **By a shift.** While the released weights wait, only the clock's embedding and the head
  are trained, and an amount added to every token of the later frame can cancel the mean
  difference between two gaps without any speed. The log gives the rate term in two parts
  for this (`rate_frame_mean`, `rate_rest`).
- **By the last frame but one.** In D10 the token meets the rate term if it looks at the
  frame before it alone and never at the older ones. What D10 can show is that a token says
  the same whatever came before; not that it puts more than two frames to use. This was
  said before the run (protocol §11, 2026-12-24), and stands.

## 28. Two claims, and which work belongs to which (the user's point, 2026-12-26)

An outside review proposed one mechanism for everything, with the speed had by dividing a
distance by a time outside of the encoder. The user: say which claim is made, since the
two need different things, and a sharp reader rejects a mix of them.

| | Claim A: the token holds the speed | Claim B: a state that is carried and put right |
|---|---|---|
| Said | One reader of the token, told nothing of the time, is right at every frame rate | Moving what a place holds along its velocity foretells the next frames, and a memory that is foretold, compared and put right stays with a thing |
| Where time enters | **Inside the encoder, which is told the seconds between its frames** | In the open: distance over time gives the velocity, and the step is told how far ahead |
| What is new | That the time need be told once, to the encoder, and to no reader after it | The carrying and the memory. **Not the division** |
| Rival | Meta's model with a reader that is told the time: on moving points it is as right as `w14` (within 0.04; protocol §11a, 2026-12-22). One reader told nothing is off by 0.73, 0.64, 0.52 and 0.50 octaves on `w14` and by 0.86, 0.73, 0.62 and 0.64 on Meta's. **So A counts only where the reader is not told.** On what moves at all there is no gain: fitted on moving and still points both are level (0.84 inside one point) | A step that moves nothing and is told the time; the last frame as it is |
| Tested by | The common test; the false clock | `pointtrack-ahead`, which goes on by frames and is told no time (failed with a constant velocity, 2026-12-27; asked again with the whole of the last path, protocol §11, 2026-12-27); `pointtrack-loop`; then the trained step, which is told how far ahead (section 23) |
| Work | `w14`; D1 to D10; run 3 | `pointtrack-follow`, `pointtrack-ahead`, the step, the memory |

- **A is not "without the time".** `w14`, D9 and D10 are all told the seconds between their
  frames. Two frames alone do not say how far apart in time they are, so nothing could be
  right without being told. The false clock shows that `w14` goes by what it is told, and D9
  by half to most of it (0.56 to 0.60 on RoboTAP, 0.72 to 0.85 on DAVIS). The claim is that
  the reader need not be told.
- **A result counts for one of them.** A velocity had by division is no evidence for A, and
  a token that holds a speed is none for B. S12 (the gap taken off by a formula) is of B.
- **They can meet later, and that would be said as such**: a state that holds a velocity, fed
  by an encoder that already gives one. Not now.
- **Which is the end goal.** B is what a model of a stream needs (the user's end goal). A is
  what has been shown with a teacher, and run 3 asks it without one. The paper is set aside
  until one of them works; which it is to be is the user's to say then.

## 29. Where claim B goes on (2026-12-30)

`PREDICTOR_DESIGN.md`: a predictor that is asked in seconds, on features that do not depend on the gap they were seen
with. It takes up section 23 (a step that learns) as its step 1, and section 22 (a memory of a thing) as its step 5. It
starts after the ICWM paper.
