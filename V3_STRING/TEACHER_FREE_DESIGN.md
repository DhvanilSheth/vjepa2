# G2: a fixed interval without a teacher

Status: proposed 2026-12-17; **stage A agreed and built the same day**
(`app/rate_views/`, tests in `tests/rate_views/`), with the order "LeVJEPA
first, then the rest", **and scored 2026-12-18** (section 8: A1 gives a
speed code on a token per frame, its clock share misses; every term is
kept). **Stage B built for LeVJEPA** (the three gates below; not yet
run). Stages C to E not built. What was run,
and when, is in `EVAL_PROTOCOL.md`.
Background: `CANONICAL_TARGETS_DESIGN.md` (the method with a frozen
teacher), `PROGRESS.md` §8.4 (LeVJEPA), `EVAL_PROTOCOL.md` §11a (the
released LeVJEPA ViT-L is a displacement code, scored 2026-12-17).

What this document can and cannot promise. It cannot promise that the
training works: no one has trained this. It does promise that every way
I can find for it to fail is named, has a term that opposes it, a
reading that detects it and a control arm that tells it from the others,
and that the cheap tests come before the dear ones.

## 1. What has to be true at the end

An encoder trained with **no second network of any kind** (no moving
average, no frozen copy, no released model as target) whose token states
motion per second whatever the gap between the frames it is shown.

Measured as now, with nothing new invented for the occasion:

| Reading | Released models today | Asked of the new model |
|---|---|---|
| Point tracks (R3), interval share, token alone and last in a clip | 0.81 to 1.17 | 0.3 or less |
| R3 sensitivity | 0.49 to 0.82 | within 0.1 of the model it started from |
| R3 with a false clock, clock share | – | 0.7 or more |
| Moving against still, change of the separation from 6 frames apart to 1 | −1.2 to −1.6 | within ±0.5 |
| Rendered motion, slope | 0.71 to 0.80 | 0.2 or less |
| Tracking (DAVIS J&F) | 68.9 (ViT-B) | within 3 points of the start |

The reading against the teacher (R1, R2) does not apply: there is no
teacher to read against.

## 2. What the teacher was doing

In the method as built, the frozen copy does three jobs at once. Without
it each needs its own replacement, and most of the risk is in the second
and third.

| Job | With the frozen teacher | Without it |
|---|---|---|
| 1. Gives a target at a fixed interval, so the loss depends on seconds | the teacher's feature of the pair 0.25 s apart | the encoder's own feature of that pair (section 3, term 1) |
| 2. Keeps motion in the target | the teacher's weights cannot change, so its feature of a moving pair keeps the motion | **nothing.** Two features can be made equal by taking the motion out of both. Needs term 2 |
| 3. Stops collapse | the target cannot move | **nothing.** Needs a regulariser, term 3 |

Job 2 is the one the paper names as its first limit ("a re-expression of
motion information the teacher already holds"), and it is why "make the
views at different frame rates agree" is not a design by itself.

## 3. The design: frame rate is a view, the clock is given

Training without a teacher (LeJEPA, LeVJEPA, CleanJepa with a
regulariser) makes the features of two views of one thing agree, or
predicts one from the other, with gradients through both sides and a
regulariser against collapse. Their views differ by crop and colour.
**Ours differ by the gap between frames, and the encoder is told the
time of each frame.**

A *moment* is one frame (the anchor) and the motion around it. It can be
shown at many gaps: the anchor and a second frame Δ away. The token read
is the token of that moment (section 5 says which, per kind of encoder).
`z(Δ)` is that token when the gap is Δ and the encoder is told Δ. `q` is
a linear map of `z` that sees one token and no times (as the
`canonical_head` now).

Three terms.

1. **Same moment, any gap, same token** (job 1).
   `L_rate = ‖ q(z(Δ_in)) − q(z(Δ_ref)) ‖²`, Δ_ref fixed in seconds,
   Δ_in drawn. Gradients through both sides. This is the present
   encoder term with the teacher's feature replaced by the encoder's
   own. It is on the token the tests read, through a linear map that
   knows no time, so the conversion has to be inside the encoder and
   the interval cannot be left in the token.
2. **The token must be worth something over a time given in seconds**
   (job 2). From the tokens of ONE moment and a horizon h, a small
   predictor gives the feature of the single frame at time h later:
   `L_pred = ‖ P(q(z(Δ_in)), h) − q(frame at τ + h) ‖²`.
   - The predictor is told h in seconds. It is **not** told Δ_in.
   - The encoder is told Δ_in. It is **not** told h.
   - h is drawn independently of Δ_in.
   - The context is one moment only. With several moments in view a
     predictor can get the motion by comparing them and the token
     itself needs none (measured for the released model: G0).
   To say where things will be after h seconds, the predictor needs
   speed times h. It cannot divide by an interval it is not given, so
   the token must hold the speed.
3. **A regulariser against collapse** (job 3): SIGReg on `q`, in two
   parts. *Across frames:* on each frame's mean token, over the frames
   of the batch. *Inside a frame:* on each token with its frame's mean
   taken off, at a few patch positions, each over the frames of the
   batch (section 6, failure F3, says why the second is there). Neither
   part pools the tokens of all frames and positions into one sample:
   pooled, the patches of one picture can fill the Gaussian while every
   picture is alike. CleanJepa's SIGReg makes the same choice (its
   `framemean` mode), and says why in its source.

`L = L_rate + β · L_pred + γ · R`. No moving average, no stop-gradient,
no frozen network. A stop-gradient on the target side is one control arm
(section 8), not the design.

**How time enters.** As now: the position along time in seconds, and an
added embedding of the interval that starts at zero. For an encoder that
counts frames by index the time coordinate is `t / Δ_ref`, so at its own
frame rate the model computes exactly what the released model computes.
That equality is a test, as for G1.

**Δ_ref is the encoder's own interval:** 0.25 s for V-JEPA 2.1 (as
now), 1 / 7.5 s for LeVJEPA (its training frame step), the configured
frame skip for CleanJepa. At that interval a released model is inside
what it was trained on.

**A frame shown twice** (interval 0) is told 0 and its target is the
feature of that one frame, as in the revision that made `w14`. It is
what the tracking evaluation and the "first frame twice" control feed.

## 4. The argument, and what it does not cover

Write a moment as (look a, velocity v), with v steady over the times
used. A view at gap Δ shows a displacement d = v·Δ.

1. **Without the clock, term 1 removes the amount of motion.** An
   encoder not told Δ computes F(a, d). Term 1 asks F(a, v·Δ₁) =
   F(a, v·Δ₂) for all the gaps drawn, so F cannot depend on the length
   of d. Direction survives, the amount does not. This is the fate of
   every "agree across frame rates" objective with no time input, and
   it is the untimed control arm.
2. **With the clock, term 1 leaves a function of speed or nothing.**
   F(a, v·Δ, Δ) equal for all Δ means F = G(a, v). G may ignore v.
   Term 1 alone does not choose.
3. **Term 2 chooses.** The frame at τ + h shows the look moved by v·h.
   h is independent of Δ_in and the predictor does not have Δ_in, so
   where the look is textured the token has to fix v for the loss to
   be low. Together: the token is G(a, v) with v recoverable. A code of
   speed, in the units of the clock supplied.
4. **Why term 1 is still needed with term 2.** Without it the encoder
   may pass d and Δ_in side by side and let the predictor divide. The
   linear readout of the tests would then still find displacement.
5. **Why the horizon must be in seconds and independent.** A horizon
   counted in steps of the input's own gap needs only d per step:
   ratios of times, as the paper says of prediction inside a clip.
   That is the baseline arm.

Not covered by the argument:
- Motion that is not steady over the times used, and what comes into
  view. The second frame at another gap does not look the same, so
  term 1 has a floor above zero, as the reading against the teacher has
  now. With a causal encoder the two views share their *last* frame and
  the floor should be lower (section 5); not measured.
- Slow motion over a short horizon moves the look by less than the
  features resolve, so term 2 says little about low speeds. Horizons up
  to 0.5 s are drawn for this reason.
- The argument is about the minimum of the loss. Whether training finds
  it from released weights is what the runs are for.
- Scaling every time by one constant (gaps and horizon together) leaves
  the loss unchanged. That is right: it is the paper's Proposition 1,
  the same frames with a slower clock are a slower scene. The false
  clock test changes the encoder's clock only.

## 5. Which token, per kind of encoder

| | Tokens of two frames (V-JEPA 2.1, our runs, CleanJepa) | A token per frame, causal (LeVJEPA) |
|---|---|---|
| Token of a moment | the pair's token | the later frame's token |
| Anchor frame (shared by the two views of term 1) | the first frame of the pair | the **last** frame: views (τ − Δ_in, τ) and (τ − Δ_ref, τ) |
| Why | as built | a causal token describes its own frame; two views that end on the same frame differ only in the evidence of motion |
| Feature of a single frame (target of term 2) | the frame fed twice, told interval 0 | the token of a first frame, which sees only itself |
| Time input | rotary seconds and interval embedding, as built | rotary time coordinate `t / Δ_ref`; interval embedding to be added, zero at start |
| Existing objective of the framework | masked prediction inside a clip | agreement of crops on a summary token |

For the causal kind the point-track test needs one addition: pairs that
END on a shared frame, (s − k, s), with the label the move over the 6
frames ending at s. The released LeVJEPA must be scored on it first
(gate B1). **Built 2026-12-17:** `--anchor last` of `run pointtrack` and
`run pointtrack-still`; the token is that of frame s at the patch that
holds the point at s. Without the option the test shares the first
frame, as before.

## 6. Ways to fail

| | Failure | What opposes it | How it shows | Arm that isolates it |
|---|---|---|---|---|
| F1 | Motion is dropped: both sides of term 1 lose it | term 2 | R3 sensitivity falls; moving and still not told apart at any gap | term 1 without term 2 |
| F2 | Full collapse | SIGReg | regulariser value, rank of the features | – |
| F3 | Collapse over space: every token of a clip becomes one code for the clip. Terms 1 and 2 are then zero and a regulariser on pooled tokens does not see it | SIGReg on tokens with the frame's mean taken off | position of a patch no longer readable from its token; tracking falls | pooled regulariser only (the CleanJepa form) |
| F4 | The interval stays in the token and the predictor divides | term 1, through a linear map with no times | R3 share stays near 1 with the clock share high | term 2 without term 1 |
| F5 | The clock is ignored and the amount of motion averaged | the two terms together | share near 1 or sensitivity low; clock share near 0 | untimed arm |
| F6 | Speed is kept only where the features resolve the move | longer horizons | sensitivity falls at low speeds only | reading by speed |
| F7 | Features drift from the released model (semantics, tracking) | small learning rate, 9,000 updates; the framework's own loss can be kept running | tracking falls more than 3 points: the run stops (standing rule) | – |
| F8 | The summary token does the conversion and the patch tokens stay as they were | terms 1 and 2 are on patch tokens | – | LeVJEPA's own loss with rate views only |
| F9 | Easy at the start: from released weights the time path begins at zero, so the first gradient of term 1 can only shrink motion | term 2 from the first step; a warm-up in which term 1 is ramped from 0 | sensitivity dips early | logged every 500 updates |
| F10 | Motion never enters: from random weights term 2 falls without it (the frame's look is predicted, the rest is not) and nothing rewards the first trace of motion; found in the stage A pilots, 2026-12-17 | none in the three terms. Every later stage begins from weights that hold motion, and stage A now does. A fourth term opposes it in the rendered world (scored 2026-12-19: from random weights a speed code on both seeds): the embedding of the difference of two frames, predicted from the moment's tokens (MotionJEPA's, in a timed form; arms A8 and A9, section 8) | sensitivity at 0 while the losses fall and the tokens stay about their patch | an arm from random weights |

F9 is the one that did not exist with the teacher, whose target held
the motion fixed. It is why term 1 is ramped and why sensitivity is read
during the run, not after.

## 7. Considered and not chosen

| Option | Why not |
|---|---|
| A frozen copy of the released model as target | it is the method we have. It is a second network. Kept as the reference each stage is compared with |
| A moving average of the student as target | a teacher |
| LeVJEPA's own loss with frame rate as one more local view, nothing else | acts on the summary token only; the tests read patch tokens (F8); a summary that ignores position does not need motion to predict its own future, so nothing keeps the speed. Cheap, kept as a control arm of stage D |
| Classifying the playback speed (SpeedNet and after) | a label, not a JEPA objective; teaches the ratio of two speeds, not a unit |
| Regulariser alone to keep motion | it shapes the distribution; a Gaussian can be filled with the look of the scene alone. `README.md` §9.7 records the same of an earlier attempt |

## 8. Stages, cheapest first

Each stage has its predictions written into the protocol and pushed
before it runs, and a rule for what is claimed.

| Stage | What | Trains | Where | Cost |
|---|---|---|---|---|
| A | **The argument on rendered motion, from a small displacement code.** A small encoder on textures moving at known speeds, made a displacement code first (as the released encoders are), then 7 arms. Changed 2026-12-17 after two pilots from random weights learned no motion (below) | yes, small | this Mac, by me | about 20 minutes an arm, no server time |
| B | **Gates on released models.** B1: R3 with pairs that end on a shared frame, on the released LeVJEPA. B2: how far apart the token at Δ_in and at Δ_ref are at the start, per model (the floor of term 1). B3: seconds per update of stages C and D, one preflight step | no | server | about 2 h |
| C | **`w17`: our loop, V-JEPA ViT-B, no teacher.** As `w14` with the frozen copy replaced by the live encoder, the anchor off, the regulariser on, masks that show one moment. Against `w14` (teacher) and the released model | yes, 9,000 updates | server | about one run of `w14` each; 1 or 2 arms, chosen by stage A |
| D | **LeVJEPA ViT-L, no teacher from start to end.** The same three terms on a token per frame | yes | server | not known before B3 |
| E | **CleanJepa.** A loader for its encoder (tests), then its regulariser recipe with the same three terms | later | – | – |

**Stage B as built, for LeVJEPA** (predictions and what each gate
decides: `EVAL_PROTOCOL.md` §11, 2026-12-17, later).
- B1: the point-track test with pairs that end at the label
  (`evals/input_format_study/pointtrack.py`, `--anchor last`): lone
  token, the clip that ends at the token, moving against still.
- B2: `pointtrack.between_pairs`, written by `run pointtrack-still`: the
  distance between the tokens of one label at two pairs, as a share of
  the distance between tokens of different videos, on moving and on
  still rows. On still rows it is the floor of term 1.
- B3: `app/rate_views/preflight.py`: one update of the three terms on
  the encoder itself at learning rate 0 (two views that end on one
  frame, the single later frame, the linear map, the predictor), timed
  per batch size, with peak memory, each term's gradient on the encoder
  and the weights no term reaches.
- Not built: the gates for stage C (our loop). The same B2 measure is
  run on Meta's ViT-B with pairs that start at the label.

Stage C says whether the objective needs a teacher. Its starting weights
were still trained with one. Stage D starts from weights trained without
one, which is the full claim. A fails → nothing dear is spent.

**Stage A in full, as built** (`app/rate_views/`).
- World (`world.py`): 64 px frames. A ground texture moving at a steady
  velocity and, in half of the scenes, a round object with its own
  texture and velocity; in half of those the ground is still. Speed
  log-uniform over 8 to 96 px/s (2 to 24 px in 0.25 s), any direction.
  Textures are periodic, hold nothing finer than 4 px a cycle and
  nothing coarser than 32, and are moved in the Fourier domain, so a
  move by part of a pixel is exact and leaves no blur that tells its
  length. A frame can be drawn at any time: gaps log-uniform over 1/48
  to 1/4 s, Δ_ref = 1/8 s, horizons log-uniform over 1/16 to 1 s, drawn
  independently of the gap.
- Models (`toy.py`): two small ViTs, patches of 8 px, width 128, 4
  blocks. **A token per frame, causal over frames (LeVJEPA's kind): the
  one all seven arms are run on, as agreed.** Its attention starts with
  a trained preference for patches near its own (without it this small
  encoder does not learn motion even from labels: pilots, below).
  Tokens of two frames (the kind of V-JEPA and CleanJepa): A1 and A5
  after that. The gap is an added embedding that starts at zero. The
  predictor (2 blocks) takes tokens and a horizon and has no argument
  for the gap. The terms act on a linear map of the token to 32 numbers.
- **Where an arm begins (`start.py`): a small displacement code, not
  random weights.** The encoder, given no times, is first fitted with
  labels so that a linear map of the token at a patch gives how far the
  patch moved between the two frames shown (800 updates). That is what
  the released encoders are by the point-track test, and what stages C
  and D begin from. The labels are used there and nowhere else: an arm
  sees no label and no teacher, and a timed arm begins as the same
  function (its time path starts at zero). So stage A asks what the
  three terms do to a displacement code. **It does not ask whether they
  make motion appear from nothing, and the pilots say that in this
  small world they do not** (F10).
- Terms (`terms.py`): functions of token tensors only, so the same file
  serves any encoder that hands over the tokens of a moment.
  Regulariser weight 0.1 per frame of the batch (LeWorldModel's 0.1 in
  LeJEPA's units).
- Reading (`readings.py`): **the point-track test's own code.** Rows
  from rendered scenes (pairs 1, 2, 4, 6 frames apart at 24 a second,
  label the move in 0.25 s, the same frames told another clock) go to
  `pointtrack.analyse` unchanged: sensitivity, share, clock share,
  direction. The encoder's tokens are read, not `q`. Two more: whether
  a token says if its patch is object or ground, and the spread of
  tokens inside a frame (F3); the number of directions used (F2). The
  scenes read are drawn from a seed no model trains on.
- **Settings are fixed on pilots, not on the arms.** Pilots use seed
  100 and are not reported as arms; what they showed and what was
  changed after each is in `EVAL_PROTOCOL.md` §11 (2026-12-17). Every
  arm reported uses seed 0 (and 1 for A1 and A3) with the settings
  fixed there: 2,500 updates of 128 scenes, learning rate 5e-4.
- Arms and what each is for:

| Arm | Terms | Clock | Predicted | If not |
|---|---|---|---|---|
| A1 | all three | yes | share −0.2 to 0.3, sensitivity 0.5 or more, clock share 0.7 to 1.3 | the design is wrong or does not train; nothing after A is run until it is understood |
| A2 | all three | no | not a speed code: share 0.5 or more, or sensitivity under 0.25 | speed is inferred from the look of the texture; the world is too easy and is changed |
| A3 | terms 1 and 3 | yes | motion dropped: sensitivity under half of A1's (the least sure line) | motion survives without term 2; term 2 becomes optional and stage D may use LeVJEPA's own loss |
| A4 | terms 2 and 3 | yes | share at least 0.3 above A1's | the predictor does not divide; term 1 is not needed for the readout |
| A5 | term 2 with the horizon in steps of the input gap, term 3 | no | displacement code: share 0.7 or more | the baseline is not what the paper says of prediction inside a clip; stop and read |
| A6 | A1 with a stop-gradient on the targets | yes | as A1 | says whether gradients through the target matter |
| A7 | A1 with the regulariser on pooled tokens only | yes | position read worse than in A1 | F3 does not happen at this size; the second regulariser is dropped |

  A1 and A3 on two seeds. The ranges are first guesses with no earlier
  number behind them, written for arms from random weights and kept
  word for word for arms from the displacement code. How each line is
  scored, and two arms from random weights added as a record of F10,
  are in the protocol entry.

**Stage A as scored, 2026-12-18** (numbers and each prediction:
`EVAL_PROTOCOL.md` §11a).
- A1 on a token per frame, two seeds: share 0.03 to 0.13 from 0.94 to
  1.29, sensitivity 0.58 to 0.86. Its clock share, 0.58 to 0.80, misses
  the range written. By the rule the design goes on to stage B, and the
  claim is made without "it is the clock that does it".
- What is kept, by arm. Term 2 (A3: without it motion is gone on both
  seeds, F1). Term 1 (A4: share 0.29 to 0.74 without it, still falling
  at the end). No stop-gradient (A6: with one, less motion is read and
  its direction is mostly lost). The regulariser inside a frame (A7:
  without it the tokens of a frame draw together and motion goes with
  position, F3). The clock (A2: without it the share stays at 0.90 to
  1.02).
- F10 on reported runs: from random weights A1 holds no motion after
  2,500 updates; the baseline holds a little (sensitivity 0.19 at
  most).
- **Open for stages C and E:** with tokens of two frames A1 stopped at
  share 0.27 to 0.39 (one seed). Stage D is the kind that met its line.
- Not explained: the clock share under 1 with the share near 0; the
  baseline's share falling slowly with no clock (0.70 to 0.87 at the
  end, its line missed by 0.005 at one pair).

**The term against F10, scored 2026-12-19** (`EVAL_PROTOCOL.md` §11a).
From random weights, both seeds, 2,500 updates: A8 holds motion as a
speed code (share −0.14 to 0.06, sensitivity 0.39 to 0.68), A1 holds
none, A5 a little (0.18 at most), A9 none (0.11 at most; predicted to
hold it as a displacement code: failed). From the displacement code A8
does as A1 or a little better (share −0.03 to 0.17, sensitivity 0.68
to 0.91). So F10 has a term that opposes it in this world, and by the
rule written a difference arm is added to stage D. Open: the clock
share of A8 from random weights is 0.55 to 1.88; whether the timing of
the term matters is not shown (A1 with the published form was not
run). **Scored 2026-12-19:** from random weights neither of the two
other combinations holds motion (A10, the design with the published
form: 0.02 at most, as predicted; A11, the baseline with the term over
its own horizon: 0.03 at most, predicted to hold it: failed). Motion
enters in one cell of six, A8. The term needs the design around it and
the design needs the term in this form; which part of the design is
not separated. **As built 2026-12-19:** the two other combinations, A10
(A1 with the published form) and A11 (the baseline with the term over
its own horizon, told the count of gaps); predictions in the protocol,
§11, 2026-12-19.

**A term against F10, as built 2026-12-18** (predictions and
the rule for what is said: `EVAL_PROTOCOL.md` §11, 2026-12-18, later).
MotionJEPA (arXiv 2609.23881) names F10 for losses of this family and
adds a term: a second encoder embeds the difference of two frames, a
predictor given both frames' embeddings predicts it, SIGReg on both. It
is given no time. Two arms of stage A:
- **A8 = A1 plus the term in a timed form.** The difference is of the
  frame a horizon after the moment and the frame of the moment; its
  predictor has the moment's tokens and the horizon in seconds, never
  the gap. The move the difference shows is speed times horizon, so the
  token has to hold the speed.
- **A9 = A5 plus the term as published.** The difference is of the two
  frames shown; the predictor has both frames' tokens and no time.
Run on the server with `python -m app.rate_views.several --set
difference`: A1 and A8 from the displacement code, and A1, A5, A8, A9
from random weights, two seeds. If A8 from random weights holds motion
as a speed code, a difference arm is added to stage D. The difference
encoder is trained with everything else and gives no target from a
frozen or averaged copy; it is a second set of weights all the same,
and the claim then reads "one encoder and a small encoder of
differences".

**Stage B scored, 2026-12-18** (`EVAL_PROTOCOL.md` §11a). B1 passes:
with pairs that end at the label, the token of the frame at the point's
own patch is readable and a displacement code (RoboTAP alone, 2, 4, 6
frames: sensitivity 0.59, 0.75, 0.83, share 0.89 to 0.98). **B2 does
not pass:** when only the earlier frame changes, the token of a point
at rest moves as far as that of a moving point (0.164 against 0.136 of
the distance between videos, 2 against 4 frames). The motion the test
reads is a small part of what term 1 would start from on this model;
what the larger part is (shared by every token of a frame, or of each
patch) is not known. Stage A did not contain this case. **Term 1 is
looked at again before anything of stage D is trained.** B3, second
run with the GPU empty: a batch of 32 fits (1.80 s an update, 9,000
updates in 4.5 hours); every term's gradient reaches the encoder.

**The look at term 1 that gate B2 asks for, 2026-12-19**
(`EVAL_PROTOCOL.md` §11, 2026-12-19, later). One more run without
training splits the distance between pairs into the part all the
tokens of a frame share and the rest (`pointtrack.frame_mean_parts`).
Decided before it: term 1 stays on every patch token, unsplit (a code
at a fixed interval may not depend on the gap in anything it holds,
and the regulariser holds both parts at one scale); stage D reports
the rate term in the same two parts, which add up to it. **Scored
2026-12-19:** the shared part is 0.18 of the still rows' distance at 2
against 4 frames (predicted half or more: failed). The floor of gate
B2 is of each patch and is not explained.

**Stage D with clips of several lengths (D10), built 2026-12-24, not run**
(`EVAL_PROTOCOL.md` §11, 2026-12-24, night, later). D9 was shown two
frames and never more, and at the end of a clip of four its token says
how far again and not how fast. D10 is D9 with the drawn view made L
frames, k apart, that end at frame s (L of 2, 3, 4, 6 or 8, one length
a batch); the reference view and the later frame are as they were, and
every term is on the tokens of frame s. The rate term then asks for the
same token of frame s whatever was seen before it. `--lengths` gives any
arm on patch tokens such views; `--start-from` begins a run from weights
an earlier one saved (its folder ends in `-warm`); a run shown clips is
also read on the way at the end of a clip of four frames. Order: what a
view of 8 and of 16 frames costs; a screen of 3,000 updates from D9's
weights; then two seeds from the released model. Predictions 118 to 124.
What it costs, measured 2026-12-25 (protocol §11a): what an update holds
on the GPU goes by the frames of its batch, and 32 views of 8 frames do
not fit 48 GB. So a batch of longer views has fewer examples, as many as
make no more frames than `--batch` views of two (32, 26, 22, 17, 14 for
2, 3, 4, 6, 8 frames at 32), and the regulariser, whose weight was by the
example of the batch, is weighed as in a batch of `--batch` whatever the
batch has. A batch of two-frame views is as it was. The regulariser of a
batch of fewer examples cannot come as low (what is left of it on
Gaussian tokens goes as 1 over the examples), so it is logged by length.

**Stage D trained, 2026-12-20 and 21, and scored, 2026-12-21 and 22**
(`EVAL_PROTOCOL.md` §11a, the two entries on stage D): the claim is for
the four terms of D9 and not for the three of D1. Readings on the way, 40 videos:
D1 was stopped by the rule at update 2,000 (failure F1: sensitivity
0.73 to 0.55); D5 did not change; D9 ran its 9,000 updates, kept the
motion (0.70) and ended at a share of 0.40, 0.36, 0.33; D8 was stopped
at 3,000. Nearly all of D9's change came before the released weights
were trained. Built for the question that leaves: the terms act on a
linear map of the tokens (1,024 to 256) and the tests read the tokens,
so `run pointtrack --through-map` reads the tokens after that map,
with a random map as the control and four predictions on record.

**Stage D revised, 2026-12-19, run since** (`EVAL_PROTOCOL.md` §11,
2026-12-19, last). Batch 32 by gate B3's rule. A fourth arm, D9: D1
and the timed difference term of arm A8 (a second small encoder on
the pixels of frame s + h less frame s; a second predictor from the
moment's tokens, told the horizon in seconds). On a released encoder
it is the guard against F1, not the way motion gets in. Order: 20
updates of D9 to time it, then D1, D5, D9, D8.

**Stage D as built, 2026-12-18, then on hold after gate B2 (revised and
run since, above)**
(`app/rate_views/stage_d.py`,
`timed.py`, `video.py`; predictions, the rule and the checks:
`EVAL_PROTOCOL.md` §11, 2026-12-18, later). Built for the case that
gates B1 and B2 pass; revised before any run if either does not.
- An example is four frames of one video at its own frame rate: the
  anchor s, the frame a drawn gap before it (1/24 to 1/4 s), the frame
  1/7.5 s before it, the frame a drawn horizon after it (1/12 to
  1/2 s). The encoder is fed (s − k, s) and (s − r, s), told the true
  seconds, and s + h alone; the terms act on a linear map of the
  tokens of frame s.
- The time enters as a vector added to the patch embedding of every
  frame after the first, zero at the start, so the encoder begins as
  the released one exactly (checked before the first update of every
  run). **The rotary position along time is left as the index of the
  frame**: section 5 named both ways in, and only this one is built
  (LeVJEPA computes that position inside every attention layer).
- Recipe of `w14`: batch 16, 9,000 updates, 2e-4 for the new parts and
  a tenth for the released weights after 900 updates without them,
  term 1 ramped over 1,000 updates. The videos `w14` was trained on.
- Arms: D1 the design; D5 the baseline (no clock, no rate term,
  horizon in steps of the input gap); D8 the rate term and SIGReg on
  the summary token only (F8).
- On the way: every 500 updates the point-track test's own command on
  the saved weights (pairs ending at the label, lone token, 40 RoboTAP
  videos); a fall of sensitivity of 0.15 stops the run. Tracking is
  read after the run on the weights kept, not during it (a change from
  what this section said for stage C).
- Weights saved by a run load back into every evaluation through
  `--levjepa-weights` (`evals/video_tracking_frozen/external.py`).

**Stage C, as far as it can be fixed now.** Settings of `w14` except:
targets from the live encoder with gradients; anchor weight 0; SIGReg
as in section 3; a share of clips masked so that one moment is visible
and the others are asked; the predictor not given the intervals of
visible tokens; term 1 ramped over the first 1,000 updates. R3
sensitivity and tracking read every 500 updates on the saved weights; a
fall of sensitivity by 0.15 or of tracking by 3 points stops the run.
The weights β and γ come from stage A's ratios of gradient size, checked
by the preflight step, not tuned on the result.

## 9. What each evaluation feeds, and its target in training

The rule of `PROGRESS.md` §4.4, which `w11` failed.

| Evaluation feeds | Training view that matches | Its target |
|---|---|---|
| a pair 1, 2, 4 or 6 frames apart (R3 alone, moving against still) | a moment at a drawn gap | the encoder's own token at Δ_ref (term 1) |
| 8 frames each k apart, read at the end (R3 in a clip) | a clip at a drawn even gap | the same, per moment |
| the first frame twice (control of the still check; tracking) | interval 0 | the feature of that frame |
| a pair with a false clock | none: training never contradicts the frames | – (as now) |
| rendered pairs at 4 gaps | a moment at a drawn gap | as the first row |

## 10. Limits known now

- One GPU. Stage D on a ViT-L may not fit 9,000 updates in a day; B3
  says.
- A model that starts from the released LeVJEPA weights carries their
  licence (CC BY-NC 4.0: no commercial use).
- The first stages start from released weights. Training from random
  weights on video without a teacher is not in this plan.
- Whether LeVJEPA's own training code for the released (first) version
  and its projector weights are to be had is not checked; stage D as
  written does not need them.
- MotionJEPA (arXiv 2609.23881), read 2026-12-18 from the text of its
  arXiv page: a second encoder embeds the difference of two frames, a
  predictor given the two frames' embeddings predicts it, and the loss
  is that error (0.5) with SIGReg on the embeddings (0.25) and on the
  differences (2), beside the prediction of the next embedding. No time
  or frame rate is given to any part. One vector per frame, small
  environments. Arms A8 and A9 use its form on a token per patch with
  our weights; they are not its method.
- LeWorldModel (arXiv 2603.19312), read 2026-12-17 before stage A was
  built (first 40k characters of the paper's text verbatim, the rest
  through a summary): its loss is the squared error of the predicted
  next embedding plus 0.1 times SIGReg, with no stop-gradient and no
  moving average, gradients through every part. One vector per frame;
  the predictor is given actions, no time. Term 2 here differs in
  predicting patch tokens, from one moment, over a horizon in seconds.

## 11. CleanJepa: what was checked (2026-12-17)

Read from a copy of github.com/HappyFox001/CleanJepa at commit
`19b705d` (MIT), its code not run.

| | CleanJepa | Fits |
|---|---|---|
| Video encoder | `VideoViTEncoder.forward(video [B, C, T, H, W], mask_indices) -> [B, M, D]`, tokens of 2 frames by default, (time, row, column) order, rotary position as in V-JEPA 2 | the call and the order every test here already uses; a loader is all the tests need |
| Time | none: rotary position by index, `frameskip` in the data only | as V-JEPA 2.1 before G1: the time path has to be added (seconds in the rotary coordinate, the added gap) |
| Training without a teacher | `recipes/pretrain_video.py` with a regulariser: masked prediction in which the target is the same encoder on the whole clip, with gradients, plus the regulariser on a projection of the mean token | the family of stage C; term 1 and term 2 are added losses on its tokens |
| Regulariser | SIGReg, VICReg, VISReg and others from one registry; for patch tokens SIGReg over frames, never pooled over positions | term 3 follows the same rule; its SIGReg can be passed in place of ours |
| Predictor of a later embedding | present in its world-model recipes (LeWM among them) | term 2's form |
| Rendered data | a coloured patch moving in one of a few directions; speed is not varied and not returned | not enough for stage A: `world.py` is ours |

So nothing in stage A depends on our fork: `terms.py` takes tensors,
and `toy.PairEncoder` has CleanJepa's call. Building in a fork of
CleanJepa is possible for stage E; stages A to D stay here, where the
LeVJEPA loader and the tests are.
