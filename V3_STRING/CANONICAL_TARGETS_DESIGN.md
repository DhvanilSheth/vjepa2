# G1b: canonical-interval targets from a frozen teacher

Status: built 2026-12-08 (`README.md` §9.14 says where each piece is); run 2026-12-09
(`PROGRESS.md` §5.1); revised 2026-12-10 (section 14);
the revised arm `w14` keeps the velocity code and tracking (2026-12-11, `PROGRESS.md` §5.2).
Gate 0 passed (section 7).
Prerequisites in the repository: G1 (`README.md` §9.13), the anchor loss, the
velocity probe. Background: `PROGRESS.md` §3.2 (G0) and §4 (reasoning and reviews).

## 1. The problem this solves

G1 supplies every token's time and intervals. That gives the model access to
time, and it is not enough. Predicting hidden tokens of a clip from visible
tokens of the same clip is unchanged if every timestamp is multiplied by a
constant c: with evenly spaced tokens, interpolation and linear extrapolation
use index ratios only. The loss therefore depends on ratios of intervals
(interval inside a token against spacing between tokens) and never on seconds.
A model can use the supplied time and keep a displacement code.

To make the loss depend on absolute time, the target has to contain a
quantity with a fixed duration in it.

## 2. The idea

For a hidden token k at time τ_k, the target is no longer the teacher's
feature of the student's own frames. It is the feature of a **canonical pair**

    ( x(τ_k),  x(τ_k + Δ_ref) ),        Δ_ref fixed in seconds,

whatever intervals the student's clip was drawn with. The tubelet embedding
turns that pair into Ws(xa + xb) + Wd(xa − xb), and the difference term is,
for small motion, v · Δ_ref · ∇x.

Why this breaks the invariance. Take a student clip whose frame pair shows a
displacement d_in at interval Δ_in. The target's displacement is

    d_ref = d_in · Δ_ref / Δ_in .

Relabel the same frames with timestamps scaled by c: Δ_in becomes c·Δ_in and
the correct target becomes d_in · Δ_ref / (c·Δ_in). The loss changes, so the
model has to use Δ_in in units of Δ_ref, that is, in seconds. For a static
pair (Δ_in = 0) the same holds with the spacing between tokens:
d_ref = d_out · Δ_ref / Δ_out.

This is MV-JEPA's held-out view applied to time: the held-out view of a
moment is that moment sampled at the canonical rate.

## 3. The teacher

**Frozen, released encoder.** Not an EMA of the student.

- The released model is in its own training distribution on pairs about
  0.25 s apart (2.1 samples frames 6 or 7 apart at 24 fps), so its features
  there are the best targets available.
- Targets cannot drift or collapse.
- It is the plain model: no timed second network has to be kept in step.

It is the same frozen copy the anchor loss already keeps, so no extra memory.
The student's EMA is still maintained, because the probes evaluate it; it no
longer supplies targets.

**What the teacher is fed.** Three options were considered.

| | Teacher input per target token | Cost against today | Problem |
|---|---|---|---|
| T1 | the canonical pair alone, as a 2-frame clip (one time-step) | about 1/8 (8 clips of 256 tokens against 1 of 2,048) | no temporal context in the target; whether a lone pair's feature encodes displacement is not measured (gate 0) |
| T2 | a full 16-frame clip sampled the way 2.1 samples, centred on the token | about 8 times | cost |
| T3 | one 16-frame clip made of the 8 canonical pairs at the student's token times | the same | token spacing is the student's, so the teacher's context between tokens is out of its distribution and carries displacement per token step into the target |

**Choice: T1**, subject to gate 0. It is the only option whose target is a
function of the moment alone, it is cheaper than the present teacher pass,
and the released model handles one-time-step input well when the two frames
are identical (frame-mode tracking, 68.9).

## 4. Where the pressure has to land: the encoder, not the predictor

The loss of a JEPA constrains the predictor's output. The predictor is given
token times and intervals. So the encoder could hand over displacement and
interval separately and let the predictor do the division. The probe measures
the encoder. Canonical targets through the predictor alone may leave the
encoder's code unchanged.

Hence two terms.

1. **Predictor term** (the existing loss, new targets). Hidden tokens and,
   through the context loss, visible tokens are predicted in the canonical
   feature space. Unchanged in form: L1 on layer-normalised teacher features,
   four levels.
2. **Encoder term** (new). For every visible token, a linear map of the
   encoder's own output is held to the teacher's canonical feature of that
   token's moment:

       L_enc = mean || A · z(k, p) + b − h_ref(k, p) ||²,   A starts as identity.

   The linear map sees one token and no times. To satisfy it, the encoder's
   token feature must contain, linearly, what the canonical pair at its
   moment looks like, so the conversion from (d_in, Δ_in) or (d_out, Δ_out)
   has to happen inside the encoder. This is the term that should move the
   velocity probe.

The encoder term is close to the anchor loss, with two differences: the
target is the canonical single-pair feature, not the frozen copy's feature of
the student's own clip; and it applies to every clip, not to native ones only.

## 5. Data

Per clip the loader returns, in addition to what G1 returns, 8 more frames:
for every token start frame i_k, the frame i_k + c, with
c = round(Δ_ref · fps).

- The 16 student frames and the 8 extra frames go through the transform as
  one buffer, so they share the random crop and flip. Token (k, row, column)
  of the teacher then lies on token (k, row, column) of the student.
- The sampler leaves room for the last canonical pair; a video too short for
  it is skipped, as an unreadable file is. No clip with an invalid target
  reaches the loss.
- `get_item_video` of the frozen dataset keeps only the first 16 frames of
  the buffer, so the subclass overrides it too (it already overrides
  `loadvideo_decord`).

On the GPU the teacher batch is built from student frame 2k and extra frame
k: [B · 8, 3, 2, H, W] → teacher → [B · 8, h·w, D] → [B, 8·h·w, D], the
student's token order.

Cost: 8 more decoded frames per clip (24 against 16), and a teacher pass
about 8 times cheaper than today's. Expected to be about the present speed;
not measured.

## 6. Settings

| Key | Default | Meaning |
|---|---|---|
| `loss.canonical_targets` | false | targets from the frozen initial encoder on canonical pairs; false = G1 as it is |
| `loss.canonical_encoder_weight` | 0.0 | weight of the encoder term (§4) |
| `data.canonical_interval_s` | 0.25 | Δ_ref; fixed by gate 0 |

`canonical_targets` needs `data.interval_sampling` (it needs frame times and
the extra frames) and a `meta.pretrained_encoder` (the teacher). Defaults
leave every existing run unchanged, checked the usual way.

## 7. Gate 0: before any code

**Question.** Does the released encoder's feature of a lone frame pair encode
the displacement between its two frames, and over which displacements?

If it does not, T1's targets carry appearance only, and the design falls back
to T2 or to a Δ_ref at which it does.

**How.** The existing probe on 2-frame clips (already runs; no new code):

    python -m evals.input_format_study.run synthetic --released <ViT-B file> \
        --out <runs>/g0/vitb-2f --davis <DAVIS> --frames 2

It reports direction error, magnitude error and moving-or-static AUC per
displacement 0.25 to 32 px, for real pairs (R) and identical pairs (U, where
nothing can decode).

**Reading it.** A speed v gives a canonical displacement d = v · Δ_ref.

| Result at the encoder output, real pairs | Consequence |
|---|---|
| direction error under about 25° from 1 to 16 px or more | T1 stands. Δ_ref = 0.25 s puts speeds of 4 to 64 px/s in range; shorten Δ_ref if faster motion matters more |
| decodes only below a few pixels | choose Δ_ref so that typical displacements fall there (1/24 or 1/12 s), accepting that the teacher never trained on that interval |
| near chance everywhere | T1 is dead; use T2, at about 8 times the teacher cost |

G0 measured this on 16-frame clips only: there the within-tubelet difference
carries most of the signal below 1 px and attention between tokens above
2 px. A lone pair has only its own time-step, so the range may be narrower.

**Result (2026-12-07, released ViT-B, 80 test scenes; direction error in
degrees at the encoder output, chance 90).**

| d px | pan, lone pair | pan, 16 frames (G0) | object, lone pair | object, 16 frames (G0) |
|---|---|---|---|---|
| 0.25 | 71.9 | 41.7 | 68.1 | 32.0 |
| 0.5 | 44.7 | 28.3 | 36.4 | 23.8 |
| 1 | 34.2 | 20.7 | 23.4 | 20.4 |
| 2 | 30.1 | 16.8 | 22.0 | 18.7 |
| 4 | 26.7 | 13.1 | 21.5 | 15.5 |
| 8 | 23.0 | 10.7 | 20.6 | 12.7 |
| 16 | 20.1 | 9.3 | 20.3 | 10.0 |
| 32 | 16.6 | 8.7 | 26.6 | 10.4 |

Magnitude: 0.46 to 0.62 octaves from 1 to 32 px (training-mean baseline 0.5
to 3.5). Moving against static: AUC at least 0.96 from 0.5 px. Identical
pairs are at chance, and reversing the pair turns the decoded direction.

**Verdict: T1 stands, Δ_ref = 0.25 s.** A lone pair's feature carries
direction and magnitude over the whole range from about 0.5 px to 32 px,
including displacements of two patches, which only attention within the one
time-step can resolve. It is weaker than a feature with temporal context
(roughly 20 to 34 degrees against 9 to 21), and weak below 0.5 px, that is
below 2 px/s at this Δ_ref. The pan family is slightly above the 25-degree
mark set beforehand at 1 to 4 px; the object family is under it throughout 1
to 16 px. One artefact: for objects at 32 px even identical pairs decode
direction a little (70.6 degrees), because the object's start position
depends on its direction in a 2-frame clip.

## 8. Arms

All from the released ViT-B, 9,000 updates, anchored.

| Arm | Sampling | Time supplied | Canonical targets | Purpose |
|---|---|---|---|---|
| `w11-warm-canonical-timed` | varied | yes | yes, both terms | the test |
| `w12-warm-canonical` | varied | no | yes, both terms | control: without the interval the conversion is impossible, so this must fail the probe; if it passes, the model infers time from content |
| `w13-warm-canonical-fixed` | fixed | no | yes, both terms | control: what the change of target and teacher alone does (tracking, retention), where the student's pair already is the canonical one |

Compared with `w9`, `w8`, `w10` from G1. A later ablation of `w11` without
the encoder term would show whether the predictor absorbs the conversion
(§4); it is not in the first set.

## 9. Measurement

Unchanged tools.

- **Velocity probe**, on the student's EMA encoder: diagonal error against the
  mean-predictor baseline, and the transfer slope (0 speed constancy, 1
  displacement). Success for `w11`: slope near 0 with a low diagonal error,
  and `w12` near 1.
- **Tracking** in formats F0, F3, F5, against 68.9: retention.
- **Stride test** (`timescale`): for a timed model the stride is supplied, so
  this only checks that nothing broke.

One new readout, cheap: the encoder term's own loss on held-out clips, split
by clip kind. It says directly how well a token's feature predicts the
canonical pair when the student saw a static pair, a short pair or a native
pair.

## 10. What could go wrong

| Risk | How it would show | Response |
|---|---|---|
| A lone pair's teacher feature carries little motion | gate 0 | T2, or another Δ_ref |
| The encoder term pulls the encoder toward context-free features and costs tracking | `w13` F0 below `w10` F0 | lower its weight; apply it to a projection only |
| The model predicts the mean canonical feature when it cannot tell the speed | high loss on static-pair clips at fine spacing; slope stays near 1 | the rotary resolution limit (`PROGRESS.md` §6); consider added temporal frequencies |
| Canonical displacement beyond the linear regime (fast objects) | probe error rises with speed in every arm | shorter Δ_ref |
| Velocity appears in the predictor only | `w11` passes with the encoder term, fails without | keep the encoder term |

## 11. Not covered

- Motion other than what a frame pair shows: acceleration, anything needing
  more than two instants.
- Capture time against playback time (slow motion, time-lapse): timestamps
  are still playback time.
- A teacher better than the student's own starting point (ViT-L, ViT-G). A
  gain from it could not be attributed to time.
- Real-video evidence. The velocity probe is synthetic; an SSv2 probe at
  several playback speeds follows a pass.

## 12. Size of the build

Loader: extra frames and the `get_item_video` override. Training loop:
teacher batch, targets, encoder term, two logs. Three config keys, three
arms. Tests in the style of G1: exact equality where the design implies it
(at reference sampling with Δ_ref equal to the student's own interval the
teacher pair is the student's pair), token alignment between student and
teacher, shared crop and flip, and deliberate breakages. Comparable to G1.

## 13. As built (2026-12-08)

Where the code differs from, or pins down, the text above.

| Point | As built |
|---|---|
| Encoder term, which features | the final output level of the encoder (the one evaluation reads) against the teacher's final level, both before the loss-side layer norm; mean squared error |
| Encoder term, where the linear map lives | in the predictor's wrapper (`canonical_head`): trained, checkpointed and discarded with the predictor |
| Loss by clip kind (§9) | on training batches, every iteration, in `canonical_r0.csv`; not on held-out clips |
| Short videos (§5) | refused only when no valid clip fits: a short video can still give static-pair or short free clips |
| Reference clips at 24 fps | unchanged by the room rule: 2.1's last token already starts 7 frames before the end of its window |
| A timed teacher | given the pair's times (0, 0.25 s); one time-step, zero-initialised interval embedding, so it computes what the released model computes (tested) |
| Weights | anchor 1.0, encoder term 1.0, untuned; the preflight step reports the encoder's gradient against the control |

## 14. Revision after the first run: instant tokens (2026-12-10)

**What the first run showed.** `w11` reached a velocity code (slope −0.03 to
0.18) and lost tracking (62.5 / 50.0 / 54.4 against 68.9 / 69.1 / 69.3).
`w13`, the same targets on 2.1's own frames, kept it (68.7).

**The error in this design.** Section 3 gave every token the canonical pair
as its target, including the tokens of static-pair clips, whose two frames
are the same frame. Those tokens exist so that one feature per frame can be
read out, and the tracking formats feed exactly them. Their target should
have been the feature of one instant. A related number was already on
record (`PROGRESS.md` §3.2): a clip of real pairs 0.25 s apart, read as
per-frame features, scores 38.0. The design was never checked against what
each evaluation feeds. The damage also needs the supplied spacing: `w12`,
with the same targets but no time, kept its tracking (`PROGRESS.md` §5.1).

**The revision** (`loss.canonical_instant`). A token whose own interval is 0
gets the teacher's feature of its one frame fed twice. A token with a real
interval keeps the canonical pair.

| Token | Means | Target |
|---|---|---|
| interval 0 | this instant | teacher on (frame, frame) |
| interval > 0 | this motion, in fixed units | teacher on (frame at τ, frame at τ + 0.25 s) |

**What is given up.** In `w11` a static-pair token could carry the speed
read from its neighbours. Now it carries none; speed lives in tokens that
show motion.

**Arm.** `w14-warm-canonical-instant`: `w11` plus the switch. Expected:
tracking near `w9`'s (67 to 68), slope as `w11`'s. If tracking does not
return, the cause named above is wrong.

**Rule added for every later design** (`PROGRESS.md` §4.4): for each input
an evaluation feeds, name the target training gives that input, and check
the score of that target itself on that evaluation, before anything trains.

