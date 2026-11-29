# G0: how the released encoder depends on the input's time format

Status: built on 2026-11-29 (`evals/input_format_study/`, 54 tests on CPU with
stand-in and untrained encoders). Not yet run on a released checkpoint or on
real data. Section 13 lists where the code differs from the text below.

## 1. Purpose

Before any change to the input (physical time in the rotary phase, a
conditioning on the within-tubelet interval), measure what the released
V-JEPA 2.1 encoder does with time today. G0 trains no encoder. It answers
four questions:

| | Question | Decision it informs |
|---|---|---|
| Q1 | How much of the tubelet embedding is a temporal-difference filter? | whether the within-tubelet interval matters at all |
| Q2 | Over which displacements is motion linearly decodable, and does it come from inside the tubelet or from attention between tokens? | the range of intervals to train on in G1; whether rescaling the difference channel is worth an ablation |
| Q3 | How much information about the sampling interval do features of real video already carry? | whether training with varied, unsupplied intervals (G1 arm ii) is merely uninformative or actively conflicting |
| Q4 | Which input defect accounts for how much of the clip-mode tracking loss (68.9 to 62.3 for ViT-B)? | the input format every later tracking number is measured in |

## 2. A correction to the earlier framing

I proposed "a velocity probe trained at one interval fails to transfer to
another" as the main prediction. On synthetic clips without motion blur this
is not an empirical question. Frame i shows the scene displaced by i * v * D
(v velocity, D interval), which depends on the product v * D only, so the
clip for (v, D) is identical, byte for byte, to the clip for (v * D / D', D').
A deterministic encoder returns identical features. The statement is an
identity; it is kept as a test of the renderer (section 9), not as a result.

The synthetic part is therefore parametrised by displacement per sampled
frame, d = v * D in pixels, and the interval enters only in part C, on real
video, where blur and natural motion statistics could let a model infer it.

## 3. Models

Default: Meta's V-JEPA 2.1 ViT-B (`vjepa2_1_vitb_dist_vitG_384.pt`,
`ema_encoder`). By flag: Meta's ViT-L, and LeVJEPA 1.5 ViT-L as a contrast
with one token per frame (parts C only; it has no tubelet to decompose).

## 4. Part A: the patch embedding, in weight space (no forward pass)

The video patch embedding is a Conv3d with weight W of shape
[D, 3, 2, 16, 16]. Define

    Ws = (W[:, :, 0] + W[:, :, 1]) / 2        temporal-average filter
    Wd = (W[:, :, 0] - W[:, :, 1]) / 2        temporal-difference filter

so that a token is Ws(xa + xb) + Wd(xa - xb) + bias.

Reported:

- r = ||Wd||_F / ||Ws||_F, overall and as a distribution over the D output
  channels. r near 0 means the tubelet is a temporal average and carries
  almost no within-pair motion signal.
- The same ratio weighted by natural-image statistics: the variance of
  Wd(xa - xb) against that of Ws(xa + xb) on real frame pairs from part C
  at each stride. This is the quantity that matters; the Frobenius ratio
  ignores that frame differences are much smaller than frame sums.
- Image tokenizer against video tokenizer on static input: per output
  channel, the cosine between the image patch embedding's filter and 2 * Ws,
  and the ratio of their norms. If they agree, feeding one frame through the
  image path and feeding a duplicated frame through the video path differ
  only by the modality embedding.

## 5. Part B: synthetic kinematics

### 5.1 Stimuli

A continuous-time renderer; a frame can be drawn at any real time.

- Canvas 256 x 256, 16 frames, so 8 x 16 x 16 tokens.
- S1, global translation (a pan): a 256-px window moving over a natural
  image extended by reflection (source: first frames of SA-V videos, short
  side resized to 512). Every token has the same displacement.
- S2, one moving object on a static background: an object cut from a DAVIS
  2017 train sequence with its mask, long side scaled to 96 px, composited
  on a static crop of a source image. Object tokens (at least half covered in
  the tubelet's first frame) carry the displacement; background tokens are
  static. For large d the object crosses the canvas and only tokens where it
  is present are used.
- Sub-pixel positions by bilinear resampling. No motion blur.
- Displacement per sampled frame d in {0, 0.25, 0.5, 1, 2, 4, 8, 16, 32} px
  (the between-token displacement is 2d); direction in 8 steps of 45 degrees.
- 240 scenes (source image, object, start position), split 160 train / 80
  test by scene. Each scene is rendered in all 65 conditions.

### 5.2 Input formats

| Code | Frames fed | Purpose |
|---|---|---|
| R | x(0), x(1), x(2), ... (real pairs) | the trained arrangement |
| U | x(0), x(0), x(2), x(2), ... (duplicated pairs) | same token times, within-tubelet difference removed: isolates Wd |
| X | R reversed in time | the decoded direction must turn by 180 degrees |
| S | d = 0 | negative control |

### 5.3 Readouts

Linear probes on single-token features, at two depths: the patch-embedding
output (before any block) and the encoder output.

- Direction: ridge regression onto (cos, sin); metric: median angular error
  (chance 90 degrees).
- Magnitude: ridge regression onto log2(d), d > 0; metric: mean absolute
  error in octaves.
- Moving against static: logistic regression; metric: AUC.

Each metric is reported as a function of d (the displacement tuning curve),
per format and depth. Ridge strength is chosen on a held-out fifth of the
train scenes. 16 tokens are drawn per clip in S1; in S2, the object tokens
and as many background tokens.

Transfer: a direction probe fitted on d in {1, 2, 4} and tested on every
other d, to see whether small and large displacements share one code.

### 5.4 Predictions

- At the patch-embedding output, direction decodes only for d well below a
  patch (the linear regime of Wd), and not at all in format U.
- At the encoder output, direction decodes over a wider range in R; whatever
  survives in U comes from attention between tokens alone.
- R minus U, as a function of d, is the contribution of the within-tubelet
  difference. If it is small everywhere, the tubelet is in effect a temporal
  average, the within-tubelet interval matters little, and emulating one
  token per frame on released weights is viable.

## 6. Part C: real video

### 6.1 C1, implicit information about the sampling interval

- 200 SA-V videos (24 fps), split 140 / 60 by video.
- For each video one start frame and five strides s in {1, 2, 3, 6, 12}
  (intervals 42, 83, 125, 250, 500 ms), 16 frames, centre crop 256.
- Feature: mean of the output tokens. Classifier: 5-way multinomial logistic
  regression on the stride, L2 chosen by 5-fold cross-validation on the train
  videos. Chance is 20%. Also ridge regression onto log2(s).
- Baselines, same protocol:
  1. pixel statistics only: mean and quantiles of |x(i+1) - x(i)|;
  2. the 16 frames encoded one by one (no temporal input; only blur and
     content remain);
  3. duplicated tubelets (format U).

Reading: accuracy above baseline 1 means the encoder represents the motion
scale beyond what raw frame differences give; accuracy above baseline 2 means
that information comes from temporal input and not from single-frame cues.
High accuracy does not contradict the identifiability argument: the encoder
can learn the population distribution of v * D, but cannot separate v from D
for one clip.

### 6.2 C2, decomposition of the clip-mode tracking loss

DAVIS 2017 val, the existing label-propagation probe, everything fixed except
how features are extracted. d0 = 1/24 s; "dup" means each real frame is fed
twice so that one token corresponds to exactly one frame.

| Code | Feature of frame t comes from | Token spacing |
|---|---|---|
| F0 | (x_t, x_t), one tubelet [current frame mode] | none |
| F1 | x_t through the image tokenizer | none |
| F2 | block windows of 16 consecutive frames, real pairs [current clip mode] | 2 d0 |
| F3 | block windows of 8 consecutive frames, dup | d0 |
| F4 | F3 with temporal positions scaled by d0 / 0.5 s | d0 |
| F5 | window of 8 consecutive frames centred on t, dup; recomputed per t | d0 |
| F6 | F5 with temporal positions scaled | d0 |
| F7 | 8 tokens at 0.5 s spacing around t, real pairs (x_u, x_{u + 0.25 s}); the token starting at t | 0.5 s |
| F8 | 8 tokens at 0.5 s spacing around t, dup | 0.5 s |

Frames outside the video are replaced by the nearest valid frame.

| Contrast | Isolates |
|---|---|
| F1 - F0 | image tokenizer against a duplicated tubelet |
| F3 - F2 | one feature standing for two frames |
| F4 - F3, F6 - F5 | temporal position in index units against physical units |
| F5 - F3 | features computed in different windows and at different positions in them |
| F8 - F5 | context spaced at the trained interval against the native interval |
| F7 - F8 | a real within-tubelet difference at the trained interval |
| best of F1..F8 - F0 | whether any temporal context helps tracking at all |

Uncertainty: paired differences per object, bootstrap over videos. Here that
is the correct interval: one fixed checkpoint, no training variance; the
inference is about this checkpoint on videos like DAVIS.

## 7. Statistics

- Parts B and C1: the unit is the scene or the video. Intervals by bootstrap
  over test scenes or test videos; tokens of one clip are not independent and
  are never treated as such.
- Probes are closed-form or convex; seeds fix the stimulus draw and the token
  subsample. One run is reproducible bit for bit on one machine.
- No significance threshold is declared. Results are reported as effect sizes
  with intervals; the decisions in section 8 are stated on those.

## 8. What each outcome would change

| Outcome | Consequence |
|---|---|
| A: r, natural-image weighted, is negligible; B: R is about U | Tubelet acts as a temporal average. Drop the within-tubelet conditioning from G1's first version; supply token times only. |
| B: R clearly above U at small d | The difference channel is a real displacement sensor. Keep conditioning on the within-tubelet interval; the rescaling ablation is worth running. |
| B: direction decodes at the output only for d below some bound | That bound, converted with typical speeds, caps the useful interval range in G1. |
| C1: stride near chance beyond the pixel baseline | Encoder has no implicit time scale; G1 arm ii is uninformative noise. |
| C1: stride well above baselines | Encoder has a learned prior on v * D; unsupplied interval variation conflicts with it, and arm ii should degrade. |
| C2: some format recovers most of F0 - F2 | Adopt that format for every later clip-mode score; the corresponding defect was an artefact of the test. |
| C2: no format reaches F0 | Temporal context hurts this model's per-frame features regardless of format; tracking cannot serve as a readout of temporal encoding for it. |

## 9. Checks built into the code

- Renderer: the clip for (v, D) equals the clip for (v D / D', D') exactly; a
  phase-correlation estimate recovers the rendered displacement; reversing
  time negates it.
- Formats: each format's frame-index map is asserted on a clip whose frames
  are constant images encoding their own index.
- Probes: known-answer features (a planted linear code plus noise) are
  recovered; shuffled labels give chance.
- F0 and F2 reproduce the existing probe's numbers for the same checkpoint.

## 10. Not covered

- Nothing about training. G0 describes one frozen checkpoint.
- Rotation, zoom and depth motion; S1 and S2 are translations.
- Camera and object moving at once (a third stimulus family is a possible
  second pass, with probes fitted on S1 and S2).
- Capture time against playback time (slow motion, time-lapse).
- Any claim about physical velocity; see section 2.

## 11. Cost (estimates, not measured)

A: seconds. B: about 31,000 clips per format at 256 px, tens of minutes for
ViT-B. C1: 1,000 clips, minutes. C2: F0 to F4 a few minutes each as today;
F5 to F8 need one 16-frame forward per frame (about 2,000 forwards per
format), roughly half an hour each for ViT-B. All of it fits beside a running
training.

## 12. Layout

`evals/input_format_study/` with `stimuli.py`, `formats.py`, `probes.py` and
a CLI with four subcommands (`weights`, `synthetic`, `timescale`,
`tracking`); tests in `tests/probes/`. The tracking formats reuse
`propagate.py` and `metrics.py` unchanged. `app/vjepa_2_1/` and `src/` are
not touched.

## 13. As built: differences from the design above

| Design | Built | Why |
|---|---|---|
| Source images: first frames of SA-V videos, short side 512 | three frames of every DAVIS 2017 train sequence, at their own size | no video decoding in part B; the set is already on the server. Scenes are split by sequence, for backgrounds and objects alike |
| One static clip per scene | 8 static clips per scene (other window positions or object positions) | otherwise the static class is 64 times smaller than the moving one |
| Object long side 96 px | 0.375 x canvas (96 px at 256), `--object-size` to change | the same geometry at other canvas sizes |
| F5, F6: 8 frames centred on t | frames t-4 ... t+3 | 8 is even; frame t is token 4 |
| F7, F8: 8 tokens at 0.5 s spacing | 4 tokens: t-0.5 s, t, t+0.5 s, t+1 s | 8 tokens span 4 s, longer than most DAVIS sequences. The share of frames replaced by the nearest valid one is reported per format (`clamped`) |
| Stride classifier: 140 / 60 videos | 70% / 30% of the usable videos | a video shorter than 181 frames cannot be sampled at stride 12 and is skipped |
| Natural-image weighted ratio in part A | computed by the `timescale` subcommand on its clips, per stride | it needs real frame pairs |
| - | within moving object clips: AUC of object tokens against background tokens | asks whether the feature of a token says that THIS token moves |
| - | `tracking` keeps finished formats of an interrupted call (`--fresh` to redo) | four formats take about half an hour each |

Two encoders are not symmetric here. For a model with one token per frame
(LeVJEPA) "fed twice" is no change, format U and the patch-embedding depth do
not exist, and "trained spacing" in F8 is V-JEPA's 0.5 s, not that model's.

## 14. Running it (server paths)

    M=/home/user/Documents/dhvanil/RnD/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt
    O=/home/user/Documents/dhvanil/RnD/runs/g0/vitb
    D=/home/user/Documents/dhvanil/RnD/datasets/DAVIS
    V=/home/user/Documents/dhvanil/RnD/datasets/sav/train_paths.csv

    python -m evals.input_format_study.run weights   --released $M --out $O
    python -m evals.input_format_study.run synthetic --released $M --out $O --davis $D
    python -m evals.input_format_study.run timescale --released $M --out $O --videos $V
    python -m evals.input_format_study.run tracking  --released $M --out $O --davis $D

Part B reads the DAVIS train split (`ImageSets/2017/train.txt`); part C2 the
val split. Each call writes `g0_<part>_<checkpoint>.json` into `--out` and
prints its tables.
