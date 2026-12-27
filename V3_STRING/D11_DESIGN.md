# D11: the next version (planned and built 2026-12-27; not run)

*Third version, after two outside reviews the same day. What they changed is in section 9.*

D11 is D10 with five changes. D10 made the token hold speed instead of distance, alone and
at the end of a 4-frame clip (full test, seed 0: share 0.36, 0.33, 0.27 alone and 0.14,
0.21, 0.33 in the clip; the released model is at 0.89 to 0.99). D11 is meant to keep that,
get closer to 0, and fix what the end goal needs: **a model that watches a stream and keeps
knowing the same object.**

## 1. The five changes

| # | Weakness today | Change | Extra cost |
|---|---|---|---|
| 1 | Speed is learned partly in a layer we throw away | Ask for the same speed in the tokens themselves too | almost none |
| 2 | Gaps up to 0.25 s, evenly spaced | Longer and uneven gaps | none per frame |
| 3 | Looking at the previous frame is enough | Hide part of the last frames; the model must fill it in from older ones | none per frame |
| 4 | Appearance is lost (tracking 57.7 to 53.5 in D9) | Still images must look as they did to the original model | one extra pass without training |
| 5 | Every patch counts the same, though many barely move | Patches that change count more | none |

### Change 1: speed in the tokens we use
**Today.** The encoder gives each patch a token of 1,024 numbers. A small layer
(`preflight.py`, `Head.map`) squeezes it to 256, and the training loss looks only at those
256. After training the layer is thrown away and we use the 1,024. Two things follow:
- whatever the squeeze leaves out is never corrected, and can go on holding distance;
- the layer can do some of the work itself, and that work is thrown away with it.

Measured on D9: share 0.18 to 0.21 after the layer, 0.28 to 0.38 in the tokens we use.

**Change.** Add the same "two views must agree" term on the 1,024 numbers, each scaled by its
usual spread in the original model. Numbers that hardly vary are not scaled up without limit:
the spread used is never under half of the middle one. The new term has a quarter of the weight
of the old one, and starts only when the encoder itself starts to train (update 900), rising
over 1,000 updates. Before that only the clock could answer it, with one shift for all patches. The layer stays for the other terms: the term that stops
collapse needs numbers of a standard spread, and forcing that on the raw tokens would change
the encoder far more than we want.

**Risk.** The model could agree by making motion small, and nothing stops the 768 directions the
layer does not see from shrinking. Sensitivity would show it late, since a reader can turn a
small signal up again. This is a flaw of the term itself, worked out in review: two views never agree wholly, since real
things change speed; what is left goes down with the square of the size of motion; and the map, behind
which every other term sits, can make motion large again. On a small made-up problem nothing spoke
against it.
- *Two ways to close it were tried there and do not.* A bound on the map's gain leaves motion at a
  quarter or so, since the predictor behind the map can enlarge it as well (and the regulariser needs
  that gain for numbers of small spread). Dividing by the size of motion, held fixed, still pulls it
  down; not held fixed it does not, but then any mark of "something moved" is made larger for its own
  sake.
- *What would* is a floor: the size of motion, read with gradients on 8 examples of a batch, may not
  come under a share of what it was. About a tenth more frames in an update. **Designed, not built;
  it is built if M3 falls.**

So check M3 measures the size of motion in the 1,024 numbers at every
save. It is logged and stops nothing by itself: how much D10's own motion shrank is not known, and
a mark set without that could stop a good run. D10's weights are read by the same check, on the same
examples (`app/rate_views/motion.py`, on a processor), and D11 is held against them **at 1,000 and
2,000 updates already**, an hour or so into the run, and not at the end of the screen alone.

### Change 2: longer and uneven gaps
**Today** (`video.py`, `pick`). One gap is drawn between 1/24 and 1/4 s and used for every
frame of the clip.

**Change.** Every gap is drawn by itself, **evenly in octaves** as today, so that short gaps are not
crowded out:
- the last gap: 1/24 to **1/2 s**;
- each older gap: 1/24 to **1 s**.

A clip of 8 frames then covers 2.2 s in the middle case and over 4 s in 1 of 100 (drawn evenly in
seconds it would be 3.7 s and 31 of 100). The encoder is already told the time before each
frame separately (`timed.py`), so it needs no change: it is told at most 1 s, never the age of
the whole clip. It has not been trained above 1/4 s, so that range has to be learned. A stream with dropped or late frames then looks like training.

**Why not longer.** The two views are asked for one speed, and real things change speed. On
DAVIS a point's own velocity already says little about where it is 6 frames on. Past half a
second we would be asking for agreement that is not there.

**Risk.** Long clips need long videos. The run already counts videos that are too short.

### Change 3: a reason to use older frames
**Today.** A token can satisfy the loss by comparing the last two frames and ignoring the rest.

**Change.** In half of the clips, a block of patches (25 to 40% of the picture) is covered with grey
in the last frame, or in the last two where at least two others stay clear, and never for more than
3/4 s. The token of every covered patch has to be the one the other view gives there, in the 1,024
numbers themselves.
- **Nothing stands between the token and the answer.** A small network was planned there and built,
  and taken out before any run: it adds nothing that is known, and it lets the token say what is
  behind the cover in a way of its own, whose key we would throw away with the network, as with the
  layer in change 1. The hidden test reads the tokens and would not have found it.
- It is asked from update 900 on, rising over 1,000 updates, as change 1 is.
- One clear frame gives the look, two give the look and the motion. Clips of two frames are covered
  as well, though only the look can be had there: the test holds clips of 8 against clips of 2, and a
  model that was covered in longer clips alone would win for that and not for its memory.
- Nothing else is foretold for a covered patch. The two predictors of D10 see the whole picture and would do
  the carrying themselves.
- The answer it is held to is fixed for that step (no gradient), so that the clear view is not
  pulled towards the guess.
- The block lies on whole patches. The "same speed" terms are not asked for under it, nor one
  patch around it.
- Grey pixels and not a learned symbol: then the test can cover things in the same way for every
  model.

**Risk.** Much of a video is still ground, and copying it from an older frame already does well. So
this shows that older frames are used, **and no more than that until test M5 is read on moving
points alone.** It is not called "predict, compare, correct" before then.

### Change 4: keep what things look like
**Today.** Nothing holds appearance. D9 lost 4.2 points of tracking, and stayed on 0.33 of
moved points where the original has 0.44.

**Change.** Keep a frozen copy of the original model and use it on still pictures only:
- the single later frame, which every example already has;
- one batch in six is a "still clip" (one frame repeated, with time passing). Its tokens must be
  the same at every gap, and match the original's **for that frame shown twice**. Not for the
  frame alone: "nothing moved" and "I cannot tell yet" must stay different answers.

Both are asked of the 1,024 numbers.

This is what `w14` does with a quarter of its clips, and it got `w11`'s lost tracking back.

**What it costs us.** We can no longer say "no teacher" without a footnote. The honest wording
is "no moving teacher; the released weights are used as a fixed reference on still images, and
teach nothing about speed".

**If D10's tracking, due today, is 57 or more, the frozen copy is left out.** The still clips
stay, held to the model's own answer (no gradient on that side): no second set of weights, and
still things still have to look still at every gap.

That training without the speed term (D5) lost more tracking, 46.2, says that the speed term is
not the whole cause. It does not say what is.

### Change 5: patches that move count more
**Today** (`terms.py:41`). A plain average over all patches.

**Change.** In the two agreement terms, each patch is weighted by how much its pixels change
between the two frames of the reference view, whose gap is always 2/15 s, so that the weight does
not go by the gap drawn. Limited to between 1/4 and 4 and then made to average 1 (so that one can end
a little over 4, and none counts more than 16 times another), with a floor so that noise
in a still video is not turned up; off for still clips. No labels are used.
This one is a suspicion: we have not measured how much is diluted.

**Risk.** Flicker and light changes also count as change. The limits keep that small.

## 2. What we would measure

The tests stay the same for every model, as you asked. New ones are run on the released
models too.

| | What | Status |
|---|---|---|
| M1 | The common test, alone and in clips of 4, 6, 8 frames | exists |
| M2 | The same at gaps of 9 and 12 frames (0.375 and 0.5 s), and in clips with uneven gaps | to build |
| M3 | Is motion being shrunk? Its size in the 1,024 numbers, at every save | to build |
| M4 | Tracking on DAVIS **during** training, every 3,000 updates (6 to 7 minutes each) | command exists, to connect |
| M5 | Hidden test, below | to build |
| M6 | How much the answer changes across gaps (1 is perfect, 6 is distance), beside the share | to connect |

**The hidden test (M5).** The same for every model, read from the tokens themselves, nothing trained.
- **What is covered.** A grey block of 6 by 6 patches, whole patches, with the marked point inside it
  at a place drawn at random and at least one patch from its edge: never always in the middle.
- **What is compared.** The token under the cover, against the model's own token for that frame
  uncovered. **From both the mean token of that place in the picture is taken off first**
  (`follow.py` does this already).
- **`margin`**: how alike the two are at the point, less how alike the other covered patches are to
  it. 0 for a model that knows nothing of what is under the cover.
- **`shift`**, points that moved: how alike at the point, less how alike at the place it was last
  seen. Over 0: its look went with it and did not stay behind.

| | Covered | Compared | Points |
|---|---|---|---|
| **M5-A**, the main one | the last frame | clips of 8 frames against 2 | moving (1 patch or more since last seen) and still (under 1/4), never pooled |
| **M5-B** | the last two | 8 against 3 | the same |

In both, the shorter clip has seen the frame in which the point was last clear, so copying from
that frame gives neither an advantage. What 8 frames has over it on **moving** points comes from
older frames.

*Why the mean of the place comes off.* A token also says where in the picture it is. On made-up
tokens that know nothing of what is covered, with the place as strong as the look, `margin` is
+0.50 and `shift` +0.50 if it is left in, and 0.00 if it is taken off.

## 3. What counts as success

For both seeds, at the end of the full run. Exact predictions go into the protocol before
anything runs.

| Goal | Mark | Today |
|---|---|---|
| Speed, not distance | mean of the two seeds no more than 0.05 over D10's anywhere; two frames alone at least 0.05 **under** D10's, or change 1 did nothing | D10: clips of 6 and 8 frames due today |
| Longer and uneven gaps | share 0.50 or less at 9 and 12 frames; uneven within 0.15 of even | not measured |
| Appearance kept | tracking 56.5 or more; staying on moved points 0.40 or more | D9: 53.5 and 0.33; original: 57.7 and 0.44 |
| Older frames used | M5-A, **moving points**, DAVIS: `margin` of 8 frames over 2, 95% interval above 0 **on both seeds**, and more than D10's on the same rows. `shift` at 8 frames is given with it: did the look go along, or was it smeared or left behind? | not measured |
| Hidden things filled in at all | M5-A, still points: `margin` at 8 frames over the released model's | not measured |
| Motion kept | sensitivity at most 0.15 under the original | D10 seed 0: at most 0.04 under, so far |

**If it fails:** a goal that fails is reported as failed. If speed holds and appearance does
not, or the other way round, the leave-one-out runs below say which change is to blame.

## 4. How we would run it

Times use D10's measured speed (2.8 s an update, 12.6 minutes a reading). D11's own speed is
not measured yet; step 1 measures it.

| Step | What | GPU time |
|---|---|---|
| 1 | Cost check. The first update is the heaviest, the second a still clip, and tracking runs at its end. **It says how hard each term pulls at the encoder**: if a new one pulls more than three times as hard as D10's terms together, its weight comes down before the screen, and that is written here | minutes |
| 2 | **Screen:** all five changes, seed 0, the first 3,000 of its 9,000 updates; the run pauses there | about 3.5 h |
| 3 | If the screen passes: seed 0 goes on to 9,000, then seed 1 | about 6 h, then 9.5 h |
| 4 | Scoring | about 5.5 h for the parts that exist |
| 5 | Leave-one-out: five screens, each without one change | about 17 h |

**The screen passes if**, at 3,000 updates and on the 40 videos:
- the share is no more than 0.10 over D10's own at 3,000 updates (mean of two seeds, at 2, 4, 6 frames
  apart: 0.38, 0.30, 0.24 alone; 0.21, 0.29, 0.29 in a 4-frame clip). The seeds themselves were up
  to 0.12 apart there, so less than 0.10 cannot be told on one seed;
- tracking is 56 or more, sensitivity has not fallen by 0.15, and motion in the tokens (M3) is at
  least half of D10's at 3,000 updates;
- gaps of 9 and 12 frames: share 0.55 or less, and uneven clips within 0.20 of even ones (change 2);
- M5-A, **moving points**, on **all of DAVIS** (TAP-Vid's 30 videos, every 4th frame, 150 rows a
  video at most): `margin` of 8 frames over 2 has its 80% interval above 0 (change 3). An estimate
  above 0 alone would pass half the time by luck; this passes one time in ten. Videos of under 43
  frames give no rows, and the number that do is printed.

**What a pass is called.** Copying has a margin on moving points too, since things are larger than a
patch, and a model that only copies better in longer clips passes `margin` (shown on a made-up one:
+0.18, with `shift` 0.35 **worse**). So a pass is called "older frames say where it went" only if the
gain in `shift` is above 0 too, by the same interval. Else it is called "it copies better from a
longer clip". The gate itself stays as it was set. The same is read of the released model and of D10
at 3,000 updates.

*"One time in ten" is on the kind side*: with 18 to 30 videos the 80% interval is above 0 by luck in 12
to 16 of 100.

Written down and not able to pass the screen: M5-A on still points, M5-B, and `shift`. If moving
points fail and still ones pass, change 3 has learned to copy the ground and no more. DAVIS and not
the 40 videos of RoboTAP, since things move more there; RoboTAP's 40 are given beside it.

If only one of the last two fails, that change is taken out before the full run. The log gives
every term by itself and by clip length, so that a failure points somewhere. **If one change looks
useless or harmful there, its leave-one-out screen is run before the 15 or so hours that are left of the full runs, not
after.**

**Why all five at once.** Testing them one at a time first costs 17 hours before we know
whether the whole works. This way we find out in 3.5 hours, and step 5 still tells us what each
change is worth. The price: if the screen fails, we will not know why until some of step 5 is
run.

## 5. What would change in the code

- `app/rate_views/video.py`: uneven gaps, covered blocks, still clips.
- `app/rate_views/terms.py`: the weighted agreement term.
- `app/rate_views/stage_d.py`: the new arm, the frozen copy, what is asked under a cover, tracking
  during training.
- `evals/input_format_study/`: longer gaps, uneven clips, the hidden test, each video's own frame
  rate, and a reader for Perception Test.
- Tests for all of it. `src/` and `app/vjepa_2_1/` are not touched.

**Every change has its own switch, and with all of them off the run is D10 to the last bit.**
That is tested, as it was for D10.

**Memory.** D10 uses 34.3 GB at its peak on the 47 GB card. The frozen copy adds a little over
1 GB of weights, worked out from the size of the model and not measured. Step 1 checks it.

**Built, 2026-12-27.** `kept.py` holds the five changes; the arm is `--arm D11`, and `--without` takes
any of them out. `pointtrack --pairs 2 4 6 9 12` is the longer gaps, `--past-stride 0` the uneven clips,
`pointtrack-hidden` M5 and M3, `perception.py` the reader. The weights: 0.25 for raw agreement, 0.3 for
what is filled in, 0.6 for looks. They were 0.25, 0.5 and 1, set by judgement; the cost check brought two of
them down by the rule of section 5, before the screen (protocol §11a, 2026-12-27).

## 6. Left out on purpose

- **Training on raw tokens only, with no extra layer.** See change 1.
- **The regulariser without its small-batch error.** Worked out before: a few per cent, and it
  favours no direction of motion.
- **A velocity worked out by hand inside the model.** That is claim B's test, running now. If it
  succeeds, it joins later.
- **The model with a teacher (`w14`).** Changes 2 and 3 apply to it too. LeVJEPA comes first
  because D10 is the run we have just finished and can compare with.

## 7. Still open whatever D11 does

- **The third dataset: Perception Test, single point tracking, `valid`** (checked on its own pages,
  2026-12-27). Points marked by people on every frame, 30 frames a second with the rate of every
  video given, videos of 23 s on average (of the whole benchmark), CC-BY. 145 videos and 8,647
  tracks over all splits; `valid` has 73 (counted on the server). Videos 1.1 GB, tracks 11 MB, no
  form to fill in.
  - A hidden point is simply missing from a frame; coordinates are (y, x), as shares of the frame.
  - **Most of it is filmed with a still camera** (about 9 in 10 tracks), so it says little of a
    moving one. The marks between the first and last were first drawn by an optical flow program
    and then corrected by people, as in TAP-Vid.
  - Not taken: ITTO (frame rate not stated), TAP-Vid-Kinetics (from YouTube), EgoPoints (three
    frames a video), DriveTrack (made by a program, not by people; not checked by us).
  - **Sealed.** Fetched 2026-12-27. The reader is tried on one video, the first by name
    (`video_10253`, 30.009 frames a second, 68 points, its first 300 of 1,048 frames): in the four
    frames looked at the dots are on the same things, those on two cups that are moved go with them,
    and x and y are the right way round. No model has been run on it. Nothing else is read on it
    until the final weights of D11, both seeds, are fixed. Then
    once, for the released model, D10 and D11.
- **Our test has 24 frames a second written into it** (`realvideo.py:61`). At 30 the model would be
  told wrong times. It has to take each video's own rate: at 30, gaps of 1, 2, 4 and 7 frames (0.03
  to 0.23 s, inside what D10 was trained on), and 11 and 15 for the long ones. RoboTAP's own rate was never read; a rate that is off
  by the same factor in every video changes no share, but the times told would be wrong.
- D9 and D10 were designed after looking at RoboTAP. D11's screen would look at it again, so
  RoboTAP alone cannot prove D11.

## 8. Decisions

1. **The frozen copy for still images (change 4):** by D10's tracking. Under 57, yes. 57 or more, no.
   **Decided 2026-12-27: yes.** D10's tracking is 53.3 and 52.9.
2. **All five together, then leave-one-out:** yes, once D10's full test and tracking are in.
3. **Longest gaps, 1/2 s and 1 s, drawn evenly in octaves:** yes.
4. **Third dataset: Perception Test `valid`**, sealed as in section 7.

## 9. What the review changed

Taken up: the floor, the weight and the later start of change 1; motion's size read in the 1,024
numbers; gaps in octaves (as the code does already, and the first version did not say); the cap on
what is covered and for how long; the fixed answer; the clear border; the look held in all 1,024
numbers; the weight by the reference view; moving and still points apart; the wider screen; the
bar set against D10; the third dataset now and not later. From the second review: Perception
Test; the cover at a random place; `margin` and
`shift`; the two arms of M5.

Not taken as said:
- *The clock may fail at -6 s.* It is never told the age of a frame, only the time since the one
  before: 1 s at most.
- *Still clips held to the frame alone.* To the frame shown twice, for the reason in change 4.
- *Within 0.05 of D10 everywhere, on one seed.* Two seeds of D10 differ by more than that. It is
  asked of the mean of two.
- *`margin` is 0 for a random guess.* Only once the mean token of the place is taken off (see M5).
- *A learned symbol under the cover.* Other models have none, and the test has to be one for all.
- *Still points may pass change 3 in the screen.* Copying passes them.
- *A bound on the map, or a division by motion held fixed, closes the loophole of change 1.* Neither
  does: see there. It is watched, from 1,000 updates on.
- *`--looks own` leaves the later frame free to drift.* It does, as D10 does in every batch. That form is
  only used if D10 has kept its tracking.
