# τ-JEPA: one mechanism

Written 2026-12-24, after the user's point that τ-JEPA is one mechanism for one idea and
not a set of recipes. This says what the idea is, how each thing built so far is a case
of it, what is still loose, and what closes it. Numbers without a source here are in
`EVAL_PROTOCOL.md` §11a or `STATE_AND_STEP_DESIGN.md`.

## 1. The idea

**A thing has one state at a moment, whoever watches it and however. What is known of it is
carried by the seconds that pass and put right by what is seen.** Two laws, and not one:
the first version of this page wrote them as one equality of states that held how sure
one is. That was wrong. What is known from two frames and what is known from eight are
not equal, and a guess carried forward is less sure than a look; the two could be equal
only if nothing were ever unsure (an outside review, 2026-12-24).

*Of the thing.* Its state is how it looks and how it moves, `x = (a, v)`, and time takes it
on by a step that needs only the seconds, forward:

    x(t + h) = Φ_h( x(t) ) + what cannot be known,      h ≥ 0

What cannot be known: that it turns or stops, what comes in from outside or from behind.
`Φ` moves what is there to where the thing goes, and not back out of what has been covered.

*Of what is known.* From frames `O` there is a best guess and how sure it is, `(x̂, Σ)`:

    carried:    (x̂, Σ)  →  ( Φ_h x̂,  Σ grown by the seconds and by how fast it goes )
    put right:  by the next frame, as much as the one is surer than the other

**What has to be the same** however a thing was watched is the thing, so any two guesses of
one moment have to agree *to within how sure they are*. That, and foretelling the look of
later frames to within how sure it is, is all that is asked for.

## 2. What was built, and what each part taught

Not cases of one law: they are different machines. They are the way here, each a part of
it tried by itself.

| What | The part of it | What it taught |
|---|---|---|
| `w14`: a target at a fixed 0.25 s, with a teacher | two guesses of one moment from two gaps agree | an encoder can be made to hold a speed and not a distance, on real video |
| D1, D9 on LeVJEPA | the same with no teacher, and foretelling | it can be done without; and it is lost when more frames are shown than were trained on |
| S1 to S10 | look and velocity apart, by a term for each symmetry | terms for corners of one law pull against each other |
| S11, `leaks.py` | what `Φ` has to be | a velocity is of use to a step that follows the thing, and each is little without the other |
| Matching two frames | how motion is found | it is what makes the later look come out right; no label is needed |

## 3. Why the ends came loose

- **Only parts of it were asked for.** LeVJEPA was trained on two frames and never more:
  with four it reads a distance again. Nothing said that it may be shown more. Built
  for it, 2026-12-24, not run: D10, the same training with views of 2 to 8 frames that
  end at the same frame (protocol §11, predictions 118 to 124). And of the model with a
  teacher only a part was asked too (the user's point): the pair it was measured on
  always lay inside one of its tokens, never between two.
  Read by one test for all (2026-12-25), `w14` keeps a speed at every length of clip
  where D9 loses it, and `w14` itself corrects too far under the 0.25 s it was taught
  at, the more the longer the clip: right at one interval, not yet at every one.
- **Each part had a term and a weight.** Speed, way, look and step were pulled apart and
  then against each other: mending one spoiled another (S1, S8, S10).
- **The state was of a place.** At a fixed place the look of a moving thing turns back on
  itself within half a patch; along the thing it hardly changes.

## 4. One model, tried, and what it is worth so far

`Φ` moves content by velocity times seconds. The guess goes from frame to frame: carried
over the seconds since the last one, compared by pixels with the last frame and with the
oldest remembered one up to 1/8 s back, and put right by how sure the old and the new are.
Trained only by foretelling the looks of other frames of the video, **with the encoder of
single frames frozen**, which is what takes the place of a regulariser. No label, no term
for speed, way, clock or reversal. Laptop, rendered world with a flicker, 1,400 videos, about
1,000 updates; a prototype and no claim.

**Against S10, shown whole clips** (octaves off, median; two seeds alike): after 5 frames 0.03
to 0.07 where S10 has 0.83 to 0.92, after 8 frames 0.01 to 0.05 where it has 1.07 to 1.38. S10
was trained on two frames, so this shows S10's end and not the new model's worth.

**Against the plain thing it has to beat: one comparison, nothing learned and nothing
carried** (8 frames 1/24 s apart; degrees off / octaves off, medians; asked for by an outside
review):

| The way goes round by, a second | last frame alone | a frame 1/8 s back alone | one state, trained on steady motion (two seeds) | the same trained on turning motion, scored by how likely (one seed) |
|---|---|---|---|---|
| 0 degrees | 3 / 1.01 | 1 / 0.03 | 0 / 0.03 | 1 / 0.31 |
| 86 | 4 / 1.03 | 5 / 0.03 | 8 / 0.03 | 5 / 0.32 |
| 172 | 5 / 1.09 | 11 / 0.04 | 15 / 0.03 | 9 / 0.34 |
| 344 | 8 / 1.13 | 22 / 0.05 | 30 / 0.09 | 19 / 0.36 |

- **What looked like the work of a memory was the longer time between the frames compared.**
  One comparison with a frame 1/8 s back does as well, with nothing learned.
- **When a thing turns the memory goes stale**, and the state trained on steady motion is the
  worst of the four at the way.
- **Trained on turning motion, and scored by how likely what came was**, it lets go of what
  is old: it is the better of the two long ones at the way when things turn fast. It pays
  in speed at every turn. **So nothing here beats the plain comparisons on both.**
- **It now knows something of how sure it is:** off by 0.42 patches a second in the quarter
  it is surest of and 1.06 in the least sure, over all four. (Before, by the older reading,
  0.06 to 0.07 and 0.08 to 0.09 of an octave.) Fast things are both harder and less sure, so
  some of that is speed.

**Why two close frames fail.** Not the frozen look: the comparison is of pixels. It is the
flicker, which lies still over the picture and says that nothing moves. Without it two
frames 1/48 s apart are off by 0.04 of an octave and not 1.58. It is an error to one side, so
more frames do not take it away, and a filter that takes every error for noise is misled
by it. A shadow or a mark on the lens does the same on real video. To tell what lies on the
picture from what moves in it is something an encoder can learn and a filter cannot.

**What the step could reach.** `reaches` of 0.50 with the true velocity is of a step trained
for 1,000 updates. About 0.87 of the difference can be known at all (the rest comes from
outside or from behind). On the server's S10 a longer training gives 0.70 with the true
velocity and the 32 numbers of the look, and with the pixels too 0.79 (0.94 where nothing new
comes in and no object is). So most of what is missing is the training and the narrow look.

## 5. The loose ends, one by one

| End | Now |
|---|---|
| Speed lost with more frames | understood: trained on two. A state carried from frame to frame does not lose it in the rendered world; open on real video |
| Way lost past a patch; the step held back by the velocity | closed in the rendered world by matching |
| A pile of terms and weights | one, with a frozen encoder |
| How sure | begun: only when scored by how likely what came was |
| A thing that turns | open, and measured on real video: where it looks least as at first the three best memories find it in 0.30 to 0.38 of the frames, where most in 0.86 to 0.89. No memory made of frozen tokens gets that back |
| Hidden, and seen again | open |
| What lies still over the picture | open; the reason to train the encoder |
| The encoder learns from it | not begun |
| Does the look go with the thing on real video? | **yes** on DAVIS, in both released encoders (0.90 and 0.86 of the rows at 1 to 2 patches; protocol §11a, 2026-12-24), and on RoboTAP (0.93 and 0.86) |
| Which way it went, on real video | tokens over half a patch (0.77 to 0.91), pixels under it (0.84, 0.78); pixels alone fail past it, which the rendered world had not shown |
| A memory kept up to date, on real video | replaced by the latest look it is the worst (0.41 of the frames against 0.69 never changed); several views held to the first are the best (0.72) and gain only where the thing looks otherwise, by 0.05 of the 0.57 lost there, a hair under the size written before the run (+0.048 and +0.045 where 0.05 was asked; interval above 0 on both sets). A small gain that holds; **the memory is a part to be trained**, not one that frozen tokens give. The velocity adds nothing to it. It cannot tell that it has left the thing |

## 6. What comes next, and what would end it

1. **Real video, nothing trained** (`pointtrack-follow`). If the look does not go with the
   thing in released encoders, there is no paper of this page. **It does, on DAVIS and on
   RoboTAP** (2026-12-24); this does not end it.
2. **The rendered world with things that turn, stop and are hidden**, and the encoder trained
   by the same loss. It has to beat both plain comparisons at the way **and** the speed,
   and two close frames have to be read as well as by S10. If a trained encoder does not do
   it, the filter is not a contribution.
3. **The same mechanism on frozen V-JEPA 2.1 and LeVJEPA on real video**: speed at the end of
   a clip, and the foretelling of later frames against a step that is told the time and
   moves nothing.

If 1 or 2 fails, what is left to publish is the real-video part by itself: video JEPAs hold
a distance and not a speed, `w14` mends it, and what fails without a teacher. That part
does not need this page and must not be sold by it.

## 7. What a reviewer will say

- *This is optical flow with a filter.* So far it is, and a plain comparison does as well.
  It becomes something else only if the encoder learns from it (6, second).
- *The parts are different machines called one.* They are; section 2 says so.
- *S10 is no fair rival.* It is not, and the table with the plain comparisons is the one
  that counts.
- *The encoder is frozen, so of course nothing collapses.* Yes. Once it is trained something
  has to forbid a look that says nothing.
