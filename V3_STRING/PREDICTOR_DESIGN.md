# A predictor that works in seconds (design for the work after the ICWM paper)

2026-12-30. Design only: no code, no run. Asked for by the project owner on this date. It goes on from
`STATE_AND_STEP_DESIGN.md`, sections 23 and 28 (claim B). Numbers to reach are written in the protocol before any run.

## 1. In one sentence

Given what the encoder says of now, and a time h in seconds, say what it will say h seconds later, with one model for
every camera speed, for short steps and for long ones.

## 2. Why this is next

**The scores we have are modest, and why.** Skill is 1 for knowing exactly where every point will be, 0 for saying that
nothing moves. RoboTAP, up to 0.25 s ahead, gaps between frames mixed:

| | Not told the gap | Told the gap |
|---|---|---|
| V-JEPA 2.1 | 0.162 | 0.203 |
| The same training with the times and without our targets (`w9`, one run) | 0.213 | 0.256 |
| Ours from it (`w17`, one run) | 0.246 | 0.268 |
| LeVJEPA | 0.226 | 0.321 |
| Ours from it with no teacher (D10, two runs) | 0.258 | 0.307 |
| **For comparison: the true motion of the last 0.25 s, from people's tracks, carried on** | **0.299** | |

- **1 cannot be had here.** What a robot will do next is not in the frames. Carrying on the *true* motion gives 0.299.
  `w17` not told the gap reaches 82% of that, V-JEPA 2.1 54%.
- **Not all of that is the method.** Of the 0.084 that `w17` is over V-JEPA 2.1, about 0.05 comes with any training on these
  videos (`w9`). The method keeps the skill where the gap changes: at 1 frame 0.243 for 0.168.
- **Whether more than 0.299 can be had is open.** LeVJEPA told the gap is over it by 0.022 [-0.007, 0.053]: not shown.
  Step 0 asks this first.
- **On DAVIS nothing works yet.** All encoders are between -0.07 and 0.04, where carrying on the true motion gives 0.205.
  (`w17` is not read there yet.)
- **The network of the test is small on purpose.** It sees one patch of one moment, and answers with a place. It is a
  reader and no model of the world. How far a real predictor gets, we have not asked.

**What is not new.** Read at the source on 2026-12-30:

| Work | What it has | What it leaves open |
|---|---|---|
| TAWM (Nhu et al., ICML 2025, 2506.08441) | the length of a step in seconds given to the world model; trained on a mix of step lengths, tested at many | its encoder takes one observation and is not told the time; simulators |
| DINO-world (2507.19468) | any later time asked for, in seconds, on frozen features | features of single frames |
| HWM (Zhang et al., CoRL 2026, 2604.03208) | a slow and a fast predictor that share one space of features; a real robot arm | states encoded one by one; no test at another frame rate found |
| H-JEPA (Zhang et al., 2610.06805) | levels trained together, each with longer steps and features of its own; no teacher | fixed steps for each level; frames encoded one by one; no controlled test at another frame rate found |

So neither "predict in seconds" nor "several levels" can be the claim. **What is open:** in all four, what the encoder
says of a moment holds no speed, because it saw one frame. The predictor has to find the speed again from several of them.

**That frame rates go wrong in practice** is reported in H-JEPA, appendix J.1: the robot videos of DROID were recorded at
15 frames a second and their files say 60, so that published models set to 4 frames a second run at 1.

## 3. The idea, and how it is the same one as in the paper

The paper: *what is said of a moment must not depend on the gap between the frames it was seen with.*
Here: *what is said of a later moment must not depend on the steps by which one gets there.*

    P(z, h1 + h2)  =  P( P(z, h1), h2 )        two short steps are one long step

**Why the encoder of the paper is needed for it.** If z holds a distance, then z depends on the gap it was seen with. The
same moment then has many z, the predictor would have to be told the gap of what it starts from and of what it aims at,
and the line above cannot hold. If z holds a speed, it is a state: it says how things are, and not how they were filmed.
This is an argument on paper. Step 2 below tests it.

The rule of two steps is known from models of flows and is no claim of ours. The claim to be tested is that it can be had
on the features of real video **only** when these do not depend on the gap.

## 4. The model

| Part | What | Why |
|---|---|---|
| State z | all tokens of the last moment, from a clip encoder that is told the times of its frames | holds look and speed |
| Predictor P(z, h) | a transformer over the tokens; h in seconds, given to every layer | one model for every h |
| h in training | drawn evenly in octaves from 1/24 s to 1 s, later to 8 s | short and long steps count alike |
| Loss 1 | P(z, h) against the encoder's own z at the later moment | the task |
| Loss 2 | two short steps against one long step | the rule above |
| Loss 3 | how the picture changes, as in the paper | against blur |
| Action a (step 4) | what the robot does during h, as a sequence with times | control |

**Two stages, and what each gives up.**
1. *The encoder stays as it is and only P learns.* Cheap, and nothing can collapse. Gives up: the encoder does not get
   better by it.
2. *Both learn, from LeVJEPA, kept from collapse by SIGReg alone.* No teacher, no frozen copy, no stopped gradient. Gives
   up: the comparison with the released encoder is no longer clean. Only if stage 1 works.

**Two levels.** Fast: h up to 1 s, every patch. Slow: h from 1 to 8 s, on a few tokens that sum up a scene. First the same P
for both. Levels of their own only if one P is worse at both ends.

## 5. Order of work: each step can end it

| Step | Question | Goes on if |
|---|---|---|
| 0 | How much can be foreseen at all? The reader of the test, given all patches and the moments before, on encoders we have | it beats carrying on the true motion (0.299) clearly on RoboTAP, and is over 0 on DAVIS |
| 1 | Does a P that is told h beat a P of fixed steps, and content moved by hand (`STATE_AND_STEP_DESIGN.md`, section 23)? | it beats both, for h up to 1 s |
| 2 | Trained at one frame rate, used at others: does it hold with our encoder and fail with the released one? **The main result** | it holds with ours, and the released one told the gap does not do as well |
| 3 | One P for short and long steps, against two levels | whichever is better is kept |
| 4 | With actions, on robot video: trained at one frame rate, planned with at another | - |
| 5 | A memory for every object: foretold, compared with what is seen, put right | - |

Step 2 has the rival that the paper has: an encoder trained as long without our loss, its predictor told the gap. From
V-JEPA 2.1 that rival is level with ours or a little ahead (0.256 for 0.246, one run each). On LeVJEPA that rival is
strong (0.321 against 0.307 for D10). If it wins again, that is said, and steps 4 and 5 are built on it.

## 6. Traps known before building

- **Blur.** The future is not fixed, and a mean of futures is no future. It grows with h. Read: how much of the motion is left
  in P(z, h), beside the error.
- **Two steps that agree because both say nothing.** Loss 2 alone is met by a P that never moves anything. It is always read
  beside loss 1 and beside "nothing moves".
- **Speed that is had by hand.** Adding a velocity to a simple memory by hand gave +0.027 on DAVIS and +0.002 on RoboTAP
  (protocol §11a, 2026-12-28, 138). The step has to be learned.
- **Frame rates of data sets.** Taken from the times of recording, never from the tag of the file (DROID, above).
- **More training as the reason.** Every gain is read against the same training without the part in question.
- **Slow things win.** Over long steps a predictor is best served by features that hardly change. Read: speed from P(z, h).

## 7. What this cannot show

- Speed here is in pixels a second in the picture, not metres. A moving camera moves everything.
- Steps 0 to 3 are video only. Nothing about robots is claimed before step 4.
- Costs are not known. Step 0 is timed first, and the rest is planned from that.

## 8. When

Not before the ICWM paper is uploaded (planned for 6 January 2027). No arm of the paper is changed for it.
Still to be read first: H-JEPA and HWM in full, and what has come out since.
