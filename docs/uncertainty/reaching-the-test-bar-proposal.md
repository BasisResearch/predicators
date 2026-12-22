# Proposal: reaching the test bar when the belief is still wide

Status: decided on 2026-12-22 and implemented behind flags that are off by default.
The section "Decision" says what was built; the sections after it are the proposal as it was written.

## Decision: hold a won training level until a whole plan passes

An agent may win a training level with several short plans, as before.
The level then stays open until the agent has one plan that its own model carries from the level's start to the goal.

- **What must pass.** One rehearsal of a full plan from the start of the training level, with a win share of at least 0.9 and no lost draw.
  It may be another plan than the one that won.
- **What the agent may do while it is held.** It may reset the level, run experiments and refit, within the level's own step budget.
  An early release does not exist: neither half of the budget nor time ends the hold.
- **If it tries to stop.** The harness says what is missing and continues the agent, within the existing limits on rounds.
- **If the budget runs out.** The run ends with the reason "held after training win, no passing rehearsal".
  The training win keeps the step count at which it was reached.
- **After a stop and a resume.** The hold is still there.
  Passing rehearsals are kept in memory only, so the agent must rehearse once more after a restart.
- **Which arms.** Only arms that can rehearse are held.
  If the model does not load or fit, the refusal says so and says what to repair.
- **What is logged.** The steps, resets and wall-clock time spent in the hold.

The flag is `continual_training_whole_plan_check`.

A second flag, `continual_training_experiment_hint`, is a form of option 3 below.
After a rehearsal from the level's start, the harness looks for declared parameters that the recordings have hardly narrowed.
It rolls the plan at the low end and at the high end of each such parameter, one parameter at a time, for at most eight parameters.
It names the ones that change the outcome and advises the agent to measure them.
When the check failed, it proposes to run the plan or its first lines for real, fit again and rehearse again.
When the check passed, it only says that the test level may be less forgiving, and the agent may go on.
It cannot see a mechanism that the model lacks.
It says nothing about the test level.

The hold does not close every gap.
A plan can still pass after tuning alone, with no new data, as Domino seed 2 shows.
No run has used the hold yet, so its effect on the test levels is not measured.

The earlier version of option 2, which blocked the win itself, was dropped.
It is kept on the local branch `empiric-es1-dropped-win-gates`.

## The problem

In round es1 three runs won their training level and gave up on the test level: Fan seeds 1 and 2, and Domino seed 2.
No plan passed the test gate (win share 0.75, no lost draw).
Each agent wrote the same reason: more data could narrow the belief, more data needs motion, and the gate refuses motion.

| Run | Training win at step | Steps used on test (all Wait) | Best test win share with no lost draw | Best test win share at all |
| --- | --- | --- | --- | --- |
| Fan 1 | 1105 | 225 | 0 (motion plans) | 0.56, 3 lost |
| Fan 2 | 655 | 120 | 0.50 | 0.56, 1 lost |
| Domino 2 | 296 | 162 | 0.62 | 0.81, 3 lost |

The table counts rehearsals of 16 draws from the live observation.
A run may use 10000 steps.
All three left training with more than 85% of them unused.
Round es1 ran before the training rules (`continual_training_ready_gate`) existed.

## Would the training rules have held them on training?

The rules hold a run until it has used 50% of its steps, here 5000.
All three wins came long before that, so the cut-off would not have released them.

**Domino 2: yes, for the plan it ran.**
Its last training rehearsals won in 0.75 to 0.81 of the draws, and the rule asks for 0.9.
No rehearsal from its live observation reached 0.9.
But its best full plan went from 0.31 to 0.88 over 80 rehearsals, partly by tuning the push and with no recorded push in the data.
So more tuning could have reached 0.9 without more knowledge.
It had no fitted model before the win; its first fit came after it.

**Fan 1 and Fan 2: partly, and not reliably.**
Neither run rehearsed the plan that won training.
Both had a fitted model by then, so each motion request would have needed a rehearsal.
What win share that rehearsal would have shown is not known.
It needs the belief of that moment, which means a fit of 800 to 2500 seconds on a pod.

The rules also have a gap, read from the code of `_unready`.
A plan that no draw wins passes as an experiment.
A request of Wait lines alone always passes.
So an agent can rehearse and run only the last push, which wins in no draw because the ball still rolls, and then win with a Wait.
Both Fan runs won training during a Wait that followed a push.

A second limit is what the number measures.
The rehearsal starts from the current state, so it scores the rest of the plan and not the whole plan.
After most of the work is done, 0.9 says little about a full plan on a new level.
In Domino 2 this made no difference: 0.75 to 0.81 for the last push and wait, 0.88 for the best full plan.
In Fan it can, because each short push and wait is a request of its own.

## Could training experiments have identified what the test needed?

**Fan 1: likely yes for the wind field.**
The four fans stand at the same poses on both levels.
The test plan moves the ball along y at x of about 0.56, from y 1.51 to 1.88.
On training the ball moved along y only at x of about 1.01.
The training platform and ramp cover x 0.56 as well, so the same column of air could have been measured there.
The agent's own notes say that `fan_width` and `fan_range` were not identified.
Training cannot show the short second ramp and the gap after it, because it has neither.

**Fan 2: likely yes for the switch, partly for the friction.**
Among the draws of its best plan, a high `switch_on_threshold` goes with failure (AUC 0.14, winning median 0.62, failing median 0.76).
Partial presses of a switch at a few depths measure that threshold, and training allows them.
The agent names a second cause: rolling friction and drag spread the ball's stop by 4 cm, as wide as the target window.
More coasts of different lengths on training would narrow those two, if both levels use the same surface material.
I did not check that.

**Domino 2: not shown.**
The needed parameter is the friction between domino and table, with a 68% interval of [0.02, 0.29].
Training gave one push of one straight chain.
Training allows resets, so the agent could push the green domino several times: alone, with different strokes, and with a blue domino at different gaps.
Those runs would show sliding against tipping, which is what this friction decides.
The level lets no other domino be pushed, so no turn is needed for this test, but a turn on training would be the direct evidence.
Whether the interval would become narrow enough is an open question, and the two Domino seeds that won do not answer it.

On the test level of Domino no safe experiment exists.
Only the green domino may be pushed, and that push is the attempt.

A cheap check exists for all three: simulate the candidate experiment at each draw of the recorded belief, refit on the result, and measure how much the interval shrinks.
It needs a fit per run, so I did not run it here.

## Options

### 1. Keep the training rules as they are

Cost: none.
Risk: the gap above, and a win share that covers only the last lines.
Fan would probably fail in the same way in some seeds.

### 2. Close the gap and score the whole plan

A push whose scene still moves at the end of its rehearsal counts with the Wait that follows it.
The 0.9 is measured on the full training plan from the level's start state, in simulation, and not on its last lines.
Cost: one more rehearsal of the full plan before the win, a few minutes.
Risk: a full plan is harder than its last lines, so some runs will need more steps, or will wait until the 50% cut-off.
An agent that corrects its course after each observation is judged as if it did not, unless it writes the plan as a plan function.

### 3. Recommend an informative experiment before the winning plan

When a training plan is refused, the harness names the parameters that separate its winning draws from its failing draws.
It also names the ones whose interval is still as wide as the declared range.
It asks for a short experiment that separates them, with a different start or stroke from the recorded ones.
Cost: 100 to 500 real steps and one or two refits per experiment, at 800 to 2500 seconds each in Fan.
Risk: 16 draws and 8 to 20 parameters give chance leads, so the note must say how weak a lead is.
It helps only with a parameter that matters on training too: the harness does not know the test level and must not hint at it.

### 4. Allow information-gathering motion on test when no draw loses

A motion request passes with a win share below 0.75 when no draw loses, and when the agent states what it measures.
Fan 2 had 41 such rehearsals and Domino 2 had 16, against 7 for Fan 1.
Cost: real test steps, a refit after each, and a comparison with es1 that no longer holds.
Risks:

- No lost draw in 16 still allows a real loss rate of up to 17% (95% bound), and only if the model is right.
- Balloons seed 1 had no lost draw and lost for real, because its model was wrong.
- A state can be hopeless and not lost: a ball at rest in the Fan gap cannot be moved again.
  The rule would also need "the level can still be won from the end state" in most draws.
- In Domino the first push is the attempt, so the option becomes a lower win bar there.

This changes the gate, so it is a decision for Yichao and not a fix.

### 5. Let the agent go back to training from the test level

This would give the data directly.
It changes the evaluation protocol, so I list it only for completeness.

## Recommendation

Options 2 and 3 together, then one round on the three seeds before anything else.
Option 2 alone is not enough, because tuning can raise a win share without data.
They leave the bars, the goal text and the protocol alone, and they use the steps that these runs left unused.
Before that round, run the cheap check above on the Domino belief: if no training experiment narrows the friction, option 3 cannot help there.
Consider option 4 only if Fan still stops at the gate with no lost draw.
