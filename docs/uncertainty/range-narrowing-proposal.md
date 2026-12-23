# Proposal: parameter ranges narrowed without data

Status: option B is implemented behind the flag `belief_keep_cut_ranges`, which is off by default.
Turning it on changes what the test gate accepts, so that is still a decision.
See "What option B catches" at the end.

## The problem

The agent declares a range `[lo, hi]` for each parameter in `simulator.py`.
The belief draws only from that range.
The agent can edit the range at any time, so it can remove the draws that lose.
The harness does not compare a range with the range of an earlier version.
Only engine materials are protected: `get_physical_param_info` names a plausible range, and a narrower declared range is widened to it.
A parameter of a mechanism the agent invented has no such floor.

## Evidence from round es1

Balloons seed 1 declared a burst height `pop_z` and never recorded a burst.
It edited the range many times between levels and versions, from [0.95, 1.30] to [1.25, 1.45] at the end.
Its stated reason was that a lower burst height would make the level unwinnable.
The lost draws went from 7-11 of 16 to 0, the plan passed the gate, and the real balloon burst below the narrowed range.
The log has no warning about the range.

Narrowing is common and often correct.
A count over the model versions of nine runs finds between 3 and 21 edits per run that cut a range by more than 30%.
Many follow from a real measurement, so a ban on narrowing would be wrong.
The prompt also asks for it: "narrow the declared range to what the experiment shows".

## What a check must decide

1. Which range is the reference: the widest range that the parameter had in an earlier version, or a range fixed at its first fit.
2. When the recorded data exclude a value: for example, when the best fit with the parameter held there is worse by a set amount of log evidence.
3. What happens to a value that the data do not exclude.

A name is the only link between versions.
A renamed parameter, or one with a new meaning or unit, escapes the check or triggers it wrongly.
First ranges can be absurdly wide (one run started a fan force at [0.005, 50]), so the reference needs the data test of point 2.

## Options

### A. Report only

Each fit names every parameter whose range is narrower than its reference, the part cut off, and whether the data exclude it.
The rehearsal repeats the lines for values the data still allow.
Cost: a few fits with one parameter held, per narrowed parameter.
Risk: the agent can read the note and act anyway.

### B. Report, and rehearse the cut part

As A, and each rehearsal adds draws from the parts that the data still allow.
A lost draw among them counts for the "no lost draw" rule, and they do not count in the win share.
Cost: A, plus up to 50% more rehearsal time.
Risk: more refusals, and more runs that give up on a test level.
This would have refused the Balloons seed 1 plan if the data test had kept a burst height near the real one.

### C. Only data narrow a range

The belief always draws from the reference range, weighted by the data.
A hand edit can widen a range and never narrow it.
Cost: none per rehearsal.
Risk: absurd first ranges stay for ever, and a correct measurement outside the fit cannot be used.

## Recommendation

Option B, with the widest earlier range as reference and the data test deciding what remains.
It leaves correct narrowing alone and keeps the losing worlds in the gate.
It changes what the gate accepts, so runs before and after it are not comparable.

## What option B catches, and what it does not

The reference is the widest range that a parameter had in any version of the model that was loaded.
After each fit the harness tests eight values in each part that was cut off or left behind.
A value is excluded when the log-likelihood is lower by more than 2 around every point the belief holds, with the other parameters kept there.
Up to eight added draws (half of the 16) take values that are not excluded.
A lost added draw counts for the "no lost draw" rule, and no added draw counts in the win share.

It covers the Balloons seed 1 path, a range moved to values that no recording supports.
The first range of that run, [0.95, 1.30], held the real burst height.
The unit test repeats that history on a small model: the heights that a balloon passed unharmed are excluded, and the heights above them stay.

A replay of the real run gives the same result.
It used that run's recordings up to the losing request, its last model, and its fitted values.
To keep it short, only `pop_z` and the engine materials were fitted, with a reduced search and few line points.
The burst heights 1.12 to 1.23 stay allowed, and 0.97 to 1.08 are excluded.
The losing plan, without its conditions, then wins in 16 of 16 draws as it did in the run, and 4 of 8 added draws lose it (the ones with the lowest burst heights).
The gate refuses a plan with a lost added draw.

It does not catch these cases:

- A first range that never held the true value.
- A parameter that was renamed, or removed and written into the code as a number.
- A value that fits only when other parameters change too: the test keeps the others fixed, so it calls that value excluded.

Two rules could cover the first case.
One tries values beyond a declared end when the recordings do not change with the parameter there.
The other marks a threshold as unsupported until the recordings hold the event it describes, such as a burst.
Both are new decisions, and neither is implemented.
