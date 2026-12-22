# Proposal: parameter ranges narrowed without data

Status: proposal of 2026-12-22, nothing implemented.
It needs a decision before any code.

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
The lost draws went from 7-11 of 16 to 0, the plan passed the gate, and the real balloon burst at about 1.146.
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
This would have refused the Balloons seed 1 plan if the data test had kept a burst height near 1.146.

### C. Only data narrow a range

The belief always draws from the reference range, weighted by the data.
A hand edit can widen a range and never narrow it.
Cost: none per rehearsal.
Risk: absurd first ranges stay for ever, and a correct measurement outside the fit cannot be used.

## Recommendation

Option B, with the widest earlier range as reference and the data test deciding what remains.
It leaves correct narrowing alone and keeps the losing worlds in the gate.
It changes what the gate accepts, so runs before and after it are not comparable.
