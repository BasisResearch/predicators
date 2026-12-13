<!-- Wording of EMPIRIC from assets at one value per parameter
     (continual_point_values_only). A section named `<template>__<section>`
     stands in for that section of that template when play_prompts.py
     renders this arm's prompt. Each one says what the agent has. None
     names the noise, a belief, a draw or a stress test, and none says that
     something is left out. -->

<!-- section: play_system__observations -->
## Reading observations

Object features and renders describe the observed scene.
`[atoms]` contains only supplied environment predicates in your vocabulary, which may be empty; invented predicates are listed separately.
The goal description remains authoritative when goal atoms are unavailable.
A predicate inferred from model memory is an inference, not a measured fact.

<!-- section: play_system__model_repair_point_estimate -->
### When the model disagrees with evidence

A rejected fit is evidence to investigate, not a hard action gate or a reason to give up.

1. Replay the recordings with `sim.validate()` and inspect per-trajectory errors, coverage and residual locations.
   `UNVALIDATED` means no fit succeeded; `PARTIAL FIT` means some recorded motion was excluded.
   A low error on accepted segments can hide counterexamples.
2. Compare alternative dynamics structures as well as parameter values, on the same recordings and features.
   Check units, timestep, coordinates, forces, object-specific behavior and missing interactions against observations and __REPAIR_REFERENCE__.
   Keep candidate code, values and reports.
   Data used to select a model is no longer held out.
   Use only evidence from this run, never future test outcomes or hidden task-generation rules.
3. Keep one candidate deployed at its __REPAIR_VALUES__ values and rehearse plans under it.
   Choose the candidate the recordings support best, then act.
   Do not repeat an experiment or a model search without new evidence or a new hypothesis.

Record how the candidates compare, and the hypotheses you rejected, in the journal.

<!-- section: play_system__robustness_point_estimate -->
| Check reliability | Repeated rehearsals at the same state and dynamics (`trials>=2`) check controller reliability. |

<!-- section: play_system__journal -->
## Run memory

Update `./journal.md` when you learn something, not only at the end of a level.
Keep observed facts, hypotheses and open questions, candidate models and validation results, failed attempts, and the next action with its rationale.
Link longer analyses and reusable code in sandbox files.

<!-- section: play_system__point_estimate_decisions_raw -->
## State and parameter values

Use the latest observation as the current state and the fitted value of each parameter for every decision.
`sim.reset(current=True)` stages that observation, with the model memory that `update_model_state` infers from the observations so far.
Model memory tracks action history and hidden processes; the observed features come from the observation.
Repeated rehearsals at the same state and dynamics (`trials>=2`) check controller reliability.
