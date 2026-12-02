# The continual protocol: an overview for collaborators

This overview includes early results and implementation notes from September 2026.
For result selection, use the [results index](../uncertainty-results/INDEX.md); for the shared request executor, see the [interaction driver](interaction-driver.md).

Draft of 2026-09-04, updated the same evening with the changes listed at the end.
This is the short version.
The full design, with the reasoning behind each choice, is `docs/protocol/design.md`.

## In one paragraph

The paper's main table moves from the phased explore, learn, test loop to a continual protocol modelled on ARC-AGI-3.
An agent is dropped into one environment and plays its tasks in order, as levels, in one continuous run.
The protocol charges for exactly one thing: a low-level environment step.
A reset costs one step and is counted separately; the prompt tells the agent to treat it as very expensive.
Everything the agent does off-line is free: rollouts in its learned model, parameter fits, predicate and operator synthesis, code, and its own reasoning.
Each run produces a scorecard of base metrics: levels won, steps and resets per level, and the steps before the first win.
We record everything and choose how to aggregate later.

## Why change

In the phased loop the schedule was ours: fixed explore episodes, then a learning phase, then test episodes, with fixed budgets.
The agent never chose when to gather data, when to learn, and when to act.
In the continual protocol the agent decides.
Data is costly, resets are costly, and what it learns carries across tasks.
An agent that learns a model and tests its hypotheses in the model should spend fewer real steps than one that probes the real environment, and the scorecard makes that visible.

The reference is ARC-AGI-3 (docs.arcprize.org): environments with levels, one primitive action, `RESET` counted, episode states `NOT_FINISHED`, `WIN` and `GAME_OVER`, a scorecard and a recording per run.
We do not adopt its score formula, its cap, or its human baseline.

## The protocol

Levels.
An environment's levels are its random train tasks followed by its test tasks, in the order the environment generates them.
There is no difficulty ordering and no weighting by position.
Levels are sequential: the next level starts after a win, and the transition is free.
Train and test levels are played alike and every level is recorded.
The one difference is that a test level is one shot: it has no resets (`continual_allow_test_resets`, off by default), so a `GAME_OVER` there loses the level.

Actions.
The unit of account is one `env.step` call.
A reset counts as one step and as one reset.
The prompt tells the agent that the reset count is a headline result and that a reset is a last resort, never a retry button; the protocol itself does not price it higher, for now.
Skills (`Pick`, `Place`, `Push`, `Wait`, `MoveTo` and the rest of the option library) are not part of the protocol.
They are an agent-side library that runs `env.step` until the controller terminates, and their steps are charged like any other.
Our agent is offered the library; some baselines get only the primitive action space.
The vocabulary follows Kaelbling and Lozano-Pérez (2025): a skill is a parameterised closed-loop controller, a plan is a sequence of skill invocations with parameter values, a skeleton is the same with the parameters unbound.

Winning and losing.
`WIN` is the environment evaluator's certified success, not the goal atoms alone.
In domino, for example, the goal atoms can hold after an illegitimate topple, and the evaluator rejects the episode.
`GAME_OVER` comes from an environment failure, a rejected episode, or an irrecoverable state, and only a reset is valid after it on a level with resets.
Episodes have no step horizon: the pooled step cap is the only step budget.
Test levels have no resets by default (`continual_allow_test_resets`), so a `GAME_OVER` there loses the level and ends the run.
A failed skill is not `GAME_OVER`; its steps count and the episode continues.

Caps.
A run has a pooled step allowance so that early learning is amortised across levels: 5000 steps per level for boil, fan, domino and busyboard, 10000 for bridge, plus a 48 hour wall-clock cap.
These are guards against runaway runs, not scoring terms.
No skipping: a level that is never won ends the run, and later levels are recorded as not attempted.

## What is recorded

Per level: whether it was won and at which step, or lost (a `GAME_OVER` with no reset available), steps, resets, skill invocations and how many failed, game overs with their reasons, divergences between the agent's annotated expectations and what happened, wall clock split into environment and sandbox time, sandbox counts (rollouts, fits, learning sessions, sessions, turns, LLM cost), and the steps and resets before the first win.
Recovery bookkeeping (preemptions, resumes, downtime, harness resets) is kept apart from the agent's own counts.
Per run: levels completed, the totals, and the end reason (all levels won, a level lost or never won, step cap, wall-clock cap, the agent ended it, or a crash).

On disk, a run is one directory, `logs/<approach>/<experiment id>/seed<k>/run_<launch stamp>/`, the launch's log directory.
It holds the scorecard (`scorecard.json`, rewritten after every skill invocation and reset), one recording per level at `L<k>/` (every primitive step in `actions.jsonl`, an index with one line per skill invocation, reset, resume, win and game over in `index.jsonl`, the episodes, a checkpoint, and a render per event), the agent's own material in `agent/` (the system prompt, one transcript per session, and its sandbox with the journal, attempts record, data and images), and the launch's `info.log` and `debug.log`.
A launch that resumes a run (`--auto_resume` after a preemption) continues in the same directory; any other launch is a new run directory, so earlier runs of an experiment stay in place and the viewer lists them all.
With `continual_make_video` on (the launcher config sets it), a run that ends writes `run.mp4` into its directory: its recorded actions replayed through the env, with a panel beside the render naming the level and goal, the skill running and the agent's note for it, the steps used against the cap, the resets and the episode state.
`python scripts/continual_video.py --run_dir <the run's directory>` builds the same video for a finished run.
Any aggregate can be recomputed from these files.
The figure we expect to show is the cumulative steps versus levels won curve.

## The arms

- `oracle`: the ground-truth planner under the same protocol; the reference column, not a normaliser.
- `random_primitives`: uniformly random low-level actions.
- `random_skills`: random skill invocations with random parameters.
- `agent_continual`: our agent, using the C1 learner (hybrid simulator synthesis, parameter fit, predicate invention).
  It plays the run as one conversation (the harness sends one message per level; the SDK auto-compacts the context, and the journal is the durable memory), with tools `env_observe`, `env_step`, `env_reset`, `give_up`, `skills_list`, `skills_invoke`, `skills_execute_plan` and `run_python`.
  Every observation carries the object features, the atoms in its predicate vocabulary, and a render it can look at.
  It starts with no predicates: the goal is its natural-language description, and the predicates it invents as it learns are the only atoms it sees.
  There is no separate learning session: the same conversation that acts also writes `simulator.py` and `predicates.py`, fits them with `sim.fit`, and validates plans with `sim.run` / `sim.refine`, all in `run_python`.
  The `sim` probe reads the current files, so an edit is live on the next call; the prompt asks the agent to model early and often, reading the data before it acts and validating a plan in the model before spending real steps.
- `agent_continual_direct`: the Direct agent (the model-free baseline), the same agent with the env and skill tools, the sandbox and the journal only: no belief model, no `sim`, no `run_python` and no learning session.
  It starts with no predicates too and invents none, so it never sees an atom; the observation is the object features and a render, and the goal is its description.
  Its own code in the sandbox reads the recorded data; what it cannot read off the data it learns from the environment at the price of steps.
- Planned: a primitive-only agent and a fixed-schedule level player that reproduces the phased loop inside the protocol.

Preemption is handled: a requeued job replays the recorded actions to verify the environment state, reopens the agent's chat session by id, and books any lost progress separately from the agent's counts.

## First results

Boil, seed 0, two levels (one train task, then one test task), 2026-09-04.

| arm | levels won | steps per level | resets | active time | LLM cost |
|---|---|---|---|---|---|
| oracle | 2 / 2 | 217, 217 | 0 | 33 s | 0 |
| random primitives | 0 / 2 | 10000 (cap) | 19 | 2 min | 0 |
| random skills | 0 / 2 | 10000 (cap) | 19 | 10 min | 0 |
| agent | 2 / 2 | 2127, 374 | 5 | 55 min | $24.66 |

The agent won level 1 after 2127 steps and 5 resets, in one session of 129 turns and 85 skill invocations.
It never asked for a learning session and ran no rollout in a model.
Instead it probed the real environment: it measured the fill rate, found the volume cap, found that any spill is fatal, and wrote an exact recipe into its journal.
On level 2 it read the recorded data, confirmed the same recipe applied, and replayed it in 374 steps with no reset.
That is a legitimate strategy under the protocol, and the numbers show its cost.
Whether the incentives should push harder towards learning a model is the first open question below.

### All five environments, seed 0

The same two-level setup on every environment, run on 2026-09-04 with the morning's prompt (nothing yet discouraged resets, and learning ran only between sessions).

| env | oracle steps per level | agent levels won | agent steps per level | resets | learning sessions | LLM cost | active time |
|---|---|---|---|---|---|---|---|
| boil | 217, 217 | 2 / 2 | 2127, 374 | 5 | 0 | $24.66 | 55 min |
| bridge | 714, 683 | 2 / 2 | 2833, 1108 | 3 | 1 | $16.92 | 108 min |
| busyboard | 175, 176 | 2 / 2 | 1470, 381 | 0 | 0 | $3.26 | 10 min |
| domino | 434, not won | 2 / 2 | 113, 258 | 0 | 1 | $7.41 | 81 min |
| fan | 136, 166 | 2 / 2 | 1659, 176 | 4 | 0 | $33.27 | 73 min |

The agent won every level.
The oracle lost domino's second level: its skeleton search timed out on every attempt, and the run was cancelled after 15 resets.
Two of the five agent runs learned a model.
On domino the learned simulator, after about 2500 free rollouts, produced the two-domino turn plan that won the second level on the first attempt; on bridge the simulator validated the plan's shape but its placement noise was too high to tune millimetres, so the agent measured those in the real environment.
The other three runs said why they skipped learning: boil found the dynamics "fully pinned by exact arithmetic derived from the trajectories", fan fitted its own kinematics from the data pickle, and busyboard pinned the lamp wiring with six single-toggle probes.
Under those prices, probing the real environment was cheaper than a learning session.
The LLM cost column counts play sessions only: the learning sessions of bridge ($19.63) and domino ($10.77) are not yet booked to the scorecard.

An audit of every transcript (all tool calls, including the Python the agents ran in their sandboxes) found no run reading environment source or anything outside its own sandbox.

## How to run and view

Launch (name the round; `--envs`, `--approaches` and `--seeds` pick a subset; each job requeues and resumes itself):

```bash
PYTHONPATH=. python scripts/engaging/launch.py -c empiric/benchmark.yaml --round r2 --envs balloons --partition mit_preemptable
```

Add `--accounts a,b` to spread the runs over several Claude accounts (one token file per account under `~/.claude-tokens/`, see `scripts/engaging/claude_accounts.py`); each seed picks an account when its job starts, a requeue may pick another, and the scorecard records every account the run used, in order (`claude_accounts`).

View:

```bash
python scripts/continual_viewer.py --port 25152
```

The index at `http://127.0.0.1:25152/` lists every run, grouped by agent or by environment, with a filter.
Each table is one experiment id and each row one run, named by start stamp and seed, with buttons to copy the recording path, pause the run (cancel its job; a relaunch with `--auto_resume` continues it) and delete it.
A run page has a left menu: overview, the run's replay, its video when one exists, each level's entry into it and its event list, the agent's rounds, and every file of the recording (the system prompt, the transcripts, the sandbox's journal and data, each level's index and renders).
The replay plays the whole run as one continuous sequence, one frame per recorded event: the render, the action, the agent's reasoning that led to it, the tool call and its result, and the atoms that changed, with keyboard control.
Levels are bands above the slider and resets, resumes, wins and game overs are ticks below it; clicking either jumps there.
A lost level shows with a red cross wherever the viewer names a level's state.

Aggregate a set of scorecards into `runs.csv`, `levels.csv` and `summary.md`:

```bash
python scripts/aggregate_scorecards.py
```

## What changed on 2026-09-04

After the first five-environment results, four decisions landed the same evening; none of the results above were run under them.

- Test levels have no resets (`continual_allow_test_resets`, off by default).
  A test level is one shot: `env_reset` is refused there without a charge, a `GAME_OVER` loses the level, and under the no-skipping rule the run ends with reason `level_lost`.
- The prompt tells the agent to treat a reset as very expensive: the reset count is a headline result, and a reset is a last resort, never a retry button.
  The protocol still charges one step per reset; a higher price stays an option.
- The model-free baseline exists: `agent_continual_direct`, the same agent with the env and skill tools, the sandbox and the journal, and no belief model, `sim`, `run_python` or learning session.
  Both agent arms share one play loop.
- Solve and learn are one conversation: the model-based arm's rounds carry the model workbench (`run_python` with `sim`, `sim.fit`, `sim.residuals`, `sim.run`, `sim.refine`), so the agent models and acts in the same context instead of a separate learning session; the two prompts are merged into one.
- Both agent arms start with no predicates (the runs above gave the model-based arm `Holding`); the allowlist `agent_sim_learn_kept_predicates_names` can hand either arm env predicates, and `["none"]` spells the empty vocabulary explicitly.
- `sim.reset(current=True)` starts a rollout from the last real observation instead of the level's initial state, and the query now says what `sim` is before the first learning session: the base simulator, the visible physics with the hidden mechanisms stripped.

Open with these: the `--auto_resume` relaunch of the five agent runs and the oracle, and a relaunch of the model-free arm alongside them.

## Open questions

1. Aggregation: which number goes in the table (levels won, steps before the first win, the curve, a reset-weighted cost).
2. Cost pressure: in the first runs a reset cost one step, observation is free, and a failed skill costs only its steps, so probing the real environment was cheaper than learning a model on three of five environments.
   The prompt now discourages resets and learning runs inside the session; a reset price above one step and tighter caps derived from the oracle's step counts remain options.
3. A lost test level ends the run, so with the paper's five test tasks per seed one loss forfeits the rest as not attempted; advancing past a lost test level instead is a small change if per-task test results are wanted.
4. Learning-session LLM cost is not booked to the scorecard (only play sessions are); the table's cost column undercounts the runs that learned.
5. Level lists: every environment currently has one train and one test level; the paper needs the full lists.
6. The remaining arms: a primitive-only agent and the fixed-schedule level player.
7. The transcripts carry the agent's text but not its thinking blocks; the viewer shows thinking when the SDK returns it.
