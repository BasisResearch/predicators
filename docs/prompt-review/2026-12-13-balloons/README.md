# Prompt review of the nine paper arms, 2026-12-13

One review folder for each of the nine arms of the EMPIRIC benchmark (`scripts/configs/empiric/benchmark.yaml`), rendered on Balloons at seed 0 from the tree of the prompt cleanup (master `44188ab21` plus that change).
This set replaces the copies of [2026-12-12](../2026-12-12-balloons/README.md), which show the prompts before the cleanup.

## What the cleanup changed

- The prompts of EMPIRIC, its three ablations and Oracle dynamics name no object, event or mechanism of a benchmark domain as an example.
- The same five prompts are shorter: repeated sentences and long explanations are gone, and every rule, number and API name stays.
- The "EMPIRIC from assets" section has three sub-headings: "Model form", "Predictions are hypotheses" and "New levels and steps that cannot be undone".
- The EMPIRIC section again holds the two sentences on testing a model's structure that the two model-writing ablations already had.
- The EMPIRIC section said that rehearsal samples an undeclared engine material.
  The API reference and the code say that no draw varies it, and the section now says the same.
- The system prompts of Direct, Direct + scene, Direct + base simulator and WorldCoder are the same as on 2026-12-12, byte for byte.

## Layout

Each folder holds everything the agent receives at the start of a run.
Each part is one file, numbered in the order the harness assembles the text, and the folder's `README.md` links them:

1. `1_system_prompt.md`: the full system prompt, with the sandbox suffix that the local sandbox session appends.
2. `2_sandbox_claude_md.md`: the sandbox `CLAUDE.md` written into the agent's working directory.
3. `3_reference_files.md`: the reference files copied under `./reference/`.
4. `4_tools.md`: the MCP tools with the descriptions the agent sees: the static protocol tools, then the tools attached per round.
5. `5_round_1_query.md`: the first-round query, with the real level, ledger, noisy observation, model status and the skill, predicate and type vocabulary.
6. `6_round_2_query.md`: the continuation query after one zero action.

The copies come from `scripts/dump_continual_arm_prompts.py`.
The script builds the real approach and environment, plays two scripted conversation rounds (one zero action, then a give-up) and records the text.
It sends nothing to a model.

Regenerate eight of the nine folders with:

```bash
python -m scripts.dump_continual_arm_prompts --config empiric/benchmark.yaml --domain balloons --out docs/prompt-review/2026-12-13-balloons
```

Direct and Direct + scene share one approach name, so the script writes one folder for both and keeps Direct.
Render Direct + scene on its own and rename the folder:

```bash
python -m scripts.dump_continual_arm_prompts --config empiric/benchmark.yaml --domain balloons --approaches direct_scene_opus --out /tmp/direct_scene
```

```bash
cp -r /tmp/direct_scene/agent_continual_direct docs/prompt-review/2026-12-13-balloons/agent_continual_direct_scene
```

The same commands with another `--domain` (`boil`, `bridge`, `fan`, `domino_high_friction_turn`) render the other benchmark settings.
In these copies the reference file sources are written relative to the repository root.

## Arms

| Paper name | Config key | Folder | What the prompt says the agent can do |
| --- | --- | --- | --- |
| EMPIRIC | `from_assets_opus` | [agent_continual_from_assets/](agent_continual_from_assets/README.md) | Write `simulator.py` as a `SceneBase` subclass from the engine wrapper, the scene manifest and the asset files. Declare uncertain constants; the harness fits them, keeps a belief and rehearses plans under uncertainty. |
| No harness fitting | `from_assets_declared_opus` | [agent_continual_from_assets_declared/](agent_continual_from_assets_declared/README.md) | The same model writing. The harness fits nothing: declared values deploy as written, and belief handling and rehearsal run on the declarations. |
| No explicit uncertainty | `from_assets_point_opus` | [agent_continual_from_assets_point/](agent_continual_from_assets_point/README.md) | The same model writing and fitting. The prompt declares no observation noise, and every rollout runs one value for each parameter from the latest observation. |
| No learning | `from_assets_scene_opus` | [agent_continual_from_assets_scene/](agent_continual_from_assets_scene/README.md) | A supplied simulator of the scene as loaded from the manifest and assets, with no mechanism code. The agent rehearses in it and writes no model. |
| Direct | `direct_opus` | [agent_continual_direct/](agent_continual_direct/README.md) | Act with the skill library and analyze recordings in the sandbox. No simulator and no `run_python` workbench. |
| Direct + scene | `direct_scene_opus` | [agent_continual_direct_scene/](agent_continual_direct_scene/README.md) | Direct, plus the scene manifest, the per-level scene files and the URDF and mesh files as read-only references. |
| Direct + base simulator | `direct_base_sim_opus` | [agent_continual_direct_base_sim/](agent_continual_direct_base_sim/README.md) | Direct with the scene files, plus a supplied `sim` built from the manifest and assets with no hidden mechanism. `sim.run` predicts a plan and `sim.params` lists the physical values. |
| WorldCoder (adapted) | `standalone_opus` | [agent_continual_program_world_model/](agent_continual_program_world_model/README.md) | Write `world_model.py`, a standalone program over skill transitions, with the scene files as references. `sim.score` scores it on recordings and `sim.run` predicts a plan once through it. |
| Oracle dynamics (reference) | `oracle_dynamics_opus` | [agent_continual_oracle_dynamics/](agent_continual_oracle_dynamics/README.md) | A supplied simulator with the true mechanisms and parameter values, fixed for the run and closed as source. The agent rehearses, plans and writes predicates only. |

## What differs between the arms

- The identity line has four forms: the three Direct arms and WorldCoder share one, EMPIRIC and its two model-writing ablations share one, and No learning and Oracle dynamics each have their own.
- EMPIRIC and its two model-writing ablations carry the section "EMPIRIC from assets", a decision workflow, the model workbench table and the model API reference.
  One sentence of that section states the arm: the harness fits and keeps a belief (EMPIRIC), runs on the declared values (No harness fitting), or runs one value for each parameter (No explicit uncertainty).
- No explicit uncertainty has no "Observation noise" section and closes with "State and parameter values".
- No learning replaces the model sections with "The simulator" and "Simulator workbench".
- Direct + base simulator adds "Supplied base simulator" to the Direct prompt.
- Direct + scene, Direct + base simulator and WorldCoder list the scene files in a "Scene files" section.
  That section says the engine package is importable in the sandbox.
- Direct has no reference files.
  Oracle dynamics has only `reference/skills.md`.
  The other seven arms receive the scene manifest, the level scene file and the 53 URDF and mesh files.
  The four from-assets arms and Direct + base simulator receive the engine wrapper sources as well (`reference/base_sim/`).
- The sandbox `CLAUDE.md` and the static protocol tools are shared.

## What differs between the arms

- The identity line has four forms: the three Direct arms and WorldCoder share one, EMPIRIC and its two model-writing ablations share one, and No learning and Oracle dynamics each have their own.
- EMPIRIC and its two model-writing ablations carry the section "EMPIRIC from assets", a decision workflow, the model workbench table and the model API reference.
  One sentence of that section states the arm: the harness fits and keeps a belief (EMPIRIC), runs on the declared values (No harness fitting), or runs one value for each parameter (No explicit uncertainty).
- No explicit uncertainty has no "Observation noise" section and closes with "State and parameter values".
- No learning replaces the model sections with "The simulator" and "Simulator workbench".
- Direct + base simulator adds "Supplied base simulator" to the Direct prompt.
- Direct + scene, Direct + base simulator and WorldCoder list the scene files in a "Scene files" section.
  That section says the engine package is importable in the sandbox.
- Direct has no reference files.
  Oracle dynamics has only `reference/skills.md`.
  The other seven arms receive the scene manifest, the level scene file and the 53 URDF and mesh files.
  The four from-assets arms and Direct + base simulator receive the engine wrapper sources as well (`reference/base_sim/`).
- The sandbox `CLAUDE.md` and the static protocol tools are shared.

## Size

Word counts of the rendered text, Balloons seed 0.
The first column gives the system prompt of the 2026-12-12 set.

| Folder | System prompt before | System prompt | Round 1 query | Round 2 query |
| --- | ---: | ---: | ---: | ---: |
| `agent_continual_from_assets` | 6457 | 5491 | 648 | 486 |
| `agent_continual_from_assets_declared` | 6492 | 5540 | 655 | 493 |
| `agent_continual_from_assets_point` | 5087 | 4306 | 543 | 381 |
| `agent_continual_from_assets_scene` | 2597 | 2579 | 607 | 445 |
| `agent_continual_direct` | 1256 | 1256 | 508 | 346 |
| `agent_continual_direct_scene` | 1356 | 1356 | 508 | 346 |
| `agent_continual_direct_base_sim` | 1566 | 1566 | 508 | 346 |
| `agent_continual_program_world_model` | 1650 | 1650 | 534 | 372 |
| `agent_continual_oracle_dynamics` | 2522 | 2416 | 618 | 456 |
