# Tools

Static protocol tools:

| Tool | Description |
| --- | --- |
| `env_observe` | The current observation: episode state, level and goal, the environment's atoms, your predicates' atoms, every object's features, current robot joint positions and action-space order, a render of the scene, and the ledger. Free. |
| `env_step` | Apply ONE primitive action: a low-level action vector of the environment's action space. Counts one step. An action that moves a joint farther than its max_change_per_step in the action space is refused, uncharged. |
| `env_reset` | Restart the current level from its initial state. Counts one step and one reset; a last resort, not a retry button (see the rules). The only valid action after GAME_OVER on a level with resets; on a level the observation marks 'no resets' (test levels by default) it is refused and GAME_OVER ends the level. |
| `give_up` | Give up: end the run for this environment and forfeit every remaining level. Takes effect when you stop. A last resort. Refused on a training level, which can always be reset. |
| `skills_list` | The skill library: typed signatures, parameter meanings and ranges, and the plan-line grammar. Free. |
| `skills_invoke` | Invoke ONE skill from one plan line and run it to termination. Counts the steps it took. Annotate the expected outcome with `-> {atoms}` so a divergence is recorded. |
| `skills_execute_plan` | Execute a plan: one skill per line, in order. Stops at a failed skill, at a divergence from an annotated expected outcome (unless stop_on_divergence is false), at WIN or at GAME_OVER. Counts the steps taken. |
| `evaluate_trajectory` | Score a state sequence that you predict with a level's reward model. Free. The sequence is a start state followed by your predicted states. `states` holds one entry per predicted state: {object_name: {feature: value}} for the features that change from the state before it, {} for no change. `start` picks the start state: `observation` (the default) is the latest observation, `episode` is the current episode's recorded states and skill labels up to that observation, `initial` is the level's initial state. `actions` is optional: one label per predicted state, ["Skill", ["object", ...], [param, ...]], or null for a transition you do not attribute to a skill. `path` names a JSON file in the sandbox holding {"states": [...], "actions": [...]} in place of the two arguments. `task_idx` indexes the levels reached so far and scores from that level's initial state; omit it for the current level. Returns {"reward", "solved", "note"}. The tool reads only the states you give it. A rule that depends on how the physics plays out from a state is not checked: the verdict then has solved false and no success bonus, and `note` says so. |

Tools attached per round:

(none)
