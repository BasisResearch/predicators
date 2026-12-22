"""The settings that define each arm of the EMPIRIC benchmark.

An arm is one registered approach with the settings below. The settings
loader applies an arm's table when a run names its approach
(``GlobalSettings.get_arg_specific_settings``), under any flag the
command line gives. So a launch config names the approach, and this
module says what the arm is.

The tables are composed from named groups: an arm reads as the list of
what it has. A group holds only the values that differ from the
defaults in ``settings.py``.

This module holds plain data and imports nothing. The sandbox's python
may not import it, so nothing an agent can read from its sandbox names
what another arm has.
"""
from typing import Any, Dict

Settings = Dict[str, Any]

# The joint belief (docs/uncertainty/principled-belief.md): K joint draws
# for rehearsal, monitoring and experiment scoring. The prior stays at its
# declared centre, and explainable segments are pooled. Every arm starts
# from it; an arm without a belief turns its parts off below.
JOINT_BELIEF: Settings = {
    "belief_joint_draws": 16,
    "continual_uncertainty_decisions": True,
    "continual_belief_frame": True,
    "agent_explorer_info_seeking": True,
    "agent_explorer_info_seeking_adaptive": True,
    "agent_explorer_info_seeking_noise_aware": True,
    "agent_model_repair": True,
    "code_sim_learning_interval_belief": True,
    "code_sim_learning_rollout_noise_filter": True,
    "code_sim_learning_rollout_min_posterior_width": 0.1,
    "code_sim_learning_rollout_consistency_factor": 0.0,
    "code_sim_learning_fit_evidence": True,
}

# Decisions that wait for a rehearsal on the joint draws.
REHEARSED_DECISIONS: Settings = {
    # A test-level step waits for a rehearsal of the plan on the joint
    # belief from the observation.
    "continual_rehearsal_gate": True,
    # That step also waits until the agent has been shown its rehearsal's
    # notes: agents often print only a report's first line or the fields
    # they parse.
    "continual_rehearsal_notes_gate": True,
    # A test-level plan with a lost draw waits for a safer plan, a repair
    # or more data, and a new plan starts from rest, not from a speed
    # read off noisy frames.
    "continual_rehearsal_safe_plan": True,
    "continual_rehearsal_still_start": True,
    # A rehearsal scores its rollout at the point estimate, where the
    # planning model runs, as it scores a draw, and says when that
    # rollout loses, or solves, where no draw does.
    "continual_rehearsal_mean_verdict": True,
    # On a test level the agent acts on the rehearsed plan with the
    # highest P-hat; cost only breaks ties.
    "continual_rehearsal_win_first": True,
    # A request whose outcome lies outside its rehearsal's draws is
    # reported, and it widens a fitted belief.
    "continual_predictive_check": True,
    # A rehearsal counts the failing draws that end the episode in
    # GAME_OVER, and the draws that stopped at a failed skill.
    "continual_rehearsal_game_over": True,
    # A resting body's position averages every frame since it last moved,
    # up to 64, so a rehearsal draws it about as tightly as the frames
    # allow. Under the 8-frame default its spread stays at a third of the
    # noise however long it rests.
    "continual_belief_window": 64,
    # A reached level's initial state is the pooled belief over every
    # episode's opening frames, not episode zero's first noisy frame.
    "continual_pooled_level_init": True,
    # After a reset of a training level it has not won, a skill request
    # waits for a rehearsal, as on a test level.
    "continual_practise_after_reset": True,
    # At set points a skill request waits for a record of the belief the
    # step leans on, its direct tests, a rival and a separating
    # experiment.
    "continual_claim_check": True,
}

# Checks of a model the agent writes against the real steps (the losses
# of rounds bal2 and fc1: a model that could not run the plan, and a model
# whose memory held half of a glued beam).
MODEL_CHECKS: Settings = {
    # A test-level plan that most draws could not run to its end waits
    # for a model that runs it, or for another plan.
    "continual_rehearsal_runnable_plan": True,
    # A real Wait the agent did not rehearse is rehearsed by the harness,
    # so the predictive check also covers a scene the robot only watches.
    "continual_wait_check": True,
    # After a real step that no parameter value explains, a test-level
    # motion waits for a change of the model.
    "continual_model_doubt_gate": True,
    # A test-level motion carries conditions its rehearsal keeps, so each
    # real step is compared with what the model said it does.
    "continual_plan_conditions_required": True,
    # Its stricter form: each condition holds in most draws, the expected
    # outcome leads to a win, and the conditions show a failing draw.
    "continual_plan_conditions_strict": True,
    # A training-level plan that can win waits until it wins in most
    # draws, so the model is ready before the level ends.
    "continual_training_ready_gate": True,
    # A training level won in pieces stays open until a whole plan passes
    # a rehearsal from the level's start.
    "continual_training_whole_plan_check": True,
    # Without such a plan it opens the next level after half of the run's
    # steps, so that every run that wins training reaches a test level.
    "continual_training_hold_step_share": 0.5,
    # A rehearsal takes a plan function, whose draws each choose their
    # lines from what the lines before left.
    "continual_plan_function": True,
    # A rehearsal says which entries of the model's memory another draw
    # of the observation noise would have changed.
    "continual_memory_noise_redraws": 8,
    # Each state carries the hand's force and torque reading, in the real
    # environment and in the model, for predicates to read.
    "pybullet_wrist_wrench": True,
}

# Body speeds: a state restored in the model keeps its bodies' speeds, and
# an observation carries none (a rehearsal staged while a body moves uses
# the speed the state belief estimates from the noisy frames).
BODY_SPEEDS: Settings = {
    "continual_restage_velocities": True,
    "continual_belief_velocities": True,
}

# The scene from assets: the harness loads every level's bodies from its
# scene manifest, and a box or sphere body takes each level's observed
# size, so one model replays every level's recordings.
LOADED_SCENE: Settings = {
    "scene_manifest_loader": True,
    "scene_observed_sizes": True,
}

# What a rehearsal says about a model the agent wrote: the scored features
# its most likely rollout takes past the range the recordings show, and
# the scored bodies it moves faster than any recording shows. Undeclared
# engine materials keep the scene's own values in every draw.
MODEL_NOTES: Settings = {
    "continual_rehearsal_support_note": True,
    "continual_rehearsal_speed_note": True,
    "belief_keep_undeclared_materials": True,
}

# A harness fit of a model whose starting values are the agent's guesses:
# the prior spans each declared range, so a parameter the data do not
# constrain keeps its whole range.
FIT_OVER_GUESSES: Settings = {
    "code_sim_learning_prior_spans_bounds": True,
}

# What a fitted belief adds: lines for the materials the model leaves
# undeclared, a temperature per recorded segment (more recordings narrow
# the belief), and fit reports that name the features whose replays stop
# short of the recordings and the parameters held at an end of their
# range.
FITTED_BELIEF: Settings = {
    "belief_material_lines": True,
    "belief_segment_temperature": True,
    "continual_fit_reach_check": True,
    "continual_fit_bound_note": True,
}

# No harness estimation: each declaration's init_value is the value the
# deployed model runs, and nothing the agent reads names a harness fit.
NO_HARNESS_FIT: Settings = {
    "agent_sim_learn_declared_params_only": True,
    "agent_sim_learn_fit_invisible": True,
}

# No belief over the observation: the agent reads the raw noisy frame.
RAW_OBSERVATION: Settings = {
    "continual_uncertainty_decisions": False,
    "continual_belief_frame": False,
}

# The model-side machinery an arm with no harness model runs without.
NO_HARNESS_MODEL: Settings = {
    "agent_planner_use_simulator": False,
    "agent_model_repair": False,
    "agent_explorer_info_seeking_noise_aware": False,
    "code_sim_learning_interval_belief": False,
    "code_sim_learning_rollout_noise_filter": False,
    "code_sim_learning_fit_evidence": False,
}

# What every baseline reads: the level's reward model on states the agent
# predicts (with no engine behind it, so the Domino goal text names no
# rehearsal that replays), and no skill reference file, as EMPIRIC has
# none.
BASELINE_FILES: Settings = {
    "continual_provide_reward_model": True,
    "domino_goal_names_rehearsal": False,
    "continual_provide_skills_reference": False,
}

# The scene assets: the scene manifest with the URDF and mesh files, and
# the scene of each level played so far, as read-only references.
SCENE_ASSETS: Settings = {
    "continual_provide_scene_package": True,
    "continual_provide_level_scenes": True,
}

# EMPIRIC: the agent builds its scene from the scene base, the manifest
# and the asset files and adds mechanisms and parameters. The harness
# fits the parameters and keeps their uncertainty. A test-level step
# waits for a fit of the current model file.
EMPIRIC: Settings = {
    **JOINT_BELIEF,
    **LOADED_SCENE,
    **BODY_SPEEDS,
    **REHEARSED_DECISIONS,
    **MODEL_NOTES,
    **MODEL_CHECKS,
    **FIT_OVER_GUESSES,
    **FITTED_BELIEF,
    "continual_require_model_on_test": True,
}

# No harness fitting: EMPIRIC with no harness estimate. The model runs at
# its declared values, and a rehearsal draws each parameter inside its
# declared range.
NO_HARNESS_FITTING: Settings = {
    **JOINT_BELIEF,
    **LOADED_SCENE,
    **BODY_SPEEDS,
    **REHEARSED_DECISIONS,
    **MODEL_NOTES,
    **MODEL_CHECKS,
    **NO_HARNESS_FIT,
    "continual_require_model_on_test": True,
}

# No explicit uncertainty: EMPIRIC with one value for each parameter and
# the latest observation as the state. The harness fits to the raw noisy
# observations. There is no belief and no joint draw, so no decision
# waits for a rehearsal. Nothing the agent reads names the noise, a
# belief, a draw or a stress test.
NO_EXPLICIT_UNCERTAINTY: Settings = {
    **JOINT_BELIEF,
    **LOADED_SCENE,
    **BODY_SPEEDS,
    **FIT_OVER_GUESSES,
    **RAW_OBSERVATION,
    "continual_point_values_only": True,
    "continual_require_model_on_test": True,
    "continual_obs_noise_declared": False,
    "belief_joint_draws": 0,
    "agent_sim_learn_param_uncertainty": False,
    "agent_explorer_info_seeking": False,
    "agent_explorer_info_seeking_adaptive": False,
    "agent_explorer_info_seeking_noise_aware": False,
    "code_sim_learning_interval_belief": False,
    "code_sim_learning_rollout_noise_filter": False,
}

# No learning: EMPIRIC with all learning of the physics removed. The
# harness supplies the simulator, with each level's scene loaded from its
# manifest, and lists its source for reference. The agent writes no model
# file and the harness estimates nothing. A rehearsal's draw is a start
# state with its own planner seed.
NO_LEARNING: Settings = {
    **JOINT_BELIEF,
    **LOADED_SCENE,
    **BODY_SPEEDS,
    **REHEARSED_DECISIONS,
    **NO_HARNESS_FIT,
    "continual_provide_simulator_source": True,
}

# Direct agent: the skills, the observations and the reward model. Direct
# + scene is this arm with SCENE_ASSETS, which its launch entry adds.
DIRECT: Settings = {
    **JOINT_BELIEF,
    **NO_HARNESS_MODEL,
    **RAW_OBSERVATION,
    **BASELINE_FILES,
    # The hand's force and torque reading, the sensor EMPIRIC reads.
    "pybullet_wrist_wrench":
    True,
}

# Direct + base simulator: Direct + scene with the base simulator as a
# tool, with each level's scene loaded from its manifest. The agent can
# run the robot's skills in it and set physical values. It cannot add
# mechanisms, and the harness fits nothing.
DIRECT_BASE_SIMULATOR: Settings = {
    **DIRECT,
    **SCENE_ASSETS,
    **LOADED_SCENE,
    "continual_provide_simulator_source": True,
}

# WorldCoder (adapted): the agent writes and owns a program world model
# (world_model.py alone, with no invented predicates) and has no base
# simulator. It receives the scene assets.
WORLDCODER: Settings = {
    **JOINT_BELIEF,
    **RAW_OBSERVATION,
    **BASELINE_FILES,
    **SCENE_ASSETS,
    "program_world_model_invent_predicates": False,
}

# Oracle dynamics: the ground-truth dynamics program stands in for the
# learned model. The agent still reads noisy observations.
ORACLE_DYNAMICS: Settings = {
    **JOINT_BELIEF,
}

# The registered approach of each arm.
ARM_SETTINGS: Dict[str, Settings] = {
    "agent_continual_from_assets": EMPIRIC,
    "agent_continual_from_assets_declared": NO_HARNESS_FITTING,
    "agent_continual_from_assets_point": NO_EXPLICIT_UNCERTAINTY,
    "agent_continual_from_assets_scene": NO_LEARNING,
    "agent_continual_direct": DIRECT,
    "agent_continual_direct_base_sim": DIRECT_BASE_SIMULATOR,
    "agent_continual_program_world_model": WORLDCODER,
    "agent_continual_oracle_dynamics": ORACLE_DYNAMICS,
}
