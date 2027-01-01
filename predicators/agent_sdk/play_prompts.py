"""Prompt builders for continual-protocol play sessions.

Templates: ``prompts/play_system.md`` (one prompt per run) and
``prompts/play_query.md`` (one query per round of the run's
conversation). Both are rendered
through :mod:`prompt_templates` so the call sites and the templates
cannot drift.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Iterable, List, Mapping, Optional, Sequence

from predicators.agent_sdk.prompt_templates import load_sections
from predicators.agent_sdk.prompt_templates import render as _render_shared
from predicators.code_sim_learning.scene_base import plausible_materials_text
from predicators.observation_noise import ObservationNoise, fixed_objects
from predicators.run.interaction import raw_control_disallowed
from predicators.settings import CFG

# Tool descriptions shown in the system prompt, in this order. The
# tool schemas carry the argument details; this list is the map.
TOOL_BLURBS = {
    "env_observe":
    "the current observation: episode state, goal, environment atoms, "
    "your predicates, object features, current joint_positions and their "
    "action-space order, a render, the ledger. Free.",
    "env_step":
    "one primitive action (a low-level action vector). One step.",
    "env_reset":
    "restart the current level from its initial state. One step and "
    "one reset, and a last resort. The only valid action after "
    "GAME_OVER on a level with resets.",
    "give_up":
    "give up: end the run for this environment and forfeit every "
    "remaining level (takes effect when you stop). A last resort.",
    "skills_list":
    "the skill library: signatures, parameter meanings and ranges. Free.",
    "skills_invoke":
    "one skill invocation from one plan line, run to termination; "
    "counts the steps it took and reports the outcome and any "
    "divergence from the expected outcome you annotated.",
    "skills_execute_plan":
    "a plan, one line per skill, executed in order; stops at a failed "
    "skill, a divergence (unless told not to), a WIN or a GAME_OVER.",
    "claims_record":
    "the belief a step leans on, when a claim check asks for it. Free.",
    "claims_resolve":
    "closes a claim record with what its experiment showed. Free.",
    "run_python":
    "code in the sandbox with the `sim` probe over your model files "
    "(`sim.fit`, `sim.residuals`, `sim.run`, `sim.refine`, ...). Free.",
    "evaluate_trajectory":
    "a level's reward model on a state sequence you predict: `reward`, "
    "`solved` and a `note`. It reads only the states you give it. Free.",
}
# The run_python blurb of the arms whose probe never fits (frozen
# dynamics, no harness fitting).
_RUN_PYTHON_NO_FIT_BLURB = (
    "code in the sandbox with the `sim` probe over your model files "
    "(`sim.residuals`, `sim.run`, `sim.refine`, ...). Free.")
# The run_python blurb of the direct agent with the supplied base
# simulator.
_RUN_PYTHON_BASE_SIMULATOR_BLURB = (
    "code in the sandbox with `sim`, the supplied base simulator "
    "(`sim.reset`, `sim.run`, `sim.state`, ...). Free.")


def render(template: str, section: str, **values: str) -> str:
    """Render ``section`` of ``template``, in the wording the running arm has
    for it.

    Under ``continual_point_values_only`` (EMPIRIC from assets at one
    value per parameter) a section of ``play_point.md`` named
    ``<template>__<section>`` stands in for the shared section and takes
    the same placeholders. Every other arm renders the shared section.
    """
    own = f"{template}__{section}"
    if CFG.continual_point_values_only and \
            own in load_sections("play_point"):
        return _render_shared("play_point", own, **values)
    return _render_shared(template, section, **values)


def more_wins_text() -> str:
    """What the still start adds to the plans that pass while the scene moves,
    under ``continual_moving_start_more_wins``."""
    if not CFG.continual_moving_start_more_wins:
        return ""
    return (", or wins in more draws than they do once their rehearsal shows "
            "how each draw ends,")


def _win_rule_text() -> str:
    """The strict rule on what the rehearsed plan must reach: a share of wins,
    or, under ``continual_test_losses_only``, no loss."""
    win = f"{CFG.continual_rehearsal_win_share:.0%}"
    if not CFG.continual_test_losses_only:
        return render("play_system", "win_share_rule", win=win).strip()
    return render("play_system",
                  "losses_only_rule",
                  win=win,
                  reached=("" if CFG.continual_complete_outcomes else
                           " that reach the expected outcome"),
                  wait=str(CFG.continual_rehearsal_still_wait)).strip()


def _depth_noise_lines() -> str:
    """What the agent is told of the cameras' depth errors: the noise and the
    readings lost at edges, each only when the run has it."""
    sigma = float(CFG.continual_rgbd_depth_noise)
    lines = [
        render("play_system", "rgbd_depth_noise", sigma=f"{sigma * 1000:g}")
        if sigma > 0.0 else render("play_system", "rgbd_depth_exact")
    ]
    if float(CFG.continual_rgbd_edge_dropout) > 0.0:
        lines.append(render("play_system", "rgbd_edge_dropout"))
    return "\n".join(lines)


def _loaded(built: str, loaded: str) -> str:
    """The prompt section for a scene the harness loads
    (``scene_manifest_loader``), else the one for a scene the agent builds."""
    return loaded if CFG.scene_manifest_loader else built


def _built(section: str) -> str:
    """The prompt section for a scene the agent builds: from the scene's files,
    or from camera frames alone (``continual_rgbd_observation``)."""
    return f"{section}_cameras" if CFG.continual_rgbd_observation else section


# The advice in the tool blurbs that the direct agents do not get.
_TOOL_BLURB_ADVICE = {
    "env_reset":
    ("One step and one reset, and a last resort.", "One step and one reset."),
    "give_up": ("(takes effect when you stop). A last resort.",
                "(takes effect when you stop)."),
}
# The advice in the run rules that the direct agents do not get.
_PROTOCOL_ADVICE = (" Recover in place when possible; inspect why an "
                    "attempt failed before resetting.")

# What the run rules say of time, for a run with a limit on it.
_PROTOCOL_TIME = (", but uses wall-clock time", " wall-clock time,")

# What the from-assets arms say of a step that a level cannot undo, under
# continual_whole_plan_first_step: each old passage with its new one. The
# word for a run of the model differs by arm ("rehearsed" for the arms with
# draws, "rolled out" for the one that runs one value for each constant).
_FIRST_STEP_EXERCISE = (", and choose it to exercise what this level "
                        "combines that no training level showed.")
_FIRST_STEP_WHOLE_PLAN = (", and send it as the first lines of a whole plan "
                          "that you have {run} to the goal from where the "
                          "level stands.")
_MEASURE_STEP_PARTS = {
    "rehearsed":
    ("Make a measurement step only with parts some winning plan uses, and "
     "check first that each outcome its rehearsal allows still leaves a "
     "plan that can win."),
    "rolled out":
    ("Make a measurement step only with parts some winning plan uses, and "
     "check first that the outcome its rollout predicts still leaves a plan "
     "that can win."),
}
_MEASURE_STEP_WHOLE_PLAN = (
    "A step that only measures can be that first step, when the plan goes "
    "on from it to the goal; that some winning plan uses the same part is "
    "not enough, because the order of the steps can decide a level. "
    "When no whole plan reaches the goal in your model, a step the level "
    "cannot undo will not find one: work on the model first, with the "
    "recordings you have and with steps the level can undo.")


def _whole_plan_first_step(text: str, point_estimate: bool) -> str:
    """``text``, a from-assets arm section, with its advice on steps that a
    level cannot undo reworded (``continual_whole_plan_first_step``)."""
    run = "rolled out" if point_estimate else "rehearsed"
    text = _without(text, _FIRST_STEP_EXERCISE,
                    _FIRST_STEP_WHOLE_PLAN.format(run=run))
    return _without(text, _MEASURE_STEP_PARTS[run], _MEASURE_STEP_WHOLE_PLAN)


def _without(text: str, passage: str, replacement: str = "") -> str:
    """``text`` with ``passage`` replaced; a missing passage is an error."""
    assert text.count(passage) == 1, passage
    return text.replace(passage, replacement)


# The physics steps in a simulated second: PyBullet's default time step,
# which no env changes. PyBulletEnv.seconds_per_step reads the engine's own;
# the tests hold the two together.
PHYSICS_STEPS_PER_SECOND = 240


def step_length_text(simulator: bool) -> str:
    """How long one environment step lasts and, for an agent with a
    ``simulator`` built on the engine, the physics steps in it; "" for an env
    that is not on the engine."""
    if not CFG.env.startswith("pybullet"):
        return ""
    substeps = int(CFG.pybullet_sim_steps_per_action)
    length = Fraction(substeps, PHYSICS_STEPS_PER_SECOND)
    text = (f"One environment step lasts {length} s (about "
            f"{float(length):.2g} s) of real time.")
    if simulator:
        text += (f" Your simulator covers one step with {substeps} physics "
                 f"steps of 1/{PHYSICS_STEPS_PER_SECOND} s.")
    return text


def render_protocol(advice: bool = True, simulator: bool = True) -> str:
    """The run rules.

    They leave out the ``advice`` for the direct agents, and the time
    limit when the run has none. ``simulator`` False is for an agent
    with no simulator on the engine (see :func:`step_length_text`).
    """
    length = step_length_text(simulator)
    text = render("play_system",
                  "protocol",
                  step_length=" " + length if length else "")
    if not advice:
        text = _without(text, _PROTOCOL_ADVICE)
    if not CFG.continual_wall_clock_hours:
        for passage in _PROTOCOL_TIME:
            text = _without(text, passage)
    return text


def render_tool_list(tool_names: Iterable[str],
                     fit_available: bool = True,
                     base_simulator: bool = False,
                     advice: bool = True,
                     run_python: Optional[str] = None) -> str:
    """One bullet per tool the session exposes.

    ``fit_available`` False drops ``sim.fit`` from the ``run_python``
    blurb, for the arms whose probe refuses to fit. ``base_simulator``
    gives ``run_python`` the blurb of the direct agent with the supplied
    base simulator. ``advice`` False leaves out the advice on when to
    call a tool, for the direct agents. ``run_python`` is an arm's own
    blurb for that tool.
    """
    names = list(tool_names)
    lines = []
    for name in names:
        blurb = TOOL_BLURBS.get(name)
        if blurb is None:
            continue
        if name == "run_python" and run_python is not None:
            blurb = run_python
        elif name == "run_python" and base_simulator:
            blurb = _RUN_PYTHON_BASE_SIMULATOR_BLURB
        elif name == "run_python" and not fit_available:
            blurb = _RUN_PYTHON_NO_FIT_BLURB
        if name == "env_step" and raw_control_disallowed("test"):
            blurb += " Refused on a test level, uncharged."
        if name == "env_observe" and "env_step" not in names:
            blurb = blurb.replace(" and their action-space order",
                                  " and joint_names")
        if not advice and name in _TOOL_BLURB_ADVICE:
            blurb = _without(blurb, *_TOOL_BLURB_ADVICE[name])
        lines.append(f"- `{name}`: {blurb}")
    return "\n".join(lines)


def joint_order(tool_names: Iterable[str]) -> str:
    """What an observation's ``[control]`` says of its joints: the order of an
    action's entries only where ``env_step`` takes one."""
    return ("action-space order"
            if "env_step" in tool_names else "names (`joint_names`)")


def _hold_end_text() -> str:
    """What a won training level without a passing plan calls for: under
    ``continual_training_learn_prompt`` more learning, else what ends the hold
    (``continual_training_hold_step_share``)."""
    share = float(CFG.continual_training_hold_step_share)
    if share >= 1.0:
        text = render("play_system", "training_hold_to_the_end").strip()
        if CFG.continual_training_learn_prompt:
            text = render("play_system",
                          "training_hold_learn").strip() + " " + text
        return text
    if CFG.continual_training_learn_prompt:
        return render("play_system", "training_hold_learn").strip()
    return render("play_system",
                  "training_hold_share",
                  no_repair=("a step that could lose it does not run there"
                             if CFG.continual_test_losses_only else
                             "no experiment there can repair it"),
                  spent=f"{share:.0%}").strip()


def _ready_share_text() -> str:
    """When the gate of a plan that wins in too few draws ends
    (``continual_training_ready_step_share``); empty under
    ``continual_training_learn_prompt``."""
    if CFG.continual_training_learn_prompt:
        return ""
    return render(
        "play_system",
        "training_ready_share",
        spent=f"{CFG.continual_training_ready_step_share:.0%}").strip()


def render_grammar(tool_names: Iterable[str]) -> str:
    """The plan grammar, and what an observation's ``[control]`` holds."""
    return render("play_system",
                  "grammar",
                  joint_order=joint_order(tool_names))


def build_play_system_prompt(tool_names: Sequence[str],
                             base_sim_refs: Sequence[str] = (),
                             model_contract: str = "",
                             frozen_section: str = "",
                             frozen_model_supplied: bool = False,
                             oracle_dynamics: bool = False,
                             scene_built: bool = False,
                             scene_package: bool = False,
                             fit_gate: bool = False,
                             frozen_scene: bool = False,
                             base_simulator: bool = False,
                             simulator_source_refs: Sequence[str] = (),
                             rule_facts: str = "") -> str:
    """The system prompt of the run's conversation.

    The tool surface selects the variant: an arm with ``run_python``
    keeps and uses a belief model in the sandbox (``sim``); the model-
    free arm has neither, and its prompt names neither: it describes
    what the arm has. ``base_sim_refs`` are the read-only base-
    simulator source paths, listed for the model arm, and
    ``model_contract`` is the rendered contract of its model files
    (:func:`build_model_contract`), placed after the model section.

    Each comparison arm gets a prompt that describes only what it can
    do. ``frozen_section`` is the rendered arm statement of a frozen-
    dynamics arm (``play_frozen.md``): it opens the prompt, and the
    frozen workflow and workbench replace the learning ones, so no
    later section asks for fitting or repair. ``frozen_model_supplied``
    says the harness wrote the model (scene-only, oracle dynamics), so
    the workbench describes a fixed file; the zero-shot arm writes its
    own before sealing it. The point-estimate arm
    (``continual_uncertainty_decisions`` off) gets the workflow, repair
    and workbench variants without uncertainty sweeps, and the no-
    fitting arm (``agent_sim_learn_declared_params_only``) is told to
    declare values rather than fit them. ``scene_built`` (EMPIRIC from
    assets and its ablations) says no domain twin backs ``sim``: the agent
    builds the scene from the engine, the manifest and the assets, so the
    identity, the arm statement, the workflow's first-round line, the
    workbench's before-model line and the reference listing describe
    that. ``scene_package`` (a twin-backed arm that also receives the
    engine, the manifest and the assets) describes that reference
    listing instead; for the model-free arm it adds that listing as
    plain files to use however the agent likes, with no simulator. A
    model-free arm whose tools include ``evaluate_trajectory``
    (``continual_provide_reward_model``) gets the section on scoring
    predicted states with the level's reward model.
    ``fit_gate`` (EMPIRIC from assets) says the test-level gate also
    waits for a fit of the current ``simulator.py``. A scene-built arm with
    a harness fit and no uncertainty decisions (EMPIRIC from assets without
    explicit uncertainty) gets the from-assets arm statement for point
    estimates, which names no belief, draw or harness rehearsal.
    ``frozen_scene`` (the no-learning arm) says a
    frozen arm's written model stays open to edits of its scene, with no
    seal at the first real action.
    ``base_simulator`` (Direct + base simulator) is the model-free arm
    whose ``run_python`` binds a simulator that the harness supplies: it
    keeps the model-free prompt, with no model workflow, and adds the
    section on that simulator and, under
    ``continual_provide_reward_model``, the one on the reward model in
    ``run_python``. ``simulator_source_refs`` are the agent-visible
    paths of that simulator's source, which its section lists for
    reference when there are any. ``rule_facts`` lists what the win rule
    reads beside poses, for an arm that tracks objects in camera frames.

    Under ``agent_sim_learn_fit_invisible`` (EMPIRIC from assets without
    harness fitting) every section that names a harness fit gives way to
    one that says what the model runs at: its declared values and ranges.
    """
    names = set(tool_names)
    model = "run_python" in names and not base_simulator
    variant = "" if model else "_model_free"
    frozen = model and bool(frozen_section)
    supplied = frozen and frozen_model_supplied
    point_estimate = model and not CFG.continual_uncertainty_decisions
    raw_point_estimate = (point_estimate
                          and not CFG.agent_sim_learn_declared_params_only
                          and not CFG.continual_belief_frame
                          and not CFG.code_sim_learning_rollout_noise_filter)
    fit_available = (model and not frozen
                     and not CFG.agent_sim_learn_declared_params_only)
    # The arm that is told only what its model runs at.
    declared_text = bool(CFG.agent_sim_learn_fit_invisible)
    built_identity = ("identity_cameras" if CFG.continual_rgbd_observation else
                      "identity_real_to_sim")
    identity = ("identity_frozen" if supplied else built_identity
                if scene_built else "identity" if model else "identity_direct")
    if CFG.continual_rgbd_observation:
        fixed_names = " and ".join(f"`{name}`" for name in fixed_objects())
        observations = render(
            "play_system",
            "observations_rgbd",
            cameras=render(
                "play_system", "rgbd_cameras_wrist"
                if CFG.continual_rgbd_wrist_camera else "rgbd_cameras_fixed"),
            stride=str(CFG.continual_rgbd_frame_stride),
            depth_noise=_depth_noise_lines(),
            fixed_objects=render(
                "play_system", "rgbd_fixed_objects", names=fixed_names) +
            "\n" if fixed_names else "")
        if CFG.continual_rgbd_compare_colour_images:
            observations += "\n\n" + render("play_system",
                                            "rgbd_compare_colour_images")
        if CFG.continual_rgbd_values_from_sight:
            observations += "\n\n" + render("play_system",
                                            "rgbd_values_from_sight")
        if CFG.continual_rgbd_perception:
            observations += "\n\n" + render(
                "play_system",
                "rgbd_perception",
                pose_sigma=f"{CFG.continual_rgbd_pose_sigma * 1000:g}",
                angle_sigma=f"{CFG.continual_rgbd_angle_sigma:g}",
                history_arg=", history" if CFG.continual_rgbd_history else "")
            if fixed_names:
                observations += "\n" + render("play_system",
                                              "rgbd_fixed_objects_tracked",
                                              names=fixed_names)
            if CFG.continual_rgbd_mean_colour:
                observations += "\n" + render("play_system",
                                              "rgbd_mean_colour")
            if CFG.continual_rgbd_history:
                observations += "\n\n" + render("play_system", "rgbd_history")
            if rule_facts:
                observations += "\n\n" + render(
                    "play_system", "rgbd_rule_facts", facts=rule_facts)
    else:
        observations = render("play_system", "observations" + variant)
    sections = [
        render("play_system", identity),
        render_protocol(advice=model, simulator=model or base_simulator),
        observations,
    ]
    noise = ObservationNoise.from_cfg()
    # Rehearsals from a level's start then all begin in the same state.
    exact_start = noise.enabled and noise.exact_first
    if noise.enabled and noise.declared:
        sections.append(
            render(
                "play_system",
                "observation_noise_raw" if raw_point_estimate else
                "observation_noise" if model else "observation_noise_direct",
                noise_line=noise.describe() + "."))
    if not model and CFG.pybullet_wrist_wrench:
        sections.append(render("play_system", "wrist_wrench_direct"))
    if frozen:
        sections.append(frozen_section)
    if scene_built and not frozen_scene:
        if not fit_available:
            arm_section = "arm_from_assets_declared"
        elif point_estimate:
            arm_section = "arm_from_assets_point_estimate"
        else:
            arm_section = "arm_from_assets"
        arm_text = render(
            "play_system",
            arm_section,
            source="cameras" if CFG.continual_rgbd_observation else "assets",
            geometry_note=render("play_system", _built("geometry_note")),
            scene_ownership=render(
                "play_system", "scene_ownership_cameras"
                if CFG.continual_rgbd_observation else _loaded(
                    "scene_ownership_built", "scene_ownership_loaded")))
        if CFG.continual_whole_plan_first_step:
            arm_text = _whole_plan_first_step(
                arm_text, arm_section == "arm_from_assets_point_estimate")
        sections.append(arm_text)
    # The joint belief replaces trials / solved / belief_draws with one
    # rehearsal over its K joint draws (paper Section 3.3).
    joint = (int(CFG.belief_joint_draws) > 0 and not point_estimate
             and bool(CFG.continual_uncertainty_decisions))
    final_rehearsal = render(
        "play_system",
        "final_rehearsal_joint" if joint else "final_rehearsal_legacy")
    if joint:
        candidates = str(int(CFG.belief_refine_candidates))
        refine_cell = render("play_system",
                             "refine_cell_joint",
                             refine_candidates=candidates)
    else:
        refine_cell = render("play_system", "refine_cell_legacy")
    adaptive = ""
    if (model and not frozen and not point_estimate
            and CFG.agent_explorer_info_seeking
            and CFG.agent_explorer_info_seeking_adaptive
            and not CFG.agent_model_repair):
        adaptive = render(
            "play_system", "adaptive_info_seeking_declared"
            if declared_text else "adaptive_info_seeking")
    if frozen:
        sections.append(
            render("play_system",
                   "workflow_frozen",
                   poses=("poses of what has moved"
                          if exact_start else "starting poses"),
                   final_rehearsal=final_rehearsal))
    elif point_estimate:
        declared = CFG.agent_sim_learn_declared_params_only
        sections.append(
            render(
                "play_system",
                "workflow_point_estimate",
                model_ready=render(
                    "play_system", "model_ready_declared"
                    if declared else "model_ready_fitted"),
                # A from-assets `sim` has no world before the model loads.
                rehearsal_clause="once your scene model is loaded"
                if scene_built and fit_available else "model or not",
                sim_first_round=render(
                    "play_system",
                    _loaded("sim_first_round_scene",
                            "sim_first_round_scene_loaded")
                    if scene_built else "sim_first_round_twin"),
                rehearse_line=render(
                    "play_system",
                    "rehearse_declared" if declared else "rehearse_fitted")))
    elif model:
        ready = ("model_ready_declared"
                 if CFG.agent_sim_learn_declared_params_only else
                 "model_ready_fitted")
        sections.append(
            render("play_system",
                   "workflow",
                   adaptive_info_seeking=adaptive,
                   final_rehearsal=final_rehearsal,
                   rehearsal_clause="once your scene model is loaded"
                   if scene_built else "model or not",
                   sim_first_round=render(
                       "play_system",
                       _loaded("sim_first_round_scene",
                               "sim_first_round_scene_loaded")
                       if scene_built else "sim_first_round_twin"),
                   model_ready=render("play_system", ready)))
    if model:
        if not point_estimate and (not frozen or oracle_dynamics):
            sections.append(
                render("play_system",
                       "rehearsal_reliability",
                       state_rehearsal=render(
                           "play_system",
                           "state_rehearsal_joint",
                           states=("plausible current states (the exact one "
                                   "at a level's start)" if exact_start else
                                   "plausible starting states")) if joint else
                       render("play_system", "state_rehearsal_legacy")))
        if oracle_dynamics:
            sections.append(render("play_system", "oracle_discrepancies"))
        if CFG.continual_require_model_on_test:
            sections.append(
                render(
                    "play_system",
                    "model_gate_fit" if fit_gate else "model_gate_scene"
                    if frozen_scene or declared_text else "model_gate"))
        if CFG.continual_rehearsal_gate and joint:
            sections.append(render("play_system", "rehearsal_gate"))
            if CFG.continual_rehearsal_win_first:
                sections.append(render("play_system", "rehearsal_win_first"))
            if CFG.continual_rehearsal_game_over_gate > 0.0:
                sections.append(
                    render(
                        "play_system",
                        "rehearsal_game_over_gate",
                        share=f"{CFG.continual_rehearsal_game_over_gate:.0%}"))
            if CFG.continual_rehearsal_safe_plan:
                spread = render(
                    "play_system", "start_spread_exact"
                    if noise.exact_first else "start_spread_noisy").strip()
                if noise.exact_first and noise.scalar > 0.0:
                    spread += "\n" + render(
                        "play_system", "start_spread_exact_readings").strip()
                sections.append(
                    render("play_system",
                           "rehearsal_safe_plan",
                           start_spread=spread))
            if CFG.belief_keep_cut_ranges:
                sections.append(render("play_system", "cut_ranges"))
            if CFG.continual_rehearsal_still_start:
                sections.append(
                    render("play_system",
                           "rehearsal_still_start",
                           more_wins=more_wins_text(),
                           wait=str(CFG.continual_rehearsal_still_wait)))
                if CFG.continual_rehearsal_still_carried:
                    sections.append(
                        render("play_system", "rehearsal_still_carried"))
            if CFG.continual_rehearsal_runnable_plan:
                sections.append(
                    render("play_system", "rehearsal_runnable_plan"))
                sections.append(render("play_system", "rehearsal_margins"))
            if CFG.continual_plan_conditions_strict:
                sections.append(
                    render(
                        "play_system",
                        "plan_conditions_strict",
                        reset_level=(
                            "" if CFG.continual_strict_conditions_test_only
                            else ", and on a training level after its "
                            "first reset,"),
                        kept_rule=render(
                            "play_system",
                            "kept_rule_loose" if
                            CFG.continual_complete_outcomes else "kept_rule",
                            kept=f"{CFG.continual_condition_kept_share:.0%}").
                        strip(),
                        win_rule=_win_rule_text(),
                        failures=(
                            "a GAME_OVER or a failed skill"
                            if CFG.continual_test_losses_only else
                            "a GAME_OVER, a failed skill, or a missed goal "
                            "when the request ends the plan")))
                if CFG.continual_complete_outcomes:
                    sections.append(render("play_system", "complete_outcomes"))
            elif CFG.continual_plan_conditions_required:
                sections.append(render("play_system", "plan_conditions"))
                sections.append(
                    render("play_system", "plan_conditions_required"))
            if CFG.continual_least_margin_prompt and (
                    CFG.continual_plan_conditions_strict
                    or CFG.continual_plan_conditions_required):
                sections.append(render("play_system", "least_margin"))
            if CFG.continual_wait_condition_prompt:
                sections.append(render("play_system", "wait_condition"))
            if CFG.continual_unmet_wait_stops:
                sections.append(render("play_system", "unmet_wait"))
            if CFG.continual_stop_at_surprise:
                sections.append(render("play_system", "stop_at_surprise"))
            if CFG.continual_wait_reads_observation:
                sections.append(render("play_system", "observed_wait"))
            if CFG.continual_plan_function:
                sections.append(
                    render("play_system",
                           "plan_function",
                           lines=str(CFG.continual_plan_function_max_lines)))
            if CFG.continual_training_ready_gate:
                sections.append(
                    render("play_system",
                           "training_ready_gate",
                           no_experiment=(
                               "A test level cannot be reset, and a step "
                               "that could lose it does not run there."
                               if CFG.continual_test_losses_only else
                               "A test level allows no experiment."),
                           win=f"{CFG.continual_training_win_share:.0%}",
                           otherwise=_ready_share_text()).rstrip())
            if CFG.continual_training_whole_plan_check:
                sections.append(
                    render(
                        "play_system",
                        "training_whole_plan_check",
                        win=f"{CFG.continual_training_win_share:.0%}",
                        draws_vary=render(
                            "play_system", "start_draws_exact"
                            if exact_start else "start_draws_noisy").strip(),
                        only=("" if CFG.continual_training_learn_prompt else
                              "only "),
                        play=(render("play_system",
                                     "training_play_passed").strip() + "\n" if
                              CFG.continual_training_play_passed_plan else ""),
                        otherwise=_hold_end_text()))
                if CFG.continual_goal_conditions_check:
                    sections.append(render("play_system", "goal_conditions"))
        if CFG.pybullet_wrist_wrench:
            sections.append(render("play_system", "wrist_wrench"))
        if CFG.continual_practise_after_reset and joint:
            sections.append(
                render("play_system",
                       "practise_after_reset_declared"
                       if declared_text else "practise_after_reset",
                       raw_control=("Raw control waits for the model too.\n"
                                    if "env_step" in names else "")))
        if CFG.continual_claim_check:
            sections.append(
                render("play_system",
                       "claim_check",
                       resets=str(CFG.continual_claim_check_resets),
                       win=f"{CFG.continual_claim_check_win_p_hat:.2f}",
                       low=f"{CFG.continual_claim_check_low_p_hat:.2f}"))
        if CFG.continual_predictive_check and joint:
            sections.append(
                render(
                    "play_system", "predictive_check_declared"
                    if declared_text else "predictive_check"))
            if CFG.continual_prediction_range_check:
                sections.append(render("play_system",
                                       "prediction_range_check"))
                if CFG.continual_prediction_training_bar and \
                        CFG.continual_training_whole_plan_check:
                    sections.append(
                        render(
                            "play_system",
                            "prediction_training_bar",
                            motions=str(CFG.continual_prediction_bar_motions),
                            misses=str(CFG.continual_prediction_bar_misses),
                            min_motion=(
                                f"{CFG.continual_prediction_min_motion:g}")))
            if CFG.continual_wait_check and CFG.continual_rehearsal_gate:
                sections.append(
                    render("play_system",
                           "wait_check",
                           steps=str(CFG.continual_wait_check_min_steps)))
            if CFG.continual_model_doubt_gate and \
                    CFG.continual_rehearsal_gate:
                sections.append(render("play_system", "model_doubt_gate"))
            if int(CFG.continual_memory_noise_redraws) > 0 and \
                    ObservationNoise.from_cfg().enabled:
                sections.append(render("play_system", "memory_noise"))
        if CFG.agent_model_repair and not frozen:
            if point_estimate:
                sections.append(
                    render("play_system",
                           "model_repair_point_estimate",
                           repair_reference="the engine"
                           if scene_built else "the visible base",
                           repair_values="declared"
                           if CFG.agent_sim_learn_declared_params_only else
                           "fitted"))
            else:
                sections.append(
                    render("play_system",
                           "model_repair_declared"
                           if declared_text else "model_repair",
                           repair_reference=
                           "your reconstructed scene and the engine"
                           if scene_built else "the visible base"))
    files = ("sandbox_frozen_files" if supplied else
             "sandbox_base_simulator_files" if base_simulator else "sandbox" +
             variant + "_files")
    sections += [
        render("play_system",
               "tools",
               tool_list=render_tool_list(tool_names,
                                          fit_available=fit_available,
                                          base_simulator=base_simulator,
                                          advice=model)),
        render_grammar(names),
        render("play_system",
               "sandbox",
               model_files=render("play_system", files)),
    ]
    if base_simulator:
        sections.append(render("play_system", "base_simulator"))
        if simulator_source_refs:
            sections.append(
                render("play_system",
                       "base_simulator_source",
                       ref_listing="\n".join(f"- `{r}`"
                                             for r in simulator_source_refs)))
        if CFG.continual_provide_reward_model:
            sections.append(
                render("play_system", "reward_model_base_simulator"))
    if not model and "evaluate_trajectory" in names:
        # The direct agent under continual_provide_reward_model.
        sections.append(render("play_system", "reward_model_model_free"))
    sections += [
        render("play_system", "journal" if model else "journal_direct"),
        render("play_system", "context"),
    ]
    if not model and scene_package and base_sim_refs:
        sections.append(
            render("play_system",
                   "scene_refs_model_free",
                   ref_listing="\n".join(f"- `{r}`" for r in base_sim_refs)))
    if model:
        refs = ("" if not base_sim_refs else render(
            "play_system",
            _loaded(_built("scene_refs"), "scene_refs_loaded") if scene_built
            else "twin_scene_refs" if scene_package else "base_sim_refs",
            ref_listing="\n".join(f"- `{r}`" for r in base_sim_refs)))
        if joint and not point_estimate:
            robustness = render(
                "play_system",
                "robustness_joint",
                state=("current state (exact at a level's start)"
                       if exact_start else "starting state"))
        else:
            robustness = render(
                "play_system", "robustness_point_estimate"
                if point_estimate else "robustness_uncertainty")
        # The probe refuses physics_sweep without uncertainty decisions.
        if point_estimate:
            sweep_verdict = ""
        else:
            sweep_verdict = render(
                "play_system", "sweep_verdict_identified"
                if fit_available else "sweep_verdict_declared")
        if frozen:
            if oracle_dynamics:
                robustness = render(
                    "play_system", "robustness_oracle_joint"
                    if joint else "robustness_oracle")
                sweep_verdict = ""
            fixed = render(
                "play_system",
                "frozen_line_scene" if frozen_scene else "frozen_line_supplied"
                if frozen_model_supplied else "frozen_line_written")
            sections.append(
                render("play_system",
                       "model_frozen",
                       fixed_line=fixed,
                       refine_cell=refine_cell,
                       robustness_row=robustness,
                       sweep_verdict_line=sweep_verdict,
                       base_sim_refs=refs))
        else:
            fit_variant = "fitted" if fit_available else "declared"
            sections.append(
                render("play_system",
                       "model",
                       model_load_line=render(
                           "play_system", "model_load_line_declared"
                           if declared_text else "model_load_line"),
                       before_model_line=render(
                           "play_system", "before_model_scene"
                           if scene_built else "before_model_twin"),
                       after_edit_line=render("play_system",
                                              "after_edit_" + fit_variant),
                       fit_rows=render(
                           "play_system", "fit_rows_harness"
                           if fit_available else "fit_rows_declared"),
                       refine_cell=refine_cell,
                       robustness_row=robustness,
                       sweep_verdict_line=sweep_verdict,
                       base_sim_refs=refs))
        if model_contract:
            sections.append(model_contract)
    if point_estimate:
        sections.append(
            render(
                "play_system", "point_estimate_decisions_raw"
                if raw_point_estimate else "point_estimate_decisions_declared"
                if CFG.agent_sim_learn_declared_params_only else
                "point_estimate_decisions"))
    return "\n\n".join(section.strip() for section in sections)


def render_physical_params_section(
        info: Mapping[str, Mapping[str, Any]]) -> str:
    """The base-physics parameter menu for a revealed parameter menu.

    ``info`` maps a parameter name to its ``default``, ``lo``, ``hi``,
    ``description``, and optional ``scale``; empty input renders
    nothing, so envs without a menu never see the feature mentioned.
    """
    if not info:
        return ""
    lines = []
    for name, meta in info.items():
        scale_note = (", fitted in log-space"
                      if meta.get("scale") == "log" else "")
        lines.append(f"- `{name}` (built-in {meta['default']:.4g}, fit "
                     f"box [{meta['lo']:.4g}, {meta['hi']:.4g}]"
                     f"{scale_note}): {meta['description']}")
    return render("subclass_model",
                  "physical_params",
                  param_list="\n".join(lines))


def build_model_contract(
    *,
    partially_observable: bool,
    physical_params_section: str = "",
    declared_params_only: bool = False,
    frozen: bool = False,
    supplied_model: bool = False,
    scene_built: bool = False,
    sampled_materials: bool = False,
    fitted_materials: bool = False,
    scene_only: bool = False,
) -> str:
    """The contract of the model files, for the model arm's system prompt
    (``play_model_contract.md``).

    ``partially_observable`` adds the model-state callback contract and
    the latent-aware classifier note. ``physical_params_section`` is the
    rendered system-identification section, from
    ``render_physical_params_section`` above; empty when the env reveals
    no tunable physics. ``declared_params_only`` adds the no-harness-
    fitting section, since the probe then refuses to fit. ``frozen``
    (the zero-shot arm) drops the fitting guidance, since the model is
    sealed at the first action. ``supplied_model`` (oracle dynamics)
    keeps only the predicate contract: the agent never writes
    ``simulator.py``. ``scene_built`` (EMPIRIC from assets and its ablations)
    replaces the domain-twin subclass contract with the ``SceneBase``
    one: the agent loads the scene itself. ``sampled_materials`` (EMPIRIC
    from assets) says rehearsal samples the materials the scene leaves
    undeclared (as far as the recordings allow, under
    ``belief_material_lines``; not at all, under
    ``belief_keep_undeclared_materials``) and a declared material keeps
    at least its plausible range; otherwise undeclared materials keep the
    scene's values. ``fitted_materials`` (EMPIRIC from assets without
    explicit uncertainty) describes a fit that no draw follows: the fit
    and every rollout keep the scene's value of an undeclared material,
    and a declared material keeps at least its plausible range.
    ``scene_only`` (the no-learning arm)
    keeps the contract of a scene that loads its bodies, and the
    predicates. Under ``agent_sim_learn_fit_invisible`` (with
    ``declared_params_only`` and ``scene_built``) the contract says what
    the declared values and ranges do, and names no harness fit.
    """
    noise = ObservationNoise.from_cfg()
    # The arm that is told only what its model runs at.
    declared_text = bool(CFG.agent_sim_learn_fit_invisible)
    if scene_only:
        return _join_contract([
            render("play_model_contract",
                   _loaded("intro_scene_only", "intro_scene_only_loaded")),
            render(
                "subclass_model",
                _loaded("simulator_scene_only", "simulator_scene_only_loaded"),
                level_scenes=render(
                    "subclass_model", "level_scenes_loaded_no_fit" if
                    CFG.scene_manifest_loader else "level_scenes_sized_no_fit"
                    if CFG.scene_observed_sizes else "level_scenes_fixed")),
            render("play_model_contract", "predicates"),
        ])
    if supplied_model:
        parts = [
            render("play_model_contract", "intro_supplied"),
            render("play_model_contract", "predicates"),
        ]
        if partially_observable:
            parts.append(render("play_model_contract", "predicates_latent"))
        return _join_contract(parts)
    if scene_built:
        # Under belief_material_lines the draws of an undeclared material
        # follow the recordings instead of its plausible range alone;
        # under belief_keep_undeclared_materials no draw moves it.
        # With a fit that no draw follows, the fit and every rollout keep
        # the scene's value of it.
        if fitted_materials:
            section = "undeclared_materials_fitted"
        elif CFG.belief_keep_undeclared_materials:
            section = "undeclared_materials_declared_only"
        elif CFG.belief_material_lines:
            section = "undeclared_materials_lined"
        else:
            section = "undeclared_materials_sampled"
        undeclared = (render("subclass_model",
                             section,
                             plausible_ranges=plausible_materials_text())
                      if sampled_materials or fitted_materials else render(
                          "subclass_model", "undeclared_materials_kept"))
        # Under scene_observed_sizes the base gives box and sphere bodies
        # each level's observed sizes.
        if CFG.scene_manifest_loader:
            levels_section = "level_scenes_loaded"
        elif CFG.scene_observed_sizes:
            levels_section = ("level_scenes_cameras_sized"
                              if CFG.continual_rgbd_observation else
                              "level_scenes_sized")
        else:
            levels_section = "level_scenes_fixed"
        if declared_text and levels_section != "level_scenes_fixed":
            levels_section += "_no_fit"
        scene = {
            "undeclared_materials": undeclared,
            "feature_scorer":
            "the harness scores" if declared_text else "the fit scores",
            "level_scenes": render("subclass_model", levels_section),
        }
        if CFG.continual_rgbd_scene_check:
            scene["level_scenes"] += "\n" + render("subclass_model",
                                                   "scene_check")
        if CFG.scene_manifest_loader:
            # With undeclared noise the prompt never mentions noise.
            scene["static_poses"] = render(
                "subclass_model", "static_poses_plain"
                if noise.enabled and not noise.declared else "static_poses")
        simulator = render(
            "subclass_model",
            _loaded(_built("simulator_scene"), "simulator_scene_loaded"),
            **scene)
    else:
        simulator = render("subclass_model", "simulator")
    parts = [
        render("play_model_contract", "intro"),
        simulator,
        render("subclass_model",
               "dynamics",
               changed_constants="changed parameter values"
               if declared_text else "newly fitted constants"),
    ]
    if partially_observable:
        # With undeclared noise the prompt never mentions noise at all.
        parts.append(
            render("subclass_model",
                   "memory",
                   base_class="SceneBase" if scene_built else "BaseSimulator",
                   estimate_errors="errors in the model and noisy input"
                   if noise.declared else "errors in the model"))
    parts.append(render("play_model_contract", "paramspec"))
    if noise.enabled and noise.declared and not frozen:
        parts.append(
            render(
                "play_model_contract", "observation_noise_declared"
                if declared_params_only else "observation_noise"))
    if physical_params_section:
        parts.append(physical_params_section)
    if declared_params_only and declared_text:
        parts.append(render("play_model_contract", "declared_values"))
    elif declared_params_only:
        # Without uncertainty decisions the declared ranges drive nothing.
        parts.append(
            render(
                "play_model_contract",
                "no_harness_fitting" if CFG.continual_uncertainty_decisions
                else "no_harness_fitting_point_estimate"))
    parts.append(render("play_model_contract", "predicates"))
    if partially_observable:
        parts.append(render("play_model_contract", "predicates_latent"))
    return _join_contract(parts)


def _join_contract(parts: List[str]) -> str:
    """Join contract sections, demoting every heading after the intro."""
    for index in range(1, len(parts)):
        parts[index] = parts[index].strip("\n")
        if parts[index].startswith("## "):
            parts[index] = "#" + parts[index]
    return "\n\n".join(parts)


def render_data_status(*, n_episodes: int, n_steps: int) -> str:
    """The status block of the direct agent: its recorded data."""
    return render("play_query",
                  "learning_model_free",
                  n_episodes=str(n_episodes),
                  n_steps=str(n_steps))


def build_play_query(*,
                     kind: str,
                     round_number: int,
                     level_number: int,
                     levels_total: int,
                     goal_nl: str,
                     goal_atoms: Sequence[str],
                     ledger: str,
                     context: str,
                     observation: str,
                     skills: str,
                     predicates: str,
                     types: str,
                     model: str,
                     journal: str,
                     attempts: str,
                     model_heading: str = "Model and data") -> str:
    """The message that opens one round of the run's conversation.

    ``kind`` is ``first`` (the run's first message), ``level`` (a new
    level in the same conversation), ``continue`` (the agent stopped
    before the level was settled) or ``resumed`` (after a preemption). A
    continuation is short: the conversation already holds the level.
    ``model_heading`` is the heading of the status block ``model``.
    """
    assert kind in ("first", "level", "continue", "resumed"), kind
    if kind == "first":
        opening = render("play_query", "opening_first")
    else:
        opening = render("play_query",
                         "opening_" + kind,
                         round_number=str(round_number),
                         level_number=str(level_number))
    instructions = render("play_query", "instructions")
    if kind == "continue":
        return render("play_query",
                      "skeleton_continue",
                      opening=opening,
                      ledger=ledger,
                      context=context,
                      observation=observation,
                      model_heading=model_heading,
                      model=model,
                      instructions=instructions)
    return render(
        "play_query",
        "skeleton",
        opening=opening,
        level_number=str(level_number),
        levels_total=str(levels_total),
        goal_nl=goal_nl or "(no description given; the atoms are the goal)",
        goal_atoms=", ".join(goal_atoms) if goal_atoms else
        "(not expressible in your predicates; the goal description above "
        "is the goal)",
        ledger=ledger,
        context=context,
        observation=observation,
        skills=skills,
        predicates=predicates,
        types=types,
        model_heading=model_heading,
        model=model,
        journal=journal or render("play_query", "no_journal"),
        attempts=attempts or render("play_query", "no_attempts"),
        instructions=instructions,
    )
