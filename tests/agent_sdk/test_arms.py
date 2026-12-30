"""The arm tables (``agent_sdk/arms.py``): what each arm of the benchmark has,
how the arms differ, and how the settings loader applies a table."""
from typing import Any, Dict

import pytest

from predicators import utils
from predicators.agent_sdk import arms
from predicators.settings import CFG, GlobalSettings
from scripts.cluster_utils import generate_run_configs

REHEARSAL = ("continual_rehearsal_gate", "continual_rehearsal_notes_gate",
             "continual_rehearsal_safe_plan",
             "continual_rehearsal_still_start",
             "continual_rehearsal_mean_verdict",
             "continual_rehearsal_win_first", "continual_practise_after_reset",
             "continual_claim_check", "continual_predictive_check",
             "continual_rehearsal_game_over", "continual_belief_window",
             "continual_pooled_level_init")
MODEL_CHECKS = ("continual_rehearsal_runnable_plan", "continual_wait_check",
                "continual_model_doubt_gate",
                "continual_plan_conditions_required",
                "continual_plan_conditions_strict",
                "continual_training_ready_gate",
                "continual_training_whole_plan_check",
                "continual_training_hold_step_share",
                "continual_plan_function", "continual_memory_noise_redraws",
                "pybullet_wrist_wrench")
FIT = ("code_sim_learning_prior_spans_bounds", "belief_material_lines",
       "continual_fit_reach_check", "continual_fit_bound_note",
       "belief_segment_temperature")


def _less(table: Dict[str, Any], *names: str) -> Dict[str, Any]:
    return {k: v for k, v in table.items() if k not in names}


def test_tables_hold_real_settings_of_registered_approaches() -> None:
    """Every key is a setting, and every table belongs to an approach that
    exists."""
    for name, table in arms.ARM_SETTINGS.items():
        for key in table:
            assert hasattr(GlobalSettings, key), (name, key)
    # pylint: disable-next=import-outside-toplevel
    from predicators.approaches.base_approach import BaseApproach
    registered = {
        cls.get_name()
        for cls in utils.get_all_subclasses(BaseApproach)
        if not cls.__abstractmethods__
    }
    assert set(arms.ARM_SETTINGS) <= registered


def test_empiric_is_the_joint_belief_with_its_workflow() -> None:
    """EMPIRIC: the joint belief every arm starts from, a fit over the agent's
    guesses, and decisions that wait for a rehearsal."""
    assert arms.EMPIRIC == {
        **arms.JOINT_BELIEF,
        "continual_require_model_on_test": True,
        "code_sim_learning_prior_spans_bounds": True,
        "continual_rehearsal_gate": True,
        "continual_rehearsal_notes_gate": True,
        "continual_rehearsal_safe_plan": True,
        "continual_rehearsal_still_start": True,
        "continual_restage_velocities": True,
        "continual_rehearsal_mean_verdict": True,
        "continual_rehearsal_win_first": True,
        "continual_practise_after_reset": True,
        "continual_claim_check": True,
        "continual_predictive_check": True,
        "continual_belief_velocities": True,
        "belief_material_lines": True,
        "continual_rehearsal_game_over": True,
        "continual_rehearsal_support_note": True,
        "continual_rehearsal_speed_note": True,
        "continual_fit_reach_check": True,
        "continual_fit_bound_note": True,
        "scene_observed_sizes": True,
        "belief_segment_temperature": True,
        "continual_belief_window": 64,
        "continual_pooled_level_init": True,
        "belief_keep_undeclared_materials": True,
        "scene_manifest_loader": True,
        "continual_rehearsal_runnable_plan": True,
        "continual_wait_check": True,
        "continual_model_doubt_gate": True,
        "continual_plan_conditions_required": True,
        "continual_plan_conditions_strict": True,
        "continual_training_ready_gate": True,
        "continual_training_whole_plan_check": True,
        "continual_training_hold_step_share": 0.5,
        "continual_plan_function": True,
        "continual_memory_noise_redraws": 8,
        "pybullet_wrist_wrench": True,
    }
    assert arms.JOINT_BELIEF["belief_joint_draws"] == 16
    assert arms.ORACLE_DYNAMICS == arms.JOINT_BELIEF


def test_no_harness_fitting_drops_what_acts_on_a_fit() -> None:
    """No harness fitting: EMPIRIC less the settings that act on a harness fit,
    with declared parameters only and no fit named to the agent."""
    assert arms.NO_HARNESS_FITTING == {
        **_less(arms.EMPIRIC, *FIT),
        "agent_sim_learn_declared_params_only": True,
        "agent_sim_learn_fit_invisible": True,
    }


def test_no_learning_drops_what_acts_on_a_model_file() -> None:
    """No learning: EMPIRIC less the settings that act on a model file, a fit
    or a parameter, with the simulator's source listed for reference."""
    dropped = FIT + MODEL_CHECKS + (
        "continual_require_model_on_test", "continual_rehearsal_support_note",
        "continual_rehearsal_speed_note", "belief_keep_undeclared_materials")
    assert arms.NO_LEARNING == {
        **_less(arms.EMPIRIC, *dropped),
        "agent_sim_learn_declared_params_only": True,
        "agent_sim_learn_fit_invisible": True,
        "continual_provide_simulator_source": True,
    }


def test_no_explicit_uncertainty_keeps_the_fit_and_no_rehearsal() -> None:
    """No explicit uncertainty: the settings of EMPIRIC that act on the fit and
    the scene, and none that reads a belief or a rehearsal."""
    table = arms.NO_EXPLICIT_UNCERTAINTY
    assert set(
        arms.EMPIRIC) - set(table) == set(REHEARSAL) | set(MODEL_CHECKS) | {
            "belief_material_lines", "continual_rehearsal_support_note",
            "continual_rehearsal_speed_note", "continual_fit_reach_check",
            "continual_fit_bound_note", "belief_segment_temperature",
            "belief_keep_undeclared_materials"
        }
    for name in ("continual_obs_noise_declared",
                 "continual_uncertainty_decisions",
                 "agent_sim_learn_param_uncertainty",
                 "agent_explorer_info_seeking",
                 "agent_explorer_info_seeking_adaptive",
                 "agent_explorer_info_seeking_noise_aware",
                 "code_sim_learning_interval_belief",
                 "code_sim_learning_rollout_noise_filter",
                 "continual_belief_frame"):
        assert table[name] is False, name
    assert table["belief_joint_draws"] == 0
    for name in ("continual_point_values_only",
                 "continual_require_model_on_test",
                 "code_sim_learning_prior_spans_bounds",
                 "scene_observed_sizes", "scene_manifest_loader",
                 "continual_restage_velocities",
                 "continual_belief_velocities"):
        assert table[name] is True, name


def test_baselines() -> None:
    """The Direct agent has no harness model and no belief; Direct + base
    simulator adds the scene assets and the loaded scene; WorldCoder writes its
    own program and invents no predicate."""
    direct = arms.DIRECT
    assert not direct["agent_planner_use_simulator"]
    assert not direct["continual_uncertainty_decisions"]
    assert direct["continual_provide_reward_model"]
    assert not direct["continual_provide_skills_reference"]
    assert "continual_provide_scene_package" not in direct
    # It reads the hand's sensor, as EMPIRIC does.
    assert direct["pybullet_wrist_wrench"]
    assert arms.EMPIRIC["pybullet_wrist_wrench"]
    assert arms.DIRECT_BASE_SIMULATOR == {
        **direct,
        "continual_provide_scene_package": True,
        "continual_provide_level_scenes": True,
        "scene_manifest_loader": True,
        "scene_observed_sizes": True,
        "continual_provide_simulator_source": True,
    }
    coder = arms.WORLDCODER
    assert not coder["continual_uncertainty_decisions"]
    assert not coder["continual_belief_frame"]
    assert not coder["program_world_model_invent_predicates"]
    assert not coder["continual_provide_skills_reference"]
    assert coder["continual_provide_level_scenes"]
    assert coder["continual_provide_scene_package"]
    # No baseline has a decision that waits for a rehearsal.
    for table in (direct, arms.DIRECT_BASE_SIMULATOR, coder):
        assert not set(REHEARSAL) & set(table)


@pytest.mark.parametrize("name", [
    "domino_turn_v2_general", "balance2_v2_general", "balloons_general",
    "boil_v5_general", "fan_v3_general", "fan_v4_general", "fan_v5_general",
    "balloons_v2_general", "balloons_v3_general", "balloons_v4_general",
<<<<<<< HEAD
    "boil_v6_general", "fan_v6_general", "fan_v7_general", "fan_v8_general",
    "bridge_general"
=======
    "balloons_v5_general", "boil_v6_general", "fan_v6_general",
    "fan_v7_general", "bridge_general"
>>>>>>> 5e9e1090f5e40a48b7b6228ecb89cb3faf899443
])
def test_empiric_and_direct_launch_with_the_same_flags(name: str) -> None:
    """A launch gives both agents the same flags, and those with the arm tables
    resolve to the benchmark's rules: what differs is what an arm is."""
    configs = {
        config.approach: config
        for config in generate_run_configs(
            "empiric/benchmark.yaml",
            batch_seeds=True,
            envs=[name],
            approaches=["from_assets_opus", "direct_opus"])
    }
    assert set(configs) == {
        "agent_continual_from_assets", "agent_continual_direct"
    }
    empiric, direct = (configs[a].flags
                       for a in ("agent_continual_from_assets",
                                 "agent_continual_direct"))
    assert empiric == direct
    for approach, holds in (("agent_continual_from_assets", True),
                            ("agent_continual_direct", False)):
        flags = {
            key: utils.string_to_python_object(str(value))
            for key, value in empiric.items() if hasattr(GlobalSettings, key)
        }
        utils.reset_config(dict(flags, approach=approach))
        assert CFG.continual_training_whole_plan_check is holds
        assert CFG.continual_training_hold_step_share == (0.5
                                                          if holds else 1.0)
        assert CFG.continual_plan_function is holds
        assert CFG.continual_exact_first_observation is True
        assert CFG.continual_raw_control_disallowed == "all"
        assert not CFG.continual_wall_clock_hours
        assert CFG.skill_library == "general"
        assert CFG.skill_motion_plan_extra_seeds == 0
        assert CFG.belief_keep_cut_ranges is False
        assert CFG.pybullet_wrist_wrench is True
    utils.reset_config({})


def test_loader_applies_a_table_under_the_command_line() -> None:
    """A run that names an arm's approach gets the arm's settings; a flag the
    run gives overrides them; another approach keeps the defaults."""
    utils.reset_config({"approach": "agent_continual_from_assets"})
    for key, value in arms.EMPIRIC.items():
        assert getattr(CFG, key) == value, key
    utils.reset_config({
        "approach": "agent_continual_from_assets",
        "continual_rehearsal_gate": False,
        "belief_joint_draws": 4,
    })
    assert CFG.continual_rehearsal_gate is False
    assert CFG.belief_joint_draws == 4
    assert CFG.continual_claim_check is True
    utils.reset_config({"approach": "agent_continual"})
    assert CFG.continual_rehearsal_gate is False
    assert CFG.belief_joint_draws == GlobalSettings.belief_joint_draws
    utils.reset_config({})
