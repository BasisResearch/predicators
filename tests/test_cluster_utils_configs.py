"""The experiment config loader and the EMPIRIC benchmark config: includes,
parked entries, rounds and launch subsets."""
import os
import re
from typing import Any, Dict, List

import pytest
import yaml

from predicators.agent_sdk.arms import ARM_SETTINGS
from scripts.cluster_utils import SingleSeedRunConfig, generate_run_configs, \
    parse_seed_range

BENCHMARK = "empiric/benchmark.yaml"


def _benchmark_runs(**kwargs: Any) -> List[SingleSeedRunConfig]:
    runs = []
    for config in generate_run_configs(BENCHMARK, False, **kwargs):
        assert isinstance(config, SingleSeedRunConfig)
        runs.append(config)
    return runs


# The nine arms: the key of each entry and its registered approach.
ARMS = {
    "from_assets_opus": "agent_continual_from_assets",
    "direct_opus": "agent_continual_direct",
    "direct_scene_opus": "agent_continual_direct",
    "standalone_opus": "agent_continual_program_world_model",
    "direct_base_sim_opus": "agent_continual_direct_base_sim",
    "oracle_dynamics_opus": "agent_continual_oracle_dynamics",
    "from_assets_declared_opus": "agent_continual_from_assets_declared",
    "from_assets_point_opus": "agent_continual_from_assets_point",
    "from_assets_scene_opus": "agent_continual_from_assets_scene",
}


def test_benchmark_is_nine_arms_on_five_settings() -> None:
    """The default config runs the nine arms on the five settings, five seeds
    each, under the shared rules of the world."""
    runs = _benchmark_runs(round_name="r9")
    assert len(runs) == 9 * 5 * 5
    assert {r.seed for r in runs} == set(range(5))
    assert len({(r.experiment_id, r.seed) for r in runs}) == len(runs)
    assert {r.env
            for r in runs} == {
                "pybullet_balloons", "pybullet_bridge", "pybullet_boil",
                "pybullet_fan", "pybullet_domino"
            }
    assert {(r.experiment_id.split("-", 1)[1], r.approach)
            for r in runs} == {(f"{key}_r9", name)
                               for key, name in ARMS.items()}
    for run in runs:
        flags = run.flags
        assert flags["agent_sdk_model_name"] == "claude-opus-5"
        assert flags["experiment_protocol"] == "continual"
        assert flags["partially_observable"]
        assert flags["continual_wall_clock_hours"] == 48.0
        assert "auto_resume" in run.args
        # The rules of the world and the harness are shared: every arm
        # runs under the same ones.
        assert flags["continual_raw_step_limit"] is True
        assert flags["continual_refuse_training_give_up"] is True
        assert flags["continual_record_until_rest"] is True
        assert flags["pybullet_solver_residual_threshold"] == 0.0
        # What makes the approach its arm is the arm's table, which the
        # settings loader applies under these flags: no entry and no
        # shared flag sets a value of the table.
        assert not set(flags) & set(ARM_SETTINGS[run.approach])
        # Direct + scene is the Direct agent with the scene assets.
        assert bool(flags.get("continual_provide_scene_package")) == (
            "direct_scene" in run.experiment_id)
        assert bool(flags.get("continual_provide_level_scenes")) == (
            "direct_scene" in run.experiment_id)
        if run.env == "pybullet_bridge":
            assert flags["bridge_train_span_blocks"] == 3
            assert flags["bridge_test_span_blocks"] == 4
            assert flags["continual_steps_per_level"] == 10000
        else:
            assert flags["continual_steps_per_level"] == 5000
        if run.env == "pybullet_balloons":
            assert flags["num_train_tasks"] == 2
            assert flags["balloons_goal_dwell_steps"] == 25
        if run.env == "pybullet_fan":
            assert flags["fan_ramp_transfer"]
            assert flags["fan_ramp_rise"] == 0.003
        if run.env == "pybullet_boil":
            assert flags["boil_num_jugs_test"] == [2]
        if run.env == "pybullet_domino":
            assert flags["domino_contact_verdict"] is True


def test_arm_names_say_nothing_of_what_an_arm_leaves_out() -> None:
    """The agent reads its run folder's path, which holds the approach's name
    and the entry's key, so neither names what an arm does not have."""
    refused = {
        "from_assets_point_opus": ("uncertain", "nois", "belief"),
        "from_assets_declared_opus": ("fit", ),
        "from_assets_scene_opus": ("learn", "fit", "param", "mechan", "ablat"),
        "direct_opus": ("model", "free", "baseline", "ablat"),
        "direct_scene_opus": ("model", "free", "baseline", "ablat"),
    }
    for key, words in refused.items():
        for word in words:
            assert word not in ARMS[key] + " " + key, (key, word)
    assert not re.search(r"\bmf\b", " ".join(ARMS) + " ".join(ARMS.values()))


def test_benchmark_subsets_and_rounds() -> None:
    """--envs, --approaches and --seeds pick a subset; --round names every
    experiment id."""
    runs = _benchmark_runs(round_name="fan_fix_r1",
                           envs=["fan"],
                           approaches=["from_assets_opus", "direct_opus"],
                           seeds=parse_seed_range("2-4"))
    assert sorted({r.experiment_id
                   for r in runs}) == [
                       "fan-direct_opus_fan_fix_r1",
                       "fan-from_assets_opus_fan_fix_r1"
                   ]
    assert sorted(r.seed for r in runs) == [2, 2, 3, 3, 4, 4]
    with pytest.raises(ValueError, match="unknown envs"):
        _benchmark_runs(round_name="r1", envs=["fan_maze"])
    with pytest.raises(ValueError, match="unknown approaches"):
        _benchmark_runs(round_name="r1", approaches=["mb_sonnet"])
    with pytest.raises(ValueError, match="letters, digits"):
        _benchmark_runs(round_name="r 1")


def test_continual_launch_requires_a_round() -> None:
    """A launch that could resume an earlier one's run folders fails until it
    names a round."""
    with pytest.raises(ValueError, match="name a round"):
        _benchmark_runs(require_round=True)
    assert _benchmark_runs(round_name="r2", require_round=True)


def test_parse_seed_range() -> None:
    """Seed ranges are N or N-M, inclusive."""
    assert parse_seed_range("3") == (3, 1)
    assert parse_seed_range("0-4") == (0, 5)
    for bad in ("4-2", "a", "1-", "-3"):
        with pytest.raises(ValueError):
            parse_seed_range(bad)


def _write(configs_dir: str, name: str, content: Dict[str, Any]) -> None:
    with open(os.path.join(configs_dir, name), "w", encoding="utf-8") as f:
        yaml.safe_dump(content, f)


def test_includes_skip_round_and_precedence(monkeypatch: Any,
                                            tmp_path: Any) -> None:
    """A launcher includes menus and a common file; parked entries stay out
    unless selected, the ROUND key names the ids, and env flags override arm
    flags, which override the common ones."""
    configs_dir = tmp_path / "configs"
    os.makedirs(configs_dir / "menu")
    _write(
        str(configs_dir), "common.yaml", {
            "START_SEED": 0,
            "NUM_SEEDS": 1,
            "ARGS": ["debug"],
            "FLAGS": {
                "shared": 1,
                "over": "common"
            }
        })
    _write(
        str(configs_dir / "menu"), "envs.yaml", {
            "ENVS": {
                "balloons": {
                    "NAME": "pybullet_balloons",
                    "FLAGS": {
                        "over": "env"
                    }
                },
                "bridge": {
                    "NAME": "pybullet_bridge",
                    "SKIP": True
                }
            }
        })
    _write(
        str(configs_dir / "menu"), "arms.yaml", {
            "APPROACHES": {
                "mb": {
                    "NAME": "agent_continual",
                    "FLAGS": {
                        "gate": True,
                        "over": "arm"
                    }
                }
            }
        })
    _write(
        str(configs_dir), "launch.yaml", {
            "includes": ["common.yaml", "menu/envs.yaml", "menu/arms.yaml"],
            "ROUND": "r2",
            "APPROACHES": {
                "mb": {
                    "FLAGS": {
                        "round": 2
                    }
                }
            }
        })
    monkeypatch.setattr("scripts.cluster_utils.os.path.realpath",
                        lambda _: str(tmp_path / "cluster_utils.py"))
    runs = list(generate_run_configs("launch.yaml", batch_seeds=True))
    assert [r.experiment_id for r in runs] == ["balloons-mb_r2"]
    run = runs[0]
    assert run.approach == "agent_continual"
    assert run.env == "pybullet_balloons"
    assert run.flags["gate"] is True
    assert run.flags["round"] == 2
    assert run.flags["shared"] == 1
    assert run.flags["over"] == "env"
    # A command-line round overrides the config's; naming a parked entry
    # launches it.
    runs = list(
        generate_run_configs("launch.yaml",
                             batch_seeds=True,
                             round_name="r3",
                             envs=["bridge"]))
    assert [r.experiment_id for r in runs] == ["bridge-mb_r3"]
