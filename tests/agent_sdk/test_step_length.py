"""The task text says how long an environment step lasts, and says it right in
every domain."""
import re
from typing import Any

import pybullet as p
import pytest

from predicators import utils
from predicators.agent_sdk.play_prompts import PHYSICS_STEPS_PER_SECOND, \
    build_play_system_prompt, render_protocol, step_length_text
from predicators.agent_sdk.scene_simulator_prompts import \
    build_scene_simulator_system_prompt
from predicators.envs import create_new_env
from predicators.envs.pybullet_env import PyBulletEnv

# The domains of the benchmark.
_DOMAINS = [
    "pybullet_fan",
    "pybullet_balloons",
    "pybullet_boil",
    "pybullet_bridge",
    "pybullet_balance2",
    "pybullet_domino",
]
_STEP = "One environment step lasts 1/12 s (about 0.083 s) of real time."
_SIMULATOR = ("Your simulator covers one step with 20 physics steps of "
              "1/240 s.")


@pytest.mark.parametrize("name", _DOMAINS)
def test_the_text_matches_the_engine(name: str) -> None:
    """The numbers in the text are the env's own, at the default setting and at
    another one."""
    utils.reset_config({
        "env": name,
        "num_train_tasks": 1,
        "num_test_tasks": 1
    })
    env = create_new_env(name, do_cache=False, use_gui=False)
    assert isinstance(env, PyBulletEnv)
    assert step_length_text(simulator=True) == f"{_STEP} {_SIMULATOR}"
    client = env._physics_client_id  # pylint: disable=protected-access
    engine = p.getPhysicsEngineParameters(physicsClientId=client)
    assert engine["fixedTimeStep"] == pytest.approx(1 /
                                                    PHYSICS_STEPS_PER_SECOND)
    # The engine does not divide its step further.
    assert engine["numSubSteps"] in (0, 1)
    for substeps in (20, 10):
        utils.update_config({"pybullet_sim_steps_per_action": substeps})
        text = step_length_text(simulator=True)
        found = re.search(
            r"lasts (\d+)/(\d+) s \(about ([\d.]+) s\).* with (\d+) physics "
            r"steps of 1/(\d+) s", text)
        assert found is not None, text
        over, under, about, steps, rate = (float(g) for g in found.groups())
        assert over / under == pytest.approx(env.seconds_per_step())
        assert about == pytest.approx(env.seconds_per_step(), rel=0.01)
        assert steps / rate == pytest.approx(env.seconds_per_step())
    env.dispose()


@pytest.mark.parametrize("name", _DOMAINS)
def test_both_agents_read_it(name: str) -> None:
    """EMPIRIC reads both sentences; Direct, which has no simulator, the first
    alone, and with the supplied simulator both."""
    utils.reset_config({"env": name})
    tools = ["env_observe", "skills_execute_plan"]
    empiric = build_play_system_prompt(["run_python"] + tools,
                                       model_contract="")
    assert empiric.count(f"{_STEP} {_SIMULATOR}") == 1
    direct = build_play_system_prompt(tools, model_contract="")
    assert direct.count(_STEP) == 1
    assert _SIMULATOR not in direct
    supplied = build_play_system_prompt(["run_python"] + tools,
                                        model_contract="",
                                        base_simulator=True)
    assert supplied.count(f"{_STEP} {_SIMULATOR}") == 1
    scene: Any = build_scene_simulator_system_prompt(["run_python"] + tools,
                                                     [])
    assert scene.count(f"{_STEP} {_SIMULATOR}") == 1


def test_an_env_off_the_engine_says_nothing() -> None:
    """The step of an env that is not on the engine has no such length."""
    utils.reset_config({"env": "cover"})
    assert step_length_text(simulator=True) == ""
    assert "One environment step lasts" not in render_protocol()
