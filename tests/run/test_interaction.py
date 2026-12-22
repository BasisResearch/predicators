"""Behavioral parity and interruption tests on real continual environments."""
import asyncio
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from predicators import utils
from predicators.approaches import create_approach
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.run.continual import ContinualRun, ProtocolSession
from predicators.run.episode import EpisodeState
from predicators.run.interaction import ExecutePlan, ExecuteSkill, \
    ExecutionObserver, ExecutionProgress, GiveUp, PrimitiveAction, \
    RequestReset
from predicators.structs import Action


def _setup(path: Path, **flags: Any) -> Any:
    utils.reset_config({
        "env": "cover",
        "approach": "oracle",
        "seed": 5,
        "num_train_tasks": 1,
        "num_test_tasks": 0,
        "cover_num_blocks": 1,
        "cover_num_targets": 1,
        "cover_block_widths": [0.1],
        "cover_target_widths": [0.05],
        "cover_initial_holding_prob": 0.0,
        "experiment_protocol": "continual",
        "continual_render": False,
        # The requests under test are raw joint commands.
        "continual_raw_control_disallowed": "off",
        "continual_runs_dir": str(path),
        "continual_steps_per_level": 100,
        **flags,
    })
    env = create_new_env("cover", do_cache=False)
    skills = get_gt_options("cover")
    approach = create_approach("oracle", env.predicates, skills, env.types,
                               env.action_space,
                               [t.task for t in env.get_train_tasks()])
    return env, approach


def _frame(session: ProtocolSession) -> Dict[str, Any]:
    obs = session.observe()
    return {
        "objects": {str(o): obs.frame[o].tolist()
                    for o in obs.frame},
        "state": obs.state.value,
        "steps": obs.ledger.run_steps,
        "resets": obs.ledger.run_resets,
    }


@pytest.mark.parametrize("ending", ["win", "divergence", "horizon", "cap"])
def test_requests_preserve_trajectories(tmp_path: Path, ending: str) -> None:
    """Direct protocol calls and typed requests produce identical transitions,
    observations, counters and stopping behavior, including caps mid-plan."""

    def capture(use_executor: bool) -> Any:
        env, approach = _setup(
            tmp_path / str(use_executor),
            continual_episode_horizon=1 if ending == "horizon" else None,
            continual_steps_per_level=3 if ending == "cap" else 100)
        frames: List[Dict[str, Any]] = []
        actions: List[Any] = []

        class Player:
            """A scripted agent used to inspect driver behavior."""

            def play_level(self, session: ProtocolSession) -> None:
                """Drive the same commands through the selected interface."""
                frames.append(_frame(session))

                def changed() -> None:
                    frames.append(_frame(session))
                    episodes = session.level_episodes()
                    actions.append([[a.arr.tolist() for a in ep["actions"]]
                                    for ep in episodes])

                session.on_data_changed(changed)
                action = Action(np.array([0.0], dtype=np.float32))
                if use_executor:
                    asyncio.run(
                        session.executor.execute(PrimitiveAction(action),
                                                 ExecutionProgress()))
                    asyncio.run(
                        session.executor.execute(RequestReset("parity"),
                                                 ExecutionProgress()))
                else:
                    session.step(action)
                    session.reset("parity")
                approach.solve(session.observe().level.task, timeout=10)
                plan = getattr(approach, "_last_plan")
                expected = (set(session.observe().level.task.goal)
                            if ending == "divergence" else set())
                # An extra trailing action must never execute after WIN.
                requests = tuple(
                    ExecuteSkill(o, expected, "parity")
                    for o in [*plan, plan[0]])
                if use_executor:
                    progress = ExecutionProgress()
                    asyncio.run(
                        session.executor.execute(ExecutePlan(requests),
                                                 progress))
                else:
                    # Reference behavior of the original tool plan loop.
                    for request in requests:
                        result = session.invoke(request.option,
                                                request.expected, request.note)
                        if result.status != "succeeded" or result.diverged:
                            break
                        if result.outcome.episode_state is not \
                                EpisodeState.NOT_FINISHED:
                            break
                if ending != "win":
                    session.end_run("parity")

        card = ContinualRun(env, approach, Player()).run()
        lv = card.levels[0]
        assert len(actions) == len(frames) - 1
        assert actions and any(actions)
        return (frames, actions, card.end_reason, card.total_steps,
                card.total_resets, lv.won, lv.divergences,
                lv.skill_invocations, lv.failed_skill_invocations)

    assert capture(False) == capture(True)


@pytest.mark.parametrize("phase", ["before", "after"])
def test_reporting_error_stops_before_later_actions(tmp_path: Path,
                                                    phase: str) -> None:
    """A predicate or report error preserves the old tool's stopping point."""
    env, approach = _setup(tmp_path)

    class Player:
        """A scripted agent whose observation reporter fails."""

        def play_level(self, session: ProtocolSession) -> None:
            """Fail before or after the first skill of a solvable plan."""
            approach.solve(session.observe().level.task, timeout=10)
            plan = getattr(approach, "_last_plan")
            attempts: List[int] = []

            def fail(_: Any) -> None:
                raise ValueError("report failed")

            observer = ExecutionObserver(
                on_attempt=lambda: attempts.append(session.level_card().steps),
                before_skill=fail if phase == "before" else None,
                after_skill=fail if phase == "after" else None)
            progress = ExecutionProgress()
            request = ExecutePlan(tuple(ExecuteSkill(o) for o in plan))
            with pytest.raises(ValueError, match="report failed"):
                asyncio.run(
                    session.executor.execute(request, progress, observer))
            assert not session.executor.busy
            count = 0 if phase == "before" else 1
            assert progress.steps == progress.attempts == count
            assert attempts == ([] if phase == "before" else [0])
            session.executor.finish(GiveUp("done"))

    card = ContinualRun(env, approach, Player()).run()
    assert not card.levels[0].won
    assert card.total_steps == (0 if phase == "before" else 1)
