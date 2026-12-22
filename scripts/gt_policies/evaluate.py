"""Play the ground-truth policy of a domain on many tasks and count the wins.

Each task runs in the true environment, from its true state, with the
general skills and with the flags of the EMPIRIC setting
(``scripts/configs/empiric``). Nothing here is shown to an agent.

Usage, from the root of the repository::

    PYTHONPATH=. python scripts/gt_policies/evaluate.py --env balance \
        --seeds 0 1 2 --test-tasks 5 --out /path/to/results.jsonl

``--env`` is a short name (domino, balance, fan, balloons, boil) or the name
of a setting in ``envs.yaml``. ``--flags`` overrides settings as NAME=VALUE.
"""
import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import yaml

from predicators import utils

SETTINGS = {
    "domino": "domino_turn_v2_general",
    "balance": "balance2_v2_general",
    "fan": "fan_v3_general",
    "balloons": "balloons_general",
    "boil": "boil_v5_general",
}
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                          "configs", "empiric")


def load_flags(setting: str) -> Tuple[str, Dict[str, Any]]:
    """The env name and the flags of an EMPIRIC setting."""
    with open(os.path.join(CONFIG_DIR, "common.yaml"), encoding="utf-8") as f:
        flags = dict(yaml.safe_load(f)["FLAGS"])
    with open(os.path.join(CONFIG_DIR, "envs.yaml"), encoding="utf-8") as f:
        env = yaml.safe_load(f)["ENVS"][setting]
    flags.update(env["FLAGS"])
    flags.pop("log")  # an argument of main.py, not a setting
    return env["NAME"], flags


def main() -> None:
    """Evaluate one policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--train-tasks", type=int, default=None)
    parser.add_argument("--test-tasks", type=int, default=1)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--only",
                        type=int,
                        default=None,
                        help="play only the task with this index")
    parser.add_argument("--skill-seeds",
                        type=int,
                        nargs="+",
                        default=[0],
                        help="seeds of the motion planner, one episode each")
    parser.add_argument("--flags", nargs="*", default=[])
    parser.add_argument("--out", default="")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    env_name, flags = load_flags(SETTINGS.get(args.env, args.env))
    for item in args.flags:
        name, value = item.split("=", 1)
        flags[name] = yaml.safe_load(value)
    if args.train_tasks is not None:
        flags["num_train_tasks"] = args.train_tasks
    flags["num_test_tasks"] = args.test_tasks
    flags.update({"continual_render": False, "continual_make_video": False})
    wins = total = 0
    for seed in args.seeds:
        for row in _play_seed(env_name, flags, seed, args):
            total += 1
            wins += row["won"]
            print(json.dumps(row), flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    print(f"{args.env}: {wins} of {total} won", flush=True)


def _play_seed(env_name: str, flags: Dict[str, Any], seed: int,
               args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Every requested task of one seed, one row each."""
    # pylint: disable=import-outside-toplevel
    from predicators.envs import create_new_env
    from predicators.ground_truth_models import get_gt_options, get_gt_policy
    from predicators.ground_truth_models.gt_policy import SkillResult, \
        run_gt_policy
    from predicators.run.episode import EpisodeRunner, EpisodeState
    from predicators.settings import CFG

    sys.argv = [
        "main.py", "--env", env_name, "--approach", "random_options", "--seed",
        str(seed)
    ]
    utils.reset_config({
        "env": env_name,
        "approach": "random_options",
        "seed": seed,
        **flags
    })
    logging.getLogger().setLevel(logging.ERROR)
    env = create_new_env(env_name, do_cache=True, use_gui=False)
    tasks = {
        "train": env.get_train_tasks(),
        "test": env.get_test_tasks(),
    }
    skills = {o.name: o for o in get_gt_options(env_name)}
    rows = []
    for split in args.splits:
        for idx, env_task in enumerate(tasks[split]):
            if args.only is not None and idx != args.only:
                continue
            for skill_seed in args.skill_seeds:
                utils.update_config({"seed": seed})
                fresh = env.make_fresh_test_instance() or env
                runner = EpisodeRunner(
                    fresh,
                    horizon=CFG.continual_episode_horizon,
                    max_option_steps=CFG.max_num_steps_option_rollout,
                    predicates=env.predicates)
                init = runner.reset(split, idx)
                # The planner reads its seed from the settings.
                utils.update_config({"seed": seed + 1000 * skill_seed})
                trace: List[Tuple[str, str, int]] = []

                # pylint: disable-next=dangerous-default-value
                def execute(option: Any,
                            run: Any = runner,
                            log: Any = trace) -> Tuple[SkillResult, bool]:
                    out = run.run_option(option)
                    params = " ".join(f"{x:.4g}" for x in option.params)
                    log.append(
                        (f"{option.name}[{params}]", out.status, out.steps))
                    if args.verbose:
                        print("   ",
                              run.num_steps,
                              *log[-1],
                              out.reason,
                              flush=True)
                    over = out.episode_state is not EpisodeState.NOT_FINISHED
                    return SkillResult(out.observation,
                                       out.status == "succeeded", out.reason,
                                       out.steps), over

                start = time.time()
                task = env_task.task.replace_init(init) if hasattr(
                    env_task.task, "replace_init") else _with_init(
                        env_task.task, init)
                error = ""
                try:
                    run_gt_policy(get_gt_policy(env_name), task, skills,
                                  execute)
                except AssertionError as e:
                    error = f"policy error: {e}"
                rows.append({
                    "env":
                    env_name,
                    "seed":
                    seed,
                    "split":
                    split,
                    "task":
                    idx,
                    "skill_seed":
                    skill_seed,
                    "won":
                    runner.episode_state is EpisodeState.WIN,
                    "end":
                    error or runner.reason or runner.episode_state.value,
                    "steps":
                    runner.num_steps,
                    "skills":
                    len(trace),
                    "failed_skills":
                    sum(s == "failed" for _, s, _ in trace),
                    "seconds":
                    round(time.time() - start, 1),
                })
                utils.update_config({"seed": seed})
                if fresh is not env and hasattr(fresh, "dispose"):
                    fresh.dispose()
    return rows


def _with_init(task: Any, init: Any) -> Any:
    # pylint: disable-next=import-outside-toplevel
    import dataclasses
    return dataclasses.replace(task, init=init)


if __name__ == "__main__":
    main()
