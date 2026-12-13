"""Render review copies of the prompts each continual arm receives.

For every approach in a launcher config on one environment, this builds
the real approach, plays two scripted conversation rounds against the
real environment (one zero action, or one observation read for an arm
without raw control, then give up), and writes what the
agent would have been sent: the full system prompt with the sandbox
suffix, the sandbox CLAUDE.md, the reference files, the tool list with
descriptions, the first-round query and the continuation query. Each arm
gets one folder with one file per prompt part. Nothing is sent to a
model.

    python -m scripts.dump_continual_arm_prompts \
        --config empiric/benchmark.yaml \
        --domain balloons --out docs/prompt-review/2026-09-18-balloons

``--approaches`` names config entries, as the launcher's flag does, so a
parked arm (one the config SKIPs) can be rendered too:

    python -m scripts.dump_continual_arm_prompts \
        --config empiric/benchmark.yaml --domain boil \
        --approaches from_assets_point_opus --out /tmp/review
"""
import argparse
import asyncio
import os
import tempfile
from typing import Any, Dict, List

from predicators import utils
from predicators.agent_sdk.local_sandbox import _LOCAL_SANDBOX_SYSTEM_PROMPT
from predicators.agent_sdk.sandbox_prompts import build_claude_md
from predicators.agent_sdk.sandbox_setup import GeneratedReference
from predicators.agent_sdk.tools.assembly import create_mcp_tools
from predicators.approaches import create_approach
from predicators.envs import create_new_env
from predicators.ground_truth_models import get_gt_options
from predicators.run.continual import ContinualRun
from predicators.run.level_players import create_level_player
from predicators.settings import CFG
from predicators.structs import Dataset
from scripts.cluster_utils import RunConfig, generate_run_configs


def _tool_rows(tools: List[Any]) -> str:
    rows = ["| Tool | Description |", "| --- | --- |"]
    for tool in tools:
        desc = " ".join(str(tool.description).split())
        rows.append(f"| `{tool.name}` | {desc} |")
    return "\n".join(rows)


def _reference_source(source: Any) -> str:
    """Where a sandbox reference comes from, for the listing."""
    if isinstance(source, GeneratedReference):
        return f"generated from {source.origin}"
    return f"from `{source}`"


def _scripted_result() -> List[Dict[str, Any]]:
    return [{
        "type": "assistant",
        "content": [{
            "type": "text",
            "text": "done"
        }]
    }, {
        "type": "result",
        "subtype": "success",
        "num_turns": 1,
        "total_cost_usd": 0.0,
        "is_error": False,
        "result": "done",
        "session_id": "review",
        "usage": {},
    }]


def _has_tool(agent: Any, name: str) -> bool:
    tools = agent._tool_context.extra_mcp_tools  # pylint: disable=protected-access
    return any(t.name == name for t in tools)


def _call(agent: Any, name: str, **args: Any) -> str:
    tools = agent._tool_context.extra_mcp_tools  # pylint: disable=protected-access
    tool = next(t for t in tools if t.name == name)
    result = asyncio.run(tool.handler(dict(args)))
    return str(result["content"][0]["text"])


def dump_arm(cfg: RunConfig, seed: int, work_dir: str, out_dir: str) -> str:
    """Play two scripted rounds for one arm and write its review folder."""
    flags = {k: v for k, v in cfg.flags.items() if k != "log"}
    utils.reset_config({
        **flags,
        "env":
        cfg.env,
        "approach":
        cfg.approach,
        "seed":
        seed,
        "experiment_id":
        cfg.experiment_id,
        "continual_render":
        False,
        "continual_make_video":
        False,
        "continual_runs_dir":
        os.path.join(work_dir, cfg.approach, "runs"),
        "approach_dir":
        os.path.join(work_dir, cfg.approach, "saved"),
        "log_file":
        os.path.join(work_dir, cfg.approach, "log"),
    })
    env = create_new_env(cfg.env, do_cache=False, use_gui=False)
    agent: Any = create_approach(cfg.approach, env.predicates,
                                 get_gt_options(env.get_name()), env.types,
                                 env.action_space,
                                 [t.task for t in env.get_train_tasks()])
    queries: List[str] = []
    round_tools: List[List[Any]] = []
    first_calls: List[str] = []

    def query(message: str, *_args: Any,
              **_kwargs: Any) -> List[Dict[str, Any]]:
        queries.append(message)
        ctx = agent._tool_context  # pylint: disable=protected-access
        round_tools.append(list(ctx.extra_mcp_tools))
        if len(queries) == 1:
            # An arm without raw control has no env_step, so its first
            # round reads the observation and acts on nothing.
            if _has_tool(agent, "env_step"):
                first_calls.append("one zero action")
                _call(agent,
                      "env_step",
                      action=[0.0] * env.action_space.shape[0])
            else:
                first_calls.append("one observation read")
                _call(agent, "env_observe")
        else:
            # The two recorded rounds are over once the second query is
            # in. A training level refuses a give-up under
            # continual_refuse_training_give_up, and an arm that deploys
            # a supplied model every round never trips the idle guard,
            # so later rounds lift the refusal to end the run.
            if len(queries) > 2:
                utils.update_config(
                    {"continual_refuse_training_give_up": False})
            _call(agent, "give_up", note="prompt review")
        return _scripted_result()

    refuse_give_up = CFG.continual_refuse_training_give_up
    agent._query_agent_sync = query  # pylint: disable=protected-access
    agent.prepare_for_continual(Dataset([]))
    try:
        ContinualRun(env, agent, create_level_player(env, agent)).run()
    finally:
        # The prompt and the tool list below read the run's own setting.
        utils.update_config(
            {"continual_refuse_training_give_up": refuse_give_up})
    # The run is over, so no level's recording can keep the manifest the
    # reference files below rebuild.
    agent._play_session = None  # pylint: disable=protected-access

    # pylint: disable=protected-access
    system_prompt = agent._get_agent_system_prompt(
    ) + _LOCAL_SANDBOX_SYSTEM_PROMPT
    static_tools = create_mcp_tools(agent._tool_context,
                                    tool_names=agent._continual_tool_names())
    references = agent._get_sandbox_reference_files()
    # The arm's own CLAUDE.md, or the one every sandbox shares.
    claude_md = agent._get_sandbox_claude_md() or build_claude_md()
    # pylint: enable=protected-access
    dynamic = [
        t for t in round_tools[0]
        if t.name not in {s.name
                          for s in static_tools}
    ]
    sections = [
        ("1_system_prompt.md", "System prompt", system_prompt.strip()),
        ("2_sandbox_claude_md.md", "Sandbox CLAUDE.md", claude_md.strip()),
        ("3_reference_files.md", "Reference files",
         "\n".join(f"- `reference/{dst}` {_reference_source(src)}"
                   for dst, src in sorted(references.items())) or "(none)"),
        ("4_tools.md", "Tools", "\n".join([
            "Static protocol tools:",
            "",
            _tool_rows(static_tools),
            "",
            "Tools attached per round:",
            "",
            _tool_rows(dynamic) if dynamic else "(none)",
        ])),
        ("5_round_1_query.md", "Round 1 query (first round of the run)",
         queries[0].strip()),
        ("6_round_2_query.md",
         f"Round 2 query (continuation after {first_calls[0]})",
         queries[1].strip() if len(queries) > 1 else "(no second round)"),
    ]
    arm_dir = os.path.join(out_dir, cfg.approach)
    os.makedirs(arm_dir, exist_ok=True)
    for name, title, body in sections:
        with open(os.path.join(arm_dir, name), "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n{body}\n")
    index = [
        f"**`{cfg.approach}` on `{cfg.env}`**",
        "",
        f"Rendered from the launcher config with round key "
        f"`{cfg.experiment_id}`, seed {seed}, by "
        "`scripts/dump_continual_arm_prompts.py`. Two scripted rounds: "
        f"{first_calls[0]}, then give up. Nothing was sent to a model.",
        "",
        "The files follow the order in which the harness assembles the "
        "text:",
        "",
        *(f"{i}. [{title}]({name})"
          for i, (name, title, _) in enumerate(sections, start=1)),
        "",
    ]
    with open(os.path.join(arm_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index))
    return arm_dir


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(
        description="Render review copies of the continual arm prompts.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--approaches",
        default=None,
        help="Comma-separated approach keys of the config; a named key is "
        "rendered even when the config parks it. Defaults to every "
        "approach the config does not SKIP.")
    args = parser.parse_args()
    env_name = f"pybullet_{args.domain}"
    approaches = args.approaches.split(",") if args.approaches else None
    arms: Dict[str, RunConfig] = {}
    for cfg in generate_run_configs(args.config, False, approaches=approaches):
        if cfg.env == env_name and cfg.approach not in arms:
            arms[cfg.approach] = cfg
    os.makedirs(args.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work_dir:
        for approach in sorted(arms):
            path = dump_arm(arms[approach], args.seed, work_dir, args.out)
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
