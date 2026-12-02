"""Tool-name rosters and the session tool-list surface."""
from typing import List, Optional

MCP_SERVER_NAME = "predicator_tools"

# Built-in Claude tools available to the sandboxed agent.
BUILTIN_TOOLS = [
    "Bash",
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "Task",
    "TaskOutput",
    "TaskStop",
    "TaskCreate",
    "TaskGet",
    "TaskUpdate",
    "TaskList",
]

# The one code-execution tool. Play sessions get the static instance
# built by ``create_mcp_tools`` (namespace = the BeliefProbe facade over
# the deployed belief model, predicators/agent_sdk/belief_probe.py);
# synthesis sessions attach their own instance under the same name
# (fit data + the probe over the candidate simulator), which replaces
# the static one at assembly.
EXPLORATION_TOOL_NAMES = [
    "run_python",
]
ALL_TOOL_NAMES = list(EXPLORATION_TOOL_NAMES)

# Name of the tool ``create_synthesis_tools`` builds for a synthesis
# session (the same ``run_python`` name as the solve-phase instance -
# see EXPLORATION_TOOL_NAMES). ``tests/agent_sdk/test_tool_registry.py``
# asserts that the factory output matches this tuple. Predicate drafts
# are loaded through the probe (``sim.predicates()``), not through tools.
SYNTHESIS_TOOL_NAMES = ("run_python", )


def get_allowed_tool_list(tool_names: Optional[List[str]] = None) -> List[str]:
    """Compute the allowed_tools list for the agent SDK.

    ``tool_names`` is the caller's declared tool surface; it may mix
    static MCP names (in ``ALL_TOOL_NAMES``) with names of dynamic
    ``SdkMcpTool`` instances supplied via ``ctx.extra_mcp_tools``. We do
    not silently filter — typos surface as "unknown tool" errors from
    the SDK rather than as missing-allowlist mysteries. Passing ``None``
    keeps the legacy "all static MCP tools" default.
    """
    prefix = f"mcp__{MCP_SERVER_NAME}__"
    names = list(ALL_TOOL_NAMES) if tool_names is None else list(tool_names)
    return [f"{prefix}{n}" for n in names]
