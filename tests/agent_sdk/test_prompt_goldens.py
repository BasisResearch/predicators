"""Golden renders of every agent prompt.

Each phase's system prompt and query is rendered for a fixed
configuration and compared byte-for-byte against
``tests/agent_sdk/prompt_goldens/<name>.md``. The goldens are the
reviewable form of the prompts: a change to a template or a builder
shows up as a diff of the text the agent actually receives.

To accept a deliberate change, regenerate the goldens and review the
diff::

    UPDATE_PROMPT_GOLDENS=1 pytest tests/agent_sdk/test_prompt_goldens.py
"""
import difflib
import glob
import os
import re
from typing import Any

import pytest

from predicators import utils
from predicators.agent_sdk import play_prompts
from predicators.agent_sdk.prompt_templates import _PROMPTS_DIR, \
    load_sections, placeholders, render
from predicators.agent_sdk.sandbox_prompts import build_claude_md
from predicators.agent_sdk.scene_simulator_prompts import \
    build_scene_simulator_system_prompt
from predicators.agent_sdk.tools.continual_tools import CONTINUAL_TOOL_NAMES, \
    play_tool_names
from predicators.approaches.agent_continual_frozen_approach import \
    AgentContinualOracleDynamicsApproach

_GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "prompt_goldens")

# -- golden comparison -------------------------------------------------------


def _check_golden(name: str, text: str) -> None:
    path = os.path.join(_GOLDEN_DIR, f"{name}.md")
    if os.environ.get("UPDATE_PROMPT_GOLDENS"):
        os.makedirs(_GOLDEN_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return
    assert os.path.isfile(path), (
        f"missing golden {path}; run with UPDATE_PROMPT_GOLDENS=1")
    with open(path, "r", encoding="utf-8") as f:
        expected = f.read()
    if text != expected:
        diff = "\n".join(
            difflib.unified_diff(expected.splitlines(),
                                 text.splitlines(),
                                 fromfile=f"{name}.md (golden)",
                                 tofile=f"{name} (rendered)",
                                 lineterm=""))
        if not diff:
            # A line diff cannot show an editor's added final newline.
            diff = ("(no line differs: the texts differ only in line "
                    "endings or a trailing newline)")
        pytest.fail(f"prompt {name} drifted from its golden; review the diff "
                    f"and rerun with UPDATE_PROMPT_GOLDENS=1 to accept:\n"
                    f"{diff}")


# -- template hygiene --------------------------------------------------------


def test_templates_use_plain_dashes_and_declared_sections() -> None:
    """Templates contain no em dashes, and every section is named once.

    A file without section markers is a reference document handed to the
    agent verbatim (``public_skills.md``), not a template; it still
    keeps to plain dashes.
    """
    paths = sorted(glob.glob(os.path.join(_PROMPTS_DIR, "*.md")))
    assert paths
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        assert "—" not in text, path
        if "<!-- section:" not in text:
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        assert load_sections(name)


def test_render_rejects_missing_and_unused_placeholders() -> None:
    """A template placeholder without a value, or a value without a
    placeholder, fails loudly instead of shipping literal text."""
    with pytest.raises(AssertionError):
        render("subclass_model", "physical_params")
    with pytest.raises(AssertionError):
        render("subclass_model", "physical_params", param_list="p", extra="x")
    assert placeholders("a __B__ c __B__ __D__") == ["B", "D"]


def test_rendered_prompts_have_no_leftover_placeholders() -> None:
    """No rendered prompt carries an unsubstituted ``__NAME__``."""
    marker = re.compile(r"__[A-Z][A-Z0-9_]*__")
    contract = play_prompts.build_model_contract(partially_observable=True)
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    for text in (play_prompts.build_play_system_prompt(
            tools, model_contract=contract), build_claude_md()):
        assert not marker.search(text), marker.search(text)


def test_golden_sandbox_claude_md() -> None:
    """The sandbox CLAUDE.md."""
    _check_golden("sandbox_claude_md", build_claude_md())


# -- learn -------------------------------------------------------------------


@pytest.mark.parametrize("model_based,noise,repair", [
    (True, False, False),
    (True, True, True),
    (False, False, False),
    (False, True, True),
])
def test_golden_continual_system(model_based, noise, repair):
    """Review the whole prompt, including gated modeling and noise guidance."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01 if noise else 0.0,
        "continual_obs_noise_orientation": 0.02 if noise else 0.0,
        "agent_model_repair": repair,
    })
    tools = play_tool_names(CONTINUAL_TOOL_NAMES)
    contract = ""
    if model_based:
        tools = ["run_python"] + tools
        contract = play_prompts.build_model_contract(partially_observable=True)
    text = play_prompts.build_play_system_prompt(tools,
                                                 model_contract=contract)
    arm = "mb" if model_based else "mf"
    variant = "noisy_repair" if noise else "exact"
    _check_golden(f"continual_system_{arm}_{variant}", text)
    assert "__" not in text.replace("__init__", "")
    if model_based:
        assert "AGENT_PARAM_SPECS" in text
        assert not re.search(r"(?<!AGENT_)\bPARAM_SPECS\b", text)
        assert "always false on real observations" not in text
        assert "a usable veto" not in text
        assert "trials>=2, solved=True" in text and "contacts=True" in text
    else:
        assert "simulator.py" not in text and "sim.fit" not in text
    utils.reset_config({})


def test_golden_continual_system_joint_belief():
    """EMPIRIC's prompt as the experiments run it (16 joint draws): one
    rehearsal over the joint draws replaces the trial, solved and belief-draw
    flags, which the prompt no longer offers."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_orientation": 0.02,
        "agent_model_repair": True,
        "belief_joint_draws": 16,
    })
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    contract = play_prompts.build_model_contract(partially_observable=True)
    text = play_prompts.build_play_system_prompt(tools,
                                                 model_contract=contract)
    _check_golden("continual_system_mb_joint", text)
    assert "__" not in text.replace("__init__", "")
    assert render("play_system", "final_rehearsal_joint") in text
    assert "scores up to 8 proposals on the joint draws" in text
    for legacy in ("trials>=2", "solved=True", "belief_draws"):
        assert legacy not in text
    utils.reset_config({})


@pytest.mark.parametrize("kind", ["first", "level", "continue", "resumed"])
def test_golden_continual_query(kind):
    """Each round kind keeps live state separate from persistent
    instructions."""
    text = play_prompts.build_play_query(
        kind=kind,
        round_number=2,
        level_number=1,
        levels_total=3,
        goal_nl="Move the widget to the fixture.",
        goal_atoms=[],
        ledger="[ledger] 12 steps; no resets",
        context="[context] 4k tokens",
        observation="[episode] NOT_FINISHED\n[objects] widget: x=0.2",
        skills="Move(widget, fixture)[offset]",
        predicates="(none)",
        types="widget: x; fixture: x",
        model="No fit yet; 1 recorded episode.",
        journal="The first move fell short.\nTry a larger offset.",
        attempts="Round 1: 12 steps.")
    _check_golden(f"continual_query_{kind}", text)
    assert text.count("[ledger]") == text.count("[context]") == 1
    assert "[episode] NOT_FINISHED" in text


def test_golden_continual_system_scene_package():
    """The model arm with the real-to-sim arm's references lists them as the
    twin's scene package, not as a scene to build."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_orientation": 0.02,
        "agent_model_repair": True,
    })
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    contract = play_prompts.build_model_contract(partially_observable=True)
    refs = [
        "./reference/base_sim/pybullet_fan_base.py",
        "./reference/base_sim/pybullet_env.py",
        "./reference/base_sim/base_env.py",
        "./reference/scene/scene_manifest.json (9 bodies)",
        "./reference/assets/ (4 URDF and mesh files, named in the manifest)",
    ]
    text = play_prompts.build_play_system_prompt(tools,
                                                 base_sim_refs=refs,
                                                 model_contract=contract,
                                                 scene_package=True)
    _check_golden("continual_system_scene_package", text)
    assert "__" not in text.replace("__init__", "")
    assert "scene_manifest.json" in text and "URDF and mesh files" in text
    assert "already builds this scene" in text
    assert "SceneBase" not in text
    assert "sim.fit" in text


@pytest.mark.parametrize("lined", [False, True])
@pytest.mark.parametrize("kept", [False, True])
def test_undeclared_materials_section_follows_the_flag(lined, kept):
    """EMPIRIC from assets's scene contract says how the joint draws treat a
    material the model leaves undeclared: over its plausible range, under
    belief_material_lines only as far as the recordings allow, and under
    belief_keep_undeclared_materials (which takes precedence) not at all."""
    utils.reset_config({
        "belief_material_lines": lined,
        "belief_keep_undeclared_materials": kept
    })
    contract = play_prompts.build_model_contract(partially_observable=False,
                                                 scene_built=True,
                                                 sampled_materials=True)
    assert ("moves it only as far as the recordings allow" in contract) is \
        (lined and not kept)
    assert ("samples it over its plausible range" in contract) is \
        (not lined and not kept)
    assert ("No draw varies it" in contract) is kept
    # A declared material keeps its plausible floor in every mode.
    assert "A declared material's range covers at least its plausible " \
        "range" in contract
    assert "__PLAUSIBLE_RANGES__" not in contract
    utils.reset_config({})


@pytest.mark.parametrize("sized", [False, True])
def test_level_scenes_section_follows_the_flag(sized):
    """The scene contract says a box or sphere body takes each level's observed
    size under scene_observed_sizes, and asks for an edit of
    initialize_pybullet per level otherwise."""
    utils.reset_config({"scene_observed_sizes": sized})
    contract = play_prompts.build_model_contract(partially_observable=False,
                                                 scene_built=True,
                                                 sampled_materials=True)
    assert ("the base rebuilds the body at that size" in contract) is sized
    assert ("When a level's scene changes, edit `initialize_pybullet`"
            in contract) is not sized
    utils.reset_config({})


@pytest.mark.parametrize("gate", [False, True])
def test_rehearsal_gate_section_follows_the_flag(gate):
    """The system prompt announces the test-level rehearsal gate exactly when
    it is on and the joint belief can serve it."""
    utils.reset_config({
        "continual_rehearsal_gate": gate,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
    })
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert ("### Test-level steps wait for a joint rehearsal" in text) == gate
    utils.reset_config({
        "continual_rehearsal_gate": True,
        "belief_joint_draws": 0,
    })
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert "### Test-level steps wait for a joint rehearsal" not in text
    utils.reset_config({})


def test_model_check_sections_follow_their_flags():
    """Each model check has a section in the system prompt exactly when its
    setting is on; the plan line syntax shows conditions only then."""
    base = {
        "continual_rehearsal_gate": True,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
        "continual_predictive_check": True,
        "continual_obs_noise_position": 0.005,
    }
    heads = {
        "continual_rehearsal_runnable_plan":
        ("`THE MODEL CANNOT RUN THIS PLAN`",
         "Take every margin, timing and clearance"),
        "continual_plan_conditions_required":
        ("### Conditions on a plan line",
         "without conditions that its rehearsal kept in every draw"),
        "continual_plan_conditions_strict":
        ("### Conditions on a plan line", "holds in at least 90% of all draws",
         "at least 75% go on to win the rehearsed plan"),
        "continual_training_ready_gate":
        ("### Leave a training level with a model that is ready",
         "in fewer than 90% of them is refused",
         "After 50% of the run's steps any plan passes."),
        "continual_wait_check":
        ("rehearses a `Wait` request of 10 steps or more", ),
        "continual_model_doubt_gate": ("until `simulator.py` has changed", ),
        "continual_memory_noise_redraws":
        ("under other draws of the observation noise", ),
        "pybullet_wrist_wrench": ("### Wrist force and torque", ),
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    utils.reset_config(base)
    plain = play_prompts.build_play_system_prompt(tools)
    for names in heads.values():
        for name in names:
            assert name not in plain
    for flag, names in heads.items():
        value = 8 if flag == "continual_memory_noise_redraws" else True
        utils.reset_config({**base, flag: value})
        text = play_prompts.build_play_system_prompt(tools)
        for name in names:
            assert text.count(name) == 1, name
        assert not re.search(r"__[A-Z]+__", text)
    utils.reset_config({})


def test_strict_conditions_section_names_the_levels_it_covers() -> None:
    """The strict rules name a reset training level only where they apply to
    one; no other sentence of the prompt changes."""
    base = {
        "continual_rehearsal_gate": True,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
        "continual_plan_conditions_strict": True,
        "continual_practise_after_reset": True,
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    texts = []
    for test_only in (False, True):
        utils.reset_config({
            **base, "continual_strict_conditions_test_only":
            test_only
        })
        texts.append(play_prompts.build_play_system_prompt(tools))
    both = ("On a test level, and on a training level after its first reset, "
            "a motion request is refused")
    assert texts[0].count(both) == 1
    assert texts[1] == texts[0].replace(
        both, "On a test level a motion request is refused")
    assert "an experiment runs once you have rehearsed it" in texts[1]
    utils.reset_config({})


def test_direct_wrist_section_follows_its_flag() -> None:
    """The direct agent's prompt explains the hand's sensor exactly when the
    setting is on, and names no model and no predicate."""
    utils.reset_config({})
    plain = play_prompts.build_play_system_prompt(
        play_tool_names(CONTINUAL_TOOL_NAMES))
    assert "wrist" not in plain.lower()
    utils.reset_config({"pybullet_wrist_wrench": True})
    text = play_prompts.build_play_system_prompt(
        play_tool_names(CONTINUAL_TOOL_NAMES))
    utils.reset_config({})
    section = text.split("## Wrist force and torque")[1].split("\n## ")[0]
    assert "`wrist_wrench`" in section and "trajectories.pkl" in section
    for absent in ("simulat", "model", "predicate"):
        assert absent not in section, absent


def test_game_over_gate_section_follows_the_flag():
    """The rehearsal gate's section names the GAME_OVER share a test-level step
    may risk exactly when that gate is on."""
    base = {
        "continual_rehearsal_gate": True,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
    }
    utils.reset_config(base)
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert "end the episode in GAME_OVER during the request" not in text
    utils.reset_config({**base, "continual_rehearsal_game_over_gate": 0.25})
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert ("when more than 25% of its rehearsal's scored draws end the "
            "episode in GAME_OVER during the request") in text
    assert "Those `Wait` lines must cover the request's own" in text
    utils.reset_config({})


def test_win_first_section_follows_the_flag():
    """The rehearsal gate's section tells the agent to act on the highest P-hat
    exactly when the win-first flag is on, right after the gate."""
    base = {
        "continual_rehearsal_gate": True,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
    }
    rule = ("On a test level, act on the plan whose rehearsal from the "
            "current observation has the highest P-hat, and use cost only "
            "to break ties.")
    utils.reset_config(base)
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert rule not in text
    utils.reset_config({**base, "continual_rehearsal_win_first": True})
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert rule in text
    assert text.index("### Test-level steps wait for a joint rehearsal") < \
        text.index(rule)
    utils.reset_config({})


def test_wait_condition_section_follows_the_flag():
    """Only an arm that writes predicates reads the section on waiting for a
    condition, only under its flag, and the text names no environment."""
    utils.reset_config({
        "belief_joint_draws": 16,
        "continual_rehearsal_gate": True
    })
    title = "### Wait for a condition, then correct once the scene rests"
    model = ["run_python"] + list(CONTINUAL_TOOL_NAMES)
    assert title not in play_prompts.build_play_system_prompt(model)
    utils.update_config({"continual_wait_condition_prompt": True})
    system = play_prompts.build_play_system_prompt(model)
    assert title in system
    assert title not in play_prompts.build_play_system_prompt(
        list(CONTINUAL_TOOL_NAMES))
    # The lines on how a Wait stops and what it reads follow their own flags.
    stops, reads = "the plan stops there if lines are left", \
        "reads its condition on your observations"
    assert stops not in system and reads not in system
    utils.update_config({
        "continual_unmet_wait_stops": True,
        "continual_wait_reads_observation": True,
        "continual_stop_at_surprise": True
    })
    system = play_prompts.build_play_system_prompt(model)
    assert stops in system and reads in system
    section = system.split(title)[1].split("\n### ")[0].split("\n## ")[0]
    for word in ("fan", "ball", "switch", "water", "balloon", "glue", "domino",
                 "jug"):
        assert not re.search(rf"\b{word}s?\b", section, re.IGNORECASE)
    utils.reset_config({})


@pytest.mark.parametrize("check", [False, True])
def test_predictive_check_section_follows_the_flag(check):
    """The system prompt describes the predictive check exactly when it is on
    and joint rehearsals can feed it."""
    utils.reset_config({
        "continual_predictive_check": check,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
    })
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    heading = "### Each rehearsed step is checked against its rehearsal"
    assert (heading in text) == check
    utils.reset_config({
        "continual_predictive_check": True,
        "belief_joint_draws": 0,
    })
    text = play_prompts.build_play_system_prompt(
        ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))
    assert heading not in text
    utils.reset_config({})


@pytest.mark.parametrize(
    "arm", ["oracle_dynamics", "zero_shot", "no_fitting", "no_uncertainty"])
def test_golden_continual_system_ablation(arm):
    """Each comparison arm's prompt describes only what that arm can do."""
    flags = {
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_orientation": 0.02,
        "agent_model_repair": True,
    }
    if arm == "no_fitting":
        flags["agent_sim_learn_declared_params_only"] = True
    if arm == "no_uncertainty":
        flags.update({
            "continual_uncertainty_decisions": False,
            "agent_sim_learn_param_uncertainty": False,
            "agent_explorer_info_seeking": False,
            "agent_explorer_info_seeking_adaptive": False,
        })
    if arm == "no_uncertainty":
        flags["continual_obs_noise_declared"] = False
    # As the experiments run them: every arm but No uncertainty carries
    # the joint belief (scripts/configs/empiric/common.yaml and
    # approaches.yaml).
    flags["belief_joint_draws"] = 0 if arm == "no_uncertainty" else 16
    utils.reset_config(flags)
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)
    frozen = arm in ("oracle_dynamics", "zero_shot")
    contract = play_prompts.build_model_contract(
        partially_observable=True,
        declared_params_only=arm == "no_fitting",
        frozen=frozen,
        supplied_model=arm == "oracle_dynamics")
    options = {}
    if frozen:
        options = {
            "frozen_section": render("play_frozen", arm),
            "frozen_model_supplied": arm != "zero_shot",
            "oracle_dynamics": arm == "oracle_dynamics",
        }
    text = play_prompts.build_play_system_prompt(tools,
                                                 model_contract=contract,
                                                 **options)
    _check_golden(f"continual_system_{arm}", text)
    assert "__" not in text.replace("__init__", "")
    if frozen:
        assert "sim.fit" not in text
        assert "When the model disagrees" not in text
        assert "earns its keep" not in text
    if arm == "oracle_dynamics":
        oracle = object.__new__(AgentContinualOracleDynamicsApproach)
        # pylint: disable=protected-access
        assert oracle._play_prompt_options() == options
        shared = render("play_system",
                        "rehearsal_reliability",
                        state_rehearsal=render("play_system",
                                               "state_rehearsal_joint",
                                               states="plausible starting "
                                               "states"))
        assert shared in text
        assert shared in play_prompts.build_play_system_prompt(tools)
        restriction = ("do not fit, edit, or substitute a hand-built "
                       "dynamics model")
        assert restriction in text
        assert render("play_system", "robustness_oracle_joint") in text
        assert "checks replay verdicts across" not in text
    elif frozen or arm == "no_uncertainty":
        heading = "### State estimates, timing, and execution discrepancies"
        assert heading not in text
    if arm == "oracle_dynamics":
        assert "Model API reference" not in text
        assert "Predicate API reference" in text
        assert "supplied dynamics model" in text
    else:
        assert "Model API reference" in text
    if arm == "no_fitting":
        assert "No harness parameter fitting" in text
        assert "Do not implement an optimizer" not in text
        assert "have a fitted" not in text
    if arm == "no_uncertainty":
        assert "No explicit uncertainty handling" in text
        assert "latest observation as the current state" in text
        assert "do not average, smooth, or filter" in text
        for word in ("Observation noise", "sigma", "noisy", "denoise"):
            assert word not in text, word
        assert "Average only when" not in text
        assert "state smoothing" not in text
        assert "tests physical-parameter uncertainty" not in text
        assert "margin across models" not in text
        assert "what uncertainty could change" not in text
    utils.reset_config({})


@pytest.mark.parametrize("arm", ["empiric", "direct", "scene"])
@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("scalar", [0.0, 0.07])
def test_the_prompt_says_when_the_first_observation_is_exact(
        arm: str, scalar: float, exact: bool) -> None:
    """Every arm's prompt has the one line, once, and only under the flag; and
    then no rehearsal advice asks for frames of a level's untouched start."""
    utils.reset_config({
        "continual_obs_noise_position": 0.01,
        "continual_obs_noise_orientation": 0.02,
        "continual_obs_noise_scalar": scalar,
        "belief_joint_draws": 16,
        "continual_rehearsal_gate": True,
        "continual_rehearsal_safe_plan": True,
        "continual_training_whole_plan_check": True,
        "continual_exact_first_observation": exact,
    })
    tools = play_tool_names(CONTINUAL_TOOL_NAMES)
    if arm == "direct":
        text = play_prompts.build_play_system_prompt(tools, model_contract="")
    elif arm == "empiric":
        tools = ["run_python"] + tools
        text = play_prompts.build_play_system_prompt(
            tools,
            model_contract=play_prompts.build_model_contract(
                partially_observable=True))
    else:
        text = build_scene_simulator_system_prompt(["run_python"] + tools, [])
    readings = " and the exact value of every reading" if scalar else ""
    line = ("The first observation of each level, and the first after each "
            f"reset, gives the exact pose of every object{readings}; later "
            "ones have noise")
    assert text.count(line) == int(exact)
    if arm == "empiric":
        assert ("so a level's start needs no `Wait`" in text) == exact
        assert ("Few frames of the scene spread the start poses" in text) == \
            (not exact)
        assert ("are exact in the first observation only" in text) == \
            (exact and bool(scalar))
        # What the draws of a rehearsal vary: never where the bodies of an
        # exact start stand.
        assert ("where the bodies start" in text) == (not exact)
        assert ("every draw starts from the exact first observation"
                in text) == exact
        assert ("starting state" in text) == (not exact)
        assert text.count("at a level's start)") == 2 * int(exact)
        frozen = play_prompts.build_play_system_prompt(
            tools, frozen_section="The model is fixed.")
        assert ("plausible starting poses" in frozen) == (not exact)
        assert ("plausible poses of what has moved" in frozen) == exact
    utils.reset_config({})


def test_no_arm_reads_of_raw_control():
    """With raw control disallowed, the default, no system prompt names the
    tool, a raw action or the action space."""
    paths = glob.glob(os.path.join(_GOLDEN_DIR, "continual_system*.md"))
    assert len(paths) > 10
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        found = re.search(
            r"env_step|[Rr]aw (control|action|joint)|"
            r"action.space", text)
        assert found is None, (path, found)


@pytest.mark.parametrize("advice", [True, False])
def test_the_run_rules_speak_of_time_only_under_a_limit(advice: bool) -> None:
    """A run with no limit on its time does not mention it."""
    utils.reset_config({"continual_wall_clock_hours": 48.0})
    limited = play_prompts.render_protocol(advice)  # pylint: disable=protected-access
    assert "but uses wall-clock time." in limited
    assert "reset availability, wall-clock time, and any" in limited
    utils.update_config({"continual_wall_clock_hours": 0.0})
    free = play_prompts.render_protocol(advice)  # pylint: disable=protected-access
    assert "time" not in free.split("`GAME_OVER`")[0]
    assert "costs no environment steps or resets.\n" in free
    assert "reset availability, and any episode horizon" in free


def test_the_prompt_says_a_passed_plan_must_win_for_real() -> None:
    """Under continual_training_play_passed_plan the section on won training
    levels adds the real play, and nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "continual_rehearsal_gate": True,
        "continual_obs_noise_position": 0.005,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
        "continual_training_whole_plan_check": True,
        "continual_training_learn_prompt": True,
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)

    def prompt(play: bool) -> str:
        utils.reset_config({
            **config, "continual_training_play_passed_plan":
            play
        })
        return play_prompts.build_play_system_prompt(tools)

    without, told = prompt(False), prompt(True)
    start = told.index("That plan must then also win for real")
    last = "is not played again."
    end = told.index(last, start) + len(last) + 1
    assert "`play_passed_plan` resets the level" in told[start:end]
    assert " ".join((told[:start] + told[end:]).split()) == \
        " ".join(without.split())
    utils.reset_config({})


def test_the_losses_only_prompt_replaces_the_win_share_rule() -> None:
    """Under continual_test_losses_only the test rules name what could lose in
    place of the share of wins, each rule on a line of its own."""

    def prompt(**overrides: Any) -> str:
        utils.reset_config({
            "approach": "agent_continual_from_assets",
            "belief_joint_draws": 16,
            "continual_uncertainty_decisions": True,
            "continual_rehearsal_gate": True,
            "continual_obs_noise_position": 0.005,
            "continual_plan_conditions_required": True,
            "continual_plan_conditions_strict": True,
            "continual_training_ready_gate": True,
            **overrides,
        })
        return play_prompts.build_play_system_prompt(
            ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))

    plain = prompt()
    share = "\n- Of the draws that reach the expected outcome, at least 75% go"
    assert share in plain and "\nA test level allows no experiment. " in plain
    told = prompt(continual_test_losses_only=True)
    assert share not in told and "allows no experiment" not in told
    assert "\n- The rehearsal shows that the request does not lose" in told
    assert "a missed goal when the request ends the plan" not in told
    utils.reset_config({})


def test_the_prompt_tells_of_the_range_check() -> None:
    """Under continual_prediction_range_check the section on the predictive
    check gains the range check, and under continual_prediction_training_bar
    the bar with its numbers; nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "continual_rehearsal_gate": True,
        "continual_obs_noise_position": 0.005,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
        "continual_training_whole_plan_check": True,
        "continual_predictive_check": True,
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)

    def prompt(**overrides: Any) -> str:
        utils.reset_config({**config, **overrides})
        return play_prompts.build_play_system_prompt(tools)

    without = prompt()
    assert "OUTSIDE" not in without
    shown = prompt(continual_prediction_range_check=True)
    start = shown.index("The same check also compares each real line")
    last = "be wrong together."
    end = shown.index(last, start) + len(last) + 1
    assert "OUTSIDE means the reading is beyond every draw by more than" in \
        shown[start:end]
    assert shown[:start].rstrip().endswith("an edit of the file starts over.")
    assert "different motions" not in shown
    assert " ".join((shown[:start] + shown[end:]).split()) == \
        " ".join(without.split())
    held = prompt(continual_prediction_range_check=True,
                  continual_prediction_training_bar=True,
                  continual_prediction_bar_motions=4)
    assert ("your model must have predicted your last 4 different motions of "
            "the goal's objects, with at most 1 missed.") in held
    assert "moves at least 0.05 in a real line" in held
    assert not re.search(r"__[A-Z][A-Z0-9_]*__", held)
    # The bar alone, without the range check, adds nothing.
    assert prompt(continual_prediction_training_bar=True) == without
    utils.reset_config({})


def test_the_prompt_asks_for_a_predicate_on_the_least_margin() -> None:
    """Under continual_least_margin_prompt the text on plan conditions gains
    the advice, and nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "continual_rehearsal_gate": True,
        "continual_obs_noise_position": 0.005,
        "belief_joint_draws": 16,
        "continual_uncertainty_decisions": True,
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)

    def prompt(**overrides: Any) -> str:
        utils.reset_config({**config, **overrides})
        return play_prompts.build_play_system_prompt(tools)

    for rules in ("continual_plan_conditions_strict",
                  "continual_plan_conditions_required"):
        without = prompt(**{rules: True})
        told = prompt(**{rules: True, "continual_least_margin_prompt": True})
        start = told.index("Find the quantity your plan has the least margin")
        last = "repair it before you go on."
        end = told.index(last, start) + len(last) + 1
        assert "Check it before any step you can't undo." in told[start:end]
        assert " ".join((told[:start] + told[end:]).split()) == \
            " ".join(without.split())
    utils.reset_config({})


def test_the_learn_prompt_names_no_share_of_the_steps() -> None:
    """Under continual_training_learn_prompt the agent hears what a failing
    plan calls for, and of no share of the run's steps that lets one pass or
    opens the next level."""

    def prompt(**overrides: Any) -> str:
        utils.reset_config({
            "approach": "agent_continual_from_assets",
            "belief_joint_draws": 16,
            "continual_uncertainty_decisions": True,
            "continual_rehearsal_gate": True,
            "continual_obs_noise_position": 0.005,
            "continual_training_ready_gate": True,
            "continual_training_whole_plan_check": True,
            "continual_training_hold_step_share": 0.5,
            **overrides,
        })
        return play_prompts.build_play_system_prompt(
            ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES))

    learn = "your model is still wrong or unsure about something"
    plain = prompt()
    assert plain.count("50% of the run's steps") == 2 and learn not in plain
    assert "the next level opens only when one whole plan wins" in plain
    told = prompt(continual_training_learn_prompt=True)
    assert "of the run's steps" not in told and "last way out" not in told
    assert "the next level opens when one whole plan wins" in told
    assert "a plan that barely passes here will not pass there.\n" in told
    assert learn in told
    assert "not by narrowing ranges without evidence." in told
    # Where the budget is the only other end, the agent still hears it.
    told = prompt(continual_training_learn_prompt=True,
                  continual_training_hold_step_share=1.0)
    assert "without evidence. No other way leads to the next level" in told


@pytest.mark.parametrize("arm", ["fitted", "declared", "point"])
def test_the_whole_plan_prompt_rewords_the_step_that_cannot_be_undone(
        arm: str) -> None:
    """Under continual_whole_plan_first_step each from-assets arm is told to
    send a step that a level cannot undo as the first lines of a whole plan, a
    step that only measures included, and nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "belief_joint_draws": 0 if arm == "point" else 16,
        "continual_uncertainty_decisions": arm != "point",
        "agent_sim_learn_declared_params_only": arm == "declared",
        "continual_obs_noise_position": 0.005,
    }
    tools = ["run_python"] + play_tool_names(CONTINUAL_TOOL_NAMES)

    def prompt(**overrides: Any) -> str:
        utils.reset_config({**config, **overrides})
        return play_prompts.build_play_system_prompt(tools, scene_built=True)

    run = "rolled out" if arm == "point" else "rehearsed"
    old = [
        ", and choose it to exercise what this level combines that no "
        "training level showed.",
        "Make a measurement step only with parts some winning plan uses, "
        "and check first that " +
        ("the outcome its rollout predicts"
         if arm == "point" else "each outcome its rehearsal allows") +
        " still leaves a plan that can win.",
    ]
    new = [
        f", and send it as the first lines of a whole plan that you have "
        f"{run} to the goal from where the level stands.",
        "A step that only measures can be that first step, when the plan "
        "goes on from it to the goal; that some winning plan uses the same "
        "part is not enough, because the order of the steps can decide a "
        "level. When no whole plan reaches the goal in your model, a step "
        "the level cannot undo will not find one: work on the model first, "
        "with the recordings you have and with steps the level can undo.",
    ]
    plain = prompt()
    told = prompt(continual_whole_plan_first_step=True)
    for was, now in zip(old, new):
        assert plain.count(was) == 1 and was not in told, was
        assert told.count(now) == 1 and now not in plain, now
        # Nothing else changes.
        plain = plain.replace(was, now)
    assert plain == told
    # The advice names no step the agent must take and no count of wins.
    for passage in new:
        for word in ("must", "at least", "draws"):
            assert word not in passage, word
    utils.reset_config({})


@pytest.mark.parametrize("arm", ["model", "direct"])
def test_the_camera_prompt_says_to_compare_the_colour_images(arm: str) -> None:
    """Under continual_rgbd_compare_colour_images both arms that observe
    through cameras are told that masks and depth do not show how an object
    looks, in words that name no domain, and nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "continual_rgbd_observation": True,
        "continual_rgbd_perception": arm == "model",
    }
    tools = play_tool_names(CONTINUAL_TOOL_NAMES)
    if arm == "model":
        tools = ["run_python"] + tools

    def prompt(**overrides: Any) -> str:
        utils.reset_config({**config, **overrides})
        return play_prompts.build_play_system_prompt(
            tools, scene_built=arm == "model")

    text = ("\n\nMasks and depth show where an object is, not how it looks. "
            "An object can change colour or gain a mark while its shape stays "
            "the same. After a step that tests an idea, compare the colour "
            "images from before and after it.")
    plain = prompt()
    told = prompt(continual_rgbd_compare_colour_images=True)
    assert text not in plain and told.count(text) == 1
    assert told.replace(text, "") == plain
    for word in ("glue", "yellow", "patch", "must", "track"):
        assert word not in text
    # An arm that reads states gets no such line.
    assert text not in prompt(continual_rgbd_observation=False,
                              continual_rgbd_perception=False,
                              continual_rgbd_compare_colour_images=True)


@pytest.mark.parametrize("arm", ["model", "direct"])
def test_the_camera_prompt_says_to_tie_values_to_what_is_seen(
        arm: str) -> None:
    """Under continual_rgbd_values_from_sight both arms that observe through
    cameras are told to tie the values of their model to what they can see of
    an object, in words that name no domain, and nothing else changes."""
    config = {
        "approach": "agent_continual_from_assets",
        "continual_rgbd_observation": True,
        "continual_rgbd_perception": arm == "model",
        "continual_rgbd_compare_colour_images": True,
    }
    tools = play_tool_names(CONTINUAL_TOOL_NAMES)
    if arm == "model":
        tools = ["run_python"] + tools

    def prompt(**overrides: Any) -> str:
        utils.reset_config({**config, **overrides})
        return play_prompts.build_play_system_prompt(
            tools, scene_built=arm == "model")

    text = ("\n\nA new level has other objects in other places. Tie each "
            "value of your model to something you can see of an object, not "
            "to its name or its place, or what you measured in training "
            "won't carry over.")
    plain = prompt()
    told = prompt(continual_rgbd_values_from_sight=True)
    assert text not in plain and told.count(text) == 1
    assert told.replace(text, "") == plain
    for word in ("balloon", "colour", "lift", "must"):
        assert word not in text
    # An arm that reads states gets no such line.
    assert text not in prompt(continual_rgbd_observation=False,
                              continual_rgbd_perception=False,
                              continual_rgbd_compare_colour_images=False,
                              continual_rgbd_values_from_sight=True)
    utils.reset_config({})
