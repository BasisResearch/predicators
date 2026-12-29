"""Synthesis-session tools for sim learning (create_synthesis_tools)."""
import dataclasses
import hashlib
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, \
    Union

import numpy as np

from predicators.agent_sdk.synthesis_backend import SynthesisBackend
from predicators.agent_sdk.tools.budget import suspend_budget_watchdog
from predicators.agent_sdk.tools.exploration import ProbeSurface, \
    belief_probe_blurb
from predicators.agent_sdk.tools.python_exec import _make_python_exec_tool
from predicators.agent_sdk.tools.results import _make_coercing_tool, \
    _make_spilling_text_result
from predicators.agent_sdk.tools.sandbox_guard import agent_traceback, \
    model_file_import_refusal
from predicators.agent_sdk.tools.snapshots import _ArtifactSnapshotter, \
    code_key

# A trimmed segment scoring within this factor of the trimming
# threshold is reported as a model-fidelity limit rather than a chaotic
# recording. Calibrated on the 2026-08-31 bridge runs: every segment of
# three independent runs scored 1.00-1.35x the cutoff (a replay-fidelity
# floor no re-collection can move), while genuinely chaotic recordings
# score ~2x and beyond (seed4's scraping segments: 3-4x).
_TRIM_BORDERLINE_FACTOR = 1.5

# What a rehearsal on a fit whose time ran out says of it.
_UNSETTLED_REMINDER = (
    "The fit behind this model is not settled: its time ran out in its "
    "search, and the values are the best it had tried.")


def _format_parameter_belief(belief: Any) -> List[str]:
    """The ``sim.fit`` report's section on the joint belief's q(theta)."""
    return [
        f"Parameter belief q(theta) ({belief.num_draws} draws; temperature "
        f"lambda = {belief.noise_scale:.3g}): the posterior of this fit's "
        "replay loss, with independent factors along lines through the most "
        "likely values. Each rehearsal draw pairs one parameter draw with a "
        "draw of the current state.",
        *belief.describe(),
    ]


def _trim_search() -> str:
    """The parameter sets the trimming sweep tried, for its messages."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    tried = ("the starting values and one-at-a-time sweeps across each "
             "declared range")
    points = int(CFG.code_sim_learning_rollout_global_design_points)
    if CFG.code_sim_learning_prior_spans_bounds and points > 0:
        tried += f", and {points} points spread over all the ranges together"
    return tried


def _trim_cause_note(traj_rms: Sequence[float], threshold: float) -> List[str]:
    """Advice for trimmed segments, split by how far past the cutoff they
    scored.

    A segment within ``_TRIM_BORDERLINE_FACTOR`` of the threshold is the
    closest the simulator tracked that recording at any parameter set
    tried - a model-fidelity floor, not a chaotic recording - so
    re-collecting equivalent experiments cannot help and the advice says
    so; only far-over segments get the chaotic-recording advice.

    Under a declared observation-noise channel the note leads with the
    exceeds-sigma bit (docs/uncertainty/design.md, 3.5): the
    threshold is in units of the total noise with the declared sigma
    folded in, so a dropped segment's residual exceeds what the noise
    can explain and the model, not the fit, has to change.
    """
    # pylint: disable-next=import-outside-toplevel
    from predicators.observation_noise import ObservationNoise
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    dropped = [r for r in traj_rms if r > threshold]
    if dropped and CFG.agent_model_repair:
        return [
            f"{len(dropped)} recorded segment(s) exceeded the trimming "
            f"threshold {threshold:.4g} at the tested candidate values "
            f"(best RMS range {min(dropped):.4g}-{max(dropped):.4g}). "
            "This alone does not identify the cause: structural error, "
            "initial-state uncertainty, an incomplete parameter search, "
            "and contact-sensitive replay can all contribute. Use "
            "sim.validate() on the existing recordings, compare dynamics "
            "structures, and test repeatability in simulation before "
            "spending more real steps. Collect a probe only when its "
            "predicted outcomes would change the next action."
        ]
    close = [r for r in dropped if r <= _TRIM_BORDERLINE_FACTOR * threshold]
    far = [r for r in dropped if r > _TRIM_BORDERLINE_FACTOR * threshold]
    notes: List[str] = []
    noise = ObservationNoise.from_cfg()
    if dropped and noise.enabled and noise.declared:
        notes.append(
            "The trimming threshold is in units of the total noise, which "
            f"folds the declared observation sigma ({noise.summary()}) into "
            f"every feature's residual scale: these {len(dropped)} "
            "segment(s) exceed what the declared noise can explain, so the "
            "answer is a different model where the replay deviates from "
            "the recording, not a harder fit and not the same experiments "
            "re-collected.")
    if close:
        pct = int(round((_TRIM_BORDERLINE_FACTOR - 1) * 100))
        notes.append(
            f"{len(close)} dropped segment(s) score within {pct}% of the "
            f"threshold (closest {min(close):.4g} vs {threshold:.4g}). A "
            "margin that small is a model-fidelity limit, not chaotic "
            "data: the simulator replays those recordings no closer at "
            f"any parameter set tried ({_trim_search()}), so re-collecting "
            "the same experiments will score the same. To make them "
            "explainable, improve the simulator's dynamics rules where "
            "replay deviates from the recording; until then the declared "
            "init values (your own measurements) stand in as the model.")
    if far:
        notes.append(
            f"{len(far)} dropped segment(s) score well past the threshold "
            f"(worst {max(far):.4g}): such recordings are usually not "
            "repeatable under replay (prolonged scraping/jamming "
            "robot-object contact is chaotic). Collect experiments whose "
            "outcome is dominated by object dynamics: actuate one or two "
            "objects cleanly, then let the scene evolve and settle on "
            "its own.")
    return notes


def _departure_lines(approach: Any, rollouts: Sequence[Any],
                     traj_idxs: Optional[Sequence[int]], fit_result: Any,
                     num_dropped: int) -> List[str]:
    """The fit report's lines on where the model leaves each segment the
    trimming dropped (``fit_result.departures``), with each segment's recorded
    episode and steps."""
    # pylint: disable=import-outside-toplevel
    from predicators.code_sim_learning.departures import describe_departures
    from predicators.code_sim_learning.trajectory_prep import segment_origins

    # pylint: enable=import-outside-toplevel
    departures = getattr(fit_result, "departures", ())
    if not departures:
        return []
    recorded = approach._fit_trajectories  # pylint: disable=protected-access
    indices = (list(traj_idxs) if traj_idxs is not None else list(
        range(len(recorded))))
    origins = [
        None if origin is None else (indices[origin[0]], origin[1])
        for origin in segment_origins([recorded[i].states
                                       for i in indices], rollouts)
    ]
    return describe_departures(departures, num_dropped, origins)


def _reach_lines(approach: Any, kept: Sequence[Any],
                 traj_idxs: Optional[Sequence[int]],
                 gaps: Sequence[Any]) -> Tuple[List[str], List[str]]:
    """The fit report's reach check on ``gaps``, found on the ``kept``
    segments, with each segment's recorded episode and steps: the lines that
    lead the report (the on/off changes the replays miss, under
    ``continual_fit_onoff_note``) and the lines that follow the parameters."""
    # pylint: disable=import-outside-toplevel
    from predicators.code_sim_learning.reach import describe_missed_events, \
        describe_reach
    from predicators.code_sim_learning.trajectory_prep import segment_origins
    from predicators.settings import CFG

    # pylint: enable=import-outside-toplevel
    if not gaps:
        return [], []
    recorded = approach._fit_trajectories  # pylint: disable=protected-access
    indices = (list(traj_idxs) if traj_idxs is not None else list(
        range(len(recorded))))
    where = []
    starts: List[Optional[Tuple[int, int]]] = []
    for segment, origin in zip(
            kept, segment_origins([recorded[i].states for i in indices],
                                  kept)):
        if origin is None:
            where.append("")
            starts.append(None)
        else:
            starts.append((indices[origin[0]], origin[1] + 1))
            where.append(f"recording {indices[origin[0]]}, steps "
                         f"{origin[1] + 1}-{origin[1] + len(segment[1])}")
    if not CFG.continual_fit_onoff_note:
        return [], describe_reach(gaps, where)
    return (describe_missed_events(gaps, starts),
            describe_reach(
                [gap for gap in gaps if len(gap.events) < gap.short], where))


@dataclasses.dataclass(frozen=True)
class SynthesisToolkit:
    """What ``create_synthesis_tools`` builds for one synthesis session.

    ``tools`` are the MCP tools to attach; ``fit_runner`` and
    ``residuals_runner`` are the ``sim.fit`` / ``sim.residuals``
    backends (installed as ``ToolContext.probe_fit_provider`` /
    ``probe_residuals_provider``). All three share this session's
    snapshotter, so every report carries consistent
    ``[cycle_XXX_vers_YYY]`` tags.
    """
    tools: list
    fit_runner: Callable[..., str]
    residuals_runner: Callable[..., str]
    validation_runner: Callable[..., str]


def moving_feature_scope(
        rollouts: List[Tuple[Any, Any]]) -> Dict[str, List[str]]:
    """Features whose OBSERVED value moves anywhere in the fit data.

    The open-loop report scores global fidelity, so its scope is
    "everything that moves" - independent of the artifact's declared
    RESIDUAL_FEATURES, which describe rule scope and may legitimately be
    empty (a physics-only artifact, or one that concluded no rule is
    needed). A feature is in scope when its observed span across all
    recorded states exceeds the settle tolerance (the same "still
    moving" cutoff the settled-tail truncation uses).

    ``code_sim_learning_rollout_scope_types`` narrows that, and is empty
    by default so this report is unchanged. It exists because
    identifying ONE physical parameter is a different question from
    global fidelity: the arm is commanded, so it reproduces at every
    candidate value and can only dilute the signal -- and with it in
    scope nothing in the episode ever rests, so the rest-point
    segmentation this scope also drives can never cut.

    Module-level rather than a closure inside ``create_synthesis_tools``
    because it captures nothing from it, and the narrowing above is
    worth testing on its own.
    """
    # Deferred, as everywhere else in this module: importing settings at
    # module level here reintroduces an import cycle.
    # pylint: disable-next=import-outside-toplevel
    from predicators.observation_noise import SEEN_FEATURE, is_unseen
    # pylint: disable-next=import-outside-toplevel
    from predicators.settings import CFG
    tol = CFG.code_sim_learning_rollout_settle_tol
    keep_types = set(CFG.code_sim_learning_rollout_scope_types)
    drop_feats = set(CFG.code_sim_learning_rollout_nonkinematic_features)
    span_lo: Dict[Tuple[str, str], float] = {}
    span_hi: Dict[Tuple[str, str], float] = {}
    for states, _actions in rollouts:
        for state in states:
            for obj in state:
                if keep_types and obj.type.name not in keep_types:
                    continue
                if is_unseen(state, obj):
                    continue
                for feat in obj.type.feature_names:
                    if feat == SEEN_FEATURE or (keep_types
                                                and feat in drop_feats):
                        continue
                    val = float(state.get(obj, feat))
                    key = (obj.type.name, feat)
                    if key not in span_lo or val < span_lo[key]:
                        span_lo[key] = val
                    if key not in span_hi or val > span_hi[key]:
                        span_hi[key] = val
    out: Dict[str, List[str]] = {}
    for (tn, feat), lo in span_lo.items():
        if span_hi[(tn, feat)] - lo > tol:
            out.setdefault(tn, []).append(feat)
    return {t: sorted(fs) for t, fs in out.items()}


def fit_scope(
        declared: Any,
        inferred: Dict[str, List[str]]) -> Tuple[Dict[str, List[str]], str]:
    """The features ``sim.fit`` scores, and a note saying where they came from.

    A declared RESIDUAL_FEATURES that names features is the scope. One
    that names none gives the fit nothing to score: every recorded
    segment then reads as unexplainable at any parameters ("NO FIT RAN",
    RMS inf), which hides that the scope, not the model, was empty. So
    an empty declaration falls back to the inferred features (those the
    recorded data shows changing), exactly as a missing one does, and
    the note lists them. The robot's own features are left out: the arm
    is commanded, so it reproduces at every candidate value, dilutes the
    fit and keeps every recording from settling into segments.
    """
    if isinstance(declared, dict) and any(declared.values()):
        return declared, "declared"
    scope = {
        type_name: list(features)
        for type_name, features in inferred.items()
        if features and type_name != "robot"
    }
    why = "is empty" if isinstance(declared, dict) else "not declared"
    listed = "; ".join(f"{type_name}: {', '.join(features)}"
                       for type_name, features in sorted(scope.items()))
    return scope, (f"inferred (RESIDUAL_FEATURES {why}): "
                   f"{listed or 'no recorded feature changed'}")


def _unscored_moving_features(
        rollouts: Sequence[Tuple[Sequence[Any], Sequence[Any]]],
        residual_features: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Per object type, the observed features that change across the fitted
    recordings by more than observation noise while the fit does not score
    them; the robot's own features, which its commands drive, aside."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.observation_noise import SEEN_FEATURE, ObservationNoise, \
        is_unseen
    noise = ObservationNoise.from_cfg()
    # (type name, object name, feature) -> the feature's recorded values.
    series: Dict[Tuple[str, str, str], List[float]] = {}
    floors: Dict[Tuple[str, str], float] = {}
    for states, _actions in rollouts:
        for state in states:
            for obj in state:
                type_name = obj.type.name
                if type_name == "robot" or is_unseen(state, obj):
                    continue
                scored = {SEEN_FEATURE, *residual_features.get(type_name, ())}
                for feat in obj.type.feature_names:
                    if feat in scored:
                        continue
                    series.setdefault((type_name, obj.name, feat),
                                      []).append(float(state.get(obj, feat)))
                    if (type_name, feat) not in floors:
                        # Noise alone gives a spread of about one sigma.
                        floors[(type_name, feat)] = max(
                            2.0 * noise.feature_sigma(obj.type, feat), 1e-6)
    moving: Dict[str, Set[str]] = {}
    for (type_name, _name, feat), values in series.items():
        if float(np.std(values)) > floors[(type_name, feat)]:
            moving.setdefault(type_name, set()).add(feat)
    return {t: sorted(fs) for t, fs in sorted(moving.items())}


def _scope_listing(scope: Dict[str, List[str]], note: str) -> str:
    """The fit's scope for a report: the note, with the declared features."""
    if note != "declared":
        return note
    listed = "; ".join(f"{type_name}: {', '.join(features)}"
                       for type_name, features in sorted(scope.items()))
    return f"declared: {listed}"


# Ablation A3 (agent_sim_learn_declared_params_only): every estimation
# surface refuses with the same note, so the agent is told once what
# replaces it rather than left to discover a silently absent tool.
_NO_ESTIMATION_NOTE = (
    "{what} is unavailable: harness parameter estimation is disabled in "
    "this run. Every ParamSpec / PHYSICAL_PARAM_SPECS entry is used "
    "exactly as declared - init_value as the point estimate, [lo, hi] as "
    "the plausible interval the validation gate and the exploration "
    "ensemble sample from. Choose them from your knowledge of the "
    "mechanism, from checks at the declared values (sim.residuals() "
    "with no fit, sim.run / sim.refine rollouts, describe_trajectory), "
    "or from an estimator you write yourself against trajectories, "
    "then edit simulator.py.")


def create_synthesis_tools(
    exec_ns: Dict[str, Any],
    base_pred_triples: list,
    inferred_residual_features: Dict[str, List[str]],
    simulator_file: str,
    versions_dir: str,
    approach: Optional[SynthesisBackend] = None,
    sandbox_dir: Optional[str] = None,
    sandbox_dir_for_agent: Optional[str] = None,
    cycle_index_provider: Optional[Callable[[], int]] = None,
    budget_check: Optional[Callable[[], None]] = None,
    probe_surface: Optional[ProbeSurface] = None,
    output_observer: Optional[Callable[[str], None]] = None,
) -> SynthesisToolkit:
    """Create the sim-learning synthesis agent's tool surface.

    Returns a :class:`SynthesisToolkit` with ``tools = [run_python]``
    plus the ``fit_runner`` / ``residuals_runner`` behind ``sim.fit``
    and ``sim.residuals``. Plan validation is hand-composed by the
    agent in ``run_python`` (``sim.fit()`` then ``sim.refine`` then a
    continuous ``sim.run`` pass), so there is no separate refinement
    tool.

    The agent's source-of-truth for the simulator is the file at
    ``simulator_file`` (which it edits with ``Write`` / ``Edit``). The
    fit and residuals backends each ``exec`` that file fresh into an
    isolated namespace per call and read ``RESIDUAL_RULES``,
    ``PARAM_SPECS``, ``RESIDUAL_FEATURES`` from it — no namespace state
    leaks across iterations. Before loading, every call also snapshots
    the current contents into ``versions_dir`` as
    ``cycle_XXX_vers_YYY_simulator.py`` (``XXX`` from
    ``cycle_index_provider()``, ``YYY`` resetting per
    ``create_synthesis_tools`` call) so the full history of evaluated
    versions is preserved across cycles; identical-content calls reuse
    the prior snapshot. Each report is prefixed with the version tag
    (``[cycle_XXX_vers_YYY]``).

    * ``run_python`` — executes arbitrary Python in a persistent
      namespace pre-loaded with trajectory data (and, in synthesis
      sessions, the candidate probe ``sim``). It does **not** define
      rules — write ``simulator.py`` for that.
    * ``fit_runner`` (not a tool; bound as ``sim.fit``) — SSE of the
      current ``RESIDUAL_RULES`` at init_value params, plus post-fit
      SSE and fitted values; the joint rollout system-ID path when
      ``PHYSICAL_PARAM_SPECS`` is declared; exploratory ``traj_idxs`` /
      ``fixed`` variants that publish nothing.
    * ``residuals_runner`` (not a tool; bound as ``sim.residuals``) —
      per-feature breakdown of where the current rules disagree with
      observations: mismatch counts, mean/max abs error, comparison
      to the no-rule baseline, and worst-N example transitions per
      feature.

    Args:
        exec_ns: Persistent namespace for ``run_python``. Should
            contain ``trajectories``, ``np``, ``ParamSpec``.
        base_pred_triples: ``(s_base, action, s_next_obs)`` triples
            with the base step already advanced — eval/test consume
            ``s_base`` directly so no live env is needed.
        inferred_residual_features: Data-driven default scope used
            when the agent hasn't declared ``RESIDUAL_FEATURES`` in
            ``simulator.py`` yet.
        simulator_file: Host path to the canonical simulator file
            the agent edits. Synthesis tools ``exec`` this file
            fresh on every call.
        versions_dir: Directory to write per-call snapshots into
            (created on first use).
        approach: ``AgentSimLearningApproach`` instance, used by the
            rollout system-ID fit path (raw trajectories, fit env,
            applying identified params). If ``None``, that path
            returns an error.
        sandbox_dir: Host path to the agent's sandbox root.  When set,
            ``run_python`` spills oversize output to
            ``<sandbox_dir>/tool_outputs/run_python/`` instead of
            letting the agent SDK truncate and dump it to
            ``~/.claude/projects/.../tool-results/``.  When ``None``,
            output is always returned inline.
        sandbox_dir_for_agent: Path prefix the agent sees for
            ``sandbox_dir`` (e.g. ``"."`` for local sandbox or
            ``"/sandbox"`` for docker).  Used only when building the
            human-readable path included in the spilled-output message.
        cycle_index_provider: Callable returning the current online
            learning cycle (0-based, matching the harness's "ONLINE
            LEARNING CYCLE i"; negative = the offline pass, rendered
            as ``offline``). Read at snapshot time so the same tools
            instance reflects later cycle bumps. If ``None``, cycle
            defaults to 0 (still valid; produces
            ``cycle_000_vers_YYY``).
        probe_surface: What this session's probe accepts
            (:class:`ProbeSurface`); the ``run_python`` description offers
            exactly that.
        budget_check: Callable raising ``ProbeBudgetExceeded`` when the
            session's wall-clock budget is spent. Long-running backends
            (the rollout-residuals sweep) call it between rollouts so a
            budget stop returns the partial report instead of burning
            the rest of the attempt. ``None`` disables the checks.
        output_observer: Called with the text of each ``run_python``
            result as the agent is given it, or ``None``.
    """
    # pylint: disable=import-outside-toplevel
    from collections import defaultdict

    from claude_agent_sdk import tool as _sdk_tool
    tool = _make_coercing_tool(_sdk_tool)

    from predicators.agent_sdk.tools import point_fit_report
    from predicators.code_sim_learning import range_history
    from predicators.code_sim_learning.base_simulator import \
        base_simulator_class
    from predicators.code_sim_learning.config import SysIdConfig
    from predicators.code_sim_learning.evidence import format_evidence_lines
    from predicators.code_sim_learning.fit_space import ParamSpec
    from predicators.code_sim_learning.fitting import compute_sse, \
        compute_sse_recurrent, fit_rule_parameters, \
        fit_rule_parameters_latent
    from predicators.code_sim_learning.grid_seed import grid_candidates
    from predicators.code_sim_learning.identifiability import bound_hits, \
        bound_reminder, describe_bounds, format_identifiability, \
        physics_sigma_points
    from predicators.code_sim_learning.orchestrator import run_rollout_sysid
    from predicators.code_sim_learning.physical_sysid import \
        DEFAULT_NOISE_SIGMA
    from predicators.code_sim_learning.reach import reach_gaps, reach_reminder
    from predicators.code_sim_learning.rollout_objective import \
        compute_rollout_sse, per_trajectory_rms
    from predicators.code_sim_learning.trajectory_prep import \
        compute_residual_scaling
    from predicators.code_sim_learning.utils import apply_rules, \
        has_latent_rules, has_physics_rules, iter_feature_residuals, \
        read_latent_init, read_physical_param_specs, read_residual_env, \
        read_simulator_components, rollout_predictions, \
        stamp_physical_spec_scales
    from predicators.settings import CFG

    # pylint: enable=import-outside-toplevel

    _snapshotter = _ArtifactSnapshotter(
        live_file=simulator_file,
        versions_dir=versions_dir,
        artifact_name="simulator",
        cycle_index_provider=cycle_index_provider,
        missing_file_hint=("Use Write to create a RESIDUAL_ENV subclass "
                           "with AGENT_PARAM_SPECS and RESIDUAL_FEATURES."),
    )
    # Spill oversize output from the synthesis tools into the sandbox,
    # so nothing is dumped to ``~/.claude/projects/.../tool-results/``.
    # (``run_python``'s own spill lives in ``_make_python_exec_tool``.)
    _text = _make_spilling_text_result(sandbox_dir,
                                       agent_prefix=sandbox_dir_for_agent)

    loaded_native_model = False
    # The loaded file's code, comments and layout aside: what its fits are
    # remembered under.
    loaded_code_key = ""

    def _snapshot_and_load(
            path: str) -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
        """Snapshot ``path`` then exec it into a fresh namespace.

        Returns ``(rules, specs, features, latent_init, physical_specs,
        version_tag, error_msg)``; ``error_msg`` is ``None`` on success.
        ``latent_init`` is the optional ``LATENT_INIT`` export (``None``
        for fully- observable simulators) — the synthesis tools need it
        to score recurrent (5-arg) rules through the latent-threaded
        path. ``physical_specs`` is the optional
        ``PHYSICAL_PARAM_SPECS`` export (system identification); when
        present, a physics-only artifact is valid and missing
        rules/specs default to empty lists. Snapshots are deduped by
        content, so repeated calls on unchanged content reuse the prior
        ``cycle_XXX_vers_YYY`` tag.
        """
        nonlocal loaded_native_model, loaded_code_key
        loaded_native_model = False
        raw, version_tag, err = _snapshotter.snapshot(path)
        if err is not None:
            return None, None, None, None, None, None, err
        assert raw is not None and version_tag is not None
        loaded_code_key = code_key(raw)
        # The bound approach decides which base class the file
        # subclasses (the domain twin, or a scene base the agent builds
        # on); unbound sessions get the twin.
        loader = getattr(approach, "_simulator_load_namespace", None)
        ns: Dict[str, Any] = (
            dict(loader()) if callable(loader) else {
                "np": np,
                "ParamSpec": ParamSpec,
                "BaseSimulator": base_simulator_class(getattr(CFG, "env", ""))
            })
        # The file runs in this process, past the sandbox's import guard,
        # so its text is screened for the predicators modules it names.
        # The bound approach decides (a supplied model is exempt).
        screen = getattr(approach, "_model_file_import_refusal",
                         model_file_import_refusal)
        refusal = screen(raw.decode("utf-8"))
        if refusal is not None:
            return None, None, None, None, None, version_tag, (
                f"[{version_tag}] {path} was not loaded: sandbox guard: "
                f"{refusal}. Remove that import.")
        try:
            exec(raw.decode("utf-8"), ns)  # pylint: disable=exec-used
        except Exception:  # pylint: disable=broad-except
            return None, None, None, None, None, version_tag, (
                f"[{version_tag}] Error executing {path}:\n"
                f"{agent_traceback()}")
        rules, specs, features = read_simulator_components(ns)
        latent_init = read_latent_init(ns)
        physical_specs = read_physical_param_specs(ns)
        # The subclass model form (RESIDUAL_ENV): its overridden
        # _domain_specific_step is the dynamics and its AGENT_PARAM_SPECS
        # are the physical params to identify, so it is a valid artifact
        # with empty rules/specs. Install it as the approach's planning
        # base env (keyed on content so identical re-execs reuse it), so
        # the rollout system-ID (sim.fit) and the residual rollouts
        # (sim.residuals) run against an instance of the subclass.
        residual_env_cls = read_residual_env(ns)
        loaded_native_model = residual_env_cls is not None
        if residual_env_cls is not None:
            physical_specs = list(residual_env_cls.AGENT_PARAM_SPECS)
            if features is None:
                features = getattr(residual_env_cls, "RESIDUAL_FEATURES", None)
        # Keep the approach's planning base env in step with the loaded
        # file: install the subclass, or clear a previously-installed one
        # when this file is a rule form (so a later rule-form fit anchors
        # against the stock base env, not a stale subclass instance).
        if approach is not None and hasattr(approach,
                                            "_install_residual_env_cls"):
            approach._install_residual_env_cls(  # pylint: disable=protected-access
                residual_env_cls,
                hashlib.sha256(raw).hexdigest())
        if rules is None:
            if not physical_specs and residual_env_cls is None:
                return None, None, None, None, None, version_tag, (
                    f"[{version_tag}] RESIDUAL_RULES missing or empty in "
                    f"{path}.")
            rules = []
        if specs is None:
            if not physical_specs and residual_env_cls is None:
                return None, None, None, None, None, version_tag, (
                    f"[{version_tag}] PARAM_SPECS missing or empty in "
                    f"{path}.")
            specs = []
        return (rules, specs, features, latent_init, physical_specs,
                version_tag, None)

    def _groups_for(triples: list) -> List[List[Tuple[Any, Any, Any]]]:
        """Slice flat base-pred triples into per-trajectory groups.

        Recurrent rules thread their latent block within a trajectory,
        so scoring/residuals must regroup the flat triples the same way
        the engine does. Reuses the bound approach's grouping (keyed off
        the same ``_fit_trajectories`` cache the engine uses); falls
        back to a single group when no approach is bound or the lengths
        don't line up — correct for the common single-demo case.
        """
        if approach is not None and hasattr(approach,
                                            "_group_triples_by_trajectory"):
            grouped = approach._group_triples_by_trajectory(  # pylint: disable=protected-access
                triples)
            if grouped:
                return grouped
        return [triples]

    def _evaluate_rollout_fit(rules: list,
                              rule_specs: list,
                              physical_specs: list,
                              latent_init: Any,
                              residual_features: Dict[str, List[str]],
                              scope_note: str,
                              version_tag: str,
                              traj_idxs: Optional[List[int]] = None) -> str:
        """Joint physical+rule system-ID fit on free-running rollouts.

        Reached from ``run_fit`` (``sim.fit``) when the artifact
        declares ``PHYSICAL_PARAM_SPECS``. Needs the bound approach for the
        raw (states, actions) trajectories and the dedicated headless
        fit env. With ``traj_idxs=None`` (canonical) the identified
        physical values are applied in place to the approach's planning
        base env on success, so subsequent probe rollouts run against
        the calibrated sim. With ``traj_idxs`` the fit is EXPLORATORY:
        it runs on only those trajectories' data and applies nothing - a
        consistency diagnostic (per-trajectory fits that disagree mean
        heterogeneous data, not a parameter).
        """
        if approach is None:
            return (f"[{version_tag}] Error: the rollout fit "
                    "(PHYSICAL_PARAM_SPECS / command-emitting rules) requires "
                    "a bound approach (raw trajectories + base env) — "
                    "unavailable in this session.")
        exploratory = traj_idxs is not None
        if exploratory and not traj_idxs:
            return (f"[{version_tag}] Error: traj_idxs is empty - pass the "
                    "trajectory indices to fit on, or omit it for the "
                    "canonical all-data fit.")
        # Stamp the fit scale (log vs linear) from the env registry —
        # the agent's declaration carries name/init/bounds only.
        physical_specs = stamp_physical_spec_scales(physical_specs,
                                                    approach._base_env)  # pylint: disable=protected-access
        try:
            rollouts = approach._rollout_fit_trajectories(  # pylint: disable=protected-access
                residual_features,
                traj_idxs=traj_idxs)
        except ValueError as e:
            return f"[{version_tag}] Error: {e}"
        if not rollouts:
            return (
                f"[{version_tag}] Error: no complete (states, actions) "
                "trajectories are available, so the rollout system-ID fit "
                "cannot run. PHYSICAL_PARAM_SPECS needs full trajectories, "
                "not isolated transitions.")
        # Factory, not an instance: every rollout runs in a fresh env.
        fit_env = approach._get_rollout_fit_env()  # pylint: disable=protected-access
        physical_names = [s.name for s in physical_specs]
        init_params = {
            s.name: s.init_value
            for s in list(physical_specs) + list(rule_specs)
        }
        anchors = approach.fit_prior_anchors(physical_specs)
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import ProbeBudgetExceeded
        fit_timeout = float(CFG.agent_sdk_fit_call_timeout)
        # The fit's own search yields to the budget the watchdog enforces.
        fit_config = dataclasses.replace(
            SysIdConfig.from_cfg(),
            deadline=(time.monotonic() +
                      fit_timeout if fit_timeout > 0 else None),
            # An exploratory fit is of a part of the recordings, which the
            # last fit's values were not fitted to.
            last_fit=(() if exploratory else approach.last_fit_values(
                list(physical_specs) + list(rule_specs))))
        try:
            with suspend_budget_watchdog(fit_timeout):
                outcome = run_rollout_sysid(
                    fit_env,
                    rollouts,
                    physical_specs,
                    residual_features,
                    rules=rules,
                    rule_specs=rule_specs,
                    latent_init=latent_init,
                    anchors=anchors,
                    # The phase-shared caches key trajectory identity by
                    # segment lengths only - exact when every fit sees the
                    # full recording set, but two different traj_idxs
                    # subsets with equal-length segments would collide and
                    # cross-assign verdicts. Exploratory subset fits
                    # therefore never share them.
                    rms_cache=(None if exploratory else getattr(
                        approach, "_explainability_cache", None)),
                    fit_cache=(None if exploratory else getattr(
                        approach, "_sysid_fit_cache", None)),
                    # The code, not the version tag: a new round, a file put
                    # back or an edited comment gives a new tag to a model
                    # that is already fitted on the same recordings.
                    fit_cache_key=loaded_code_key,
                    config=fit_config,
                    # An exploratory fit's belief decides nothing.
                    belief_free_specs=(() if exploratory else
                                       approach.belief_free_specs()),
                    cut_ranges=(None if exploratory else approach.cut_ranges(
                        list(physical_specs) + list(rule_specs))))
        except ProbeBudgetExceeded:
            return (
                f"[{version_tag}] Error: the rollout system-ID fit ran past "
                f"its {fit_timeout:.0f} s limit and was stopped; nothing was "
                "fitted or applied, and the same fit will stop again. A fit "
                "replays every scored recording once per candidate parameter "
                "point, so its time grows with the declared parameters and "
                "with the steps each replay runs. Recordings are cut where "
                "every scored feature rests, so a scored feature that keeps "
                "changing (a robot that is always moving, a running counter) "
                "keeps a recording whole.")
        except Exception as e:  # pylint: disable=broad-except
            return (
                f"[{version_tag}] Error: rollout system-ID fit failed:\n{e}")
        if outcome.num_survivors == 0:
            # Honest empty-data output: no fit ran, nothing was
            # applied - do NOT print fitted values or identifiability
            # verdicts computed on zero surviving data (chaos makes
            # the probe report "identified" for everything).
            if not exploratory:
                # Record the refusal as this file's canonical fit
                # (pinned at the declared inits): the deployed model
                # reuses it instead of re-running the same refused fit
                # under a misleading FIT FALLBACK warning, and probe
                # results stop saying UNFITTED after the agent did
                # fit. Mirroring the joint-rollout fallback's
                # no-survivor case, nothing is applied to the planning
                # env and no sigma points are recorded.
                trim_rule_names = {s.name for s in rule_specs}
                # Pinned, with the finite SSE at the declared inits over
                # every segment rather than nan: the deploy path logs
                # it as an UNVALIDATED MODEL, and an earlier real fit of
                # the same file content stays canonical instead.
                approach._publish_probe_fit(  # pylint: disable=protected-access
                    {
                        n: v
                        for n, v in
                        outcome.fit_result.point_estimate.items()
                        if n in trim_rule_names
                    },
                    version_tag,
                    simulator_file,
                    fit_result=outcome.fit_result,
                    sse=float(outcome.pre_sse),
                    pinned=True,
                    coverage=(0, len(rollouts)))
            rms_str = ", ".join(f"{r:.4g}" for r in outcome.traj_rms)
            trim_threshold = (CFG.code_sim_learning_rollout_trim_rms_factor *
                              DEFAULT_NOISE_SIGMA)
            if CFG.continual_point_values_only:
                # The arm at one value per parameter has its own report.
                return point_fit_report.no_fit_report(
                    version_tag=version_tag,
                    scope=_scope_listing(residual_features, scope_note),
                    traj_rms=outcome.traj_rms,
                    limit=trim_threshold,
                    exploratory=exploratory,
                    departures=_departure_lines(
                        approach, rollouts, traj_idxs, outcome.fit_result,
                        sum(r > trim_threshold for r in outcome.traj_rms)))
            return "\n".join([
                f"[{version_tag}] NO FIT RAN: all {len(rollouts)} "
                "recorded motion segments were unexplainable at every "
                f"parameter set tried ({_trim_search()}; per-segment "
                f"best-achievable RMS [{rms_str}] all above the "
                f"trimming threshold {trim_threshold:.4g}). Scored "
                f"features: {_scope_listing(residual_features, scope_note)}.",
                *([outcome.fit_result.search_note] if outcome.fit_result.
                  unsettled else []),
                "",
                "Parameters were left at their baselines; nothing was "
                "applied to the planning base env.",
                ("This rejection was recorded without another harness fit. "
                 "An earlier finite fit of this same file is retained if "
                 "available; otherwise the model remains UNVALIDATED at "
                 "declared rule values and unchanged planning physics." if
                 not exploratory else "Exploratory call: nothing recorded."),
                "",
            ] + _trim_cause_note(
                outcome.traj_rms, trim_threshold) + _departure_lines(
                    approach, rollouts, traj_idxs, outcome.fit_result,
                    sum(r > trim_threshold for r in outcome.traj_rms)))
        inference = outcome.inference
        fitted = inference.point_estimate
        applied = inference.selected_parameters
        ident_report = inference.parameter_diagnostics
        pre_sse, post_sse = outcome.pre_sse, outcome.post_sse
        # How far each scored body goes in the segments the fit kept,
        # against the replays at the fitted values.
        reach_kept: List[Any] = []
        reach_found: List[Any] = []
        if CFG.continual_fit_reach_check:
            kept_threshold = (CFG.code_sim_learning_rollout_trim_rms_factor *
                              DEFAULT_NOISE_SIGMA)
            reach_kept = ([
                segment for segment, rms in zip(rollouts, outcome.traj_rms)
                if rms <= kept_threshold
            ] if outcome.traj_rms else list(rollouts))
            reach_found = reach_gaps(fit_env,
                                     reach_kept,
                                     dict(fitted),
                                     residual_features,
                                     physical_names,
                                     rules,
                                     latent_init,
                                     config=fit_config)
        # The parameters whose most likely value sits on an end of its
        # declared range: the belief's draws stop at that end.
        bounds_found = (bound_hits(ident_report,
                                   list(physical_specs) +
                                   list(rule_specs), dict(fitted))
                        if CFG.continual_fit_bound_note
                        and outcome.belief is not None else [])
        if not exploratory:
            approach._apply_identified_physical_params(applied)  # pylint: disable=protected-access
            # Deploy the rule params to the candidate probe (physical
            # params were applied to the planning base env above).
            rule_names = {s.name for s in rule_specs}
            approach._publish_probe_fit(  # pylint: disable=protected-access
                {
                    n: v
                    for n, v in outcome.fit_result.point_estimate.items()
                    if n in rule_names
                },
                version_tag,
                simulator_file,
                fit_result=outcome.fit_result,
                sse=post_sse,
                applied_physical=dict(applied),
                coverage=(outcome.num_survivors, len(rollouts)),
                # The physics sweep's +-1-sigma grid, restored when this
                # fit is deployed as the cycle's model; under the joint
                # belief the sweep reads the belief's interval ends.
                sigma_points=(physics_sigma_points(
                    applied,
                    ident_report,
                    physical_specs,
                    num_points=CFG.agent_plan_validation_physics_margin_points)
                              if outcome.belief is None else []),
                belief=outcome.belief,
                reach=reach_reminder(reach_found),
                bounds=" ".join(
                    filter(None, [
                        bound_reminder(bounds_found), _UNSETTLED_REMINDER
                        if outcome.fit_result.unsettled else None
                    ])) or None,
                cut_ranges=outcome.cut_ranges)
        kept_at_init = sorted(n for n in physical_names
                              if applied[n] != fitted[n])
        # Like-for-like SSE headline: the % reduction is measured on the
        # SAME segment set post_sse was computed on (the trimming
        # survivors). pre_sse covers all segments, so the old ratio
        # counted the trimming as fit improvement - run_20260830
        # reported "74% SSE reduction" from a fit that moved nothing.
        pre_surv = getattr(outcome, "pre_sse_survivors", float("nan"))
        if not np.isfinite(pre_surv):
            pre_surv = pre_sse
        if pre_surv > 0:
            pct = (pre_surv - post_sse) / pre_surv * 100
            pct_str = (f"({pct:.1f}% SSE reduction vs init on the SAME "
                       "segments)")
        else:
            pct_str = "(init SSE on these segments was 0)"
        n_surv = outcome.num_survivors
        surv_note = (f" on the {n_surv} surviving segments"
                     if n_surv < len(rollouts) else "")
        mode_note = (
            f"EXPLORATORY, trajectories {sorted(traj_idxs or [])} only"
            if exploratory else "canonical")
        fit_reason = ("PHYSICAL_PARAM_SPECS declared"
                      if physical_specs else "command-emitting rules")
        evidence_lines: List[str] = []
        if CFG.code_sim_learning_fit_evidence:
            evidence_lines = (point_fit_report.evidence_lines
                              if CFG.continual_point_values_only else
                              format_evidence_lines)(
                                  outcome.evidence,
                                  approach.previous_fit_evidence(version_tag))
            if not exploratory and outcome.evidence is not None:
                approach.note_fit_evidence(version_tag, outcome.evidence)
        if CFG.continual_point_values_only:
            # The arm at one value per parameter has its own report: the
            # residual error, the fitted values and the parameters the
            # recordings do not constrain.
            trim_threshold = (CFG.code_sim_learning_rollout_trim_rms_factor *
                              DEFAULT_NOISE_SIGMA)
            return point_fit_report.fit_report(
                version_tag=version_tag,
                exploratory=exploratory,
                traj_idxs=traj_idxs,
                scope=_scope_listing(residual_features, scope_note),
                num_segments=len(rollouts),
                num_used=n_surv,
                sse_declared=pre_sse,
                sse_declared_used=pre_surv,
                sse_fitted=post_sse,
                declared=init_params,
                fitted=fitted,
                runs=applied,
                constraints=ident_report,
                traj_rms=outcome.traj_rms,
                limit=trim_threshold,
                unscored=_unscored_moving_features(rollouts,
                                                   residual_features),
                evidence=evidence_lines,
                departures=(_departure_lines(
                    approach, rollouts, traj_idxs, outcome.fit_result,
                    sum(r > trim_threshold for r in outcome.traj_rms))
                            if n_surv < len(rollouts) else []))
        lines = [
            f"[{version_tag}] JOINT ROLLOUT SYSTEM-ID FIT ({fit_reason}; "
            f"{mode_note}) on {len(rollouts)} motion segments "
            f"(scope: {scope_note}; {len(physical_names)} physical + "
            f"{len(list(rule_specs))} rule params). Residuals are "
            "per-feature normalized (angles wrapped), so SSE/RMS are "
            "dimensionless fractions of typical motion.",
            "",
            f"At init params:   rollout SSE = {pre_sse:.6f} "
            f"(all {len(rollouts)} segments)" +
            (f", {pre_surv:.6f}{surv_note}" if surv_note else ""),
            f"After joint fit:  rollout SSE = {post_sse:.6f}{surv_note}  "
            f"{pct_str}",
            *evidence_lines,
            *range_history.report_lines(outcome.cut_ranges),
            "",
            "Fitted parameters:",
        ]
        unscored = _unscored_moving_features(rollouts, residual_features)
        if unscored:
            listed = "; ".join(f"{type_name}: {', '.join(features)}"
                               for type_name, features in unscored.items())
            lines.insert(
                1, "Not scored by this fit, though they change in the "
                f"recordings: {listed}. The fit never compares your model's "
                "predictions of these with the recordings, so a plan that "
                "relies on them (where an object is when it could hit "
                "something, what a goal or failure condition reads) relies "
                "on unchecked predictions: score them in RESIDUAL_FEATURES, "
                "or compare them with the recordings yourself.")
        # An inert fit must announce itself: every value below is then
        # the declared init, not an estimate, and "fitted" language
        # would launder hand-set constants as calibration. Tolerance,
        # not exact equality: log-scale params round-trip through
        # exp(log(x)) (inexact for e.g. 0.1 or 3.0) and solve_lm nudges
        # bound-sitting inits into the interior by 1e-9, so an exact
        # test never fires on exactly the fits it exists to call out.
        if fitted and all(
                np.isclose(fitted[n], init_params[n], rtol=1e-8, atol=1e-12)
                for n in fitted):
            lines.insert(
                1, "NOTE: the optimizer moved NO parameter (every delta "
                "is +0.0000) - this fit is a no-op and the values below "
                "are exactly the declared init_values, not estimates. "
                "The data as trimmed does not pull any parameter away "
                "from its starting point; treat the model as running on "
                "hand-set constants.")
        if outcome.num_survivors < len(rollouts):
            rms_str = ", ".join(f"{r:.4g}" for r in outcome.traj_rms)
            dropped = len(rollouts) - outcome.num_survivors
            trim_threshold = (CFG.code_sim_learning_rollout_trim_rms_factor *
                              DEFAULT_NOISE_SIGMA)
            lines.insert(
                1, f"Goodness-of-fit trimming: {dropped}"
                f" of {len(rollouts)} motion segments were unexplainable at "
                f"every parameter set tried ({_trim_search()}; per-segment "
                f"best-achievable RMS: [{rms_str}], trimming threshold "
                f"{trim_threshold:.4g}) and "
                "were dropped before fitting; the fit below used only the "
                "explainable ones. " +
                " ".join(_trim_cause_note(outcome.traj_rms, trim_threshold)))
            lines[2:2] = _departure_lines(
                approach, rollouts, traj_idxs, outcome.fit_result,
                sum(r > trim_threshold for r in outcome.traj_rms))
        for name in sorted(fitted):
            init_val = init_params[name]
            fit_val = fitted[name]
            delta = fit_val - init_val
            ppct = (delta / init_val * 100) if init_val != 0 else float("nan")
            kind = "physical" if name in physical_names else "rule"
            lines.append(f"  {name:<28} [{kind:<8}] {init_val:.4f} -> "
                         f"{fit_val:.4f}  (delta={delta:+.4f}, {ppct:+.1f}%)")
        if outcome.fit_result.unsettled:
            lines.insert(1, outcome.fit_result.search_note)
        missed, reach = _reach_lines(approach, reach_kept, traj_idxs,
                                     reach_found)
        lines[1:1] = missed
        if reach:
            lines.extend(["", *reach])

        if outcome.belief is not None:
            lines.extend(["", *_format_parameter_belief(outcome.belief), ""])
            if bounds_found:
                lines.extend([*describe_bounds(bounds_found), ""])
            if outcome.fit_result.search_note and \
                    not outcome.fit_result.unsettled:
                lines.extend([outcome.fit_result.search_note, ""])
            if exploratory:
                lines.append(
                    "EXPLORATORY subset fit: nothing was applied or recorded "
                    "- the deployed parameters and belief are unchanged. "
                    "Parameters whose beliefs disagree between individually "
                    "explainable trajectories indicate heterogeneous data, "
                    "not a parameter value.")
            else:
                lines.append(
                    "Applied to the planning base env: the fit's point "
                    "estimate of every parameter. sim.run, sim.refine, "
                    "experiment scores and execution monitoring draw the "
                    "parameters from this belief.")
            return "\n".join(lines)
        interval_belief = CFG.code_sim_learning_interval_belief
        if interval_belief:
            ident_heading = (
                "Identifiability and belief (posterior_std / prior_std; the "
                "'belief:' line under a parameter is the planner's belief - "
                "the most likely value with its +-1 sigma interval, the "
                "anchor's position relative to it, and whether the planner "
                "runs on it. 'wide posterior' means the data moved the "
                "parameter but only weakly: its most likely value is "
                "deployed and plans are certified across the whole "
                "interval. ~1 with no move means the data did NOT constrain "
                "the parameter, so remove it from PHYSICAL_PARAM_SPECS or "
                "collect data that exercises it):")
        else:
            ident_heading = (
                "Identifiability (posterior_std / prior_std; ~1 means the "
                "data did NOT constrain the parameter — its fitted value is "
                "arbitrary, so remove it from PHYSICAL_PARAM_SPECS or "
                "collect data that exercises it):")
        lines.extend([
            "",
            ident_heading,
            format_identifiability(ident_report),
            "",
        ])
        if exploratory:
            lines.append(
                "EXPLORATORY subset fit: nothing was applied or recorded - "
                "the deployed physical params are unchanged. Compare the "
                "identified values across subsets (and against the "
                "canonical no-arg fit): parameters that disagree between "
                "individually-explainable trajectories indicate "
                "heterogeneous data (e.g. an arm-touched episode), not a "
                "parameter value.")
        elif interval_belief:
            kept_note = (
                f"{', '.join(kept_at_init)} carried no information (or "
                "failed the sensitivity screen, sat at a box edge, or was "
                "data-equivalent to the baseline), so their baseline values "
                "were kept. " if kept_at_init else "")
            lines.append(
                "Applied to the planning base env: the most likely value of "
                "every parameter the data moved (identified, weakly "
                "identified or wide posterior). " + kept_note +
                "sim.run(plan, physics_sweep=True) certifies a plan "
                "across each deployed parameter's belief interval; "
                "a plan that passes only part of an interval is reported "
                "with the passing and failing ranges, which is the cue "
                "that one real experiment narrowing that parameter is "
                "worth more than more planning. Probe rollouts (sim.run / "
                "sim.refine) now run against the calibrated sim.")
        elif kept_at_init:
            lines.append(
                "Applied to the planning base env: fitted values for the "
                "identified params only; "
                f"{', '.join(kept_at_init)} did not contract (or failed "
                "the sensitivity screen), so their baseline values were "
                "kept (the fitted values above for them are arbitrary). "
                "Probe rollouts (sim.run / sim.refine) now run against the "
                "partially calibrated sim.")
        else:
            lines.append(
                "The identified physical params were applied to the "
                "planning base env; probe rollouts (sim.run / sim.refine) "
                "now run against the calibrated sim.")
        return "\n".join(lines)

    # ── run_python ──────────────────────────────────────────

    # The approach merges the BeliefProbe facade (`sim` over the CANDIDATE
    # simulator.py) into this same namespace - one exec namespace per
    # synthesis session, so helpers defined next to the data are
    # visible to probe sweeps. Since the fit/refine/forward-validate
    # surfaces all live on `sim` now, the probe is unconditional in
    # synthesis (there is no other validation surface). Shared blurb,
    # so the wording cannot drift from the solve-phase run_python
    # surface.
    surface = probe_surface or ProbeSurface()
    if surface.fit:
        protocol = (
            " Nothing the probe runs acts in the environment; the "
            "validation protocol "
            "before declaring the simulator done is: `sim.fit()` (canonical "
            "fit report), `sim.refine(plan, require_goal=True)` (params "
            "exist that reach each subgoal), then a continuous `sim.run` of "
            "the refined plan (the forward pass; a refine-pass/run-fail "
            "means a rule is more permissive than the data).")
    elif surface.edit_model:
        protocol = (
            " Nothing the probe runs acts in the environment; the "
            "validation protocol "
            "before relying on the simulator is: `sim.validate()` (does the "
            "model explain the recordings at its declared values), "
            "`sim.refine(plan, require_goal=True)` (params exist that reach "
            "each subgoal), then a continuous `sim.run` of the refined plan "
            "(the forward pass; a refine-pass/run-fail means a rule is more "
            "permissive than the data).")
    else:
        protocol = (
            " Nothing the probe runs acts in the environment; the "
            "rehearsal protocol "
            "before acting is: `sim.refine(plan, require_goal=True)` "
            "(params exist that reach each subgoal), then a continuous "
            "`sim.run` of the refined plan.")
    probe_blurb = (
        " This namespace ALSO binds the candidate-simulator probe: " +
        belief_probe_blurb(synthesis_probe=True, surface=surface) +
        " Probe rollouts are CANDIDATE-simulator predictions - do not "
        "mix them up with the recorded real `trajectories`." + protocol)
    if not surface.edit_model:
        model_note = ("The dynamics model is supplied and runs inside `sim`; "
                      "there is no `simulator.py` to read or write.")
    elif surface.fit:
        model_note = ("To define a model, write `simulator.py` for that; "
                      "`sim.fit` and `sim.residuals` load the RESIDUAL_ENV "
                      "subclass and its AGENT_PARAM_SPECS from that file "
                      "fresh on every call.")
    else:
        model_note = ("To define a model, write `simulator.py` for that; "
                      "the probe loads the RESIDUAL_ENV subclass and its "
                      "AGENT_PARAM_SPECS from that file fresh on every "
                      "call.")
    values_phrase = ("at its current fit"
                     if surface.fit else "at its deployed values")
    sweep_owner = "declared" if surface.fit_invisible else "identified"
    sweep_phrase = (
        "; physics_sweep=True also scores it at every point of the "
        f"{sweep_owner} parameters' belief interval and reports the fraction "
        "scored solved" if surface.uncertainty else "")
    eval_signature = ("evaluate_trajectory(states, actions=None, "
                      "task_idx=None, physics_sweep=False) -> {reward, "
                      "solved, note[, sweep]}" if surface.uncertainty else
                      "evaluate_trajectory(states, actions=None, "
                      "task_idx=None) -> {reward, solved, note}")
    run_python = _make_python_exec_tool(
        tool,
        name="run_python",
        description=(
            "Execute Python code (`code`, or `path` to a .py file you wrote "
            "in the sandbox) for ad-hoc data exploration. Available "
            "variables: trajectories (List[LowLevelTrajectory]; each has "
            "`is_demo`, `train_task_idx`, `states`, `actions`), train_tasks "
            "(List[Task]; each has `init`, `goal`, `goal_holds(state)`), "
            "is_goal_state (callable: state, task_idx=None -> bool; "
            "task_idx indexes train_tasks, the levels reached so far, and "
            "None is the current level - do the goal "
            "atoms hold in this one STATE; reaching the goal atoms does not "
            "by itself mean solved), describe_trajectory(traj_idx, "
            "include_states=True, include_atoms=False, max_timesteps=10) "
            "- a per-timestep digest of one trajectory, np, ParamSpec, "
            "and (when the env defines task evaluators) " + eval_signature +
            " - the task's reward model over a state sequence: the "
            "environment's scoring rules, on a simulator rollout or a "
            "hand-built sequence run against your " +
            ("simulator " if surface.point_values else "belief simulator ") +
            values_phrase + " (`note` says what a replaying rule simulated "
            "and on what; label transitions with (option, objects, params) "
            "so it replays your action, not its canonical one" + sweep_phrase +
            "). print() output "
            "is returned. The namespace persists across calls. If output "
            "exceeds ~30k chars it is saved to "
            "`tool_outputs/run_python/call_NNNN.txt` in the sandbox and only "
            "a head/tail preview plus that path is returned - use Read/Grep "
            "to inspect the full file. " + model_note + probe_blurb),
        exec_ns=exec_ns,
        sandbox_dir=sandbox_dir,
        sandbox_dir_for_agent=sandbox_dir_for_agent,
        text_result=_text,
        # Standalone hard cap (no solve ToolContext here): generous
        # enough for legitimate candidate-sim work, but a runaway
        # in-call sweep is stopped with its partial output returned
        # instead of silently eating hours of the learn session.
        call_timeout_s=CFG.agent_sdk_synthesis_python_call_timeout,
        output_observer=output_observer,
    )

    # ── run_fit (the ``sim.fit`` backend) ───────────────────────

    def run_fit(path: Optional[str] = None,
                traj_idxs: Optional[List[int]] = None,
                fixed: Optional[Dict[str, float]] = None) -> str:
        """Fit PARAM_SPECS (loaded fresh from ``simulator.py``) and report.

        The backend behind ``sim.fit``. With no arguments this is the
        CANONICAL fit - the same data/fit the probe deploys - and, when
        the file declares PHYSICAL_PARAM_SPECS, the identified physical
        values are applied to the planning base env. Any argument makes
        the fit EXPLORATORY: a diagnostic report only, publishing and
        applying nothing.

        ``traj_idxs`` restricts the fit to those trajectories' data
        (step transitions on the rule paths; whole recorded rollouts on
        the system-ID path - a consistency diagnostic across
        trajectories). ``fixed`` pins parameters at given values while
        the rest are fit (rule paths only - the system-ID path rejects
        it; narrow the param's bounds in PHYSICAL_PARAM_SPECS instead). Each
        call snapshots the simulator file into simulator_versions/ and
        tags output ``[cycle_XXX_vers_YYY]``.
        """
        if CFG.agent_sim_learn_declared_params_only:
            return _NO_ESTIMATION_NOTE.format(what="sim.fit")
        p = path or simulator_file
        rules, specs, declared, latent_init, physical_specs, version_tag, \
            err = _snapshot_and_load(p)
        if err:
            return str(err)

        residual_features, scope_note = fit_scope(declared,
                                                  inferred_residual_features)
        canonical = traj_idxs is None and not fixed

        native_model = loaded_native_model
        if native_model and not specs and not physical_specs:
            return (f"[{version_tag}] No learnable parameters; nothing to fit "
                    "or publish. Use sim.validate() to check complete "
                    "recordings at the model's declared dynamics.")

        # PHYSICAL_PARAM_SPECS declared, or rules on the physics-command
        # channel (a ``cmds`` parameter) -> joint system-identification
        # fit on free-running rollouts (the per-transition /
        # teacher-forced paths below cannot see physical params - State
        # carries no velocities - and cannot see command effects, which
        # only exist through engine stepping).
        # traj_idxs is allowed (exploratory subset fit; applies nothing);
        # fixed is not - pinning a physical param has a versioned channel
        # already (its lo/hi bounds in the PHYSICAL_PARAM_SPECS declaration).
        if native_model or physical_specs or has_physics_rules(rules):
            if fixed:
                return (f"[{version_tag}] Error: fixed is not supported "
                        "with the rollout fit (PHYSICAL_PARAM_SPECS or "
                        "command-emitting rules). Pin a param by narrowing "
                        "its lo/hi bounds in the declaration instead "
                        "(versioned in simulator.py, respected by the "
                        "whole fit stack).")
            # pylint: disable=import-outside-toplevel
            from predicators.code_sim_learning.model_state import \
                memory_written_note
            from predicators.code_sim_learning.rollout_env import \
                clear_memory_written, memory_written_in_rollouts

            # pylint: enable=import-outside-toplevel
            clear_memory_written()
            report = _evaluate_rollout_fit(rules,
                                           specs,
                                           physical_specs or [],
                                           latent_init,
                                           residual_features,
                                           scope_note,
                                           version_tag,
                                           traj_idxs=traj_idxs)
            written = memory_written_in_rollouts()
            if written:
                report += "\n\n" + memory_written_note(
                    "In this fit's rollouts", written)
            return report

        if fixed:
            known = {s.name for s in specs}
            unknown = sorted(set(fixed) - known)
            if unknown:
                return (f"[{version_tag}] Error: fixed names {unknown} are "
                        f"not in PARAM_SPECS (available: {sorted(known)}).")

        triples = base_pred_triples
        groups = _groups_for(base_pred_triples)
        if traj_idxs is not None:
            bad = sorted(i for i in traj_idxs if not 0 <= i < len(groups))
            if bad:
                return (f"[{version_tag}] Error: traj_idxs {bad} out of "
                        f"range (0-{len(groups) - 1}).")
            groups = [groups[i] for i in traj_idxs]
            triples = [t for g in groups for t in g]
            if not triples:
                return (f"[{version_tag}] Error: the selected trajectories "
                        "contain no step transitions.")

        # Dispatch on the rule signature exactly as the fitting engine
        # does: recurrent (5-arg, latent-declaring) rules are scored with
        # the latent block threaded per trajectory, never through the
        # legacy per-transition path (which would call them with 3 args).
        latent_mode = has_latent_rules(rules)
        # Pinning: wrap the rules so pinned values override whatever the
        # fit engine proposes, and fit only the free specs. Wrapper arg
        # names must be preserved - the engine dispatches recurrent
        # rules by inspecting for a 2nd parameter named ``latent``.
        fit_rules = rules
        fit_specs = list(specs)
        if fixed:
            fixed_vals = dict(fixed)
            if latent_mode:
                fit_rules = [
                    lambda state, latent, history, updates, params, _r=r: _r(
                        state, latent, history, updates, {
                            **params,
                            **fixed_vals
                        }) for r in rules
                ]
            else:
                fit_rules = [
                    lambda state, updates, params, _r=r: _r(
                        state, updates, {
                            **params,
                            **fixed_vals
                        }) for r in rules
                ]
            fit_specs = [s for s in specs if s.name not in fixed_vals]
        init_params = {s.name: s.init_value for s in fit_specs}
        try:
            if latent_mode:
                pre_sse = compute_sse_recurrent(fit_rules, groups, init_params,
                                                latent_init, residual_features)
            else:
                sim_fn = lambda s, _a, prm: apply_rules(  # noqa: E731
                    s, fit_rules, prm)
                pre_sse = compute_sse(sim_fn, triples, init_params,
                                      residual_features)
        except Exception as e:  # pylint: disable=broad-except
            return f"[{version_tag}] Error: SSE computation failed:\n{e}"

        sig_note = ("recurrent (latent threaded per trajectory)"
                    if latent_mode else "per-transition")
        mode_note = ("canonical - the same fit the probe deploys" if canonical
                     else "EXPLORATORY - diagnostic only, nothing published")
        lines = [
            f"[{version_tag}] Fit evaluation on {len(triples)} "
            f"step transitions (scope: {scope_note}; rules: {sig_note}; "
            f"{mode_note}).",
        ]
        if traj_idxs is not None:
            lines.append(f"Restricted to trajectories {sorted(traj_idxs)}.")
        if fixed:
            pinned = ", ".join(f"{n}={v:.4g}"
                               for n, v in sorted(fixed.items()))
            lines.append(f"Pinned parameters: {pinned}.")
        lines += ["", f"At init_value params:  SSE = {pre_sse:.6f}"]

        if not fit_specs:
            lines.append(
                "All parameters are pinned - no fit ran; the SSE above is "
                "the score at the pinned values.")
            return "\n".join(lines)
        try:
            with suspend_budget_watchdog(CFG.agent_sdk_fit_call_timeout):
                if latent_mode:
                    fit_result, post_sse = fit_rule_parameters_latent(
                        fit_rules, fit_specs, groups, latent_init,
                        residual_features)
                else:
                    fit_result, post_sse = fit_rule_parameters(
                        fit_rules, fit_specs, triples, residual_features)
            fitted_params = fit_result.point_estimate
        except Exception as e:  # pylint: disable=broad-except
            return f"[{version_tag}] Error: fit_params failed:\n{e}"
        if canonical and approach is not None:
            # Deploy: the probe runs at exactly these values from now on.
            approach._publish_probe_fit(  # pylint: disable=protected-access
                dict(fitted_params),
                version_tag,
                p,
                fit_result=fit_result,
                sse=post_sse)
        if pre_sse > 0:
            pct = (pre_sse - post_sse) / pre_sse * 100
            pct_str = f"({pct:+.1f}% vs init)"
        else:
            pct_str = "(init SSE was 0)"
        lines.append(f"After fit:             SSE = {post_sse:.6f}  "
                     f"{pct_str}")
        lines.append("")
        lines.append("Fitted parameters:")
        for name in sorted(fitted_params):
            init_val = init_params[name]
            fit_val = fitted_params[name]
            delta = fit_val - init_val
            ppct = ((delta / init_val *
                     100) if init_val != 0 else float("nan"))
            lines.append(f"  {name:<30} {init_val:.4f} -> "
                         f"{fit_val:.4f}  (delta={delta:+.4f}, "
                         f"{ppct:+.1f}%)")
        if fit_result.lm_notes:
            lines.append("")
            lines.append(
                "Zero-gradient (threshold/gate) parameters - the LM fit "
                "cannot move these, so a bracket search over each box ran "
                "instead; a parameter reported as NOT fit from data keeps "
                "whatever value you gave it:")
            lines.extend(f"  {note}" for note in fit_result.lm_notes)

        return "\n".join(lines)

    # ── rollout-mode residuals (open-loop fidelity) ─────────────

    _moving_feature_scope = moving_feature_scope

    def _run_rollout_residuals(rules: list, specs: list, latent_init: Any,
                               version_tag: str, sweep_num_points: int,
                               sweep_params: Optional[Union[str, List[str]]],
                               phys_params: Optional[Dict[str, float]]) -> str:
        """Open-loop rollout fidelity report, with opt-in param probing.

        The ``rollout=True`` branch of ``sim.residuals``. Replays each
        recorded trajectory's actions free-running from its initial
        state (fresh env per rollout, same objective the system-ID fit
        minimizes) and reports the divergence at the current baselines.
        Two mutually exclusive opt-ins ride on top:

        * ``sweep_params`` (list of registry names, or ``"all"``) sweeps
          each named env-registry physical parameter alone across its
          plausible range. The sweep is the interpretive anchor: an
          absolute rollout SSE is meaningless under chaotic replay
          divergence, but "the same data is explained N times better at
          a different friction" is exactly the evidence the
          PHYSICAL_PARAM_SPECS declaration decision needs - evidence the
          teacher-forced report structurally cannot surface
          (run_20260728_111805 declined to declare on near-zero
          per-step residuals while the open-loop SSE ratio on the same
          data was ~340x). Costs one fresh-env rollout per candidate
          per motion segment, hence opt-in.
        * ``phys_params`` ({name: value}) scores the same data at ONE
          hypothesized physical-parameter point and reports the SSE
          ratio against the baseline - the composable primitive for
          agent-written targeted sweeps.
        """
        # pylint: disable-next=import-outside-toplevel
        from predicators.agent_sdk.belief_probe import ProbeBudgetExceeded
        if sweep_params is not None and phys_params:
            return (f"[{version_tag}] Error: sweep_params and phys_params "
                    "are mutually exclusive - sweep_params tests each named "
                    "parameter across its box, phys_params scores one "
                    "explicit point. Make two calls if you want both.")
        if approach is None:
            return (f"[{version_tag}] Error: rollout residuals require a "
                    "bound approach (raw trajectories + fit env) - "
                    "unavailable in this session.")
        # Whole trajectories first (no scope -> no truncation) to derive
        # the motion scope, then re-prep with it so the scored rollouts
        # get the same settled-tail truncation and rest-point
        # segmentation the system-ID fit uses.
        whole = approach._rollout_fit_trajectories(None)  # pylint: disable=protected-access
        if not whole:
            return (f"[{version_tag}] Error: no complete (states, actions) "
                    "trajectories are available - the open-loop report "
                    "needs full trajectories, not isolated transitions.")
        scope = _moving_feature_scope(whole)
        if not scope:
            return (f"[{version_tag}] No feature moves beyond the settle "
                    "tolerance anywhere in the recorded data; there is no "
                    "motion to score open-loop.")
        rollouts = approach._rollout_fit_trajectories(scope)  # pylint: disable=protected-access
        fit_env = approach._get_rollout_fit_env()  # pylint: disable=protected-access
        scaling = compute_residual_scaling(rollouts, scope)
        rule_params = {s.name: s.init_value for s in specs}
        info: Dict[str, Dict[str, Any]] = getattr(
            approach._base_env,  # pylint: disable=protected-access
            "get_physical_param_info",
            lambda: {})()
        baseline_physical: List[str] = []
        if loaded_native_model:
            # Replay the same deployed point as sim.validate. A fresh env
            # otherwise starts at class inits even after a successful fit.
            rule_params.update(
                {n: float(entry["default"])
                 for n, entry in info.items()})
            rule_params.update(approach._identified_physical_params)  # pylint: disable=protected-access
            baseline_physical = sorted(info)
        sweepable = {
            n: e
            for n, e in info.items()
            if e.get("lo") is not None and e.get("hi") is not None
        }
        if sweep_params is None:
            selected: Dict[str, Dict[str, Any]] = {}
        elif isinstance(sweep_params, str):
            if sweep_params != "all":
                return (f"[{version_tag}] Error: sweep_params must be a "
                        "list of registry names or the string 'all', got "
                        f"{sweep_params!r} (available: "
                        f"{sorted(sweepable)}).")
            if not sweepable:
                # Say so instead of silently degrading to the bare
                # baseline report (which then advises passing
                # sweep_params - the argument the caller already passed).
                return (f"[{version_tag}] Error: sweep_params='all', but "
                        "the env's physical-param registry has no "
                        "sweepable entries (none declare a lo/hi range), "
                        "so there is nothing to sweep. Use phys_params="
                        "{name: value} to score explicit points instead.")
            selected = dict(sweepable)
        else:
            unknown = sorted(set(sweep_params) - set(sweepable))
            if unknown:
                return (f"[{version_tag}] Error: sweep_params {unknown} not "
                        "in the env's physical-param registry (available: "
                        f"{sorted(sweepable)}).")
            selected = {n: sweepable[n] for n in sweep_params}
        if phys_params:
            unknown = sorted(set(phys_params) - set(info))
            if unknown:
                return (f"[{version_tag}] Error: phys_params {unknown} not "
                        "in the env's physical-param registry (available: "
                        f"{sorted(info)}).")
            bad_vals = sorted(
                n for n, v in phys_params.items()
                if not isinstance(v, (int, float)) or not np.isfinite(v))
            if bad_vals:
                return (f"[{version_tag}] Error: phys_params values must be "
                        f"finite numbers; got {bad_vals} = "
                        f"{[phys_params[n] for n in bad_vals]!r}.")
        num_points = max(2, int(sweep_num_points))
        # Rules run inside every rollout evaluation, so a buggy rule
        # (e.g. reading a param this version no longer declares) must
        # come back as a report, not a raw traceback through the tool.
        try:
            baseline_sse = compute_rollout_sse(fit_env, rollouts, rule_params,
                                               scope, baseline_physical, rules,
                                               latent_init, scaling)
            seg_rms = per_trajectory_rms(fit_env, rollouts, rule_params, scope,
                                         baseline_physical, rules, latent_init,
                                         scaling)
            point_sse: Optional[float] = None
            point_rms: Optional[List[float]] = None
            if phys_params:
                overrides = sorted(set(baseline_physical) | set(phys_params))
                point_sse = compute_rollout_sse(fit_env, rollouts, {
                    **rule_params,
                    **phys_params
                }, scope, overrides, rules, latent_init, scaling)
                point_rms = per_trajectory_rms(fit_env, rollouts, {
                    **rule_params,
                    **phys_params
                }, scope, overrides, rules, latent_init, scaling)
        except Exception as e:  # pylint: disable=broad-except
            legacy_note = "" if loaded_native_model else " (RESIDUAL_RULES bug)"
            return (
                f"[{version_tag}] Error: open-loop rollout scoring "
                f"failed inside the candidate simulator{legacy_note}:\n{e}")
        ratio_bar = CFG.code_sim_learning_rollout_consistency_sse_ratio
        scope_str = "; ".join(f"{t}: {', '.join(fs)}"
                              for t, fs in sorted(scope.items()))
        rms_str = ", ".join(f"{r:.4g}" for r in seg_rms)
        if loaded_native_model:
            point_note = ("the current RESIDUAL_ENV at deployed parameter "
                          "values. ")
        elif CFG.agent_sim_learn_fit_invisible:
            point_note = ("the base sim with the current historical rules "
                          "(rule params at init_value; physical params at "
                          "registry baselines). ")
        else:
            point_note = (
                "the base sim with the current historical rules "
                "(rule params at init_value; physical params at registry "
                "baselines, NOT any already-applied fit). ")
        lines = [
            f"[{version_tag}] OPEN-LOOP ROLLOUT residual report - each "
            "recorded trajectory's actions replayed free-running from its "
            "initial state on " + point_note + "Errors "
            "COMPOUND across steps here; the per-step (teacher-forced) "
            "report resets to the recorded state every step and therefore "
            "CANNOT see integrated divergence - a wrong physical parameter "
            "can look near-perfect per step and still diverge wildly "
            "open-loop.",
            f"Scope (every feature with observed motion, independent of "
            f"RESIDUAL_FEATURES): {scope_str}.",
            "Residuals are normalized (angles wrapped), Huber-capped, with "
            "endpoint/onset summary terms" +
            ("." if CFG.agent_sim_learn_fit_invisible else
             " - the same objective the system-ID fit minimizes."),
            "",
            f"Rollout SSE at current baselines: {baseline_sse:.6f}",
            f"Per-segment RMS at current baselines: [{rms_str}]  "
            f"({len(rollouts)} motion segments after settled-tail "
            "truncation / rest-point segmentation).",
        ]
        if phys_params:
            assert point_sse is not None and point_rms is not None
            desc = ", ".join(f"{k}={float(v):.4g}"
                             for k, v in sorted(phys_params.items()))
            prms_str = ", ".join(f"{r:.4g}" for r in point_rms)
            lines.append("")
            lines.append(f"SSE at phys_params ({desc}): {point_sse:.6f}")
            lines.append(f"Per-segment RMS at this point: [{prms_str}]")
            if baseline_sse <= 0 and point_sse <= 0:
                lines.append("Both SSEs are exactly 0 (static or perfectly "
                             "reproduced data) - no evidence either way.")
            else:
                better = (baseline_sse /
                          point_sse if point_sse > 0 else float("inf"))
                worse = (point_sse /
                         baseline_sse if baseline_sse > 0 else float("inf"))
                if better >= ratio_bar:
                    lines.append(
                        f"The data is {better:.1f}x better explained at "
                        "this point than at the baseline - strong evidence " +
                        ("FOR the overridden value(s)." if CFG.
                         agent_sim_learn_fit_invisible else
                         "FOR declaring the overridden parameter(s) in "
                         "PHYSICAL_PARAM_SPECS."))
                elif worse >= ratio_bar:
                    lines.append(
                        f"The data is {worse:.1f}x WORSE explained at "
                        "this point than at the baseline - evidence "
                        "against this hypothesis.")
                else:
                    lines.append(
                        f"SSE ratio baseline/point = {better:.2f}, within "
                        f"the {ratio_bar:g}x consistency bar - this data "
                        "cannot distinguish the two points.")
        # What declaring a parameter the data cannot constrain would do; the
        # arm at one value per parameter is told of no noise.
        no_gain = ("fit a value the recordings do not fix"
                   if CFG.continual_point_values_only else "fit noise")
        if selected:
            lines.append("")
            lines.append(
                "Physical-parameter sweep (each requested registry param "
                "swept ALONE across its plausible range, all others held "
                "at baseline; SSEs are comparable within this report "
                "only):")
            swept: List[str] = []
            try:
                for name in sorted(selected):
                    entry = selected[name]
                    spec = ParamSpec(name,
                                     float(entry["default"]),
                                     lo=float(entry["lo"]),
                                     hi=float(entry["hi"]),
                                     scale=entry.get("scale", "linear"))
                    cands = [
                        float(v) for v in grid_candidates(spec, num_points)
                    ]
                    try:
                        sses = []
                        for c in cands:
                            # Between-rollout checkpoint: a budget stop
                            # must salvage the completed params below,
                            # not discard minutes of sim time.
                            if budget_check is not None:
                                budget_check()
                            sses.append(
                                compute_rollout_sse(
                                    fit_env, rollouts, {
                                        **rule_params, name: c
                                    }, scope,
                                    sorted(set(baseline_physical) | {name}),
                                    rules, latent_init, scaling))
                    except Exception as e:  # pylint: disable=broad-except
                        lines.append(f"  {name}: sweep failed:\n    {e}")
                        swept.append(name)
                        continue
                    best_i = int(np.argmin(sses))
                    best_sse = sses[best_i]
                    worst_sse = max(sses)
                    base_ratio = (baseline_sse /
                                  best_sse if best_sse > 0 else float("inf"))
                    spread = (worst_sse /
                              best_sse if best_sse > 0 else float("inf"))
                    if worst_sse <= 0:
                        # Every candidate scores exactly 0 (static or
                        # perfectly reproduced data): a flat landscape,
                        # not evidence.
                        verdict = ("flat across the range - this data "
                                   "cannot constrain it (declaring it "
                                   f"would {no_gain})")
                    elif base_ratio >= ratio_bar:
                        verdict = (f"the data is {base_ratio:.1f}x better "
                                   f"explained at {cands[best_i]:.4g} than "
                                   "at the baseline - strong evidence FOR "
                                   "declaring this parameter in "
                                   "PHYSICAL_PARAM_SPECS")
                    elif spread < ratio_bar:
                        verdict = ("flat across the range - this data "
                                   "cannot constrain it (declaring it "
                                   f"would {no_gain})")
                    else:
                        verdict = (f"best at {cands[best_i]:.4g} "
                                   f"({base_ratio:.1f}x vs baseline) - weak "
                                   "evidence; consider data that exercises "
                                   "it")
                    cand_str = ", ".join(f"{c:.4g} -> {s:.4g}"
                                         for c, s in zip(cands, sses))
                    lines.append(f"  {name} ({spec.scale} scale, baseline "
                                 f"{float(entry['default']):.4g}):")
                    lines.append(f"    {cand_str}")
                    lines.append(f"    {verdict}.")
                    swept.append(name)
            except ProbeBudgetExceeded as e:
                remaining = sorted(set(selected) - set(swept))
                lines.append(
                    f"  SWEEP STOPPED EARLY after {len(swept)}/"
                    f"{len(selected)} parameters ({e}). Parameters "
                    "reported above are complete; still unswept: "
                    f"{remaining} - re-run with sweep_params={remaining} "
                    "if their evidence is still needed.")
        if CFG.agent_sim_learn_fit_invisible:
            # This arm's report offers the one-point score alone.
            lines.append("")
            if phys_params:
                lines.append(
                    "How to read this: replay divergence is chaotic, so the "
                    "SSE never reaches 0 even at perfect parameters - "
                    "compare ratios, not absolutes (the run's consistency "
                    f"bar is {ratio_bar:g}x). A value that explains the "
                    "data materially better is one to write into the "
                    "declaration.")
            else:
                lines.append("No parameter point requested. Parameters this "
                             "data could be tested against:")
                for name in sorted(sweepable):
                    entry = sweepable[name]
                    lines.append(
                        f"  {name}: baseline {float(entry['default']):.4g}, "
                        f"box [{float(entry['lo']):.4g}, "
                        f"{float(entry['hi']):.4g}] "
                        f"({entry.get('scale', 'linear')} scale)")
                lines.append(
                    "An absolute rollout SSE is meaningless under chaotic "
                    "replay divergence - only ratios between parameter "
                    "values carry evidence. Pass phys_params={name: value} "
                    "to score one hypothesized point against the baseline.")
        elif selected or phys_params:
            lines.extend([
                "",
                "How to read this: replay divergence is chaotic, so the "
                "SSE never reaches 0 even at perfect parameters - compare "
                "ratios, not absolutes (the run's consistency bar is "
                f"{ratio_bar:g}x). A parameter materially better at "
                "another value belongs in PHYSICAL_PARAM_SPECS so the "
                "system-ID fit can calibrate it; a flat sweep means this "
                "data cannot distinguish values.",
            ])
        else:
            lines.append("")
            lines.append(
                "No parameter probing requested. Env-registry physical "
                "parameters this data could be tested against:")
            for name in sorted(sweepable):
                entry = sweepable[name]
                lines.append(
                    f"  {name}: baseline {float(entry['default']):.4g}, "
                    f"box [{float(entry['lo']):.4g}, "
                    f"{float(entry['hi']):.4g}] "
                    f"({entry.get('scale', 'linear')} scale)")
            lines.append(
                "An absolute rollout SSE is meaningless under chaotic "
                "replay divergence - only ratios between parameter values "
                "carry evidence. Pass sweep_params=[...] (or 'all') to "
                "sweep each named parameter alone across its box, or "
                "phys_params={name: value} to score one hypothesized "
                "point. Consult a sweep BEFORE deciding the "
                "PHYSICAL_PARAM_SPECS declaration, in either direction: 'this "
                "data is explained Nx better at a different value' is the "
                "open-loop evidence the declaration needs, and a flat "
                "sweep is honest evidence the data cannot constrain a "
                "parameter.")
        return "\n".join(lines)

    # ── run_residuals (the ``sim.residuals`` backend) ───────────

    def run_residuals(max_transitions: int = 100,
                      abs_tol: float = 1e-4,
                      rel_tol: float = 1e-3,
                      num_worst_examples: int = 3,
                      fit_params: bool = False,
                      path: Optional[str] = None,
                      rollout: bool = False,
                      sweep_num_points: int = 6,
                      sweep_params: Optional[Union[str, List[str]]] = None,
                      phys_params: Optional[Dict[str, float]] = None) -> str:
        """Per-feature residual report for the current RESIDUAL_RULES.

        The backend behind ``sim.residuals``. Loads the rules fresh
        from ``simulator.py`` and reports, for each feature in
        RESIDUAL_FEATURES (or the inferred fallback), the mismatch
        count, mean/max abs error, and the relative improvement over
        the no-rule baseline (negative means the rules are worse than
        not running them at all), plus the worst-N example transitions
        per feature, each located as (traj, step, executing option).
        A final section lists every feature that differs from the data
        but sits OUTSIDE the scored scope - no rule predicts it, so
        the combined model falls back to the base prediction there;
        each such feature is a candidate missing mechanism. With no
        ``simulator.py`` on disk yet (a fresh cycle-0 session) the
        report scores the BASE simulator alone: everything is out of
        scope, so it is the map of candidate mechanisms the first
        file needs to cover. Uses init_value params by default;
        ``fit_params=True`` LM-fits first (diagnostic only - nothing
        is published). Tolerance: ``|pred - obs| > rel_tol * |obs| +
        abs_tol``. Each call snapshots the simulator file into
        simulator_versions/ and tags output ``[cycle_XXX_vers_YYY]``.

        ``rollout=True`` switches to the OPEN-LOOP report (see
        ``_run_rollout_residuals``): free-running replay divergence at
        the current baselines. On top of that, ``sweep_params`` (a list
        of registry names, or ``"all"``) opts into a per-parameter
        sweep of the env's physical-param registry
        (``sweep_num_points`` candidates each - each candidate costs
        one fresh-env rollout per motion segment, so a full-registry
        sweep takes minutes), and ``phys_params`` ({name: value},
        mutually exclusive with ``sweep_params``) scores the data at
        one hypothesized point and reports the SSE ratio vs the
        baseline. The two modes answer different questions: per-step
        localizes WHICH feature has an unmodeled process; rollout
        answers whether the base physics is globally faithful, which
        per-step residuals cannot see.
        """
        if CFG.agent_sim_learn_declared_params_only and (
                fit_params or sweep_params is not None):
            what = ("sim.residuals(fit_params=True)"
                    if fit_params else "sim.residuals(sweep_params=...)")
            return _NO_ESTIMATION_NOTE.format(what=what)
        if path is not None:
            # Resolve a relative path against the sandbox (where the
            # canonical simulator.py lives), never the process cwd, and
            # error on a missing file instead of falling through to the
            # no-simulator baseline report: run_20260830_145216 scored
            # "simulator_glueonly.py" as the bare base sim for a whole
            # session because the path resolved against the repo root.
            p = (path if os.path.isabs(path) else os.path.join(
                os.path.dirname(simulator_file), path))
            if not os.path.isfile(p):
                return (f"Error: path={path!r} not found (resolved to "
                        f"{p}). Pass a file that exists in the sandbox.")
        else:
            p = simulator_file
        if not os.path.isfile(p):
            # No simulator.py yet (a fresh cycle-0 learn session): score
            # the BASE simulator alone. Everything is out of scope, so
            # the report is the map of candidate missing mechanisms the
            # first simulator.py needs to cover. The open-loop /
            # physical-parameter modes need a real file.
            if rollout or sweep_params is not None or phys_params:
                return ("Error: no simulator.py exists yet - the open-loop "
                        "/ physical-parameter report needs one; write the "
                        "file first.")
            rules: List[Any] = []
            specs: List[Any] = []
            declared: Dict[str, List[str]] = {}
            latent_init = None
            version_tag = "no_simulator_yet"
            fit_params = False  # nothing to fit
        else:
            rules, specs, declared, latent_init, _physical_specs, \
                version_tag, err = _snapshot_and_load(p)
            if err:
                return str(err)
            if not rollout and (sweep_params is not None or phys_params):
                names = ("phys_params applies"
                         if CFG.agent_sim_learn_fit_invisible else
                         "sweep_params/phys_params apply")
                return (f"[{version_tag}] Error: {names} to the open-loop "
                        "report only - pass rollout=True.")
            native_model = loaded_native_model
            if not rollout and (native_model or has_physics_rules(rules)):
                # Command-emitting rules act through engine stepping,
                # which the per-transition report cannot replay;
                # auto-route to the open-loop report rather than scoring
                # a commands-free prediction and reporting phantom
                # residuals.
                reason = (
                    "RESIDUAL_ENV supplies simulator dynamics"
                    if native_model else
                    "RESIDUAL_RULES emit physics commands (a `cmds` parameter)"
                )
                note = (f"[{version_tag}] Note: {reason}, so the "
                        "per-transition report cannot score them; showing "
                        "the OPEN-LOOP rollout report instead (equivalent "
                        "to rollout=True).")
                report = _run_rollout_residuals(rules, specs, latent_init,
                                                version_tag, sweep_num_points,
                                                sweep_params, phys_params)
                return note + "\n\n" + report
            if rollout:
                return _run_rollout_residuals(rules, specs, latent_init,
                                              version_tag, sweep_num_points,
                                              sweep_params, phys_params)

        residual_features = (declared if isinstance(declared, dict) else
                             inferred_residual_features)
        scope_label = ("declared"
                       if isinstance(declared, dict) else "inferred")

        max_n = int(max_transitions)
        abs_tol = float(abs_tol)
        rel_tol = float(rel_tol)
        n_examples = int(num_worst_examples)
        do_fit = bool(fit_params)

        # Same engine-matching dispatch as run_fit: recurrent
        # rules are fit and rolled out with the latent threaded per
        # trajectory, never called per-transition with 3 args.
        latent_mode = has_latent_rules(rules)
        groups = _groups_for(base_pred_triples)
        if do_fit:
            try:
                if latent_mode:
                    fit_result, _ = fit_rule_parameters_latent(
                        rules, specs, groups, latent_init, residual_features)
                else:
                    fit_result, _ = fit_rule_parameters(
                        rules, specs, base_pred_triples, residual_features)
                t_params = fit_result.point_estimate
                param_label = "fitted"
            except Exception as e:  # pylint: disable=broad-except
                return f"[{version_tag}] Error: param fitting failed:\n{e}"
        else:
            t_params = {s.name: s.init_value for s in specs}
            param_label = "init_value"

        # Predicted next states, latent threaded per trajectory for
        # recurrent rules (legacy rules roll each transition independently).
        # Roll out all groups in flat order, then truncate to max_n so the
        # reported step indices line up with the flat triples slice below.
        try:
            all_preds = rollout_predictions(rules, t_params, groups,
                                            latent_init)
        except Exception as e:  # pylint: disable=broad-except
            return f"[{version_tag}] Error: rule rollout failed:\n{e}"
        triples_rules: List = all_preds[:max_n]
        triples_base: List = [(bs, sn)
                              for bs, _a, sn in base_pred_triples[:max_n]]

        # Per-feature accumulators keyed by (type_name, feat_name).
        rule_n_total: Dict = defaultdict(int)
        rule_n_mismatch: Dict = defaultdict(int)
        rule_sum_err: Dict = defaultdict(float)
        rule_max_err: Dict = defaultdict(float)
        base_n_total: Dict = defaultdict(int)
        base_sum_err: Dict = defaultdict(float)
        worst: Dict = defaultdict(list)
        mismatched_steps: set = set()

        for i, obj, tn, feat, pred, obs in iter_feature_residuals(
                triples_rules, residual_features):
            key = (tn, feat)
            err = abs(pred - obs)
            thr = rel_tol * abs(obs) + abs_tol
            rule_n_total[key] += 1
            rule_sum_err[key] += err
            if err > rule_max_err[key]:
                rule_max_err[key] = err
            if err > thr:
                rule_n_mismatch[key] += 1
                mismatched_steps.add(i)
                worst[key].append((i, obj.name, pred, obs, err))

        for _, _, tn, feat, pred, obs in iter_feature_residuals(
                triples_base, residual_features):
            key = (tn, feat)
            base_n_total[key] += 1
            base_sum_err[key] += abs(pred - obs)

        # Full-feature sweep OUTSIDE the scoped table: a feature that
        # really changes but has no rule is exactly a mechanism the
        # model is missing, and the scoped table cannot see it. The
        # combined model predicts out-of-scope features with the base
        # step alone (the declared scope IS the overwrite scope), so
        # these are scored on the base triples.
        in_scope = {(tn, f)
                    for tn, fs in residual_features.items() for f in fs}
        all_feats: Dict[str, List[str]] = {}
        if base_pred_triples:
            for obj in base_pred_triples[0][0]:
                all_feats.setdefault(obj.type.name,
                                     list(obj.type.feature_names))
        out_scope = {
            tn: [f for f in fs if (tn, f) not in in_scope]
            for tn, fs in all_feats.items()
        }
        out_scope = {tn: fs for tn, fs in out_scope.items() if fs}
        unmodeled_n: Dict = defaultdict(int)
        unmodeled_total: Dict = defaultdict(int)
        unmodeled_max: Dict = defaultdict(float)
        unmodeled_worst: Dict = {}
        for i, obj, tn, feat, pred, obs in iter_feature_residuals(
                triples_base, out_scope):
            key = (tn, feat)
            err = abs(pred - obs)
            unmodeled_total[key] += 1
            if err > rel_tol * abs(obs) + abs_tol:
                unmodeled_n[key] += 1
                if err >= unmodeled_max[key]:
                    unmodeled_max[key] = err
                    unmodeled_worst[key] = (i, obj.name, pred, obs)

        # Locate a flat transition index for the reader: which recorded
        # trajectory, which step within it, and which option was
        # executing (the flat index lines up with base_pred_triples by
        # construction - see the truncation comment above).
        group_lens = [len(g) for g in groups]

        def _where(flat_idx: int) -> str:
            t_idx, s_idx, rem = 0, flat_idx, flat_idx
            for g_idx, glen in enumerate(group_lens):
                if rem < glen:
                    t_idx, s_idx = g_idx, rem
                    break
                rem -= glen
            opt_name = ""
            if flat_idx < len(base_pred_triples):
                act = base_pred_triples[flat_idx][1]
                if hasattr(act, "has_option") and act.has_option():
                    opt_name = f", during {act.get_option().name}"
            return f"traj {t_idx} step {s_idx}{opt_name}"

        if not rule_n_total and not unmodeled_n:
            return (f"[{version_tag}] RESIDUAL_FEATURES is empty and no "
                    "out-of-scope feature differs from the data; nothing "
                    "to report.")

        n_steps = len(triples_rules)
        perfect_steps = n_steps - len(mismatched_steps)
        lines = [
            f"[{version_tag}] Residual report — {n_steps} step transitions, "
            f"scope: {scope_label} RESIDUAL_FEATURES, "
            f"params: {param_label}, "
            f"tol: {rel_tol:g}*|obs| + {abs_tol:g}.",
            f"Steps with all in-scope features within tol: "
            f"{perfect_steps}/{n_steps}.",
        ]
        if rule_n_total:
            lines.append("")
            lines.append(f"{'feature':<35} {'misses/total':<14} "
                         f"{'mean_err':<10} {'max_err':<10} {'vs base':<14}")
        else:
            lines.append("(no in-scope features - the scoped table is "
                         "empty; see the out-of-scope section below)")
        for key in sorted(rule_n_total):
            tn, feat = key
            n_tot = rule_n_total[key]
            n_mm = rule_n_mismatch[key]
            mean = rule_sum_err[key] / max(1, n_tot)
            mx = rule_max_err[key]
            bn = max(1, base_n_total[key])
            base_mean = base_sum_err[key] / bn
            if base_mean > 0:
                improvement = (base_mean - mean) / base_mean * 100
                vs_base = f"{improvement:+.0f}%"
                if improvement < 0:
                    vs_base += " (worse)"
            elif mean == 0:
                vs_base = "exact"
            else:
                vs_base = "rules add err"
            lines.append(f"{tn + '.' + feat:<35} {f'{n_mm}/{n_tot}':<14} "
                         f"{mean:<10.4f} {mx:<10.4f} {vs_base:<14}")

        if n_examples > 0 and worst:
            lines.append("")
            lines.append(f"Worst {n_examples} mismatches per feature:")
            for key in sorted(worst):
                tn, feat = key
                entries = sorted(worst[key], key=lambda x: x[4], reverse=True)
                for step, oname, pred, obs, err in entries[:n_examples]:
                    lines.append(f"  {_where(step)}  {oname}.{feat}: "
                                 f"pred={pred:.6f} obs={obs:.6f} "
                                 f"err={err:.6f}")

        if unmodeled_n:
            lines.append("")
            lines.append(
                f"Features that differ from the data but are OUTSIDE the "
                f"{scope_label} scope (no rule predicts them, so the "
                "combined model uses the base prediction; each is a "
                "candidate missing mechanism; worst transition shown):")
            for key in sorted(unmodeled_n, key=lambda k: -unmodeled_max[k]):
                tn, feat = key
                i, oname, pred, obs = unmodeled_worst[key]
                lines.append(
                    f"  {tn + '.' + feat:<35} "
                    f"{unmodeled_n[key]}/{unmodeled_total[key]} differ, "
                    f"worst at {_where(i)}: {oname}.{feat} "
                    f"base_pred={pred:.6f} obs={obs:.6f}")

        return "\n".join(lines)

    def run_validation(traj_idxs: Optional[List[int]] = None,
                       params: Optional[Dict[str, float]] = None) -> str:
        """Replay the current candidate at the values planning actually
        uses."""
        # pylint: disable=import-outside-toplevel,protected-access
        from predicators.agent_sdk.fit_status import format_fit_status
        from predicators.agent_sdk.model_validation import replay_report
        if approach is None:
            return "Error: sim.validate requires a bound learning approach."
        rules, specs, _features, latent_init, _physical, version, err = \
            _snapshot_and_load(simulator_file)
        if err:
            return str(err)
        whole = approach._rollout_fit_trajectories(None)
        if not whole:
            return "No recorded actions to validate; collect initial evidence."
        count = len(approach._fit_trajectories)
        indices = list(range(count)) if traj_idxs is None else traj_idxs
        if not indices or len(set(indices)) != len(indices) or any(
                not isinstance(i, int) or not 0 <= i < count for i in indices):
            return f"Error: traj_idxs must be distinct indices in [0, {count})."
        selected = []
        for index in indices:
            recordings = approach._rollout_fit_trajectories(None, [index])
            if not recordings:
                return f"Error: trajectory {index} has no complete recording."
            selected.append((index, recordings[0]))
        scope = moving_feature_scope(whole)
        if not scope:
            return "No observed motion to score; this is not model validation."
        info: Dict[str, Dict[str, Any]] = getattr(approach._base_env,
                                                  "get_physical_param_info",
                                                  lambda: {})()
        physical = {n: float(v["default"]) for n, v in info.items()}
        physical.update(approach._identified_physical_params)
        values = {
            s.name: approach._fitted_params.get(s.name, s.init_value)
            for s in specs
        }
        values.update(physical)
        if params is not None:
            if set(params) - set(values) or any(
                    not isinstance(v, (int, float)) or not np.isfinite(v)
                    for v in params.values()):
                return ("Error: params must contain known finite parameter "
                        f"values; known names: {sorted(values)}.")
            values.update(params)
        fit_state = approach._probe_fit_state()
        with open(simulator_file, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        if CFG.agent_sim_learn_fit_invisible:
            status = f"declared values ({version})"
        elif fit_state.get("digest") == digest:
            status = format_fit_status(fit_state)
        else:
            status = f"UNFITTED ({version}); carried/declared values"
        if params is not None:
            status += "; explicit diagnostic overrides (nothing deployed)"
        return f"[{version}] " + replay_report(approach._get_rollout_fit_env(),
                                               whole,
                                               selected,
                                               scope,
                                               values,
                                               sorted(physical),
                                               rules,
                                               latent_init,
                                               status,
                                               budget_check=budget_check)

    return SynthesisToolkit(tools=[run_python],
                            fit_runner=run_fit,
                            residuals_runner=run_residuals,
                            validation_runner=run_validation)
