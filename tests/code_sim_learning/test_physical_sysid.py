"""Tests for the rollout system-ID pure-Python pieces.

The rollout engine's physics (PyBullet resets, velocity zeroing) is
exercised end-to-end by the domino experiments; here we unit-test the
noise-aware curvature probe (given an ``sse_fn``), the settled-tail
trajectory truncation, and the fresh-env-per-rollout plumbing.
"""
# pylint: disable=protected-access,import-outside-toplevel

import os

import numpy as np
import pybullet as p
import pytest

import predicators.approaches  # noqa: F401  # pylint: disable=unused-import
from predicators import utils
from predicators.code_sim_learning import grid_seed, physical_sysid, \
    rollout_env, rollout_objective, trajectory_prep
from predicators.code_sim_learning.fit_space import FitResult, ParamSpec
from predicators.code_sim_learning.identifiability import Verdict, \
    format_identifiability, identifiability_report, \
    select_trustworthy_params
from predicators.code_sim_learning.physical_sysid import \
    fit_params_rollout_trimmed
from predicators.code_sim_learning.trajectory_prep import truncate_settled_tail
from predicators.code_sim_learning.utils import stamp_physical_spec_scales
from predicators.structs import Action, Object, State, Type

_DOMINO_TYPE = Type("domino", ["x"])
_ROBOT_TYPE = Type("robot", ["x"])
_RESIDUAL_FEATURES = {"domino": ["x"]}


@pytest.fixture(autouse=True, scope="module")
def _default_settings() -> None:
    """Start this module from the default settings.

    Most tests here read the fit settings without a reset of their own.
    Settings that an earlier test module left on (a prior that spans the
    declared range, from an arm's table) sent eight of them down another
    fit path.
    """
    utils.reset_config({})


def _trajectory(domino_xs, robot_xs=None):
    """Build a (states, actions) trajectory from per-step feature values."""
    domino = Object("d0", _DOMINO_TYPE)
    robot = Object("r0", _ROBOT_TYPE)
    if robot_xs is None:
        robot_xs = [0.0] * len(domino_xs)
    states = [
        State({
            domino: np.array([dx], dtype=float),
            robot: np.array([rx], dtype=float),
        }) for dx, rx in zip(domino_xs, robot_xs)
    ]
    actions = [
        Action(np.zeros(1, dtype=np.float32)) for _ in range(len(states) - 1)
    ]
    return states, actions


def test_truncate_cuts_static_tail():
    """Motion for 10 steps, static for 90 -> cut at last motion + margin."""
    xs = [0.01 * i for i in range(11)] + [0.1] * 90
    states, actions = truncate_settled_tail(_trajectory(xs),
                                            _RESIDUAL_FEATURES,
                                            motion_tol=1e-3,
                                            margin=5)
    # Last moving step is index 9 (states[9] -> states[10]); keep 9+1+5.
    assert len(actions) == 15
    assert len(states) == 16


def test_truncate_keeps_intermediate_pause():
    """Push -> pause -> second push: the cut anchors to the LAST motion."""
    xs = ([0.01 * i for i in range(11)] + [0.1] * 40 +
          [0.1 + 0.01 * i for i in range(10)] + [0.2] * 60)
    states, actions = truncate_settled_tail(_trajectory(xs),
                                            _RESIDUAL_FEATURES,
                                            motion_tol=1e-3,
                                            margin=5)
    # Last motion is the step onto the final plateau (index 60); both
    # pushes and the pause between them are retained.
    assert len(actions) == 66
    assert states[-1].get(Object("d0", _DOMINO_TYPE), "x") == 0.2


def test_truncate_noop_when_motion_never_stops():
    """Continuous motion to the last step -> nothing is cut."""
    xs = [0.01 * i for i in range(100)]
    traj = _trajectory(xs)
    states, actions = truncate_settled_tail(traj,
                                            _RESIDUAL_FEATURES,
                                            motion_tol=1e-3,
                                            margin=5)
    assert len(actions) == len(traj[1])
    assert len(states) == len(traj[0])


def test_truncate_static_trajectory_keeps_margin_prefix():
    """No scored feature ever moves -> keep only the margin prefix."""
    xs = [0.5] * 100
    states, actions = truncate_settled_tail(_trajectory(xs),
                                            _RESIDUAL_FEATURES,
                                            motion_tol=1e-3,
                                            margin=5)
    assert len(actions) == 5
    assert len(states) == 6


def test_truncate_ignores_unscored_features():
    """Robot motion is not scored, so it must not defer the cut."""
    domino_xs = [0.01 * i for i in range(11)] + [0.1] * 90
    robot_xs = [0.02 * i for i in range(101)]  # robot moves the whole time
    states, actions = truncate_settled_tail(_trajectory(domino_xs, robot_xs),
                                            _RESIDUAL_FEATURES,
                                            motion_tol=1e-3,
                                            margin=5)
    assert len(actions) == 15
    assert len(states) == 16


def _single_sample_result(names, values, prior_sigma):
    return FitResult(names=list(names),
                     samples=np.array([values], dtype=float),
                     log_probs=np.zeros(1),
                     jacobian=None,
                     noise_sigma=0.05,
                     prior_sigma=np.asarray(prior_sigma, dtype=float))


def test_probe_identifies_curved_param_with_deterministic_sse():
    """A strongly curved direction is identified; a flat one is not."""
    result = _single_sample_result(["curved", "flat"], [0.5, 0.5],
                                   [0.25, 0.25])
    specs = [
        ParamSpec("curved", 0.5, lo=0.0, hi=1.0),
        ParamSpec("flat", 0.5, lo=0.0, hi=1.0),
    ]

    def sse_fn(params):
        return 1e4 * (params["curved"] - 0.5)**2

    report = identifiability_report(result, sse_fn, specs)
    assert report["curved"]["verdict"] is Verdict.IDENTIFIED
    assert report["flat"]["verdict"] is Verdict.NOT_IDENTIFIED


def test_probe_discounts_curvature_below_noise_floor():
    """Same-theta SSE jitter must not read as curvature.

    Regression for run_20260705_203314: a chaotic rollout objective
    jittered by thousands of SSE units at the SAME parameters, and the
    probe declared every parameter identified because the jitter looked
    like a large SSE increase under perturbation. With the noise-aware
    probe, a perturbation response inside the same-theta spread yields
    no curvature -> NOT identified.
    """
    result = _single_sample_result(["friction"], [0.5], [0.375])
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2.0)]

    # Deterministic pseudo-noise: SSE cycles through a large spread at
    # every call, independent of the parameters (pure jitter, no signal).
    values = [24748.0, 27359.0, 9671.0, 25406.0, 20000.0, 30000.0]
    calls = {"n": 0}

    def sse_fn(_params):
        v = values[calls["n"] % len(values)]
        calls["n"] += 1
        return v

    report = identifiability_report(result, sse_fn, specs)
    assert report["friction"]["verdict"] is Verdict.NOT_IDENTIFIED


def test_probe_survives_noise_floor_on_top_of_signal():
    """Real curvature well above the noise floor is still identified."""
    result = _single_sample_result(["friction"], [0.5], [0.375])
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2.0)]
    rng = np.random.default_rng(0)

    def sse_fn(params):
        # Strong quadratic signal + jitter two orders below the signal
        # at prior scale.
        signal = 1e6 * (params["friction"] - 0.1)**2
        return signal + float(rng.uniform(0.0, 100.0))

    report = identifiability_report(result, sse_fn, specs)
    assert report["friction"]["verdict"] is Verdict.IDENTIFIED


def test_resolved_interval_extends_collapsed_flat_set():
    """A single-point flat set resolves to the midpoints toward the nearest
    REJECTED evaluations, not to zero width.

    Regression for run_20260723_091108: flat-edge bisection lowered the
    best SSE until the flat set collapsed to the refined point, and the
    zero-width flat interval read as posterior_std=0 ("identified" with
    infinite confidence in a value +6.4% off truth).
    """
    spec = ParamSpec("friction", 0.5, lo=0.01, hi=2.0, scale="log")
    # Evaluated pool: rejected neighbors at 0.4 and 0.8, flat set {0.53}.
    pool = [(0.4, 10.0), (0.53, 1.0), (0.8, 10.0)]
    lo, hi = grid_seed._resolved_interval(spec, pool, [0.53])
    # Fit-space (log) midpoints toward the rejected neighbors.
    assert np.isclose(np.log(lo), 0.5 * (np.log(0.4) + np.log(0.53)))
    assert np.isclose(np.log(hi), 0.5 * (np.log(0.8) + np.log(0.53)))
    assert lo < 0.53 < hi


def test_resolved_interval_edge_without_rejected_neighbor():
    """A flat set reaching the last evaluated value keeps that edge."""
    spec = ParamSpec("friction", 0.5, lo=0.01, hi=2.0)
    # No rejected value above the flat set.
    pool = [(0.2, 10.0), (0.5, 1.0), (0.8, 1.0)]
    lo, hi = grid_seed._resolved_interval(spec, pool, [0.5, 0.8])
    assert np.isclose(lo, 0.5 * (0.2 + 0.5))
    assert np.isclose(hi, 0.8)


def _swept_result(sensitivity):
    return FitResult(names=["friction"],
                     samples=np.array([[0.53]], dtype=float),
                     log_probs=np.zeros(1),
                     jacobian=None,
                     noise_sigma=0.05,
                     prior_sigma=np.asarray([0.75], dtype=float),
                     scales=["log"],
                     sensitivity=sensitivity)


def test_report_uses_resolved_interval_and_floor():
    """Swept width = max(resolved-interval half-width, configured floor)."""
    specs = [ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log")]
    sens = {
        "friction": {
            "sse_span": 100.0,
            "noise_floor": 0.0,
            # Degenerate flat interval (bisection collapse); resolved
            # interval spans x1.5 in external units.
            "flat_interval": (0.53, 0.53),
            "resolved_interval": (0.53, 0.53 * 1.5),
        }
    }
    report = identifiability_report(_swept_result(sens),
                                    param_specs=specs,
                                    min_posterior_width=0.0)
    expected = 0.5 * np.log(1.5)
    assert np.isclose(report["friction"]["posterior_std"], expected)
    # A floor above the landscape width takes over.
    report = identifiability_report(_swept_result(sens),
                                    param_specs=specs,
                                    min_posterior_width=0.4)
    assert np.isclose(report["friction"]["posterior_std"], 0.4)
    assert report["friction"]["resolved_interval"] == (0.53, 0.53 * 1.5)


def test_report_floor_prevents_degenerate_zero_width():
    """A fully collapsed landscape width never reads as certainty."""
    specs = [ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log")]
    sens = {
        "friction": {
            "sse_span": 100.0,
            "noise_floor": 0.0,
            "flat_interval": (0.53, 0.53),
            "resolved_interval": (0.53, 0.53),
        }
    }
    report = identifiability_report(_swept_result(sens),
                                    param_specs=specs,
                                    min_posterior_width=0.1)
    assert np.isclose(report["friction"]["posterior_std"], 0.1)
    # Still identified (0.1 / 0.75 < 0.3) - the floor reports honest
    # width, it does not veto deployment.
    assert report["friction"]["verdict"] is Verdict.IDENTIFIED


def test_physics_sigma_points_log_scale_and_clipping():
    """+-1-sigma points are multiplicative for log params and box-clipped."""
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [
        ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log"),
        ParamSpec("restitution", 0.02, lo=0.0, hi=0.9),
    ]
    applied = {"friction": 0.53, "restitution": 0.02}
    report = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.IDENTIFIED
        },
        "restitution": {
            "posterior_std": 0.05,
            "verdict": Verdict.WEAKLY_IDENTIFIED
        },
    }
    pts = physics_sigma_points(applied, report, specs)
    assert len(pts) == 2
    lo_pt, hi_pt = pts[0], pts[1]
    assert np.isclose(lo_pt["friction"], 0.53 * np.exp(-0.1))
    assert np.isclose(hi_pt["friction"], 0.53 * np.exp(0.1))
    # Linear param moves additively; the low point clips at the box.
    assert np.isclose(lo_pt["restitution"], 0.0)
    assert np.isclose(hi_pt["restitution"], 0.07)


def test_physics_sigma_points_dense_grid():
    """num_points spreads a grid across the +-1-sigma range.

    Endpoints alone cannot see an interior failure hole
    (run_20260724_140531: a captured design passed both +-1-sigma
    endpoints and failed deterministically at the true value between
    them). The fitted point itself is dropped (validation rollouts
    already run there), as are duplicates from box clipping.
    """
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log")]
    applied = {"friction": 0.4746}
    report = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.IDENTIFIED
        }
    }
    pts = physics_sigma_points(applied, report, specs, num_points=5)
    vals = [p["friction"] for p in pts]
    # t in {-1, -0.5, +0.5, +1}; t=0 (the fitted value) is dropped.
    assert np.allclose(vals,
                       [0.4746 * np.exp(t * 0.1) for t in (-1, -0.5, 0.5, 1)])
    # Clipping collapse: a tight box folds interior points onto the
    # bound; duplicates are dropped rather than re-measured.
    tight = [ParamSpec("friction", 0.53, lo=0.46, hi=0.49, scale="log")]
    pts_tight = physics_sigma_points(applied, report, tight, num_points=5)
    tight_vals = [p["friction"] for p in pts_tight]
    assert len(tight_vals) == len(set(tight_vals))
    assert all(0.46 <= v <= 0.49 for v in tight_vals)
    # num_points=2 keeps the historical endpoint behavior.
    endpoints = physics_sigma_points(applied, report, specs, num_points=2)
    assert np.isclose(endpoints[0]["friction"], 0.4746 * np.exp(-0.1))
    assert np.isclose(endpoints[1]["friction"], 0.4746 * np.exp(0.1))


def test_physics_sigma_points_empty_without_width():
    """Zero/NaN posterior width or a missing report entry perturbs nothing."""
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log")]
    assert not physics_sigma_points({"friction": 0.53},
                                    {"friction": {
                                        "posterior_std": 0.0
                                    }}, specs)
    assert not physics_sigma_points(
        {"friction": 0.53}, {"friction": {
            "posterior_std": float("nan")
        }}, specs)
    assert not physics_sigma_points({"friction": 0.53}, {}, specs)


def test_physics_sigma_points_skip_untrusted_verdicts():
    """Params kept at their anchor (untrusted verdicts) are not perturbed.

    A NOT-identified param's reported width is prior-scale (the data
    never constrained it); swinging the belief physics that far would
    reject every plan for uncertainty the fit was never asked to
    resolve. Only the identified param moves.
    """
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [
        ParamSpec("friction", 0.53, lo=0.01, hi=2.0, scale="log"),
        ParamSpec("restitution", 0.02, lo=0.0, hi=0.9),
    ]
    applied = {"friction": 0.53, "restitution": 0.02}
    report = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.IDENTIFIED
        },
        "restitution": {
            "posterior_std": 0.75,
            "verdict": Verdict.NOT_IDENTIFIED
        },
    }
    pts = physics_sigma_points(applied, report, specs)
    assert len(pts) == 2
    lo_pt, hi_pt = pts[0], pts[1]
    assert lo_pt["restitution"] == 0.02
    assert hi_pt["restitution"] == 0.02
    assert lo_pt["friction"] < 0.53 < hi_pt["friction"]
    # All-untrusted -> nothing to perturb -> vacuous.
    report_none = {
        "friction": {
            "posterior_std": 0.75,
            "verdict": Verdict.NOT_IDENTIFIED
        }
    }
    assert not physics_sigma_points({"friction": 0.53}, report_none, specs[:1])


def test_physics_sigma_points_hull_widens_beyond_sigma():
    """candidate_values (segment/cycle disagreement) widen the sweep.

    Regression for run_20260724_232411 seed1: applied 1.0358 at the
    0.1 sigma floor swept only [0.937, 1.145] while the dropped
    segment's fits pointed at ~0.27; the hull sweep must span from the
    lowest candidate through the +1 sigma endpoint (true 0.5 then lies
    inside the swept interval).
    """
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [ParamSpec("friction", 1.0358, lo=0.01, hi=2.0, scale="log")]
    applied = {"friction": 1.0358}
    report = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.IDENTIFIED,
            "candidate_values": [0.2742, 1.0358],
        }
    }
    pts = physics_sigma_points(applied, report, specs, num_points=32)
    vals = [p["friction"] for p in pts]
    assert min(vals) == pytest.approx(0.2742, rel=1e-6)
    # The upper end is still the +1 sigma endpoint, not the raw fit.
    assert max(vals) == pytest.approx(1.0358 * np.exp(0.1), rel=1e-6)
    assert any(0.45 < v < 0.55 for v in vals)


def test_physics_sigma_points_inconsistent_is_swept():
    """An INCONSISTENT param is swept across both incompatible fits.

    Regression for run_20260724_232411 seed2 cycle 2: the INCONSISTENT
    verdict emptied the sweep entirely (capture ran with NO margin
    check) although the cross-cycle interval [0.3236, 0.6267] contained
    the true 0.5. The applied value is the held/trusted one; the sweep
    must cover the whole disagreement.
    """
    from predicators.code_sim_learning.identifiability import \
        physics_sigma_points
    specs = [ParamSpec("friction", 0.3236, lo=0.01, hi=2.0, scale="log")]
    applied = {"friction": 0.3236}  # held value
    report = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.INCONSISTENT,
            "candidate_values": [0.3236, 0.6267],
        }
    }
    pts = physics_sigma_points(applied, report, specs, num_points=16)
    vals = [p["friction"] for p in pts]
    assert min(vals) == pytest.approx(0.3236 * np.exp(-0.1), rel=1e-6)
    assert max(vals) == pytest.approx(0.6267, rel=1e-6)
    assert any(0.45 < v < 0.55 for v in vals)
    # Without candidates the +-1 sigma band still keeps the gate armed.
    report_plain = {
        "friction": {
            "posterior_std": 0.1,
            "verdict": Verdict.INCONSISTENT,
        }
    }
    pts_plain = physics_sigma_points(applied, report_plain, specs)
    assert pts_plain, "INCONSISTENT must not disarm the margin sweep"


def test_select_trustworthy_params_keeps_init_for_unidentified():
    """Un-contracted params keep the declared init; identified ones apply.

    On uninformative data the fitted value of a NOT-identified parameter
    is arbitrary (grid seed lands on a noise minimum), so applying it
    would move the planner's belief randomly.
    """
    fitted = {"friction": 1.337, "restitution": 0.44}
    inits = {"friction": 0.5, "restitution": 0.02}
    report = {
        "friction": {
            "verdict": Verdict.NOT_IDENTIFIED
        },
        "restitution": {
            "verdict": Verdict.IDENTIFIED
        },
    }
    applied = select_trustworthy_params(fitted, inits,
                                        ["friction", "restitution"], report)
    assert applied == {"friction": 0.5, "restitution": 0.44}


def test_select_trustworthy_params_weakly_identified_applies():
    """Weak contraction still counts as data-constrained -> apply."""
    fitted = {"friction": 0.12}
    inits = {"friction": 0.5}
    report = {"friction": {"verdict": Verdict.WEAKLY_IDENTIFIED}}
    applied = select_trustworthy_params(fitted, inits, ["friction"], report)
    assert applied == {"friction": 0.12}


def _batched(fake_rms):
    """A trajectory_terms_by_point stand-in built from a per_trajectory_rms
    stub: each candidate's terms are one residual per trajectory, of the
    stubbed RMS."""

    def fake_terms(env, trajectories, points, *args, **kwargs):
        return [[
            np.array([r])
            for r in fake_rms(env, trajectories, point, *args, **kwargs)
        ] for point in points]

    return fake_terms


def _patch_fit_and_rms(monkeypatch, fit_thetas, rms_by_count):
    """Stub the heavy PyBullet fit/residual calls for trimming tests.

    ``fit_thetas`` maps the number of trajectories passed to the fit to
    the friction value it "fits"; ``rms_by_count`` maps it to the per-
    trajectory RMS list returned at those params.
    """

    def fake_fit(_env, trajectories, *_args, **_kwargs):
        theta = fit_thetas[len(trajectories)]
        return FitResult(names=["friction"],
                         samples=np.array([[theta]]),
                         log_probs=np.zeros(1),
                         jacobian=None,
                         noise_sigma=0.05,
                         prior_sigma=np.array([0.375]))

    def fake_rms(_env, trajectories, *_args, **_kwargs):
        return rms_by_count[len(trajectories)]

    monkeypatch.setattr(physical_sysid, "fit_params_rollout", fake_fit)
    monkeypatch.setattr(physical_sysid, "per_trajectory_rms", fake_rms)
    # min_explainable_rms (called by the trimmed fit) scores its
    # candidate grid in one batch through grid_seed's namespace.
    monkeypatch.setattr(grid_seed, "trajectory_terms_by_point",
                        _batched(fake_rms))
    # The stub trajectories are plain strings; skip the data-derived
    # residual scaling and the replays of the dropped ones (both
    # exercised by their own tests).
    monkeypatch.setattr(physical_sysid, "compute_residual_scaling",
                        lambda *_a, **_k: None)
    monkeypatch.setattr(physical_sysid, "segment_departures",
                        lambda *_a, **_k: [])


def test_trimming_drops_unexplainable_and_refits(monkeypatch):
    """A high-RMS trajectory is dropped and the refit's theta is returned."""
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    trajs = ["chaotic", "clean"]  # stand-ins; the stubs only count them
    # Pooled fit (2 trajs) lands at 0.34; refit on the 1 survivor at 0.1.
    _patch_fit_and_rms(monkeypatch, {
        2: 0.34,
        1: 0.1
    }, {
        2: [0.7, 0.001],
        1: [0.001]
    })
    result, survivors, rms, _hull = fit_params_rollout_trimmed(
        None, trajs, specs, {"domino": ["x"]})
    assert survivors == ["clean"]
    assert rms == [0.7, 0.001]
    assert result.point_estimate["friction"] == 0.1


def test_trimming_keeps_all_when_explainable(monkeypatch):
    """No trajectory above threshold -> single fit, nothing dropped."""
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    trajs = ["a", "b"]
    _patch_fit_and_rms(monkeypatch, {2: 0.1}, {2: [0.001, 0.002]})
    result, survivors, rms, _hull = fit_params_rollout_trimmed(
        None, trajs, specs, {"domino": ["x"]})
    assert survivors == ["a", "b"]
    assert result.point_estimate["friction"] == 0.1
    assert rms == [0.001, 0.002]


def test_trimming_notes_where_the_model_leaves_each_dropped_segment(
        monkeypatch):
    """Each unexplainable segment is replayed at its own best values for the
    report, whether or not anything survives the trimming."""
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    calls = []

    def fake_departures(_env, trajectories, segments, params, *_args,
                        **_kwargs):
        calls.append((list(trajectories), list(segments), list(params)))
        return [f"departure of segment {s}" for s in segments]

    _patch_fit_and_rms(monkeypatch, {
        2: 0.34,
        1: 0.1
    }, {
        2: [0.7, 0.001],
        1: [0.001]
    })
    monkeypatch.setattr(physical_sysid, "segment_departures", fake_departures)
    result, survivors, _rms, _hull = fit_params_rollout_trimmed(
        None, ["chaotic", "clean"], specs, {"domino": ["x"]})
    assert survivors == ["clean"]
    assert result.departures == ("departure of segment 0", )
    assert calls == [(["chaotic", "clean"], [0], [{"friction": 0.5}])]
    _patch_fit_and_rms(monkeypatch, {}, {2: [0.8, 0.6]})
    monkeypatch.setattr(physical_sysid, "segment_departures", fake_departures)
    result, survivors, _rms, _hull = fit_params_rollout_trimmed(
        None, ["chaos1", "chaos2"], specs, {"domino": ["x"]})
    assert survivors == []
    assert result.departures == ("departure of segment 0",
                                 "departure of segment 1")


def test_consistency_loop_drops_disagreeing_survivor(monkeypatch):
    """Explainable-but-wrong data loses to cleaner data on disagreement.

    Regression for the measured failure: a quiet chaotic shove was
    explainable at friction ~1.34 (best RMS 0.034) while the clean
    topple's best is at ~0.1 (best RMS 0.01); the joint fit compromised
    where the clean trajectory fits far worse than its own best. The
    consistency loop must drop the higher-best-RMS survivor (the shove)
    and refit on the clean one.
    """
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    shove, clean = "shove", "clean"
    state = {"fit_called": False}

    def fake_fit(_env, trajectories, *_args, **_kwargs):
        state["fit_called"] = True
        theta = {
            ("shove", "clean"): 1.34,
            ("clean", ): 0.1
        }[tuple(trajectories)]
        return FitResult(names=["friction"],
                         samples=np.array([[theta]]),
                         log_probs=np.zeros(1),
                         jacobian=None,
                         noise_sigma=0.05,
                         prior_sigma=np.array([0.375]))

    def fake_rms(_env, trajectories, *_args, **_kwargs):
        if not state["fit_called"]:
            # min_explainable_rms sweep: both look explainable.
            return [0.034, 0.010]
        # Consistency check at the joint fit (friction 1.34): the shove
        # fits at its best, the clean trajectory fits 6x worse.
        assert tuple(trajectories) == ("shove", "clean")
        return [0.034, 0.060]

    monkeypatch.setattr(physical_sysid, "fit_params_rollout", fake_fit)
    monkeypatch.setattr(physical_sysid, "per_trajectory_rms", fake_rms)
    monkeypatch.setattr(grid_seed, "trajectory_terms_by_point",
                        _batched(fake_rms))
    monkeypatch.setattr(physical_sysid, "compute_residual_scaling",
                        lambda *_a, **_k: None)
    result, survivors, _rms, hull = fit_params_rollout_trimmed(
        None, [shove, clean], specs, {"domino": ["x"]})
    assert survivors == ["clean"]
    assert result.point_estimate["friction"] == 0.1
    # The disagreement survives as hull candidates: the pre-drop joint
    # fit and the dropped segment's own-best (grid-argmin) values (the
    # sweep fake returns identical RMS at every candidate, so the
    # argmin stays at the base candidate, friction=0.5).
    assert hull == [{"friction": 1.34}, {"friction": 0.5}]


def test_trimming_all_dropped_pins_result_at_inits(monkeypatch):
    """Nothing explainable -> empty survivors, result PINNED at inits.

    The fit must not run at all (nothing to learn from), and the point
    estimate must be the declared init so that applying it is a no-op
    even if a downstream probe on chaotic data falsely says
    "identified".
    """
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    trajs = ["chaos1", "chaos2"]
    # No fit_thetas entries: any call to the (stubbed) fit would KeyError.
    _patch_fit_and_rms(monkeypatch, {}, {2: [0.8, 0.6]})
    result, survivors, _rms, _hull = fit_params_rollout_trimmed(
        None, trajs, specs, {"domino": ["x"]})
    assert survivors == []
    assert result.point_estimate["friction"] == 0.5


def test_guessed_starting_values_judge_explainability_over_the_box(
        monkeypatch):
    """With guessed starting values a recording is dropped only if no point of
    the whole-box design explains it either.

    This recording needs both parameters moved together, far from the
    guesses: the sweeps from the guesses alone drop it and the fit never
    runs, while the design finds parameter sets that explain it.
    """
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    specs = [
        ParamSpec("a", 0.5, lo=0.0, hi=4.0),
        ParamSpec("b", 0.5, lo=0.0, hi=4.0)
    ]
    joint = ("states", [None] * 10)

    def fake_terms(_env, trajectories, points, *_args, **_kwargs):
        # RMS 0.05 per unit of distance from (3, 3): explainable within
        # 2 noise sigmas (0.1) only inside the disc of radius 2.
        return [[
            np.array([0.05 * np.hypot(p["a"] - 3.0, p["b"] - 3.0)])
            for _ in trajectories
        ] for p in points]

    def fake_fit(_env, _trajectories, *_args, **_kwargs):
        return FitResult(names=["a", "b"],
                         samples=np.array([[3.0, 3.0]]),
                         log_probs=np.zeros(1),
                         jacobian=None,
                         noise_sigma=0.05,
                         prior_sigma=np.array([1.0, 1.0]))

    monkeypatch.setattr(physical_sysid, "fit_params_rollout", fake_fit)
    monkeypatch.setattr(physical_sysid, "per_trajectory_rms",
                        lambda _env, trajs, *_a, **_k: [0.0] * len(trajs))
    monkeypatch.setattr(grid_seed, "trajectory_terms_by_point", fake_terms)
    monkeypatch.setattr(physical_sysid, "compute_residual_scaling",
                        lambda *_a, **_k: None)
    monkeypatch.setattr(physical_sysid, "segment_departures",
                        lambda *_a, **_k: [])
    base = dataclasses.replace(SysIdConfig.from_cfg(),
                               trim_rms_factor=2.0,
                               grid_seed_points=7,
                               global_design_points=128)
    for guesses, kept in ((False, []), (True, [joint])):
        config = dataclasses.replace(base, anchors_are_guesses=guesses)
        result, survivors, rms, _hull = fit_params_rollout_trimmed(
            None, [joint],
            specs, {"domino": ["x"]},
            noise_sigma=0.05,
            config=config)
        assert survivors == kept, (guesses, rms)
        if not guesses:
            # Nothing survives: the result stays at the declared inits.
            assert rms[0] > 0.1
            assert result.point_estimate == {"a": 0.5, "b": 0.5}
        else:
            assert rms[0] <= 0.1
            assert result.point_estimate == {"a": 3.0, "b": 3.0}


def test_discrete_estimates_snap_to_the_cheaper_whole_neighbour():
    """A discrete parameter the LM left between two values moves to the
    neighbouring whole value of lower cost, inside its box; whole values and
    continuous parameters stay put."""
    # pylint: disable-next=import-outside-toplevel
    from predicators.code_sim_learning.physical_sysid import _snap_discrete
    specs = [
        ParamSpec("gain", 1.0, lo=0.1, hi=10.0),
        ParamSpec("law", 0.0, lo=0.0, hi=1.0, discrete=True),
        ParamSpec("steps", 24, lo=8, hi=45, discrete=True),
    ]
    calls = []

    def cost_of(thetas):
        calls.append(len(thetas))
        # Law 1 and 28 steps fit best.
        return [abs(t[1] - 1.0) + abs(t[2] - 28.0) for t in thetas]

    snapped = _snap_discrete(np.array([2.0, 0.5, 27.59]), specs, cost_of)
    assert snapped.tolist() == [2.0, 1.0, 28.0]
    assert calls == [2, 2]
    # Whole values are left alone.
    calls.clear()
    assert _snap_discrete(np.array([2.0, 0.0, 8.0]), specs,
                          cost_of).tolist() == [2.0, 0.0, 8.0]
    assert not calls
    # A neighbour outside the box is not tried.
    slots = [ParamSpec("slots", 3, lo=0, hi=4.5, discrete=True)]
    assert _snap_discrete(np.array(
        [4.4]), slots, lambda thetas: [0.0] * len(thetas)).tolist() == [4.0]


def test_multi_row_samples_bypass_probe():
    """With multi-row samples, widths come from the samples, not the probe."""
    rng = np.random.default_rng(0)
    samples = np.column_stack([
        rng.normal(0.1, 0.01, size=200),  # contracted -> identified
        rng.normal(0.5, 0.375, size=200),  # prior-wide -> NOT identified
    ])
    result = FitResult(names=["friction", "restitution"],
                       samples=samples,
                       log_probs=np.zeros(200),
                       jacobian=None,
                       noise_sigma=0.05,
                       prior_sigma=np.array([0.375, 0.375]))
    report = identifiability_report(result)
    assert report["friction"]["verdict"] is Verdict.IDENTIFIED
    assert report["restitution"]["verdict"] is Verdict.NOT_IDENTIFIED


# ── Stale-override hygiene ────────────────────────────────────────


class _FakeStickyEnv:
    """Env stub with the real API's sticky per-param merge semantics."""

    def __init__(self, info):
        self._info = info
        self.overrides = {}

    def get_physical_param_info(self):
        """Return the per-param registry this stub was built with."""
        return self._info

    def apply_physical_param_overrides(self, params):
        """Merge overrides in, rejecting any undeclared param name."""
        unknown = set(params) - set(self._info)
        assert not unknown, unknown
        self.overrides.update(params)


class _LiveStickyEnv(_FakeStickyEnv):
    """A sticky env whose registry reports each applied value as the default,
    as a declared parameter's does."""

    def get_physical_param_info(self):
        """The registry, with the applied values as defaults."""
        return {
            name: {
                **entry, "default": self.overrides.get(name, entry["default"])
            }
            for name, entry in self._info.items()
        }

    def dispose(self):
        """Nothing to release."""


_REGISTRY = {
    "lateral_friction": {
        "default": 0.5,
        "lo": 0.01,
        "hi": 2.0,
        "scale": "log",
        "description": "",
    },
    "rolling_friction": {
        "default": 0.006,
        "lo": 0.0,
        "hi": 0.1,
        "description": "",
    },
}


def test_pin_all_physical_params_reverts_undeclared():
    """A fit declaring a subset must not inherit an earlier fit's values."""
    env = _FakeStickyEnv(_REGISTRY)
    # Earlier fit's eval left lateral_friction at 2.0 on the shared env.
    rollout_env._pin_all_physical_params(env, {"lateral_friction": 2.0})
    assert env.overrides["lateral_friction"] == 2.0
    # A later fit declares only rolling_friction: lateral_friction must be
    # pinned back to the env default, not stay at 2.0.
    rollout_env._pin_all_physical_params(env, {"rolling_friction": 0.02})
    assert env.overrides["lateral_friction"] == 0.5
    assert env.overrides["rolling_friction"] == 0.02


def test_pin_all_physical_params_env_without_registry():
    """Envs without a registry just get the params applied."""

    class _Bare:
        applied = None

        def apply_physical_param_overrides(self, params):
            """Record whatever params get applied."""
            self.applied = dict(params)

    env = _Bare()
    rollout_env._pin_all_physical_params(env, {"k": 1.0})
    assert env.applied == {"k": 1.0}


def test_apply_identified_reverts_params_dropped_from_declaration(monkeypatch):
    """Regression for run_20260707_112310: an intermediate artifact applied
    lateral_friction 1.9993, the final artifact declared only rolling_friction,
    and the planner silently kept 1.9993.

    The revert target is the default of a model no fit has touched: the
    planning model's own registry reports the applied 1.9993 by then.
    """
    from predicators.approaches.agent_sim_learning_approach import \
        AgentSimLearningApproach
    approach = AgentSimLearningApproach.__new__(AgentSimLearningApproach)
    env = _LiveStickyEnv(_REGISTRY)
    approach._base_env = env
    approach._identified_physical_params = {}
    approach._baseline_param_cache = None
    # Patched through monkeypatch: pylint reads a plain assignment as the
    # approach's own attribute and then types the method's fresh envs in
    # the approach module as this stub.
    monkeypatch.setattr(approach,
                        "_make_planning_base_env",
                        lambda use_gui=False: _LiveStickyEnv(_REGISTRY))
    apply = approach._apply_identified_physical_params

    apply({"lateral_friction": 1.9993, "rolling_friction": 0.007})
    assert env.overrides["lateral_friction"] == 1.9993
    assert env.get_physical_param_info()["lateral_friction"]["default"] == \
        1.9993

    apply({"rolling_friction": 0.006})
    assert env.overrides["lateral_friction"] == 0.5  # reverted to default
    assert env.overrides["rolling_friction"] == 0.006
    # The tracked dict mirrors the current declaration exactly, so env
    # recreation re-applies only what the final artifact declared.
    assert approach._identified_physical_params == {"rolling_friction": 0.006}


# ── Fresh-env-per-rollout plumbing ────────────────────────────────


class _FreshRolloutEnv:
    """Env stub owning a real DIRECT PyBullet client (empty world), so velocity
    zeroing and client disposal exercise the real API."""

    def __init__(self, log):
        self._physics_client_id = p.connect(p.DIRECT)
        log.append(self)
        self.reset_to = None
        self.steps = 0

    def apply_physical_param_overrides(self, params):
        """No-op: this stub carries no physical params."""
        del params

    def _set_state(self, state):
        self.reset_to = state

    def step(self, action):
        """Advance the step counter and return a marker of progress."""
        del action
        self.steps += 1
        return f"post_{self.steps}"

    @property
    def connected(self):
        """Whether this stub's PyBullet client is still connected."""
        info = p.getConnectionInfo(self._physics_client_id)
        return bool(info["isConnected"])


def test_rollout_states_factory_builds_and_disposes_fresh_env():
    """A factory ``base_env`` gets one fresh env per rollout, disposed after.

    Regression for run_20260708_213258: rollouts on a reused env are
    nondeterministic (same-theta SSE alternated 0.15/78).
    """
    states, actions = _trajectory([0.0, 0.1, 0.2])
    built = []

    def factory():
        return _FreshRolloutEnv(built)

    out1 = rollout_env.rollout_states(factory, states[0], actions, {"k": 1.0})
    out2 = rollout_env.rollout_states(factory, states[0], actions, {"k": 1.0})
    assert out1 == ["post_1", "post_2"] == out2
    assert len(built) == 2  # one fresh env per rollout
    assert all(not env.connected for env in built)  # both disposed
    assert all(env.reset_to is states[0] for env in built)


def test_rollout_states_factory_disposes_on_rollout_error():
    """The fresh env is disconnected even when a step raises."""
    states, actions = _trajectory([0.0, 0.1, 0.2])
    built = []

    class _ExplodingEnv(_FreshRolloutEnv):

        def step(self, action):
            raise RuntimeError("mid-rollout failure")

    def factory():
        return _ExplodingEnv(built)

    try:
        rollout_env.rollout_states(factory, states[0], actions, {})
        assert False, "expected the step error to propagate"
    except RuntimeError:
        pass
    assert len(built) == 1
    assert not built[0].connected


def test_rollout_states_env_instance_is_not_disposed():
    """Passing an env instance keeps the caller-owned-env behavior."""
    states, actions = _trajectory([0.0, 0.1, 0.2])
    built = []
    env = _FreshRolloutEnv(built)
    out = rollout_env.rollout_states(env, states[0], actions, {"k": 1.0})
    assert out == ["post_1", "post_2"]
    assert env.connected  # caller-owned env stays alive
    p.disconnect(env._physics_client_id)  # pylint: disable=protected-access


# ── Residual scaling (angle wrap + per-feature normalization) ──────

_ANGULAR_TYPE = Type("spinner", ["x", "yaw"], angular_features=["yaw"])


def _angular_trajectory(xs, yaws):
    obj = Object("s0", _ANGULAR_TYPE)
    states = [
        State({obj: np.array([x, y], dtype=float)}) for x, y in zip(xs, yaws)
    ]
    actions = [
        Action(np.zeros(1, dtype=np.float32)) for _ in range(len(states) - 1)
    ]
    return states, actions


def test_residual_scaling_wraps_angular_features():
    """-pi vs +pi is the same orientation, so the residual must be ~0."""
    scaling = trajectory_prep.ResidualScaling(angular=frozenset({("spinner",
                                                                  "yaw")}),
                                              scales={
                                                  ("spinner", "yaw"):
                                                  float(np.pi)
                                              })
    near_zero = scaling.residual("spinner", "yaw", -np.pi + 1e-6, np.pi)
    assert abs(near_zero) < 1e-5
    # A genuine quarter-turn error survives the wrap: pi/2 / pi = 0.5.
    quarter = scaling.residual("spinner", "yaw", np.pi / 2, 0.0)
    assert abs(quarter - 0.5) < 1e-9


def test_residual_scaling_normalizes_linear_features():
    """Linear residuals are divided by the feature's scale entry."""
    scaling = trajectory_prep.ResidualScaling(angular=frozenset(),
                                              scales={("spinner", "x"): 0.5})
    assert abs(scaling.residual("spinner", "x", 0.6, 0.5) - 0.2) < 1e-12
    # Unknown features fall back to scale 1 (raw difference).
    assert abs(scaling.residual("spinner", "q", 0.6, 0.5) - 0.1) < 1e-12


def test_compute_residual_scaling_reads_type_metadata():
    """Angular features come from the Type; linear scales from the span."""
    xs = [0.0, 0.1, 0.4]  # span 0.4 > floor
    yaws = [0.0, 1.0, 3.0]
    traj = _angular_trajectory(xs, yaws)
    scaling = trajectory_prep.compute_residual_scaling(
        [traj], {"spinner": ["x", "yaw"]})
    assert scaling is not None
    assert ("spinner", "yaw") in scaling.angular
    assert abs(scaling.scales[("spinner", "yaw")] - np.pi) < 1e-12
    assert abs(scaling.scales[("spinner", "x")] - 0.4) < 1e-12


def test_compute_residual_scaling_floors_static_features(monkeypatch):
    """A feature that never moves gets the floor, not a ~0 divisor."""
    from predicators.settings import CFG
    monkeypatch.setattr(CFG, "code_sim_learning_rollout_feature_scale_floor",
                        0.05)
    traj = _angular_trajectory([0.2, 0.2, 0.2], [0.0, 0.0, 0.0])
    scaling = trajectory_prep.compute_residual_scaling([traj],
                                                       {"spinner": ["x"]})
    assert scaling is not None
    assert abs(scaling.scales[("spinner", "x")] - 0.05) < 1e-12


def test_compute_residual_scaling_folds_declared_noise(monkeypatch):
    """A declared observation-noise channel widens each scale by its feature's
    sigma relative to the fit's noise_sigma; an undeclared one leaves the fit
    as blind as the agent."""
    from predicators.settings import CFG
    monkeypatch.setattr(CFG, "continual_obs_noise_position", 0.02)
    monkeypatch.setattr(CFG, "continual_obs_noise_orientation", 0.1)
    monkeypatch.setattr(CFG, "continual_obs_noise_declared", True)
    traj = _angular_trajectory([0.0, 0.1, 0.4], [0.0, 1.0, 3.0])
    scaling = trajectory_prep.compute_residual_scaling(
        [traj], {"spinner": ["x", "yaw"]})
    assert scaling is not None
    assert abs(scaling.scales[("spinner", "x")] -
               np.sqrt(0.4**2 + (0.02 / 0.05)**2)) < 1e-12
    assert abs(scaling.scales[("spinner", "yaw")] -
               np.sqrt(np.pi**2 + (0.1 / 0.05)**2)) < 1e-12
    # The fold is relative to the fit's own noise width.
    wide = trajectory_prep.compute_residual_scaling([traj],
                                                    {"spinner": ["x", "yaw"]},
                                                    noise_sigma=0.1)
    assert wide is not None
    assert abs(wide.scales[("spinner", "x")] -
               np.sqrt(0.4**2 + (0.02 / 0.1)**2)) < 1e-12
    monkeypatch.setattr(CFG, "continual_obs_noise_declared", False)
    blind = trajectory_prep.compute_residual_scaling([traj],
                                                     {"spinner": ["x", "yaw"]})
    assert blind is not None
    assert abs(blind.scales[("spinner", "x")] - 0.4) < 1e-12
    assert abs(blind.scales[("spinner", "yaw")] - np.pi) < 1e-12


def test_split_at_rest_points_separates_phases():
    """Two motion phases with a long rest between -> two segments."""
    xs = ([0.01 * i for i in range(11)] + [0.1] * 40 +
          [0.1 + 0.01 * i for i in range(11)] + [0.2] * 40)
    segments = trajectory_prep.split_at_rest_points(_trajectory(xs),
                                                    _RESIDUAL_FEATURES,
                                                    motion_tol=1e-3,
                                                    min_rest_steps=10,
                                                    margin=5)
    assert len(segments) == 2
    for states, actions in segments:
        assert len(states) == len(actions) + 1
    # Each segment starts at an at-rest observed state and keeps a
    # settle margin after its last motion.
    first_states, first_actions = segments[0]
    # Last active step index 9 -> keep 9 + 1 + margin 5 = 15 steps,
    # matching the truncate_settled_tail convention.
    assert len(first_actions) == 15
    assert float(first_states[0].get(Object("d0", _DOMINO_TYPE), "x")) == 0.0
    second_states, _ = segments[1]
    assert abs(
        float(second_states[0].get(Object("d0", _DOMINO_TYPE), "x")) -
        0.1) < 1e-12


def test_split_at_rest_points_keeps_short_pauses_together():
    """A pause shorter than min_rest_steps must not split the segment."""
    xs = ([0.01 * i for i in range(11)] + [0.1] * 4 +
          [0.1 + 0.01 * i for i in range(11)] + [0.2] * 30)
    segments = trajectory_prep.split_at_rest_points(_trajectory(xs),
                                                    _RESIDUAL_FEATURES,
                                                    motion_tol=1e-3,
                                                    min_rest_steps=10,
                                                    margin=5)
    assert len(segments) == 1


def test_split_at_rest_points_static_trajectory_yields_nothing():
    """No scored motion -> no segments (no parameter signal at all)."""
    segments = trajectory_prep.split_at_rest_points(_trajectory([0.5] * 50),
                                                    _RESIDUAL_FEATURES,
                                                    motion_tol=1e-3,
                                                    min_rest_steps=10,
                                                    margin=5)
    assert not segments


# ── Verdict hardening ──────────────────────────────────────────────


def test_identified_downgraded_on_single_segment():
    """A sharp posterior from one explainable segment is only weak."""

    def sse_fn(params):
        return 1e4 * (params["friction"] - 0.1)**2

    specs = [ParamSpec("friction", 0.1, lo=0.01, hi=2.0)]
    result = _single_sample_result(["friction"], [0.1], [0.75])
    report = identifiability_report(result, sse_fn, specs, num_explainable=1)
    assert report["friction"]["verdict"] is Verdict.WEAKLY_IDENTIFIED
    # With two segments the same posterior keeps the full verdict.
    report2 = identifiability_report(result, sse_fn, specs, num_explainable=2)
    assert report2["friction"]["verdict"] is Verdict.IDENTIFIED


def test_insensitive_param_overrides_probe_and_is_not_applied():
    """The sensitivity screen wins over apparent probe curvature."""

    def sse_fn(params):
        return 1e4 * (params["mass"] - 0.05)**2  # chaos-fake curvature

    specs = [ParamSpec("mass", 0.05, lo=0.005, hi=1.0)]
    result = _single_sample_result(["mass"], [0.03], [0.75])
    result.sensitivity = {
        "mass": {
            "sse_span": 0.001,
            "noise_floor": 0.01,
            "sensitive": False
        }
    }
    report = identifiability_report(result, sse_fn, specs, num_explainable=3)
    assert report["mass"]["verdict"] is Verdict.INSENSITIVE
    applied = select_trustworthy_params({"mass": 0.03}, {"mass": 0.05},
                                        ["mass"],
                                        report,
                                        anchors={"mass": 0.05})
    assert applied == {"mass": 0.05}


def test_untrusted_param_falls_back_to_anchor_not_declared_init():
    """Unsupported agent hypotheses must not reach the planner."""
    report = {"restitution": {"verdict": Verdict.UNKNOWN}}
    applied = select_trustworthy_params({"restitution": 0.13},
                                        {"restitution": 0.15}, ["restitution"],
                                        report,
                                        anchors={"restitution": 0.02})
    assert applied == {"restitution": 0.02}
    # Without an anchor the declared init remains the fallback.
    applied2 = select_trustworthy_params({"restitution": 0.13},
                                         {"restitution": 0.15},
                                         ["restitution"], report)
    assert applied2 == {"restitution": 0.15}


def test_annotated_weak_verdicts_still_apply():
    """Downgraded-but-supported verdicts keep applying the fitted value."""
    report = {
        "friction": {
            "verdict":
            Verdict.WEAKLY_IDENTIFIED,
            "note": ("sharp posterior, but only 1 explainable "
                     "segment(s) back it)")
        }
    }
    applied = select_trustworthy_params({"friction": 0.09}, {"friction": 0.2},
                                        ["friction"],
                                        report,
                                        anchors={"friction": 0.5})
    assert applied == {"friction": 0.09}


def test_inconsistent_param_holds_currently_applied_value():
    """INCONSISTENT holds the deployed value, not the new fit or anchor.

    Two mutually-incompatible confident fits cannot be arbitrated on
    this evidence; hopping between them churned the belief env for whole
    runs (run_20260721_205821 seed1).
    """
    report = {
        "restitution": {
            "verdict": Verdict.INCONSISTENT,
            "note": "0.5138 -> 0.3219 is 97.6 combined sigmas",
        }
    }
    applied = select_trustworthy_params({"restitution": 0.3219},
                                        {"restitution": 0.02}, ["restitution"],
                                        report,
                                        anchors={"restitution": 0.02},
                                        held={"restitution": 0.5138})
    assert applied == {"restitution": 0.5138}
    # Without a held value the anchor is the fallback, like the other
    # untrusted verdicts.
    applied2 = select_trustworthy_params({"restitution": 0.3219},
                                         {"restitution": 0.02},
                                         ["restitution"],
                                         report,
                                         anchors={"restitution": 0.02})
    assert applied2 == {"restitution": 0.02}


def test_trimming_uses_rms_cache(monkeypatch):
    """A second call with the same signature reuses the cached sweep."""
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    trajs = [_trajectory([0.0, 0.1, 0.2]), _trajectory([0.0, 0.05, 0.1])]
    calls = {"sweep": 0}

    def fake_min_fits(_env, trajectories, *_args, **_kwargs):
        calls["sweep"] += 1
        return ([0.001] * len(trajectories), [{
            "friction": 0.1
        } for _ in trajectories])

    def fake_fit(_env, _trajectories, *_args, **_kwargs):
        return FitResult(names=["friction"],
                         samples=np.array([[0.1]]),
                         log_probs=np.zeros(1),
                         jacobian=None,
                         noise_sigma=0.05,
                         prior_sigma=np.array([0.375]))

    monkeypatch.setattr(physical_sysid, "min_explainable_fits", fake_min_fits)
    monkeypatch.setattr(physical_sysid, "fit_params_rollout", fake_fit)
    monkeypatch.setattr(physical_sysid, "per_trajectory_rms",
                        lambda *_a, **_k: [0.001, 0.001])
    cache = {}
    for _ in range(2):
        _result, survivors, _rms, _hull = fit_params_rollout_trimmed(
            None,
            trajs,
            specs, {"domino": ["x"]},
            anchors={"friction": 0.5},
            rms_cache=cache)
        assert len(survivors) == 2
    assert calls["sweep"] == 1


def test_map_at_box_bound_is_not_trusted():
    """A MAP pinned at its box edge must not be applied, however sharp.

    Regression for the replay of run_20260711_141026: mass fit to its
    1.0 hi bound with posterior_std 5e-11 ("identified" per the
    one-sided curvature probe, which reads the box wall as sharpness)
    while the true value was 0.1.
    """

    def sse_fn(params):
        return 1e6 * (1.0 - params["mass"])**2  # optimum on the box wall

    specs = [ParamSpec("mass", 0.1, lo=0.005, hi=1.0)]
    result = _single_sample_result(["mass"], [1.0], [0.75])
    report = identifiability_report(result, sse_fn, specs, num_explainable=5)
    assert report["mass"]["verdict"] is Verdict.AT_BOUND
    assert "hi" in report["mass"]["note"]
    applied = select_trustworthy_params({"mass": 1.0}, {"mass": 0.05},
                                        ["mass"],
                                        report,
                                        anchors={"mass": 0.1})
    assert applied == {"mass": 0.1}
    # An interior MAP with the same curvature stays identified.
    result_interior = _single_sample_result(["mass"], [0.5], [0.75])
    report2 = identifiability_report(result_interior,
                                     lambda p: 1e6 * (p["mass"] - 0.5)**2,
                                     specs,
                                     num_explainable=5)
    assert report2["mass"]["verdict"] is Verdict.IDENTIFIED


# ── Grid sweep: flat set, multi-pass, flat-edge refinement ─────────


def _run_sweep(monkeypatch, sse_fn, specs, anchors, **flags):
    """Run the grid seeding against a synthetic SSE landscape."""
    from predicators.settings import CFG
    for flag, value in flags.items():
        monkeypatch.setattr(CFG, flag, value)

    def fake_sse(_env, _trajs, params, *_args, **_kwargs):
        return sse_fn(params)

    def fake_batch(_env, _trajs, points, *_args, **_kwargs):
        return [sse_fn(params) for params in points]

    monkeypatch.setattr(grid_seed, "compute_rollout_sse", fake_sse)
    # A pool's new candidates are scored together.
    monkeypatch.setattr(grid_seed, "rollout_sse_by_point", fake_batch)
    seeded, info = grid_seed._grid_seed_physical_specs(None, ["traj"],
                                                       specs,
                                                       {"domino": ["x"]}, [],
                                                       [],
                                                       None,
                                                       anchors=anchors)
    return {s.name: s.init_value for s in seeded}, info


def _saturating_sse(params):
    """The measured run_20260711_224624 shape: lateral friction saturates
    above ~0.45 (topple reach), and low spinning friction buys a token
    1.6% SSE gain by compensating lateral's quantization error."""
    lat = params["lateral_friction"]
    spin = params["spinning_friction"]
    base = 60.0 if lat >= 0.45 else 60.0 + 300.0 * (0.45 - lat) / 0.45
    return base - (1.0 if spin < 0.05 else 0.0)


_HIGH_FRICTION_SPECS = [
    ParamSpec("lateral_friction", 0.1, lo=0.01, hi=2.0, scale="log"),
    ParamSpec("spinning_friction", 0.5, lo=0.01, hi=2.0, scale="log"),
]
_HIGH_FRICTION_ANCHORS = {"lateral_friction": 0.1, "spinning_friction": 0.5}


def test_grid_sweep_keeps_anchor_for_insignificant_gain(monkeypatch):
    """A compensating param must not move off its anchor for a ~1.6% gain.

    Regression for run_20260711_224624: with lateral_friction parked
    high, the argmin sweep dragged spinning_friction 0.5 -> 0.024 (true
    0.5) for a 1.6% SSE improvement - well inside the flat tolerance.
    """
    seeds, _info = _run_sweep(monkeypatch, _saturating_sse,
                              _HIGH_FRICTION_SPECS, _HIGH_FRICTION_ANCHORS)
    assert seeds["spinning_friction"] == 0.5


def test_grid_sweep_refines_flat_edge_toward_anchor(monkeypatch):
    """A true value mid-grid-gap becomes expressible via edge bisection.

    On run_20260711_224624 the 7-point log grid had no candidate between
    0.342 and 0.827, so a saturated landscape (flat above ~0.45) was
    always reported as the 0.827 grid point against a true 0.5. The
    flat-edge bisection must land near the saturation onset instead,
    and the flat interval must report the full data-equivalent range.
    """
    seeds, info = _run_sweep(monkeypatch, _saturating_sse,
                             _HIGH_FRICTION_SPECS, _HIGH_FRICTION_ANCHORS)
    assert 0.44 <= seeds["lateral_friction"] <= 0.54
    lo, hi = info["lateral_friction"]["flat_interval"]
    assert lo <= 0.46
    assert hi == 2.0
    # Without refinement the seed is quantized to the grid point.
    seeds_coarse, _info2 = _run_sweep(
        monkeypatch,
        _saturating_sse,
        _HIGH_FRICTION_SPECS,
        _HIGH_FRICTION_ANCHORS,
        code_sim_learning_rollout_grid_refine_evals=0)
    assert abs(seeds_coarse["lateral_friction"] - 0.827) < 1e-2


def test_grid_sweep_second_pass_relaxes_early_param(monkeypatch):
    """A param swept before its neighbor moved is re-examined next pass."""

    def coupled_sse(params):
        a, b = params["a"], params["b"]
        return 50.0 * (a * b - 6.0)**2 + 50.0 * (b - 3.0)**2

    specs = [
        ParamSpec("a", 1.0, lo=0.0, hi=4.0),
        ParamSpec("b", 1.0, lo=0.0, hi=4.0),
    ]
    anchors = {"a": 1.0, "b": 1.0}
    # Pass 1 greedily sends a to the 4.0 grid edge (with b still at 1);
    # after b moves to 2, pass 2 must relax a back to 3.
    seeds, _info = _run_sweep(monkeypatch,
                              coupled_sse,
                              specs,
                              anchors,
                              code_sim_learning_rollout_grid_seed_points=5,
                              code_sim_learning_rollout_grid_refine_evals=0)
    assert seeds == {"a": 3.0, "b": 2.0}
    seeds_one_pass, _info2 = _run_sweep(
        monkeypatch,
        coupled_sse,
        specs,
        anchors,
        code_sim_learning_rollout_grid_seed_points=5,
        code_sim_learning_rollout_grid_refine_evals=0,
        code_sim_learning_rollout_grid_sweep_passes=1)
    assert seeds_one_pass == {"a": 4.0, "b": 2.0}


def test_grid_sweep_sharp_basin_not_dragged_to_anchor(monkeypatch):
    """Refinement must respect a sharp basin's own extent.

    The relative flat tolerance shrinks with the best SSE, so on clean
    data (deep narrow basin, e.g. the low-friction-arm landscape) the
    anchor-ward bisection stops at the basin edge instead of dragging
    the seed toward the anchor.
    """

    def basin_sse(params):
        v = params["lateral_friction"]
        return 0.05 if 0.12 <= v <= 0.16 else 80.0

    specs = [ParamSpec("lateral_friction", 0.5, lo=0.01, hi=2.0, scale="log")]
    seeds, info = _run_sweep(monkeypatch, basin_sse, specs,
                             {"lateral_friction": 0.5})
    assert 0.12 <= seeds["lateral_friction"] <= 0.165
    lo, hi = info["lateral_friction"]["flat_interval"]
    assert 0.12 <= lo and hi <= 0.165


def test_flat_interval_drives_verdict_over_local_curvature():
    """The landscape's data-equivalent interval IS the posterior width.

    Regression for run_20260722_123949: the local curvature probe
    stamped every parameter "identified" while its own report noted the
    fitted value was merely "the edge of this interval ... not a unique
    optimum". A plateau-wide interval must read NOT identified no
    matter how sharp the local curvature at the chosen edge is - and
    the probe must not even be consulted (or spend rollouts) for a
    swept parameter.
    """
    specs = [ParamSpec("friction", 0.6, lo=0.01, hi=2.0, scale="log")]
    result = _single_sample_result(["friction"], [0.6], [0.75])
    result.sensitivity = {
        "friction": {
            "sse_span": 100.0,
            "noise_floor": 0.0,
            "sensitive": True,
            "flat_interval": (0.5, 2.0),
        }
    }
    probe_calls = {"n": 0}

    def sharp_sse(params):
        probe_calls["n"] += 1
        return 1e3 * (np.log(params["friction"]) - np.log(0.6))**2

    report = identifiability_report(result,
                                    sharp_sse,
                                    specs,
                                    num_explainable=3)
    entry = report["friction"]
    # log half-width ln(2.0/0.5)/2 ~= 0.693 vs prior 0.75 -> ~0.92.
    assert entry["verdict"] is Verdict.NOT_IDENTIFIED
    assert entry["flat_interval"] == (0.5, 2.0)
    assert probe_calls["n"] == 0
    text = format_identifiability(report)
    assert "data-equivalent over [0.5, 2]" in text
    assert "not a unique optimum" in text
    # A degenerate interval means the sweep resolved the value: width 0,
    # contraction 0, identified - and nothing rendered.
    result.sensitivity["friction"]["flat_interval"] = (0.6, 0.6)
    report2 = identifiability_report(result,
                                     sharp_sse,
                                     specs,
                                     num_explainable=3)
    assert report2["friction"]["verdict"] is Verdict.IDENTIFIED
    assert probe_calls["n"] == 0
    assert "data-equivalent" not in format_identifiability(report2)


# ── Anchor-ablation backward elimination ──────────────────────────


class _CompensatingEnv:
    """DIRECT-client rollout env whose per-step motion mixes two params.

    ``x`` advances by ``0.01*gain_a + 0.5*(gain_b - 0.02)`` per step, so
    the observed motion constrains only the combination: a co-adapted
    (gain_a=1.0, gain_b=0.04) reproduces data generated at the true
    (gain_a=2.0, gain_b=0.02) exactly - the compensation ridge the
    ablation must resolve toward the standing belief.
    """

    def __init__(self):
        self._physics_client_id = p.connect(p.DIRECT)
        self._params = {"gain_a": 1.0, "gain_b": 0.02}
        self._x = 0.0

    def get_physical_param_info(self):
        """Registry with a wide log param and a tight linear param."""
        return {
            "gain_a": {
                "default": 1.0,
                "lo": 0.1,
                "hi": 10.0,
                "scale": "log",
                "description": "",
            },
            "gain_b": {
                "default": 0.02,
                "lo": 0.0,
                "hi": 0.9,
                "description": "",
            },
        }

    def apply_physical_param_overrides(self, params):
        """Sticky per-param merge, like the real env API."""
        self._params.update(params)

    def _set_state(self, state):
        self._x = float(state.get(Object("d0", _DOMINO_TYPE), "x"))

    def step(self, action):
        """Advance ``x`` by the params' combined per-step motion."""
        del action
        self._x += (0.01 * self._params["gain_a"] + 0.5 *
                    (self._params["gain_b"] - 0.02))
        domino = Object("d0", _DOMINO_TYPE)
        robot = Object("r0", _ROBOT_TYPE)
        return State({
            domino: np.array([self._x], dtype=float),
            robot: np.array([0.0], dtype=float),
        })


def _ablation_fixtures():
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    from predicators.code_sim_learning.fit_space import prior_widths
    spec_a = ParamSpec("gain_a", 1.0, lo=0.1, hi=10.0, scale="log")
    spec_b = ParamSpec("gain_b", 0.02, lo=0.0, hi=0.9)
    anchors = {"gain_a": 1.0, "gain_b": 0.02}
    prior_sigma = prior_widths([spec_a, spec_b], 0.75)
    config = dataclasses.replace(SysIdConfig.from_cfg(), grid_flat_frac=0.05)
    # Observed data generated at the TRUE params (gain_a=2, gain_b=0.02):
    # dx = 0.02 per step.
    traj = _trajectory([0.02 * t for t in range(11)])
    return spec_a, spec_b, anchors, prior_sigma, config, traj


def _spin_sse(params):
    """Spinning friction above 0.3 fits 2% better: inside the relative flat
    band of the model-bias SSE, beyond a zero likelihood floor."""
    return 10.0 - (0.2 if params["spinning_friction"] > 0.3 else 0.0)


def test_grid_sweep_defers_to_calibrated_anchors_only(monkeypatch):
    """A calibrated anchor keeps its value when a better candidate lies inside
    the relative flat band; a guessed one does not.

    With guessed starting values (code_sim_learning_prior_spans_bounds)
    the flat band is the likelihood floor alone, the scale the parameter
    belief scores with. Seed 0 of the Domino round fixes_r3 kept a
    guessed spinning friction of 0.005 although its best candidate, 0.67
    with the world at 0.5, was 2.8 nats better, outside the belief's own
    68% interval.
    """
    specs = [ParamSpec("spinning_friction", 0.005, lo=0.0, hi=1.0)]
    anchors = {"spinning_friction": 0.005}
    seeds, _info = _run_sweep(monkeypatch,
                              _spin_sse,
                              specs,
                              anchors,
                              code_sim_learning_prior_spans_bounds=False)
    assert seeds["spinning_friction"] == 0.005
    seeds, _info = _run_sweep(monkeypatch,
                              _spin_sse,
                              specs,
                              anchors,
                              code_sim_learning_prior_spans_bounds=True)
    assert seeds["spinning_friction"] > 0.3


def test_anchor_ablation_runs_for_calibrated_anchors_only(monkeypatch):
    """The anchor ablation pins moved parameters back to calibrated baselines;
    with guessed starting values it does not run, since a guess has no claim
    beyond the prior the fit folds in."""
    from predicators.settings import CFG
    specs = [ParamSpec("mu", 0.5, lo=0.1, hi=1.0)]
    calls = []

    def fake_lm(_env,
                _trajs,
                physical_specs,
                _features,
                _rules=(),
                rule_specs=(),
                _latent=None,
                **_kwargs):
        all_specs = list(physical_specs) + list(rule_specs)
        return np.array([s.init_value for s in all_specs], dtype=float), None

    def fake_grid(_env, _trajs, physical_specs, *_args, **_kwargs):
        return list(physical_specs), {}

    def fake_ablation(*args, **_kwargs):
        calls.append(True)
        return args[11]  # the fit result, unchanged

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    monkeypatch.setattr(physical_sysid, "_grid_seed_physical_specs", fake_grid)
    monkeypatch.setattr(physical_sysid, "compute_rollout_sse",
                        lambda *_args, **_kwargs: 1.0)
    monkeypatch.setattr(physical_sysid, "_anchor_backward_elimination",
                        fake_ablation)
    # The whole-box search guessed starting values also get is not under
    # test here.
    monkeypatch.setattr(CFG, "code_sim_learning_rollout_global_design_points",
                        0)
    trajectory = _trajectory([0.0, 0.1, 0.2])
    for guesses, ran in ((False, True), (True, False)):
        monkeypatch.setattr(CFG, "code_sim_learning_prior_spans_bounds",
                            guesses)
        calls.clear()
        physical_sysid.fit_params_rollout(None, [trajectory], specs,
                                          _RESIDUAL_FEATURES)
        assert bool(calls) is ran


def _two_basins(k):
    """A landscape with a local basin at 0.2 (SSE 10.5) and a better one at
    0.8 (SSE 10.3)."""
    return 10.0 + min(0.5 + 10.0 * (k - 0.2)**2, 0.3 + 10.0 * (k - 0.8)**2)


def _stub_multistart(monkeypatch):
    """Score points on _two_basins and let the LM settle in the basin its start
    lies in."""

    def fake_batch(_env, _trajs, points, *_args, **_kwargs):
        return [_two_basins(point["k"]) for point in points]

    def fake_lm(_env, _trajs, physical_specs, *_args, **_kwargs):
        start = physical_specs[0].init_value
        return np.array([0.2 if start < 0.5 else 0.8]), np.array([[start]])

    monkeypatch.setattr(physical_sysid, "rollout_sse_by_point", fake_batch)
    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)


def test_global_multistart_leaves_the_guesses_basin(monkeypatch):
    """From a guess in the worse basin, the multi-start finds the better one
    and makes it the point estimate; the worse basin joins the belief only when
    it lies within twice the model's own misfit, which is returned for the
    belief's temperature."""
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    _stub_multistart(monkeypatch)
    spec = ParamSpec("k", 0.2, lo=0.0, hi=1.0)
    config = dataclasses.replace(SysIdConfig.from_cfg(),
                                 global_design_points=16,
                                 global_starts=2)

    def run(noise_sse):
        return physical_sysid._global_multistart(
            None, [_trajectory([0.0, 0.1])], [spec], [spec],
            [], _RESIDUAL_FEATURES, (), None, None, np.array([0.2]),
            np.array([1e6]), 0.05, config, (np.array([0.2]), None), noise_sse,
            0.0, physical_sysid._SearchClock(None, 0.0, 0, 0.0))[:4]

    # The best fit leaves 0.05 above the noise: the 0.2 basin, 0.2 worse,
    # is distinguishable.
    theta, jac, basins, misfit = run(10.25)
    assert theta[0] == 0.8 and jac is not None
    assert [(b[0]["k"], b[1]) for b in basins] == [(0.8, 10.3)]
    assert misfit == pytest.approx(0.05)
    # The best fit leaves 0.3 above the noise: the data cannot tell the
    # basins apart, so both are kept, the worse one weighted down.
    theta, _jac, basins, misfit = run(10.0)
    assert theta[0] == 0.8
    assert [b[0]["k"] for b in basins] == [0.8, 0.2]
    assert basins[0][2] == 1.0
    assert basins[1][2] == pytest.approx(np.exp(-0.2 / 0.6))
    assert misfit == pytest.approx(0.3)
    # Without a declared noise channel the misfit is unknown, so the
    # point estimate is the only basin.
    theta, _jac, basins, misfit = run(0.0)
    assert theta[0] == 0.8
    assert [(b[0]["k"], b[2]) for b in basins] == [(0.8, 1.0)]
    assert misfit is None


class _FakeTime:
    """A monotonic clock that only the test advances."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        """The current fake time."""
        return self.now


def test_global_multistart_stays_inside_the_fit_budget(monkeypatch):
    """The whole-box search runs the LM starts that end within its share of the
    fit's time budget and says how far it got; with no room for the design and
    one start it keeps the guesses' fit, still measures its misfit, and mixes
    no basins."""
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    _stub_multistart(monkeypatch)
    fake = _FakeTime()
    monkeypatch.setattr(physical_sysid, "time", fake)
    stub_lm = physical_sysid.fit_map_lm_rollout

    def ten_second_lm(*args, **kwargs):
        fake.now += 10.0
        return stub_lm(*args, **kwargs)

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", ten_second_lm)
    spec = ParamSpec("k", 0.2, lo=0.0, hi=1.0)
    config = dataclasses.replace(SysIdConfig.from_cfg(),
                                 global_design_points=16,
                                 global_starts=3)

    def run(budget):
        deadline = None if budget is None else fake.now + budget
        clock = physical_sysid._SearchClock(deadline, fake.now,
                                            physical_sysid.num_rollouts_run(),
                                            10.0)
        return physical_sysid._global_multistart(
            None, [_trajectory([0.0, 0.1])], [spec], [spec],
            [], _RESIDUAL_FEATURES, (), None, None, np.array([0.2]),
            np.array([1e6]), 0.05, config, (np.array([0.2]), None), 10.0, 0.0,
            clock)

    # Half of a 50 s budget holds two 10 s starts, not a third.
    theta, _jac, basins, _misfit, note = run(50.0)
    assert theta[0] == 0.8 and basins
    assert "from 2 of its 3 best design points" in note
    # Half of a 10 s budget holds no start: the guesses' fit stays, with
    # its misfit (SSE 10.5 at 0.2, against 10.0 of noise).
    theta, _jac, basins, misfit, note = run(10.0)
    assert theta[0] == 0.2 and basins is None
    assert misfit == pytest.approx(0.5)
    assert "did not run" in note
    # Without a limit the whole search runs.
    theta, _jac, basins, _misfit, note = run(None)
    assert theta[0] == 0.8 and note == ""


def test_global_multistart_runs_for_guessed_starting_values_only(monkeypatch):
    """Calibrated starting values sit in the right basin, so only guessed ones
    get the whole-box search."""
    from predicators.settings import CFG
    calls = []

    def fake_lm(_env,
                _trajs,
                physical_specs,
                _features,
                _rules=(),
                rule_specs=(),
                _latent=None,
                **_kwargs):
        all_specs = list(physical_specs) + list(rule_specs)
        return np.array([s.init_value for s in all_specs], dtype=float), None

    def fake_multistart(*args, **_kwargs):
        calls.append(True)
        return args[13][0], args[13][1], [({"mu": 0.5}, 1.0, 1.0)], 0.2, ""

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    monkeypatch.setattr(physical_sysid, "_grid_seed_physical_specs",
                        lambda _e, _t, specs, *_a, **_k: (list(specs), {}))
    monkeypatch.setattr(physical_sysid, "compute_rollout_sse",
                        lambda *_args, **_kwargs: 1.0)
    monkeypatch.setattr(physical_sysid, "_global_multistart", fake_multistart)
    specs = [ParamSpec("mu", 0.5, lo=0.1, hi=1.0)]
    for guesses in (False, True):
        monkeypatch.setattr(CFG, "code_sim_learning_prior_spans_bounds",
                            guesses)
        calls.clear()
        result = physical_sysid.fit_params_rollout(
            None, [_trajectory([0.0, 0.1, 0.2])], specs, _RESIDUAL_FEATURES)
        assert bool(calls) is guesses
        assert (result.basins is not None) is guesses
        assert result.misfit == (0.2 if guesses else None)


def test_guessed_fit_measures_its_misfit_without_the_multistart(monkeypatch):
    """With the whole-box search off, a fit from guessed starting values still
    measures its misfit at the local fit for the belief's temperature."""
    from predicators.settings import CFG

    def fake_lm(_env, _trajs, physical_specs, *_args, **_kwargs):
        return np.array([s.init_value for s in physical_specs]), None

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    monkeypatch.setattr(physical_sysid, "_grid_seed_physical_specs",
                        lambda _e, _t, specs, *_a, **_k: (list(specs), {}))
    monkeypatch.setattr(physical_sysid, "compute_rollout_sse",
                        lambda *_args, **_kwargs: 5.0)
    monkeypatch.setattr(physical_sysid, "expected_noise_sse",
                        lambda *_args, **_kwargs: 4.0)
    monkeypatch.setattr(CFG, "code_sim_learning_prior_spans_bounds", True)
    monkeypatch.setattr(CFG, "code_sim_learning_interval_belief", True)
    monkeypatch.setattr(CFG, "code_sim_learning_rollout_global_design_points",
                        0)
    result = physical_sysid.fit_params_rollout(
        None, [_trajectory([0.0, 0.1, 0.2])],
        [ParamSpec("mu", 0.5, lo=0.1, hi=1.0)], _RESIDUAL_FEATURES)
    assert result.basins is None
    assert result.misfit == pytest.approx(1.0)


def test_anchor_ablation_reverts_compensatory_param():
    """A co-adapted MAP on the compensation ridge is resolved to the anchor-
    consistent basin: the tight-prior param reverts to its anchor and the wide-
    prior param refits to its true value."""
    spec_a, spec_b, anchors, prior_sigma, config, traj = _ablation_fixtures()
    env = _CompensatingEnv()
    # Co-adapted MAP: gain_a stuck at its anchor, gain_b compensating.
    result = FitResult(names=["gain_a", "gain_b"],
                       samples=np.array([[1.0, 0.04]]),
                       log_probs=np.zeros(1),
                       noise_sigma=0.05,
                       prior_sigma=prior_sigma,
                       scales=["log", "linear"])
    out = physical_sysid._anchor_backward_elimination(
        env, [traj], [spec_a, spec_b], [], _RESIDUAL_FEATURES, [], None, None,
        anchors, 0.05, 0.75, result, 0.01, config)
    assert out.anchor_ablation is not None
    assert set(out.anchor_ablation) == {"gain_b"}
    point = out.point_estimate
    assert point["gain_b"] == 0.02
    assert abs(point["gain_a"] - 2.0) < 0.15
    entry = out.anchor_ablation["gain_b"]
    assert entry["anchor"] == 0.02
    assert entry["sse_pinned"] <= entry["sse_map"] + entry["tol"]
    # The verdict pipeline renders it "anchored" and applies the anchor.
    report = identifiability_report(out)
    assert report["gain_b"]["verdict"] is Verdict.ANCHORED
    applied = select_trustworthy_params(point, {
        "gain_a": 1.0,
        "gain_b": 0.04
    }, ["gain_a", "gain_b"], report, anchors)
    assert applied["gain_b"] == 0.02
    text = format_identifiability(report)
    assert "anchor ablation" in text


def test_anchor_ablation_cheap_pretest_skips_lm_refit(monkeypatch):
    """A tiny drift that is data-equivalent when pinned alone must revert via
    the one-eval cheap pre-test, without any LM refit.

    The common case on real runs (run_20260722_123949 seed2: spinning
    0.4993 -> 0.5, restitution 0.02021 -> 0.02): the LM refits were the
    dominant ablation cost and are unnecessary when pinning the param
    with everything else unchanged already explains the data.
    """
    spec_a, spec_b, _anchors, prior_sigma, config, traj = _ablation_fixtures()
    env = _CompensatingEnv()
    # Standing belief already carries gain_a's true value, so gain_b is
    # the only movable param (a genuinely-moved co-declared param would
    # legitimately get - and fail - its own pinned refit attempt).
    anchors = {"gain_a": 2.0, "gain_b": 0.02}
    refits = {"n": 0}
    real_fit = physical_sysid.fit_map_lm_rollout

    def counting_fit(*args, **kwargs):
        refits["n"] += 1
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", counting_fit)
    # gain_b drifted slightly (0.021 vs anchor 0.02 - a per-step x
    # error of 5e-4, well inside the flat tolerance).
    result = FitResult(names=["gain_a", "gain_b"],
                       samples=np.array([[2.0, 0.021]]),
                       log_probs=np.zeros(1),
                       noise_sigma=0.05,
                       prior_sigma=prior_sigma,
                       scales=["log", "linear"])
    out = physical_sysid._anchor_backward_elimination(
        env, [traj], [spec_a, spec_b], [], _RESIDUAL_FEATURES, [], None, None,
        anchors, 0.05, 0.75, result, 0.01, config)
    assert out.anchor_ablation is not None
    assert set(out.anchor_ablation) == {"gain_b"}
    assert out.point_estimate["gain_b"] == 0.02
    assert abs(out.point_estimate["gain_a"] - 2.0) < 1e-9
    assert refits["n"] == 0


def test_anchor_ablation_keeps_genuinely_moved_param():
    """A MAP whose single move the data requires (and whose alternative is
    farther from the belief) is returned unchanged."""
    spec_a, spec_b, anchors, _prior_sigma, config, traj = _ablation_fixtures()
    env = _CompensatingEnv()
    from predicators.code_sim_learning.fit_space import prior_widths
    result = FitResult(names=["gain_a", "gain_b"],
                       samples=np.array([[2.0, 0.02]]),
                       log_probs=np.zeros(1),
                       noise_sigma=0.05,
                       prior_sigma=prior_widths([spec_a, spec_b], 0.75),
                       scales=["log", "linear"])
    out = physical_sysid._anchor_backward_elimination(
        env, [traj], [spec_a, spec_b], [], _RESIDUAL_FEATURES, [], None, None,
        anchors, 0.05, 0.75, result, 0.01, config)
    assert out is result
    assert out.anchor_ablation is None
    assert out.point_estimate == {"gain_a": 2.0, "gain_b": 0.02}


def test_huberize_caps_outliers():
    """Squared huberized residual follows the Huber loss; 0 disables."""
    from predicators.code_sim_learning.rollout_objective import _huberize
    assert _huberize(0.5, 1.0) == 0.5
    assert _huberize(-0.5, 1.0) == -0.5
    # Outside delta: r'^2 == 2*delta*|r| - delta^2 (linear growth).
    big = _huberize(10.0, 1.0)
    assert big**2 == pytest.approx(2 * 1.0 * 10.0 - 1.0)
    assert _huberize(-10.0, 1.0) == -big
    # delta <= 0 disables the cap.
    assert _huberize(10.0, 0.0) == 10.0


def test_rollout_sse_summary_residuals(monkeypatch):
    """Endpoint + onset summary terms are appended with the flag weight.

    The observed domino starts moving at step 1 and ends at x=0.3; the
    (faked) rollout never moves it. With summary_weight w: per-step
    residuals (huber-capped), plus w * endpoint residual squared per
    scored feature, plus w * ((sim_onset - obs_onset)/horizon)^2 with
    the never-moving sim onset clamped to the horizon.
    """
    from predicators.settings import CFG
    monkeypatch.setattr(CFG, "code_sim_learning_rollout_huber_delta", 0.0)
    states, actions = _trajectory([0.0, 0.1, 0.2, 0.3])
    sim_static = [states[0]] * len(actions)  # sim: domino never moves

    monkeypatch.setattr(rollout_objective, "rollout_states",
                        lambda *_a, **_k: sim_static)

    def sse(weight):
        monkeypatch.setattr(CFG, "code_sim_learning_rollout_summary_weight",
                            weight)
        return rollout_objective.compute_rollout_sse(None, [(states, actions)],
                                                     {"friction": 0.5},
                                                     _RESIDUAL_FEATURES,
                                                     ["friction"])

    base = sse(0.0)
    # Per-step residuals: sim x stays 0.0 vs obs 0.1, 0.2, 0.3.
    assert base == pytest.approx(0.01 + 0.04 + 0.09)
    with_summary = sse(4.0)
    # Endpoint: 4 * 0.3^2. Onset: obs moves at state 1, sim never
    # (clamped to horizon 3): 4 * ((3 - 1) / 3)^2.
    assert with_summary == pytest.approx(base + 4 * 0.09 + 4 * (2 / 3)**2)


def test_rollout_sse_huber_caps_spike(monkeypatch):
    """A qualitatively-diverged replay contributes linearly, not squared."""
    from predicators.settings import CFG
    monkeypatch.setattr(CFG, "code_sim_learning_rollout_summary_weight", 0.0)
    states, actions = _trajectory([0.0, 0.0, 100.0])
    sim_static = [states[0]] * len(actions)
    monkeypatch.setattr(rollout_objective, "rollout_states",
                        lambda *_a, **_k: sim_static)

    def sse(delta):
        monkeypatch.setattr(CFG, "code_sim_learning_rollout_huber_delta",
                            delta)
        return rollout_objective.compute_rollout_sse(None, [(states, actions)],
                                                     {"friction": 0.5},
                                                     _RESIDUAL_FEATURES,
                                                     ["friction"])

    assert sse(0.0) == pytest.approx(100.0**2)
    assert sse(1.0) == pytest.approx(2 * 100.0 - 1.0)


# ── Fork-parallel rollout objective ────────────────────────────────


class _LinearParamEnv:
    """Fresh-per-rollout env whose domino advances by the physical param ``k``
    each step, so residuals depend on theta and on the trajectory."""

    def __init__(self, log):
        self._physics_client_id = p.connect(p.DIRECT)
        log.append(self)
        self._k = 0.0
        self._x = 0.0
        self._domino = Object("d0", _DOMINO_TYPE)
        self._robot = Object("r0", _ROBOT_TYPE)

    def apply_physical_param_overrides(self, params):
        """Record the candidate ``k`` the rollout advances by."""
        self._k = float(params.get("k", 0.0))

    def _set_state(self, state):
        domino = next(o for o in state if o.name == "d0")
        self._x = float(state.get(domino, "x"))

    def step(self, action):
        """Advance the domino by ``k`` and return the post-step state."""
        del action
        self._x += self._k
        return State({
            self._domino: np.array([self._x], dtype=float),
            self._robot: np.array([0.0], dtype=float),
        })

    @property
    def connected(self):
        """Whether this stub's PyBullet client is still connected."""
        return bool(
            p.getConnectionInfo(self._physics_client_id)["isConnected"])


def test_rollout_residuals_parallel_matches_serial(monkeypatch):
    """The fork-parallel objective path returns exactly the serial terms.

    The parallel path exists purely as a wall-clock optimization of the
    sysID objective (LM Jacobian columns, sensitivity/identifiability
    sweeps, grid seeding all funnel through it); any value or ordering
    difference from the serial path would silently change fits.
    """
    from predicators.agent_sdk.parallel_rollouts import \
        parallel_rollouts_available
    from predicators.settings import CFG
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    trajectories = [
        _trajectory([0.0, 0.1, 0.2]),
        _trajectory([0.0, 0.2, 0.4]),
        _trajectory([0.0, 0.05, 0.1]),
    ]
    built = []

    def factory():
        return _LinearParamEnv(built)

    params = {"k": 0.1}
    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 0)
    serial = rollout_objective.compute_rollout_residuals(
        factory, trajectories, params, _RESIDUAL_FEATURES, ["k"])
    assert serial.size > 0

    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 2)
    n0 = rollout_env.num_rollouts_run()
    parallel = rollout_objective.compute_rollout_residuals(
        factory, trajectories, params, _RESIDUAL_FEATURES, ["k"])
    assert np.array_equal(serial, parallel)
    # The parent's rollout counter stays honest: every trajectory is
    # credited exactly once whether its rollout ran in a child or (on a
    # child failure) was recomputed serially here.
    assert rollout_env.num_rollouts_run() - n0 == len(trajectories)
    # Every parent-built env was disposed (children build their own).
    assert all(not env.connected for env in built)


def test_batched_points_match_point_by_point(monkeypatch):
    """Scoring many points in one fork wave returns every (point, trajectory)
    pair's serial terms, and each point's SSE equals compute_rollout_sse
    exactly, with workers or without.

    The grid sweep and the explainability sweep score their candidates
    this way; any value difference would change fits.
    """
    from predicators.agent_sdk.parallel_rollouts import \
        parallel_rollouts_available
    from predicators.settings import CFG
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    trajectories = [
        _trajectory([0.0, 0.1, 0.2]),
        _trajectory([0.0, 0.2, 0.4]),
        _trajectory([0.0, 0.05, 0.1]),
    ]
    built = []

    def factory():
        return _LinearParamEnv(built)

    points = [{"k": k} for k in (0.0, 0.05, 0.1, 0.2)]
    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 0)
    want_terms = [[
        rollout_objective.compute_rollout_residuals(
            factory, [traj],
            point,
            _RESIDUAL_FEATURES, ["k"],
            episode_count=len(trajectories)) for traj in trajectories
    ] for point in points]
    want_sse = [
        rollout_objective.compute_rollout_sse(factory, trajectories, point,
                                              _RESIDUAL_FEATURES, ["k"])
        for point in points
    ]
    for workers in (0, 3):
        monkeypatch.setattr(CFG, "agent_validation_parallel_workers", workers)
        n0 = rollout_env.num_rollouts_run()
        terms = rollout_objective.trajectory_terms_by_point(
            factory, trajectories, points, _RESIDUAL_FEATURES, ["k"])
        # Every pair is credited once, in a child or here.
        assert rollout_env.num_rollouts_run() - n0 == \
            len(points) * len(trajectories)
        for got_row, want_row in zip(terms, want_terms):
            assert len(got_row) == len(want_row)
            for got, want in zip(got_row, want_row):
                assert np.array_equal(got, want)
        assert rollout_objective.rollout_sse_by_point(factory, trajectories,
                                                      points,
                                                      _RESIDUAL_FEATURES,
                                                      ["k"]) == want_sse
    assert all(not env.connected for env in built)


def test_rollout_lm_fit_is_the_same_with_and_without_workers(monkeypatch):
    """The rollout LM fit returns the same MAP and Jacobian whether its
    Jacobian columns are scored together in forked children or one by one in
    this process."""
    from predicators.agent_sdk.parallel_rollouts import \
        parallel_rollouts_available
    from predicators.settings import CFG
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    trajectories = [
        _trajectory([0.0, 0.1, 0.2]),
        _trajectory([0.0, 0.2, 0.4]),
        _trajectory([0.0, 0.05, 0.1]),
    ]
    built = []

    def factory():
        return _LinearParamEnv(built)

    specs = [ParamSpec("k", 0.3, lo=0.0, hi=1.0)]
    fits = []
    for workers in (0, 3):
        monkeypatch.setattr(CFG, "agent_validation_parallel_workers", workers)
        fits.append(
            rollout_objective.fit_map_lm_rollout(factory, trajectories, specs,
                                                 _RESIDUAL_FEATURES))
    theta, jac = fits[0]
    fast_theta, fast_jac = fits[1]
    assert np.array_equal(theta, fast_theta)
    assert jac is not None and np.array_equal(jac, fast_jac)
    assert all(not env.connected for env in built)


class _DominoRowEnv:
    """A real DIRECT PyBullet world with contact: a row of six dominoes on a
    plane, the first pushed near its top on every physics step.

    ``k`` is every domino's lateral friction; ``r0`` reports the first
    domino's x and ``d0`` the last one's, so the residual sees the whole
    cascade. Only ``builder_pid`` may build one: a forked child of a
    template wave must replay on its copy of the template world.
    """

    def __init__(self, log, builder_pid):
        if os.getpid() != builder_pid:
            raise RuntimeError("a forked child built a world")
        cid = p.connect(p.DIRECT)
        self._physics_client_id = cid
        log.append(self)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        p.createMultiBody(0,
                          p.createCollisionShape(p.GEOM_PLANE,
                                                 physicsClientId=cid),
                          physicsClientId=cid)
        shape = p.createCollisionShape(p.GEOM_BOX,
                                       halfExtents=[0.005, 0.03, 0.05],
                                       physicsClientId=cid)
        self._bodies = [
            p.createMultiBody(0.05,
                              shape,
                              basePosition=[0.06 * i, 0.0, 0.05],
                              physicsClientId=cid) for i in range(6)
        ]
        self._domino = Object("d0", _DOMINO_TYPE)
        self._robot = Object("r0", _ROBOT_TYPE)

    def apply_physical_param_overrides(self, params):
        """Set every domino's lateral friction to ``k``."""
        for body in self._bodies:
            p.changeDynamics(body,
                             -1,
                             lateralFriction=float(params.get("k", 0.5)),
                             physicsClientId=self._physics_client_id)

    def _set_state(self, state):
        """Space the row evenly from ``r0``'s x to ``d0``'s x."""
        first = float(state.get(self._robot, "x"))
        last = float(state.get(self._domino, "x"))
        for i, body in enumerate(self._bodies):
            x = first + i * (last - first) / (len(self._bodies) - 1)
            p.resetBasePositionAndOrientation(
                body, [x, 0.0, 0.05], [0.0, 0.0, 0.0, 1.0],
                physicsClientId=self._physics_client_id)

    def step(self, action):
        """Push the first domino for 24 physics steps; report the row's
        ends."""
        del action
        cid = self._physics_client_id
        for _ in range(24):
            p.applyExternalForce(self._bodies[0],
                                 -1, [0.05, 0.0, 0.0], [0.0, 0.0, 0.04],
                                 p.LINK_FRAME,
                                 physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
        ends = [
            p.getBasePositionAndOrientation(body, physicsClientId=cid)[0][0]
            for body in (self._bodies[0], self._bodies[-1])
        ]
        return State({
            self._robot: np.array([ends[0]], dtype=float),
            self._domino: np.array([ends[1]], dtype=float),
        })

    @property
    def connected(self):
        """Whether this world's PyBullet client is still connected."""
        return bool(
            p.getConnectionInfo(self._physics_client_id)["isConnected"])


def test_forked_children_replay_on_copies_of_one_template_world(monkeypatch):
    """A fork wave builds one template world, and every forked child replays on
    its copy of it instead of building a world; the terms equal fresh-world
    rollouts bit for bit on contact-rich physics.

    Building dominates a short rollout of a real scene, and a fresh
    world per rollout is what keeps the fit deterministic, so a copy
    that differs from a fresh world in any bit would change fits. A
    template around several waves (as around a whole fit) serves them
    all, and a rollout in the building process still gets a fresh world.
    """
    from predicators.agent_sdk.parallel_rollouts import \
        parallel_rollouts_available
    from predicators.settings import CFG
    if not parallel_rollouts_available():
        pytest.skip("fork not available on this platform")
    features = {"domino": ["x"], "robot": ["x"]}
    trajectories = [
        _trajectory([0.30] * 8, robot_xs=[0.0] * 8),
        _trajectory([0.325] * 8, robot_xs=[0.0] * 8),
        _trajectory([0.275] * 8, robot_xs=[0.0] * 8),
    ]
    builder = os.getpid()
    built = []

    def factory():
        return _DominoRowEnv(built, builder)

    def terms_by_point():
        return rollout_objective.trajectory_terms_by_point(
            factory, trajectories, points, features, ["k"])

    def assert_same(got, want):
        for got_row, want_row in zip(got, want):
            assert len(got_row) == len(want_row)
            for got_terms, want_terms in zip(got_row, want_row):
                assert np.array_equal(got_terms, want_terms)

    points = [{"k": k} for k in (0.2, 0.5, 0.9)]
    pairs = len(points) * len(trajectories)
    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 0)
    fresh = terms_by_point()
    assert len(built) == pairs  # no template without forks
    # The cascade reaches the far end and depends on the friction.
    assert not np.array_equal(fresh[0][0], fresh[-1][0])

    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 3)
    assert_same(terms_by_point(), fresh)
    # Only the wave's template was built here: no child built a world
    # (one that tried would raise and be rescored here, building more).
    assert len(built) == pairs + 1

    with rollout_env.fork_template(factory):
        assert len(built) == pairs + 2
        for _ in range(2):
            assert_same(terms_by_point(), fresh)
        assert len(built) == pairs + 2  # both waves used the outer one
        serial = rollout_objective.compute_rollout_residuals(
            factory,
            trajectories[:1],
            points[0],
            features, ["k"],
            episode_count=len(trajectories))
        assert len(built) == pairs + 3  # this process built a fresh world
        assert np.array_equal(serial, fresh[0][0])
    assert all(not env.connected for env in built)


def test_a_fork_wave_builds_one_template_world_per_level(monkeypatch):
    """With the states its recordings start in, a fork wave builds one template
    world for each level among them, each built for a state of its level; a
    forked child takes the one that holds its recording's level, once, and none
    when no template is for that level."""
    from predicators.agent_sdk import parallel_rollouts
    from predicators.code_sim_learning import scene_loader

    level_type = Type("level", ["index"])
    marker = Object("marker", level_type)

    def state_of(level):
        return State({marker: np.array([float(level)])})

    def level_of(state):
        return int(state.get(marker, "index"))

    class _LevelWorld:
        """A world that holds one level's scene: the level of the state it was
        built for, else the latest (3)."""

        def __init__(self):
            # pylint: disable-next=protected-access
            states = scene_loader._FOR_STATES
            self.level = level_of(states[-1]) if states else 3
            self.disposed = False

        def holds_scene_of(self, state):
            """Whether ``state`` is of this world's level."""
            return level_of(state) == self.level

        def dispose(self):
            """Mark the world freed."""
            self.disposed = True

    built = []

    def factory():
        built.append(_LevelWorld())
        return built[-1]

    monkeypatch.setattr(parallel_rollouts, "parallel_workers", lambda: 3)
    starts = [state_of(level) for level in (1, 1, 2, 1, 2)]
    with rollout_env.fork_template(factory, starts):
        assert [world.level for world in built] == [1, 2]
        # The building process replays in worlds of its own.
        # pylint: disable-next=protected-access
        assert rollout_env._forked_template_copy(factory, starts[0]) is None
        # A forked child (another pid) takes its level's template, once.
        monkeypatch.setattr(rollout_env.os, "getpid", lambda: -1)
        # pylint: disable-next=protected-access
        copy = rollout_env._forked_template_copy(factory, starts[2])
        assert copy is built[1]
        # pylint: disable-next=protected-access
        assert rollout_env._forked_template_copy(factory, starts[2]) is None
        monkeypatch.undo()
        assert not any(world.disposed for world in built)
    assert all(world.disposed for world in built)

    # Without states, one template for the level being played; a child
    # whose recording is of another level finds none and builds its own.
    del built[:]
    monkeypatch.setattr(parallel_rollouts, "parallel_workers", lambda: 3)
    with rollout_env.fork_template(factory):
        assert [world.level for world in built] == [3]
        monkeypatch.setattr(rollout_env.os, "getpid", lambda: -1)
        # pylint: disable-next=protected-access
        assert rollout_env._forked_template_copy(factory, starts[0]) is None
        monkeypatch.undo()
    assert all(world.disposed for world in built)


def test_segment_gaps_add_each_segments_gap_at_its_own_temperature(
        monkeypatch):
    """Under a temperature per segment, a point's gap from the best is each
    segment's SSE gap over twice its own temperature times sigma^2, added up;
    terms that do not add up to the fit's SSE give no gaps."""
    from predicators.code_sim_learning.config import SysIdConfig
    from predicators.code_sim_learning.parameter_belief import \
        segment_temperatures
    built = []
    trajectories = [
        _trajectory([0.0, 0.1, 0.2, 0.3]),
        _trajectory([0.0, 0.1, 0.2]),
    ]
    points = [{"k": 0.1}, {"k": 0.15}, {"k": 0.3}]

    def factory():
        return _LinearParamEnv(built)

    config = SysIdConfig.from_cfg()
    per_point = rollout_objective.trajectory_terms_by_point(
        factory, trajectories, points, _RESIDUAL_FEATURES, ["k"])
    sses = [[float(np.dot(t, t)) for t in row] for row in per_point]
    finals = [sum(row) for row in sses]
    sigma = 0.05
    gaps = physical_sysid._segment_gaps(factory, trajectories, points, 0,
                                        finals, _RESIDUAL_FEATURES, ["k"], (),
                                        None, None, config, sigma)
    temperatures = segment_temperatures(sses[0],
                                        [len(t) for t in per_point[0]],
                                        [0.0, 0.0], sigma)
    assert temperatures == [1.0, 1.0]
    assert gaps[0] == 0.0
    for gap, row in zip(gaps[1:], sses[1:]):
        assert gap == pytest.approx(
            sum(sse - top
                for sse, top in zip(row, sses[0])) / (2.0 * sigma**2))
    assert gaps[1] < gaps[2]
    # A best point that misfits one segment tempers that segment's gaps.
    hot = physical_sysid._segment_gaps(factory, trajectories, points, 1,
                                       finals, _RESIDUAL_FEATURES, ["k"], (),
                                       None, None, config, sigma)
    warm = segment_temperatures(sses[1], [len(t) for t in per_point[1]],
                                [0.0, 0.0], sigma)
    assert max(warm) > 1.0
    assert hot[2] == pytest.approx(
        sum((sse - top) / (2.0 * t * sigma**2)
            for sse, top, t in zip(sses[2], sses[1], warm)))
    monkeypatch.setattr(physical_sysid, "trajectory_terms_by_point",
                        lambda *_a, **_k: [[np.ones(2)] * 2 for _ in points])
    assert physical_sysid._segment_gaps(factory, trajectories, points, 0,
                                        finals, _RESIDUAL_FEATURES, ["k"],
                                        (), None, None, config, sigma) is None


def test_rollout_residuals_shared_env_instance_stays_serial(monkeypatch):
    """A caller-owned env instance never takes the parallel path: its rollouts
    mutate the caller's env, which must happen in-process."""
    from predicators.settings import CFG
    monkeypatch.setattr(CFG, "agent_validation_parallel_workers", 4)
    trajectories = [
        _trajectory([0.0, 0.1, 0.2]),
        _trajectory([0.0, 0.2, 0.4]),
    ]
    built = []
    env = _LinearParamEnv(built)
    res = rollout_objective.compute_rollout_residuals(env, trajectories,
                                                      {"k": 0.1},
                                                      _RESIDUAL_FEATURES,
                                                      ["k"])
    assert res.size > 0
    assert len(built) == 1  # the caller's env, used for every rollout
    assert env.connected  # and never disposed
    p.disconnect(env._physics_client_id)


# ── Bracket-grid flat verdicts feeding the identifiability report ──


def test_fit_params_rollout_folds_bracket_flat_into_sensitivity(monkeypatch):
    """Box-flat LM bracket verdicts become INSENSITIVE evidence for params the
    grid sweep does not cover, and the notes ride the FitResult."""
    phys_specs = [ParamSpec("mu", 0.5, lo=0.1, hi=1.0)]
    rule_specs = [ParamSpec("gate", 2.0, lo=1.0, hi=3.0)]

    def fake_lm(_env,
                _trajs,
                physical_specs,
                _features,
                _rules=(),
                rule_specs=(),
                _latent=None,
                **kwargs):
        notes = kwargs.get("notes_out")
        flat = kwargs.get("flat_params_out")
        if notes is not None:
            notes.append("gate: data SSE is flat at both box edges, so the "
                         "data do not constrain it; kept at 2 (NOT fit from "
                         "data).")
        if flat is not None:
            flat.append("gate")
        all_specs = list(physical_specs) + list(rule_specs)
        theta = np.array([s.init_value for s in all_specs], dtype=float)
        return theta, None

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    result = physical_sysid.fit_params_rollout(None, [],
                                               phys_specs, {"domino": ["x"]},
                                               rule_specs=rule_specs)
    assert result.sensitivity is not None
    entry = result.sensitivity["gate"]
    assert entry["sensitive"] is False
    assert entry["flat_interval"] == [1.0, 3.0]
    # Only MEASURED flats are folded in; the physical param (grid sweep
    # skipped: no trajectories) stays uncovered.
    assert "mu" not in result.sensitivity
    assert result.lm_notes and result.lm_notes[0].startswith("gate:")

    # Downstream: the report renders the flat param INSENSITIVE and the
    # curvature probe never spends rollouts on it - its two ±sigma
    # evals would only re-measure what the bracket grid already did.
    calls = []

    def counting_sse(params):
        calls.append(dict(params))
        return 1.0

    report = identifiability_report(result, counting_sse,
                                    phys_specs + rule_specs)
    assert report["gate"]["verdict"] is Verdict.INSENSITIVE
    # 3 MAP evals (noise floor) + 2 perturbations of mu only.
    assert len(calls) == 5
    assert all(p["gate"] == 2.0 for p in calls)


def test_a_segments_own_best_keeps_the_rule_values_it_was_found_at(
        monkeypatch):
    """A segment's own best point is the whole candidate that scored it best,
    rule values included, so a note replayed there replays that point; the hull
    keeps its physical values only."""
    utils.reset_config({})
    specs = [ParamSpec("friction", 0.5, lo=0.01, hi=2)]
    rule_specs = [ParamSpec("gain", 1.0, lo=0.0, hi=4.0)]

    def fake_terms(_env, _trajectories, candidates, *_args, **_kwargs):
        # The one segment fits only where the rule value moved.
        return [[np.array([0.0 if c["gain"] == 3.0 else 1.0])]
                for c in candidates]

    monkeypatch.setattr(grid_seed, "trajectory_terms_by_point", fake_terms)
    best, argmins = grid_seed.min_explainable_fits(None, ["segment"],
                                                   specs, {"domino": ["x"]},
                                                   rule_specs=rule_specs,
                                                   extra_candidates=[{
                                                       "friction":
                                                       0.7,
                                                       "gain":
                                                       3.0
                                                   }])
    assert best == [0.0]
    assert argmins == [{"friction": 0.7, "gain": 3.0}]


def test_basins_are_measured_from_the_point_the_recordings_favour():
    """Basin gaps count from the most likely point, which the cost need not
    rank first; the point estimate keeps its basin at its own weight, and
    basins come heaviest first."""
    # pylint: disable=protected-access
    points = [{"k": 0.1}, {"k": 0.5}, {"k": 0.9}, {"k": 0.52}]
    zs = [np.array([p["k"]]) for p in points]
    finals = [10.0, 9.0, 12.0, 9.1]
    # The cost ranks point 0 best (the prior favours it); the recordings
    # favour point 1 by 2 nats, point 3 sits in point 1's basin, and
    # point 2 is 3.5 nats worse than point 1.
    costs = [1.0, 2.0, 5.0, 2.1]
    gaps = [0.0, -2.0, 1.5, -1.9]
    basins = physical_sysid._select_basins(points, zs, finals, costs, gaps, 0,
                                           True, np.array([1.0]))
    assert [b[0]["k"] for b in basins] == [0.5, 0.1]
    assert basins[0][2] == pytest.approx(1.0)
    assert basins[1][2] == pytest.approx(np.exp(-2.0))
    # Without a measured misfit the point estimate is the one basin.
    alone = physical_sysid._select_basins(points, zs, finals, costs, gaps, 0,
                                          False, np.array([1.0]))
    assert [(b[0]["k"], b[2]) for b in alone] == [(0.1, 1.0)]


def test_plausible_widening_keeps_a_log_scale_box_positive():
    """A registry's plausible range widens a declared box, but a log-scale box
    keeps its positive low end when that range starts at zero; a linear box,
    and a log box whose plausible range starts above zero, widen."""

    class _Registry:

        @staticmethod
        def get_physical_param_info():
            """Two engine materials with plausible ranges."""
            return {
                "ball_rolling_friction": {
                    "plausible": (0.0, 0.1)
                },
                "ball_mass": {
                    "plausible": (0.01, 2.0)
                },
            }

    specs = [
        ParamSpec("ball_rolling_friction", 3e-5, lo=1e-7, hi=3e-3,
                  scale="log"),
        ParamSpec("ball_mass", 0.05, lo=0.04, hi=0.6, scale="log"),
    ]
    stamped = stamp_physical_spec_scales(specs, _Registry())
    assert [(s.name, s.lo, s.hi, s.scale) for s in stamped] == [
        ("ball_rolling_friction", 1e-7, 0.1, "log"),
        ("ball_mass", 0.01, 2.0, "log"),
    ]
    linear = stamp_physical_spec_scales(
        [ParamSpec("ball_rolling_friction", 3e-5, lo=1e-7, hi=3e-3)],
        _Registry())
    assert (linear[0].lo, linear[0].hi, linear[0].scale) == (0.0, 0.1,
                                                             "linear")


# ── A further start from the last fit's values ────────────────────


def test_last_fit_start_carries_values_by_name():
    """The last fit's values become start values by parameter name: a value
    outside the declared range moves to its nearest end, a new parameter and a
    discrete one keep their own start values, and a parameter that is gone is
    ignored."""
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    from predicators.code_sim_learning.physical_sysid import _last_fit_start
    physical = [
        ParamSpec("kept", 1.0, lo=0.0, hi=4.0),
        ParamSpec("narrowed", 1.0, lo=0.5, hi=1.5),
        ParamSpec("new", 2.0, lo=0.0, hi=4.0),
        ParamSpec("law", 0.0, lo=0.0, hi=1.0, discrete=True),
    ]
    rules = [ParamSpec("gain", 1.0, lo=0.1, hi=10.0, scale="log")]
    last = (("kept", 3.0), ("narrowed", 9.0), ("gone", 5.0), ("law", 1.0),
            ("gain", 0.2))
    config = dataclasses.replace(SysIdConfig.from_cfg(),
                                 start_from_last_fit=True,
                                 last_fit=last)
    started = _last_fit_start(config, physical, rules)
    assert started is not None
    # pylint: disable-next=unpacking-non-sequence
    physical_started, rules_started = started
    assert [s.init_value for s in physical_started] == [3.0, 1.5, 2.0, 0.0]
    assert [s.init_value for s in rules_started] == [0.2]
    # Ranges and scales are the ones declared now.
    assert (physical_started[1].lo, physical_started[1].hi) == (0.5, 1.5)
    assert rules_started[0].scale == "log"
    # Off, without a last fit, or with nothing to move: no further start.
    assert _last_fit_start(
        dataclasses.replace(config, start_from_last_fit=False), physical,
        rules) is None
    assert _last_fit_start(dataclasses.replace(config, last_fit=()), physical,
                           rules) is None
    assert _last_fit_start(
        dataclasses.replace(config, last_fit=(("kept", 1.0), ("gone", 2.0))),
        physical, rules) is None
    # A new parameter takes its declared start value, not the one the grid
    # sweep seeded in the specs.
    swept = [dataclasses.replace(s, init_value=3.5) for s in physical]
    started = _last_fit_start(config, swept, rules,
                              {s.name: s.init_value
                               for s in physical})
    assert started is not None
    # pylint: disable-next=unpacking-non-sequence
    physical_started, _ = started
    assert [s.init_value for s in physical_started] == [3.0, 1.5, 2.0, 3.5]
    # That alone makes another start: here the specs hold the last fit's
    # value already, and only the new parameter was moved by the sweep.
    specs = [
        ParamSpec("kept", 3.0, lo=0.0, hi=5.0),
        ParamSpec("new", 0.4, lo=0.0, hi=1.0)
    ]
    started = _last_fit_start(
        dataclasses.replace(config, last_fit=(("kept", 3.0), )), specs, [], {
            "kept": 3.0,
            "new": 0.0
        })
    assert started is not None
    # pylint: disable-next=unpacking-non-sequence
    physical_started, _ = started
    assert [s.init_value for s in physical_started] == [3.0, 0.0]


def test_a_version_with_a_new_parameter_starts_at_the_last_fits_error(
        monkeypatch):
    """A version adds the parameter ``mix``; at its declared value 0 the model
    is the old version.

    The grid sweep moves ``mix`` with the other parameter at its
    declared value. The start from the last fit takes ``mix`` at its
    declared value, so it starts at the old version's error (0 here),
    runs first and gives the result.
    """
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig

    def sse_of(point):
        return (point["a"] - 8.0)**2 + 1000.0 * point["mix"]**2

    ran = []

    def fake_lm(_env, _trajectories, physical_specs, *_args, **_kwargs):
        start = [s.init_value for s in physical_specs]
        ran.append(start)
        return np.array(start), None

    def fake_grid(_env, _trajectories, physical_specs, *_args, **_kwargs):
        return [
            dataclasses.replace(s, init_value=0.5) if s.name == "mix" else s
            for s in physical_specs
        ], {}

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    monkeypatch.setattr(physical_sysid, "_grid_seed_physical_specs", fake_grid)
    monkeypatch.setattr(physical_sysid, "compute_rollout_sse",
                        lambda *_a, **_k: 0.0)
    monkeypatch.setattr(
        physical_sysid, "rollout_sse_by_point",
        lambda _env, _trajs, points, *_a, **_k: [sse_of(pt) for pt in points])
    config = dataclasses.replace(SysIdConfig.from_cfg(),
                                 grid_seed_points=3,
                                 grid_flat_frac=0.0,
                                 global_design_points=0,
                                 anchors_are_guesses=False,
                                 interval_belief=False,
                                 start_from_last_fit=True,
                                 last_fit=(("a", 8.0), ))
    result = physical_sysid.fit_params_rollout(
        None, [("states", [None] * 10)], [
            ParamSpec("a", 1.0, lo=0.0, hi=10.0),
            ParamSpec("mix", 0.0, lo=0.0, hi=1.0)
        ], {"domino": ["x"]},
        noise_sigma=0.05,
        config=config)
    assert ran[0] == [8.0, 0.0]
    assert sse_of(dict(zip(["a", "mix"], ran[0]))) == 0.0
    assert result.point_estimate == {"a": 8.0, "mix": 0.0}


def _two_basin_fit(monkeypatch, config, declared, last, now=None):
    """A fit of one parameter whose error has a shallow basin at 2 (SSE 1) and
    a deep one at 8 (SSE 0), with a local search that ends at the bottom of the
    basin it starts in.

    Returns the result and the start values the local search ran from.
    """
    import dataclasses

    def sse_of(value):
        return min((value - 2.0)**2 + 1.0, (value - 8.0)**2)

    ran = []

    def fake_lm(_env, _trajectories, physical_specs, *_args, **_kwargs):
        start = physical_specs[0].init_value
        ran.append(start)
        if now is not None:
            now[0] += 100.0
        return np.array([2.0 if start < 5.0 else 8.0]), None

    monkeypatch.setattr(physical_sysid, "fit_map_lm_rollout", fake_lm)
    monkeypatch.setattr(
        physical_sysid, "rollout_sse_by_point", lambda _env, _trajs, points, *
        _a, **_k: [sse_of(pt["a"]) for pt in points])
    config = dataclasses.replace(config,
                                 grid_seed_points=0,
                                 grid_flat_frac=0.0,
                                 global_design_points=0,
                                 anchors_are_guesses=False,
                                 interval_belief=False,
                                 last_fit=last)
    result = physical_sysid.fit_params_rollout(
        None, [("states", [None] * 10)],
        [ParamSpec("a", declared, lo=0.0, hi=10.0)], {"domino": ["x"]},
        noise_sigma=0.05,
        config=config)
    return result, ran


def test_fit_keeps_the_better_of_the_declared_and_the_last_fit_start(
        monkeypatch):
    """Under ``start_from_last_fit`` the local fit runs from the declared start
    value and from the last fit's value, and the result is the one that fits
    better; the declared start still wins where it is the better one."""
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    on = dataclasses.replace(SysIdConfig.from_cfg(), start_from_last_fit=True)
    off = dataclasses.replace(on, start_from_last_fit=False)
    # Off: only the declared start, which ends in the shallow basin.
    result, ran = _two_basin_fit(monkeypatch, off, 1.0, (("a", 7.0), ))
    assert result.point_estimate == {"a": 2.0}
    assert ran == [1.0]
    assert result.search_note == ""
    # On: the last fit's value is in the deep basin, fits better at its
    # start, runs first and gives the result.
    result, ran = _two_basin_fit(monkeypatch, on, 1.0, (("a", 7.0), ))
    assert result.point_estimate == {"a": 8.0}
    assert ran == [7.0, 1.0]
    assert "the last fit's values, which fits better" in result.search_note
    # On, with the last fit in the shallow basin: the declared start wins.
    result, ran = _two_basin_fit(monkeypatch, on, 9.0, (("a", 3.0), ))
    assert result.point_estimate == {"a": 8.0}
    assert ran == [9.0, 3.0]
    assert "the declared start values, which fits better" in \
        result.search_note
    # On, without a last fit: as off.
    result, ran = _two_basin_fit(monkeypatch, on, 1.0, ())
    assert result.point_estimate == {"a": 2.0}
    assert ran == [1.0]
    assert result.search_note == ""


def test_fit_with_little_time_runs_only_the_start_that_fits_better(
        monkeypatch):
    """When a second local fit would not end inside the search's share of the
    fit's time, only the start that fits the recordings better runs, and the
    report says so."""
    import dataclasses

    from predicators.code_sim_learning.config import SysIdConfig
    now = [1000.0]
    monkeypatch.setattr(physical_sysid.time, "monotonic", lambda: now[0])
    # Each local fit takes 100 s; half of the 300 s budget allows one.
    config = dataclasses.replace(SysIdConfig.from_cfg(),
                                 start_from_last_fit=True,
                                 deadline=1300.0)
    result, ran = _two_basin_fit(monkeypatch,
                                 config,
                                 1.0, (("a", 7.0), ),
                                 now=now)
    assert ran == [7.0]
    assert result.point_estimate == {"a": 8.0}
    assert "allowed no second local fit" in result.search_note
    # With the time for both, both run.
    now[0] = 1000.0
    result, ran = _two_basin_fit(monkeypatch,
                                 dataclasses.replace(config, deadline=1500.0),
                                 1.0, (("a", 7.0), ),
                                 now=now)
    assert ran == [7.0, 1.0]
    assert result.point_estimate == {"a": 8.0}
