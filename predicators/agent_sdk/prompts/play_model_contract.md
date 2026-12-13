# Model-file notes for continual play

The model reference follows the workflow and workbench API.
Examples are illustrative; use the current environment's types and features.

<!-- section: intro -->
## Model API reference

Write dynamics in `./simulator.py` and optional monitoring predicates in `./predicates.py`.
Do not encode an unexplained task answer.
The example names below are placeholders for this environment's types and features.

<!-- section: paramspec -->
## Parameter declarations

```python
ParamSpec(name, init_value, lo=None, hi=None, scale="linear", discrete=False)
```

Give every parameter finite, plausible bounds.
Use `scale="log"` for positive multiplicative scales, with a strictly positive lower bound, and `discrete=True` for integer choices or counts.
A parameter is identifiable only if it changes scored recorded features.
Values used only by predicates stay at their initial values unless set explicitly.

<!-- section: observation_noise -->
## Observation noise and the fit

Do not smooth or filter the data before `sim.fit`: the fit accounts for the declared observation noise and a model noise floor.
Read residuals relative to that noise and in the report's units.
A rejected fit alone does not say whether the cause is model structure, parameter values, starting-state uncertainty or a fitting limit.
Use recorded transitions to constrain effects too small to see in one frame.

<!-- section: observation_noise_declared -->
## Observation noise and the declared values

Keep the raw recorded features: the declared observation noise and a model noise floor set the scale on which residuals are judged.
Read residuals relative to that noise and in the report's units.
A mismatch alone does not say whether the cause is model structure, declared values, starting-state uncertainty or a limit of an estimator you wrote.
Use recorded transitions to constrain effects too small to see in one frame.

<!-- section: predicates -->
## `predicates.py`

Export `LEARNED_PREDICATES`, a list of `Predicate` objects.
The loader supplies `Predicate`, `np`, `<typename>_type` for each environment type, and `params`, a live view of model parameter values.
A classifier receives a state and its bound objects and returns a boolean.

```python
LEARNED_PREDICATES = [
    Predicate("Ready", [widget_type],
              lambda state, objs:
              state.get(objs[0], "glow") >= params["ready_glow"]),
]
```

Define predicates for outcomes you rely on: they support skill expectations, divergence checks, and `Wait` targets.
Share a physical threshold with its mechanism, and keep completion thresholds within the model's output range.
Call `sim.predicates()` after edits to load them and to see whether each grounding ever holds, changes or latches in the recordings.
Supplied and invented predicates stay distinct even with the same name.

<!-- section: predicates_latent -->
A classifier can accept a keyword argument named exactly `latent` to read inferred model memory, for example `lambda state, objs, latent=None: (latent or {}).get(objs[0].name, {}).get("charge", 0.0) >= params["done"]`.
`sim.predicates()` reconstructs that memory over the recordings first.
Such a classifier is model-dependent; prefer an observable one when its readings carry the signal.

<!-- section: no_harness_fitting -->
### No harness parameter fitting

The harness estimates nothing in this run: `sim.fit`, fitted residuals, and automatic parameter sweeps are disabled, and the deployed model uses each declaration's `init_value` and `[lo, hi]` exactly as written.
Set and revise those declarations yourself from recorded experience.
You may estimate values in your own sandbox code by any method, from qualitative checks against recordings and model rollouts to fits you write against `trajectories`; the result only takes effect once you write it into the declaration.
Uncertainty-aware planning over your declared ranges remains available.

<!-- section: no_harness_fitting_point_estimate -->
### No harness parameter fitting

The harness estimates nothing in this run: `sim.fit`, fitted residuals, and automatic parameter sweeps are disabled, and the deployed model uses each declaration's `init_value` exactly as written.
Set and revise those declarations yourself from recorded experience.
You may estimate values in your own sandbox code by any method, from qualitative checks against recordings and model rollouts to fits you write against `trajectories`; the result only takes effect once you write it into the declaration.
Plans are rehearsed at the declared values; there are no belief draws or parameter sweeps.

<!-- section: declared_values -->
### Declared values and ranges

The deployed model runs each declaration's `init_value` exactly as written.
Each rehearsal draw takes every declared parameter from a bell curve centred on its `init_value` and cut to its `[lo, hi]`.
The curve's standard deviation is 0.75 times the `init_value` (for `scale="log"`, 0.75 in log units; for an `init_value` of zero, half the range), so a wide range alone does not spread the draws.
`sim.run(plan, physics_sweep=True)` tests each parameter at the ends of the 95% interval of those draws.
Set and revise the declarations from recorded experience.
Estimate values in your own sandbox code by any method, from qualitative checks against recordings and model rollouts to estimators you write against `trajectories` or with `sim.validate(params=...)`; a result takes effect once you write it into the declaration.
Put your best value in `init_value`, and narrow `[lo, hi]` where the recordings pin the parameter down more tightly than that curve: no draw, and so no P-hat, reaches past a declared range.

<!-- section: intro_scene_only -->
## Model API reference

Load the scene in `./simulator.py`, and write optional monitoring predicates in `./predicates.py`.

<!-- section: intro_scene_only_loaded -->
## Model API reference

Write `./simulator.py` for the scene the base loads, and write optional monitoring predicates in `./predicates.py`.

<!-- section: intro_supplied -->
## Predicate API reference

The dynamics model is supplied and fixed; it runs inside `sim` and is not exposed as source.
Write optional monitoring predicates in `./predicates.py`.
