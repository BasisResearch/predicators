# Shared simulator contract for model-based agents

<!-- section: simulator -->
## `simulator.py`: a simulator subclass

Export `RESIDUAL_ENV`, a subclass of the supplied `BaseSimulator`, from `./simulator.py`.
`BaseSimulator` is pre-injected when the file loads and is already concrete.
It supplies this environment's visible physics, without inheriting hidden mechanism helpers, their constants, or task generators in the five benchmark domains.
Mechanism readouts that the visible core cannot compute remain at their restored observed values until your model implements them.
Override `_get_domain_specific_feature(self, obj, feature)` for such predicted readouts and `_set_domain_specific_state(self, state)` for their initialization, delegating other features and visible-state restoration to `super()`.
When reference source is supplied under `reference/base_sim/`, use it to understand body accessors and reset behavior.
Implement the missing dynamics in `_domain_specific_step(self)`; ordinary Python functions and methods can keep simple mechanisms small.
Use this same interface for a simple rate equation, a latch, or engine dynamics.
The harness retains compatibility with historical rule artifacts, but new models should use this subclass contract.

Declare learnable constants in the class's `AGENT_PARAM_SPECS` and read their current values with `self.agent_param(name)`.
Declare `RESIDUAL_FEATURES` on the class or module as `{type_name: [feature_name, ...]}` to select observed quantities for the fitting loss.
For a subclass this is a loss scope, not an instruction to overwrite the base simulator's outputs.
Include the pose features affected by forces and the readings affected by hidden processes.
An empty `AGENT_PARAM_SPECS` is valid when there is nothing to estimate; do not invent a dummy parameter or a no-op rule.
Export only `RESIDUAL_ENV` as the dynamics implementation.

```python
# BaseSimulator is supplied by the loader.
from predicators.code_sim_learning.fit_space import ParamSpec

class MyDynamics(BaseSimulator):
    AGENT_PARAM_SPECS = [ParamSpec("rate", 0.03, lo=0.0, hi=0.1)]
    RESIDUAL_FEATURES = {"widget": ["progress"]}

    def _domain_specific_step(self):
        update_widgets(self, self.agent_param("rate"))

RESIDUAL_ENV = MyDynamics
```

`widget` and `update_widgets` above illustrate the structure; use this environment's types and implement the helper from observed evidence.
A supplied base model requires no task-generation or predicate boilerplate.
You may also subclass a supplied domain base directly, implementing its abstract members when necessary.
Import dependencies at module scope; `np` and `ParamSpec` are also pre-injected by the loader.

<!-- section: simulator_scene -->
## `simulator.py`: a scene simulator subclass

Export `RESIDUAL_ENV`, a subclass of the supplied `SceneBase`, from `./simulator.py`.
`SceneBase` is pre-injected when the file loads; its source is at `reference/base_sim/scene_base.py`, read-only.
It supplies the robot, its home pose and gripper conventions, the observation types, the render camera, the binding of observed object names to the bodies you load, and your bodies' engine materials as parameters; it holds no scene, no mechanism and no calibration.
Override the classmethod `initialize_pybullet(cls, using_gui)`: call `super()` (it connects the engine and loads the ground plane and the robot), load every body the manifest lists with `p.loadURDF(cls.asset(path), globalScaling=scale, useFixedBase=..., physicsClientId=client)` or `p.createMultiBody` for primitive shapes, and return the bodies dict with each observed object's body id under its observed name (`None` under the name of an observed object that has no body).
A body the manifest marks `visual_only` has no collision shape: nothing touches it, but it is part of the scene a camera sees, and its visual shapes give its place and size.
Observed poses set body poses through the base; features no pose carries (a reading, a counter, a flag) round-trip through the base's feature store unless you override `_set_domain_specific_state` and `_get_domain_specific_feature` to back them with joints or your own state, calling `super()` for the rest.
Implement the mechanisms in `_domain_specific_step(self)`; ordinary Python functions and methods can keep simple mechanisms small.

Declare learnable constants in the class's `AGENT_PARAM_SPECS` and read their current values with `self.agent_param(name)`.
The base offers the engine materials of your bodies as parameters: for every observed type whose objects have bodies, `<type>_mass` (total mass, with inertia scaled to it), `<type>_lateral_friction`, `<type>_spinning_friction` (resistance to twisting about a contact), `<type>_rolling_friction`, `<type>_restitution`, `<type>_linear_damping` and `<type>_angular_damping`; and `support_lateral_friction`, `support_spinning_friction`, `support_rolling_friction` and `support_restitution` for the static bodies you load without an observed name.
Declare any of these names in `AGENT_PARAM_SPECS` to make it a parameter of your model: the base sets it on every body of its group after each reset and whenever its value changes, so do not also set it in your own code.
__UNDECLARED_MATERIALS__
Declare `RESIDUAL_FEATURES` on the class or module as `{type_name: [feature_name, ...]}` to select the observed quantities __FEATURE_SCORER__ your scene on: the poses that forces and contacts move and the readings your mechanisms change.
The deployment gate requires it; an empty one scores every feature of the scene's objects that the recorded data shows changing.
Export only `RESIDUAL_ENV` as the dynamics implementation.

```python
# SceneBase, np and ParamSpec are supplied by the loader.
import pybullet as p

class MyScene(SceneBase):
    AGENT_PARAM_SPECS = [ParamSpec("rate", 0.03, lo=0.0, hi=0.1)]
    RESIDUAL_FEATURES = {"widget": ["progress"]}

    @classmethod
    def initialize_pybullet(cls, using_gui):
        client, robot, bodies = super().initialize_pybullet(using_gui)
        bodies["widget0"] = p.loadURDF(cls.asset("urdf/widget.urdf"),
                                       globalScaling=0.2,
                                       physicsClientId=client)
        return client, robot, bodies

    def _domain_specific_step(self):
        update_widgets(self, self.agent_param("rate"))

RESIDUAL_ENV = MyScene
```

`widget` and `update_widgets` above illustrate the structure; use this environment's manifest, types and features.
A URDF may place a body's origin away from the observed pose reference; check that `sim.reset(current=True)` reconstructs the initial observation before relying on the scene.
__LEVEL_SCENES__

<!-- section: simulator_scene_cameras -->
## `simulator.py`: a scene simulator subclass

Export `RESIDUAL_ENV`, a subclass of the supplied `SceneBase`, from `./simulator.py`.
`SceneBase` is pre-injected when the file loads; its source is at `reference/base_sim/scene_base.py`, read-only.
It supplies the robot, its home pose and gripper conventions, the observation types, the render camera, the binding of observed object names to the bodies you load, and your bodies' engine materials as parameters; it holds no scene, no mechanism and no calibration.
Override the classmethod `initialize_pybullet(cls, using_gui)`: call `super()` (it connects the engine and loads the ground plane and the robot), build a body for every object the state lists and for whatever else the images show that a body can touch, such as the table, with `p.createCollisionShape`, `p.createVisualShape` and `p.createMultiBody`, and return the bodies dict with each observed object's body id under its observed name (`None` under the name of an observed object that has no body).
Take each body's shape and size from the images, and put the body's origin and axes where your `track` puts the object's frame.
The poses your `track` returns set body poses through the base; your own features that no pose carries (a level, a counter, a flag) round-trip through the base's feature store unless you override `_set_domain_specific_state` and `_get_domain_specific_feature` to back them with joints or your own state, calling `super()` for the rest.
Implement the mechanisms in `_domain_specific_step(self)`; ordinary Python functions and methods can keep simple mechanisms small.

Declare learnable constants in the class's `AGENT_PARAM_SPECS` and read their current values with `self.agent_param(name)`.
The base offers the engine materials of your bodies as parameters: for every observed type whose objects have bodies, `<type>_mass` (total mass, with inertia scaled to it), `<type>_lateral_friction`, `<type>_spinning_friction` (resistance to twisting about a contact), `<type>_rolling_friction`, `<type>_restitution`, `<type>_linear_damping` and `<type>_angular_damping`; and `support_lateral_friction`, `support_spinning_friction`, `support_rolling_friction` and `support_restitution` for the static bodies you load without an observed name.
Declare any of these names in `AGENT_PARAM_SPECS` to make it a parameter of your model: the base sets it on every body of its group after each reset and whenever its value changes, so do not also set it in your own code.
__UNDECLARED_MATERIALS__
Declare `RESIDUAL_FEATURES` on the class or module as `{type_name: [feature_name, ...]}` to select the observed quantities __FEATURE_SCORER__ your scene on: the poses that forces and contacts move and the readings your mechanisms change.
The deployment gate requires it; an empty one scores every feature of the scene's objects that the recorded data shows changing.
Export only `RESIDUAL_ENV` as the dynamics implementation.

```python
# SceneBase, np and ParamSpec are supplied by the loader.
import pybullet as p

class MyScene(SceneBase):
    AGENT_PARAM_SPECS = [ParamSpec("rate", 0.03, lo=0.0, hi=0.1)]
    RESIDUAL_FEATURES = {"widget": ["progress"]}

    @classmethod
    def initialize_pybullet(cls, using_gui):
        client, robot, bodies = super().initialize_pybullet(using_gui)
        half = [0.02, 0.03, 0.05]  # measured in the images
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                       physicsClientId=client)
        look = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                   rgbaColor=[0.8, 0.2, 0.2, 1],
                                   physicsClientId=client)
        bodies["widget0"] = p.createMultiBody(baseMass=0.1,
                                              baseCollisionShapeIndex=shape,
                                              baseVisualShapeIndex=look,
                                              basePosition=[0.8, 1.3, 0.5],
                                              physicsClientId=client)
        return client, robot, bodies

    def _domain_specific_step(self):
        update_widgets(self, self.agent_param("rate"))

RESIDUAL_ENV = MyScene
```

`widget`, its numbers and `update_widgets` above illustrate the structure; use this environment's objects, types and your own features.
Check that `sim.reset(current=True)` reconstructs your tracked poses, and compare `sim.render` with the camera images, before relying on the scene.
__LEVEL_SCENES__

<!-- section: scene_check -->
When you use `sim` with a new version of `simulator.py` or `perception.py`, a `[scene check]` compares your scene with the depth images of the episode's first frame, from the same cameras.
It lists the largest places where they differ, such as a table that is too short or a height step that is missing, and shows a picture: the images on top, your scene below them, and the differences in red at the bottom.
It appears again only when its result changes, and nothing is refused because of it.
It cannot see what no camera sees, and it can miss gaps narrower than about 2 cm and height steps below about 3 mm.

<!-- section: simulator_scene_loaded -->
## `simulator.py`: a scene simulator subclass

Export `RESIDUAL_ENV`, a subclass of `SceneBase`, as the only dynamics implementation.
`SceneBase` is injected when the file loads; its source is at `reference/base_sim/scene_base.py`, read-only, and you do not import it.
It supplies the robot, its home pose and gripper conventions, the observation types, the render camera and the scene's bodies; it holds no mechanism and no calibration.
The base loads the scene: every body the scene manifest lists, with its shapes, meshes, joints, limits, hard stops and contact margins, and each observed object's body under its observed name.
Do not build bodies and do not override `initialize_pybullet`.
A body no observation names stands at its manifest pose; an observed body takes its pose from each state.
__STATIC_POSES__
The manifest records no masses or materials: a body from a URDF file has the file's masses, a moving body built from shapes has the mass of its volume at 1000 kg/m^3, and every material is PyBullet's default.
Your model adds the masses and materials as declared parameters, the features that no body pose carries, and the mechanisms.
Get a body's id from `self.body(name)` or its object's `id` each time you use it, because the base loads another level's scene when a state of that level is set.
Override `_on_scene_loaded(self)` to set up what your model keeps per body (a joint index, a joint motor setting, a constraint); the base calls it after every load.
Features no pose carries (a reading, a counter, a flag) round-trip through the base's feature store unless you override `_set_domain_specific_state` and `_get_domain_specific_feature`, calling `super()` for the rest.
Implement the mechanisms in `_domain_specific_step(self)`.

Declare learnable constants in `AGENT_PARAM_SPECS` and read them with `self.agent_param(name)`.
The base offers the engine materials as parameter names: for every observed type whose objects have bodies, `<type>_mass` (total mass, with inertia scaled to it), `<type>_lateral_friction`, `<type>_spinning_friction` (resistance to twisting about a contact), `<type>_rolling_friction`, `<type>_restitution`, `<type>_linear_damping` and `<type>_angular_damping`; and for the static bodies no observation names, `support_lateral_friction`, `support_spinning_friction`, `support_rolling_friction` and `support_restitution`.
A type whose bodies are all static has the four contact properties only.
Declare a name to make it a parameter of your model: the base sets it on every body of its group after each reset and whenever its value changes, so do not set it in your own code.
__UNDECLARED_MATERIALS__
Declare `RESIDUAL_FEATURES` as `{type_name: [feature_name, ...]}` to select the observed quantities __FEATURE_SCORER__ your scene on: the poses that forces and contacts move and the readings your mechanisms change.
The deployment gate requires it; an empty one scores every feature that the recordings show changing.

```python
# SceneBase, np and ParamSpec are supplied by the loader.
import pybullet as p

class MyScene(SceneBase):
    AGENT_PARAM_SPECS = [ParamSpec("rate", 0.03, lo=0.0, hi=0.1),
                         ParamSpec("widget_mass", 0.2, lo=0.05, hi=0.8)]
    RESIDUAL_FEATURES = {"widget": ["progress"]}

    def _domain_specific_step(self):
        update_widgets(self, self.agent_param("rate"))

RESIDUAL_ENV = MyScene
```

A body's origin can differ from the observed pose reference, and a joint reading needs your mapping: check that `sim.reset(current=True)` reconstructs the initial observation.
__LEVEL_SCENES__

<!-- section: simulator_scene_only -->
## `simulator.py`: a scene subclass

Export `RESIDUAL_ENV`, a subclass of the supplied `SceneBase`, from `./simulator.py`.
`SceneBase` is pre-injected when the file loads; its source is at `reference/base_sim/scene_base.py`, read-only.
It supplies the robot, its home pose and gripper conventions, the observation types, the render camera and the binding of observed object names to the bodies you load; it holds no scene, no mechanism and no calibration.
Override the classmethod `initialize_pybullet(cls, using_gui)`: call `super()` (it connects the engine and loads the ground plane and the robot), load every body the manifest lists with `p.loadURDF(cls.asset(path), globalScaling=scale, useFixedBase=..., physicsClientId=client)` or `p.createMultiBody` for primitive shapes, and return the bodies dict with each observed object's body id under its observed name (`None` under the name of an observed object that has no body).
A body the manifest marks `visual_only` has no collision shape: nothing touches it, but it is part of the scene a camera sees, and its visual shapes give its place and size.
Observed poses set body poses through the base; features no pose carries (a reading, a counter, a flag) round-trip through the base's feature store unless you override `_set_domain_specific_state` and `_get_domain_specific_feature` to back them with joints or your own state, calling `super()` for the rest.
Materials keep the value your scene gives them, or PyBullet's default: lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04.
Declare `RESIDUAL_FEATURES` on the class or module as `{type_name: [feature_name, ...]}`, naming the observed quantities the scene reproduces; the deployment gate requires it, and it may be empty.
Export only `RESIDUAL_ENV`.

```python
# SceneBase and np are supplied by the loader.
import pybullet as p

class MyScene(SceneBase):
    RESIDUAL_FEATURES = {"widget": ["x", "y", "z"]}

    @classmethod
    def initialize_pybullet(cls, using_gui):
        client, robot, bodies = super().initialize_pybullet(using_gui)
        bodies["widget0"] = p.loadURDF(cls.asset("urdf/widget.urdf"),
                                       globalScaling=0.2,
                                       physicsClientId=client)
        return client, robot, bodies

RESIDUAL_ENV = MyScene
```

`widget` above illustrates the structure; use this environment's manifest, types and features.
A URDF may place a body's origin away from the observed pose reference; check that `sim.reset(current=True)` reconstructs the initial observation before relying on the scene.
__LEVEL_SCENES__

<!-- section: simulator_scene_only_loaded -->
## `simulator.py`: a scene subclass

Export `RESIDUAL_ENV`, a subclass of `SceneBase`, as the only dynamics implementation.
`SceneBase` is injected when the file loads; its source is at `reference/base_sim/scene_base.py`, read-only, and you do not import it.
It supplies the robot, its home pose and gripper conventions, the observation types, the render camera and the scene's bodies; it holds no mechanism and no calibration.
The base loads the scene: every body the scene manifest lists, with its shapes, meshes, joints, limits, hard stops and contact margins, and each observed object's body under its observed name.
Do not build bodies and do not override `initialize_pybullet`.
A body no observation names stands at its manifest pose; an observed body takes its pose from each state.
An observed body with a static base stands at the pose the level's scene has it at, whatever noise one observation of it carries; only a state that shows it moved by more than that noise moves it.
The manifest records no masses or materials: a body from a URDF file has the file's masses, a moving body built from shapes has the mass of its volume at 1000 kg/m^3, and every material is PyBullet's default (lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04).
Your model declares no parameters and adds no mechanisms; it may set a body's physical values once, in `_on_scene_loaded` with `p.changeDynamics`.
Get a body's id from `self.body(name)` or its object's `id` each time you use it, because the base loads another level's scene when a state of that level is set.
Override `_on_scene_loaded(self)` to set up what your model keeps per body (a joint index, a joint motor setting); the base calls it after every load.
Features no pose carries (a reading, a counter, a flag) round-trip through the base's feature store unless you override `_set_domain_specific_state` and `_get_domain_specific_feature`, calling `super()` for the rest.
Declare `RESIDUAL_FEATURES` as `{type_name: [feature_name, ...]}`, naming the observed quantities the scene reproduces; the deployment gate requires it, and it may be empty.

```python
# SceneBase and np are supplied by the loader.
import pybullet as p

class MyScene(SceneBase):
    RESIDUAL_FEATURES = {"widget": ["x", "y", "z"]}

RESIDUAL_ENV = MyScene
```

A body's origin can differ from the observed pose reference, and a joint reading needs your mapping: check that `sim.reset(current=True)` reconstructs the initial observation.
__LEVEL_SCENES__

<!-- section: level_scenes_loaded -->
The fit replays the recordings of every level in the scene of that level: `reference/scene/levels/` holds the manifest of every level played so far.
So write mechanisms that hold for every level's objects, counts and sizes: read positions and sizes from the state or the bodies, not from the numbers of one level.

<!-- section: level_scenes_loaded_no_fit -->
`reference/scene/levels/` holds the manifest of every level played so far, and the base loads the scene a state belongs to.
So read positions and sizes from the state or the bodies, not from the numbers of one level.

<!-- section: level_scenes_fixed -->
When a level's scene changes, edit `initialize_pybullet` to load the new bodies; the harness rebuilds your world when the file changes.

<!-- section: level_scenes_sized -->
The fit replays the recordings of every level with your current model, so build a scene that fits every level the observation can show, not the numbers of one level.
The base gives a body built as one box or one sphere on a base without links (`p.createCollisionShape` with `p.GEOM_BOX` or `p.GEOM_SPHERE`, then `p.createMultiBody`) the size that its object's observation gives (`x_len`, `y_len` and `z_len`, or `half_x`, `half_y` and `half_z`, or `radius`).
When a state sets another size, the base rebuilds the body at that size, with the same shape frame, pose, mass, materials and look.
So get a body's id from `self.body(name)` or from its object's `id` when you use it; do not keep a copy from the build.
A body of another kind keeps the size you build it with, and a rehearsal names the size features that it cannot take.
When a level adds objects that your scene does not load, edit `initialize_pybullet` to load them too; the harness rebuilds your world when the file changes.

<!-- section: level_scenes_cameras_sized -->
The fit replays the recordings of every level with your current model, so build a scene that fits every level you have seen, not the numbers of one level.
When an object's size can differ between levels, name its size as features of your own: `x_len`, `y_len` and `z_len` of a box along its own axes, or `radius` of a sphere.
Measure a size once per episode and return the same number on every frame.
The base then gives a body built as one box or one sphere on a base without links the size of the state it restores, and rebuilds the body when a state sets another size.
So get a body's id from `self.body(name)` or from its object's `id` when you use it; do not keep a copy from the build.
When a level adds objects that your scene does not build, edit `initialize_pybullet` to build them too; the harness rebuilds your world when the file changes.

<!-- section: level_scenes_sized_no_fit -->
The base gives a body built as one box or one sphere on a base without links (`p.createCollisionShape` with `p.GEOM_BOX` or `p.GEOM_SPHERE`, then `p.createMultiBody`) the size that its object's observation gives (`x_len`, `y_len` and `z_len`, or `half_x`, `half_y` and `half_z`, or `radius`).
When a state sets another size, the base rebuilds the body at that size, with the same shape frame, pose, mass, materials and look.
So get a body's id from `self.body(name)` or from its object's `id` when you use it; do not keep a copy from the build.
A body of another kind keeps the size you build it with, and a rehearsal names the size features that it cannot take.
When a level adds objects that your scene does not load, edit `initialize_pybullet` to load them too; the harness rebuilds your world when the file changes.

<!-- section: static_poses -->
An observed body with a static base stands at the pose the level's scene has it at, whatever noise one observation of it carries; only a state that shows it moved by more than that noise moves it.

<!-- section: static_poses_plain -->
An observed body with a static base stands at the pose the level's scene has it at; only a state that shows it clearly moved moves it.

<!-- section: undeclared_materials_kept -->
Undeclared, a material keeps the value your scene gives it, or PyBullet's default: lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04.

<!-- section: undeclared_materials_sampled -->
Undeclared, a material is not fitted: each joint draw of `sim.run` samples it over its plausible range around the value your scene gives it, or PyBullet's default (lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04), and `physics_sweep` tests the ends of that range.
The plausible ranges are __PLAUSIBLE_RANGES__.
Declare a material to fit it to the recordings.
A declared material's range covers at least its plausible range: a narrower declared range is widened to it, and the model status lists each one widened.
The recordings narrow the range only where they test the material, so put your best value in `init_value`.

<!-- section: undeclared_materials_lined -->
Undeclared, a material is not fitted: the fit keeps the value your scene gives it, or PyBullet's default (lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04).
Each joint draw of `sim.run` moves it only as far as the recordings allow while every other parameter stays at its fitted value, within its plausible range widened to hold your value, and `physics_sweep` tests the ends of that interval.
The plausible ranges are __PLAUSIBLE_RANGES__.
A material that the recordings do not test keeps its whole plausible range in the draws.
Declare a material to fit it together with the other parameters.
A declared material's range covers at least its plausible range: a narrower declared range is widened to it, and the model status lists each one widened.
The recordings narrow the range only where they test the material, so put your best value in `init_value`.

<!-- section: undeclared_materials_declared_only -->
Undeclared, a material keeps the value your scene gives it, or PyBullet's default (lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04), in the fit and in every joint draw of `sim.run`.
No draw varies it, so a rehearsal and `physics_sweep` say nothing about a material you did not declare.
Declare each material that a plan's outcome can turn on: the fit then measures it, and the draws carry what the recordings leave open.
The plausible ranges are __PLAUSIBLE_RANGES__.
A declared material's range covers at least its plausible range: a narrower declared range is widened to it, and the model status lists each one widened.
The recordings narrow a range only where they test the material, so put your best value in `init_value`.

<!-- section: undeclared_materials_fitted -->
Undeclared, a material is not fitted: the fit and every rollout keep the value your scene gives it, or PyBullet's default (lateral friction 0.5, spinning and rolling friction 0, restitution 0 and damping 0.04).
Declare each material that a plan's outcome can turn on, so the fit measures it.
The plausible ranges are __PLAUSIBLE_RANGES__.
A declared material's range covers at least its plausible range: a narrower declared range is widened to it, and the model status lists each one widened.
The fit moves a value only where the recordings test the material, so put your best value in `init_value`.

<!-- section: dynamics -->
## Step and restoration behavior

Each primitive action advances the base physics, updates declared model memory, then calls `_domain_specific_step` once; forces applied there act during the next physics step.
The hook has full engine access; pass `physicsClientId=self._physics_client_id` to PyBullet calls.
Join bodies that must move together with engine constraints, never by writing the follower's pose each step.
Use the base's command and state restoration helpers where available, so attachments and pending effects survive planning branches.
Apply a mechanism to every relevant object or pair, and key remembered state by object name, not on shared `Object` instances or class attributes.
Make engine properties survive `_set_state` and body recreation: `_on_agent_params_changed` can apply __CHANGED_CONSTANTS__, but a reset may recreate a body afterward.
Restore any extra engine state your model creates, and verify that replay from a saved state matches continuous execution.
If inferred memory creates attachments or other persistent engine effects, implement `restore_model_state(self)` to realize them right after a reset, before controller initiation and motion planning.
The hook must be idempotent: do not step physics, advance counters, snap poses or infer new joints there.
For rigid links your model infers, call `self.restore_model_attachments([(name_a, name_b), ...])` from this hook and whenever the links change; it registers them for held-assembly collision checking and snapshot restoration, which an unregistered engine constraint does not get.
Run `sim.reset(current=True).check_restore()` after model edits; it checks pose and memory round trips, not that the inferred memory is correct.

For geometric conditions, transform a learned local offset by the object's orientation before comparing contact points.
Declare offsets, distances, rates and thresholds as parameters with finite bounds, and check that recorded positive and negative examples separate before choosing a cutoff.
Keep the base's physics unless the recordings support changing it.

<!-- section: memory -->
## Hidden model state

When a mechanism needs memory, declare `MODEL_STATE_INIT` on the subclass as a dict or a callable returning a fresh dict.
The optional classmethod `update_model_state(observation, model_state, params, action)` updates that dict in place, once per primitive action, from observable features, the parameter values and the action only: no engine access, side effects or privileged state.
The first observation initializes memory without advancing it.
Store counters, accumulated quantities, previous observed values and irreversible flags, keyed by `obj.name` (by both names for a pair).

```python
class MyDynamics(__BASE_CLASS__):
    AGENT_PARAM_SPECS = [ParamSpec("rate", 0.03, lo=0.0, hi=0.1)]
    MODEL_STATE_INIT = {}

    @classmethod
    def update_model_state(cls, observation, model_state, params, action):
        for obj in observation:
            if obj.type.name == "widget":
                value = model_state.setdefault(obj.name, {"charge": 0.0})
                if observation.get(obj, "is_on") > 0.5:
                    value["charge"] += params["rate"]

    def _domain_specific_step(self):
        apply_readouts_and_forces(self, self.model_state)
```

Turn the memory into observable outputs or engine effects in `_domain_specific_step`, reading it through `self.model_state`.
The runtime carries independent copies in `State.latent` across prediction, resets and planning branches.
Execution tracking runs the same callback on real observations: the result is an estimate that inherits __ESTIMATE_ERRORS__, not measured truth.

<!-- section: physical_params -->
## Supplied physical parameter menu

The base simulator exposes these tunable quantities:

__PARAM_LIST__

Declare parameters you want to estimate in `AGENT_PARAM_SPECS`.
Names from this menu are connected to the supplied base's physical setters automatically.
For additional constants, implement their effect in your own hook, read them with `self.agent_param(name)`, and ensure changes survive state restoration.
Use full rollout validation to check that each fitted parameter affects the intended mechanism.
