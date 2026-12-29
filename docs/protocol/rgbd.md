# RGB-D and segmentation observations

With `continual_rgbd_observation` the agent observes the scene through cameras.
It reads no object features and gets no object assets.
The flag is off by default, and nothing changes while it is off.

## What the agent reads

- The state names each object and gives it one feature, `mask_id`.
  The number marks that object's pixels in the mask images of every camera and every frame of a level.
- The robot keeps its own readings: hand pose, fingers, joint positions, and the wrist force and torque when that sensor is on.
- Each frame holds colour, depth and mask images from `continual_rgbd_num_cameras` fixed cameras, with their calibration.
  The masks are the simulator's own, so they are exact.
- `continual_rgbd_wrist_camera` adds one more camera, `wrist`, which moves with the hand and looks past the fingertips.
  It is on by default with the channel and has its own switch, so runs with and without it can be compared.
  Every frame stores the pose of each camera at that step.
- A frame is stored every `continual_rgbd_frame_stride` steps, when a skill ends, and when an episode starts.
  The recording keeps frames in `L<level>/rgbd/`, and the agent finds copies in `./rgbd/`.
- `./reference/rgbd_tools.py` loads a frame, turns masked depth pixels into world points, and fits a box to points.
- Renders are the colour images of the same cameras.
  The agent gets no other view.

The state no longer holds the command welds and the body speeds, because they are facts about the objects.

The prompt says that the state gives nothing about an object but its mask id, and that the agent estimates whatever features it finds useful.

## EMPIRIC: the agent's own perception

EMPIRIC (`agent_continual_from_assets`) fits a model to object states and restores a scene from them, so it needs `continual_rgbd_perception`.
The agent writes `./perception.py`, whose function `track(views, mask_ids, robot, previous)` turns one frame into a pose per object.
It can name more features of its own per type in `FEATURES`, such as a size, a colour or a level.

- The harness runs `track` over every recorded frame in order (`predicators/rgbd/perception.py`).
  The results are the agent's states, beside `mask_id`: the recordings, the belief, the fit and the rehearsals use them.
- A new version is tried on the first frame of the current episode.
  If it fails there it is refused, and the version before it stays in use.
  If it works, every recorded frame is read again.
- When `track` fails on a later frame, that frame keeps the features of the frame before it.
  The status that the agent reads counts these failures.
- The agent builds every body in `./simulator.py` itself, from what it measured.
  It gets the engine wrapper, the scene base and the camera tools, and no manifest or asset.
- Some win rules read facts that no pose gives, such as a burst balloon, the water in a jug, or a fan that is on.
  The prompt lists these facts for the domain, and the agent returns its own estimate of each one as a feature (`predicators/rgbd/rule_facts.py`).
  A rehearsal is judged on the values that the agent's model gives.
- The note about the model's memory perturbs the agent's tracks, never the true states.
- `continual_rgbd_pose_sigma` and `continual_rgbd_angle_sigma` are the pose errors that the fit and the belief assume.
  The agent's own features count as exact.

With `continual_rgbd_history` (off by default) `track` has a fifth argument, `history`:

- It holds the earlier steps of the episode: images, mask ids, robot readings, the action and its skill, and the results.
  It never holds a later step or a true object state.
- Each object has one more feature, `is_seen`, which the harness sets from the masks.
  It is 0 while the object's mask covers fewer than `continual_rgbd_unseen_pixels` pixels over all cameras and less than a tenth of the most it covered before in the episode.
  The agent's values then stay in the states for planning, and the loss, its scales and the check of a real step against its prediction leave them out.
- A file that reads an action is run a second time with all actions `None`.
  The status names each object in view whose values then differ by more than the assumed pose errors, or by more than 5% for other features.
  This doubles the tracking time of such a file.
- The prompt names OpenCV, SciPy, scikit-learn and PyTorch.

With `continual_rgbd_mean_colour` (off by default) every tracked object also has `mean_red`, `mean_green` and `mean_blue`, from 0 to 1.
The harness measures them over the object's pixels on an episode's first frame, and they stand for the whole episode.

With `continual_rgbd_scene_check` (off by default) the harness draws each new version of the agent's scene from the real cameras (`predicators/rgbd/scene_check.py`).
It compares the depths with the frame that opened the episode, lists the largest places where they differ, and adds a picture to the tool's result.
The robot is left out, and the heights of bodies that can move are not compared.
The check uses only the agent's own frame and scene, and nothing is refused because of it.

These settings are needed: `continual_rgbd_frame_stride: 1`, `scene_manifest_loader: false`, `continual_provide_scene_package: false` and `continual_provide_level_scenes: false`.
`scene_observed_sizes` can stay on, since the sizes are then the agent's own features.

## What stays on the true state

The skills plan and run on the true state, and the evaluator judges the true state.
This is the same as in the feature setting.

A rehearsal runs the skills and the win rule in the agent's model, whose states hold tracked poses.
`predicators/rgbd/true_scene.py` translates those states for them.
The first frame of each episode fixes how the agent's frame on an object lies to the true one.
After that the model's state alone decides the translated pose.
The agent sees only what a rehearsal reports: whether the skills ran and whether the plan won.

## Noise

The feature noise (`continual_obs_noise_*`) does not apply.
The depth images have noise that grows with the square of the distance.
Some pixels at the edges of objects have no reading.

## Limits

- Only the Direct agent (`agent_continual_direct`) and EMPIRIC (`agent_continual_from_assets`) are supported.
  A run with another arm stops at once with an error.
- A frame takes about 1.7 MB at 640 by 480 with four cameras, and the sandbox holds a second copy.
  EMPIRIC stores one for every step.
- Tracking six boxes takes about 0.2 seconds a frame on a laptop.
  On a busy pod with 16 cores a frame took 1.5 to 2 seconds, rendering included, and a changed `./perception.py` reads every frame again.
- A wrong pose on the first frame of an episode puts the same error in every translated pose of that episode.
- The box tracker loses an object that few pixels show, such as a domino that fell off the table.
- Agent runs of EMPIRIC have used Domino only.
  A scripted agent, with no model calls, has also run tracking, fit and rehearsal on Balloons, Boil, Fan and Bridge.
- In Fan the floor pieces differ in height by as little as 0.5 mm, and a rehearsal moves every tracked pose by the assumed error.
  A model that reads the floor from its noisy poses opens small steps that stop the ball.
  Keep fixed geometry in the agent's own features, which count as exact.
- An object that moves fast, or that few pixels show, can slip by several centimetres for a frame.
- The skills must take no object, so the general skill library is needed.
- The reward model tool is left out, since it scores object features.
- Object names and type names still say what an object is, such as `domino_0:domino`.
