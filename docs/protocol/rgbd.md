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

## What stays on the true state

The skills plan and run on the true state, and the evaluator judges the true state.
This is the same as in the feature setting.

## Noise

The feature noise (`continual_obs_noise_*`) does not apply.
The depth images have noise that grows with the square of the distance.
Some pixels at the edges of objects have no reading.

## Limits

- Only the Direct agent (`agent_continual_direct`) is supported.
  The other arms fit a model to object features, restore a scene from them, or read the scene assets.
  A run with another arm stops at once with an error.
- The skills must take no object, so the general skill library is needed.
- The reward model tool is left out, since it scores object features.
- Object names and type names still say what an object is, such as `domino_0:domino`.
