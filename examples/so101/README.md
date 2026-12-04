# FoveaVLA on SO101 (drawer + red block)

These scripts port FoveaVLA-Single to one SO101 left-arm task,
[`hungho77/so101-left_arm_task_drawer_placing_red_squre_block`](https://huggingface.co/datasets/hungho77/so101-left_arm_task_drawer_placing_red_squre_block)
(LeRobot v3.0, 57 episodes, 30 fps, cameras `top`, `wrist` and `top_depth`). They also cover the two π0.5 baselines
the port is compared against. Checkpoints, eval outputs and the interaction boxes are on
[`twanghcmut/foveavla-so101-drawer-red-block`](https://huggingface.co/twanghcmut/foveavla-so101-drawer-red-block).

| run | config | repo | held-out MAE |
|---|---|---|---|
| A: π0.5, top + wrist | `pi05_so101_drawer_top_wrist` | [hungho77/openpi](https://github.com/hungho77/openpi) | 2.69 |
| B: π0.5, top only | `pi05_so101_drawer_top` | hungho77/openpi | 3.22 |
| C: FoveaVLA-Single, JAX | `foveavla_so101_single` | this repo | 3.39 |
| C': FoveaVLA-Single, PyTorch fp32 | `foveavla_so101_single` | this repo | 3.37 |

All four start from `pi05_base` and train at batch 32 for 20k steps. They hold out episodes 2, 15, 17, 28, 34 and 44
(`SO101_HELDOUT_EPISODES`) and skip 5 and 24, whose gripper never moves.

## Files

| file | step |
|---|---|
| `label_boxes.py` | Qwen3-VL-8B boxes (arm base, gripper, cube, drawer) on every 3rd top frame |
| `qa_sheet.py` | contact sheet of the raw labels |
| `build_boxes.py` | cleans the tracks, derives the phases (pull, pick, place, push) from the gripper joint, writes the per-frame interaction box |
| `qa_final.py` | contact sheet of the interaction boxes and the foveal crops they give |
| `build_store.py` | 224×224 store: letterboxed top, foveal crop, wrist, metric depth and its validity, plus `meta.parquet` |
| `calibrate_camera.py` | arm-to-camera calibration from the recorded episodes, for the spatial state (below) |
| `eval_foveavla.py` | open-loop eval of C/C' on the held-out episodes, with crops from the model's own boxes (`self`) or the labels (`gt`) |
| `packages/foveavla-client/.../gaze.py` | `GazeController` and locators for a gaze model (below): the box a client crops its next foveal image with |
| `eval_pi05.py` | the same eval for A/B |
| `check_pt_policy.py` | JAX vs PyTorch policy on one frame with the same noise |

## Pipeline

Run from the repo root:

```bash
export PYTHONPATH=src:packages/foveavla-client/src:examples/so101
export DATA=/path/to/hungho77/so101-left_arm_task_drawer_placing_red_squre_block
export FOVEAVLA_SO101_STORE=/path/to/foveavla_store  # read by foveavla_so101_single
export FOVEAVLA_BASE_CHECKPOINT=$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_base
```

This reproduction ran the scripts with the openpi virtualenv (JAX, PyTorch, `av`, `pandas`, `transformers` for
Qwen3-VL) and the `PYTHONPATH` above.

**1. Interaction boxes.** You can skip this step by downloading the built boxes from `code/so101_port/boxes/` of the
HF repo into `examples/so101/boxes/`. To rebuild them:

```bash
python examples/so101/label_boxes.py --root $DATA --out labels_raw   # resumable: skips finished episodes
python examples/so101/qa_sheet.py $DATA labels_raw qa_raw.jpg 20
python examples/so101/build_boxes.py --root $DATA --labels labels_raw --out examples/so101/boxes
python examples/so101/qa_final.py $DATA examples/so101/boxes qa_0_1_10.jpg 0,1,10 8
```

Check the QA sheets before you build the store. The phase split and the box cleaning are heuristics tuned on this
task, so `examples/so101/boxes/summary.csv` lists any episode that has no holding segment.

**2. Store.**

```bash
python examples/so101/build_store.py --root $DATA --boxes examples/so101/boxes --out $FOVEAVLA_SO101_STORE --workers 6
```

**3. C (JAX) and C' (PyTorch).**

```bash
python scripts/compute_norm_stats.py --config-name foveavla_so101_single
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/train.py foveavla_so101_single --exp-name=so101_bs32_20k \
    --no-wandb-enabled
python scripts/train_pytorch.py foveavla_so101_single --exp-name so101_bs32_20k_pt --no-wandb-enabled \
    --pytorch-weight-path /path/to/pi05_base_pytorch     # float32, 4 x 8 accumulated (docs/pytorch_training.md)
```

**4. A and B.** Run these in a checkout of [hungho77/openpi](https://github.com/hungho77/openpi) `main`, with
`SO101_DRAWER_STORE` set to the same store:

```bash
python scripts/compute_norm_stats.py --config-name pi05_so101_drawer_top_wrist   # and pi05_so101_drawer_top
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/train.py pi05_so101_drawer_top_wrist --exp-name=so101_bs32_20k \
    --no-wandb-enabled
```

**5. Eval.** Each eval queries every 8 frames and reports action-chunk MAE against the recorded absolute actions. For C
and C', it also reports the IoU of the predicted future box.

```bash
python examples/so101/eval_foveavla.py --root $DATA --boxes examples/so101/boxes \
    --checkpoint checkpoints/foveavla_so101_single/so101_bs32_20k/19999 --out eval/C
# in the openpi checkout:
python /path/to/FoveaVLA/examples/so101/eval_pi05.py --config pi05_so101_drawer_top_wrist \
    --checkpoint checkpoints/pi05_so101_drawer_top_wrist/so101_bs32_20k/19999 --store $SO101_DRAWER_STORE --out eval/A
```

The eval runs on 6 held-out episodes of one task. It measures action error, not task success.

## Three tasks in one model

`foveavla_so101_task3` trains one FoveaVLA-Single on the merged left-arm dataset `hungho77/so101-left-arm-task3`
(LeRobot v3.0, 159 episodes, 133,763 frames, cameras `top`, `wrist` and `top_depth`). Each frame is prompted with its
own task:

| episodes | task | phases → interaction box |
|---|---|---|
| 0–50 | red cube out of the steel pot into the orange hollow cube | pick: gripper + pot (the cube is inside it) → place: gripper + cube + target → retreat: gripper + target |
| 51–107 | the drawer/red-block task above (identical frames) | pull → pick → place → push, unchanged |
| 108–158 | open the drawer, stack the red cube on the blue cube | pull: gripper + drawer → pick: gripper + cube → place: gripper + cube + target → retreat: gripper + target |

`label_boxes.py` picks the objects to ask for from each episode's task string, and `build_boxes.py` picks the phases
and roles from the task recorded in the label file. The drawer prompt and drawer boxes are unchanged, so the
drawer labels can be copied over with episode index + 51 instead of labeling them again. The pot and target never
move on their own, so each episode uses its median box for them. The recipe follows the π0.5 run on the same data
(`pi05_so101_leftarm_task3` in hungho77/openpi): batch 128, 6,000 steps, cosine decay over the run, PyTorch float32
on one 80GB GPU as 16 micro-batches of 8. It trains on every episode except 56 and 75, the two drawer episodes whose
gripper never moves.

Labeling needs `transformers>=4.57` (Qwen3-VL), which the openpi environment does not have. Use a separate venv with
torch, transformers, av, pandas<3 and pyarrow<20 for it.

```bash
export DATA=/path/to/hungho77/so101-left-arm-task3
export FOVEAVLA_SO101_TASK3_STORE=/path/to/foveavla_store_task3
python examples/so101/label_boxes.py --root $DATA --out labels_task3 --episodes 0-50,108-158
python examples/so101/build_boxes.py --root $DATA --labels labels_task3 --out boxes_task3
python examples/so101/qa_final.py $DATA boxes_task3 qa_pot.jpg 0,17,34,50 8
python examples/so101/build_store.py --root $DATA --boxes boxes_task3 --out $FOVEAVLA_SO101_TASK3_STORE \
    --key-prefix so101_task3 --no-wrist
python scripts/compute_norm_stats.py --config-name foveavla_so101_task3
python scripts/train_pytorch.py foveavla_so101_task3 --exp-name task3_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
```

### Subtask-focused boxes

The union boxes above jump in size (they stretch with the hand-to-object distance) and 15–19% of the frames have no box,
mostly because a gripper label was dropped. `build_focus_boxes.py` builds the boxes differently: every subtask looks at
one target with a fixed window that does not include the gripper (100 px of the 640×360 view for a cube, 120 px for a
drawer focus, 125 px for the pot; `build_store.py` crops 1.5× that). At a subtask boundary the window moves to the next
target over 30 frames, eased, starting at the boundary, so a grasp or release is finished before the eye leaves it
(`--saccade 1`: it is on the next target from the first frame of the subtask, see the reach model below).

| task | subtask → focus |
|---|---|
| pot | pick → pot · place, retreat → orange hollow cube |
| stack | pull → drawer handle · pick → red cube · place, retreat → blue cube |
| drawer | pull → drawer handle · pick → red cube · place → where the cube ends up in the drawer · push → drawer front |

Where each focus comes from:

- **Red and blue cube**: colour (`color_track.py`). More precise than a detector and it sees the cube inside the
  translucent drawer. Clusters much smaller than the cube are ignored (the arm's red servo wires, a blue sticker).
- **Pot, orange cube**: LocateAnything-3B (`detect_objects.py`, every 5th frame, median per episode).
- **Drawer handle and drawer front**: where the gripper tip is while the arm pulls / pushes. The tip pixel is a
  quadratic ridge fit from the five arm joints, trained on the moments where it is known: on the cube at the grasp, on
  the target at the release, and on the cube's colour while it is carried (~15 px median error on held-out episodes at
  grasp / release poses, ~23 px in transit). This is the weakest focus: there is no direct evidence for the handle.
- **Subtask boundaries**: robot state. Grasp and release from the gripper, pull → pick from the closed-jaw segment
  (stack) or from the arm leaving for the grasp pose (drawer).

In the pot task the top camera does not see the cube inside the pot in about half of the episodes (the arm starts
above it), so the top-only model cannot learn that grasp; train drawer + stack without it.

```bash
python examples/so101/detect_objects.py --root $DATA --tasks labels_task3 --out det_task3 \
    --eagle /path/to/Eagle/Embodied --model /path/to/LocateAnything-3B        # needs transformers 4.57, peft, decord
python examples/so101/color_track.py --root $DATA --out color_task3
python examples/so101/build_focus_boxes.py --root $DATA --labels labels_task3 --det det_task3 --color color_task3 \
    --out boxes_focus
python examples/so101/qa_video.py $DATA boxes_focus qa_focus 0,51,108
```

### Two tasks, held-out episodes

`foveavla_so101_task2` trains drawer + stack only (episodes 51–158) on a store built from the focus boxes, with the
recipe above. It holds out five episodes per task (`SO101_TASK2_HELDOUT_EPISODES`: 66, 68, 80, 86, 96 and 132, 139,
146, 152, 158) and skips 56, 75 and 136 (no grasp), which leaves 95 training episodes. The store still holds all 159
episodes; the config picks the ones to train on.

```bash
export FOVEAVLA_SO101_TASK2_STORE=/path/to/foveavla_store_focus
python examples/so101/build_store.py --root $DATA --boxes boxes_focus --out $FOVEAVLA_SO101_TASK2_STORE \
    --key-prefix so101_task3 --no-wrist
python scripts/compute_norm_stats.py --config-name foveavla_so101_task2
python scripts/train_pytorch.py foveavla_so101_task2 --exp-name task2_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py --root $DATA --boxes boxes_focus --config foveavla_so101_task2 \
    --checkpoint checkpoints/foveavla_so101_task2/task2_bs128_6k/5999 --out eval/task2 \
    --episodes 66 68 80 86 96 132 139 146 152 158 --steps 400
```

### Motion stream

A single frame does not say whether the arm is moving, which way, or how long it has been still, and the open-loop
error of the focus-box model sits at those moments (the start of a motion, closing and opening the gripper).
`foveavla_so101_task2_motion` adds a third visual stream for it, modelled on the rods of the eye: wide, coarse,
colour-blind, sensitive to change.

- **Motion image** (`foveavla.shared.motion`): signed luminance difference between the letterboxed top view and the
  same view a few frames earlier, 3×3 blurred, differences under 4 grey levels set to zero (static frames differ by
  up to ~6 before that, a moving arm by 50–110). Grey means still.
- **Tokens**: the shared SigLIP encodes it; the model keeps the 10 patch rows with image content and mean-pools 2×2,
  so the stream costs 40 prefix tokens (the other four streams take 1,024). No parameters are added, and
  `pi05_base` loads unchanged. PyTorch model only.
- **Training**: the lag is drawn per sample from 4–16 frames (the dataset computes the image from the stored full
  views, so the store is the one above). The stream is dropped in 25% of the samples, which keeps the model usable
  without it and limits the "keep doing what you were doing" shortcut that history inputs invite.
- **Inference**: `SO101MotionInputs` builds the image from the full view of the previous `infer` call, so a client
  that replans every 4–16 frames needs no change. The first call, a call more than 3 s after the last one, or a
  sample with `"reset": True` sees a still image. A client can instead send `observation/exterior_image_1_left_prev`
  or a ready `observation/motion_image`; `observation/motion_image_mask: False` hides the stream.

```bash
python scripts/train_pytorch.py foveavla_so101_task2_motion --exp-name task2_motion_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py ... --config foveavla_so101_task2_motion [--motion off] [--motion-lag 8]
```

### Spatial state

The arm knows where its hand is without looking at it; the model so far gets six joint angles and has to learn the
kinematics and the camera geometry from 95 episodes. `foveavla_so101_task2_spatial` gives it the result directly, as
seven more numbers in the discrete state of the prompt (`foveavla.shared.spatial`):

- **Hand position** (3): the point between the jaw tips in the robot base frame, in metres, by forward kinematics
  of the SO101 URDF chain.
- **Gaze offset** (3): the shortest move that puts the hand on the line of sight through the centre of the foveal
  crop, in the same frame. Its length is 10 cm three seconds before a grasp, 4.8 cm two seconds before, 2.0 cm one
  second before and 1.7 cm at the grasp (medians over 105 grasps; 0.5-3.4 cm at the grasp). At a release it is
  3.2 cm on the blue cube and 4.7 cm over the drawer, where the cube is dropped from above.
- **Has gaze** (1): 0 when the crop is the whole view.

No model change and no new parameters; the state stays within the 32 padded dimensions and the prompt within its
200 tokens (98 used). The norm stats are computed for this config (13 state dimensions).

- **Calibration** (`calibrate_camera.py`, result in `src/foveavla/policies/so101_leftarm_calibration.json`): no
  target, only the episodes. The table plane in the depth background fixes the camera's roll, pitch and height; the
  pixels of the carried cube and 3D anchors at the grasps and releases fix the rest (base pose on the table, joint
  zero offsets, tool point, focal length). On the held-out episodes the tool point lands 13 px (median, 640x360)
  from the carried cube and 2.9 cm from the anchors. Redo it when the camera or the arm base moves.
- **No depth in the gaze offset**: placing the gaze point in 3D with the depth under the box was tried and was more
  than 15 cm off in a tenth of the frames (the arm in front of the target, depth through the translucent drawers,
  depth and colour images a few pixels apart on near objects). The offset therefore says how far the hand is from
  the line of sight, not where on that line the target is; the depth streams carry that.
- **Training**: the dataset passes the region of the full view that each stored crop shows
  (`observation/foveal_region`); jittered crops are off the labelled box as a mispredicted box would be. The gaze
  is hidden where the crop is the whole view (12%) and in a further 15% of the samples.
- **Inference**: `SO101SpatialInputs` needs the joints and the region the client's crop shows. A client that crops
  with `image_tools.extract_foveal_crop_direct` around the last valid box the policy returned needs no change: the
  policy remembers that box (`BoxMemory`; forgotten after 3 s without a query or on `"reset": True`). A client can
  send `observation/foveal_region` instead; `observation/gaze_mask: False` hides the gaze.

```bash
python examples/so101/calibrate_camera.py --store $FOVEAVLA_SO101_TASK2_STORE --color color --boxes boxes_focus \
    --out src/foveavla/policies/so101_leftarm_calibration.json --heldout 66 68 80 86 96 132 139 146 152 158
python scripts/compute_norm_stats.py --config-name foveavla_so101_task2_spatial
python scripts/train_pytorch.py foveavla_so101_task2_spatial --exp-name task2_spatial_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py ... --config foveavla_so101_task2_spatial [--gaze off]
```

### Gaze model

On the held-out episodes the box of `foveavla_so101_task2` is recalled, not measured: 98% of its predicted boxes lie
within 3 px of the box of some training episode (22% of the labels do), 19 px off the label (median centre error, 120
px window; 50 px when picking the cube in the drawer task). Each training episode has one fixed box per subtask, so
there are only about fifty answers per task and subtask to choose from, and holding the current box would score an
IoU of 0.96 where the model scores 0.61. Recalling is a fair first guess; it has to be corrected against what is
seen, and then held. `foveavla_so101_task2_gaze` and `foveavla_client.gaze` do that in four steps:

1. **What** - the model names the focus of the subtask at t+8, an index into `so101_policy.FOCI` (drawer handle, red
   cube, blue cube, place in the drawer, drawer front, ...).
2. **Recall** - the future box in the full view, as before. Coarse.
3. **Correct** - the same box in the frame of the foveal crop the model was shown (the *foveal box*). The target is
   several times larger there than in the full view, and 45% of the training crops are jittered, each frame by its
   own offset, so this output cannot be recalled per episode: it has to be read off the crop. Where a locator
   exists for the focus (the two cubes: `gaze.RED`, `gaze.BLUE`, a colour threshold on the native frame), the client
   uses that instead.
4. **Hold** - `GazeController` (client side, where the native-resolution frame is) starts a fixation when the focus
   changes or the recall box moves away for two queries in a row, takes the median of the measurements since then as
   the gaze, and locks it once three agree; a locked gaze ignores measurements more than 15 px away (the cube being
   carried off, the hand in front of it). A measurement farther than half a foveal crop (90 px) from the recall box
   is not trusted - except that a locator which finds nothing there looks for the target in the whole view (for the
   cubes: the largest blob of the colour of at least 300 px): the recall box is where the target was in training
   episodes, and a target that is somewhere else is still the thing to look at.
   With `glide=3.75` the box moves to a measured target over that many queries, as the windows of the training
   labels do (30 frames), instead of at once; `measured` is not delayed.

The three outputs are three groups of four location tokens (`future_bbox_count=3`; the focus is the box
`[k/16, 1/4, (k+1)/16, 3/4]`), so the model code, the parameters and `pi05_base` are unchanged; the box loss weight
is tripled to keep the weight of each token. The policy returns `future_interaction_box` (the recall box, so a client
without a controller works as before), `focus`, `focus_name`, `foveal_box` and their `_valid` flags.

The focus labels come from the focus boxes: `build_store.py` writes `future_focus` (`--add-focus` adds it to an
existing store without rendering). Fed with the recorded boxes of `foveavla_so101_task2` on the held-out episodes
(focus looked up from the nearest training fixation, colour locators, no foveal box), the controller brings the
gaze to 0.3-1 px of the label on the two cubes (from 8-50 px) and the mean jump between queries inside a fixation
from 6.9 to 3.0 px. The handle, the drawer front and the place in the drawer have no locator - their labels are
where the hand will be - and are left to the foveal box.

```bash
python examples/so101/build_store.py --root $DATA --boxes boxes_focus --out $FOVEAVLA_SO101_TASK2_STORE --add-focus
cp -r assets/foveavla_so101_task2 assets/foveavla_so101_task2_gaze   # same state and actions: same norm stats
python scripts/train_pytorch.py foveavla_so101_task2_gaze --exp-name task2_gaze_bs128_2k --num-train-steps 2001 \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py ... --config foveavla_so101_task2_gaze --modes self,gt,shift \
    [--locators off] [--foveal-box off]
```

On the robot:

```python
from foveavla_client import gaze, image_tools
controller = gaze.GazeController({1: gaze.RED, 2: gaze.BLUE})   # indices of "red cube", "blue cube" in FOCI
box, region = None, None                                        # controller.reset() at the start of an episode
...
crop = frame_224 if box is None else image_tools.extract_foveal_crop_direct(frame, box)
out = policy.infer({..., "observation/foveal_image": crop})
foveal = out["foveal_box"] if out["foveal_box_valid"] else None
box = controller.update(frame, int(out["focus"]), out["future_interaction_box"], foveal, region)
h, w = frame.shape[:2]
region = None if box is None else (
    np.array(image_tools.resolve_foveal_crop_direct_bbox((h, w), box), np.float32) / [w, h, w, h])
```

### Reach model

The actions of the models above do not depend on where the target is seen. Moving the blue cube by 30 px in the
image and the depth while the hand carries the red cube to it (stack task, 5 held-out episodes, 24 edits) moves the
end of the predicted chunk of `foveavla_so101_task2` by 0.07 of the shift: the hand goes where the cube was in the
training episodes. `foveavla_so101_task2_reach` ties the action to the target the client measures:

- **Outputs**: the focus and the recall box (`future_bbox_count=2`, no foveal box; the box loss weight is doubled).
  The client locates the target (`GazeController.measured`) and sends it as `observation/gaze_point` (xy normalized
  to the view; NaN or absent: no target).
- **State** (9): joints, gripper, then how far the hand is from the line of sight to the target (camera x and y,
  metres) and whether there is a target (`spatial.reach_state`).
- **Actions** (9): joint deltas of pan, lift and elbow | the commanded hand relative to the line of sight (camera x,
  y) and its move along the optical axis (metres; zero without a target) | wrist deltas, gripper
  (`spatial.encode_reach`). Training hides the target for 15% of the samples that have one, so the model also works
  without it (`--reach off`).
- **Decoding** (`spatial.decode_reach`, in `SO101ReachActions`): the chunk starts on the joint deltas and goes onto
  the anchored hand path within the 8 executed steps; pan, lift and elbow are solved for it. The anchored path counts
  only near the target (`reach_homing=(0.10, 0.20)`: fully within 0.10 m of the line of sight, not beyond 0.20 m).
  A model's anchored offsets are as coarse as their range is wide (0.33 m in camera x): on held-out episodes they
  beat the joint deltas within 60 mm of the line of sight (hand error 10.9 against 13.4 mm) and lose beyond 120 mm
  (23.9 against 17.9 mm).

The labels are the store's `gaze_point` (`build_store.py --add-focus`; the two cubes, 24% of the frames; the handle,
the drawer front and the place in the drawer have no locator). The state and the actions differ from the baseline's,
so the norm stats are computed for this config.

```bash
python examples/so101/build_store.py --root $DATA --boxes boxes_focus --out $FOVEAVLA_SO101_TASK2_STORE --add-focus
python scripts/compute_norm_stats.py --config-name foveavla_so101_task2_reach
python scripts/train_pytorch.py foveavla_so101_task2_reach --exp-name task2_reach_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py ... --config foveavla_so101_task2_reach --modes self,gt \
    [--reach off] [--homing 0.06,0.12]
```

Checkpoint 5999 against checkpoint 5999 of `foveavla_so101_task2` on the 10 held-out episodes (1,131 queries; crops
and target from the labels; hand error over the 8 executed steps; differences are per-episode means ± standard
error):

| | task2 | task2_reach | difference |
|---|---|---|---|
| End of the chunk follows a cube moved by 30 px | 0.07 | 0.66 (0.08 with the target hidden) | |
| Hand error, 375 queries with a measured target (mm) | 12.8 | 11.9 | -1.24 ± 0.44 |
| the same at the end of the chunk (mm) | 21.8 | 20.1 | -2.2 ± 0.9 |
| Hand error, all queries (mm) | 12.6 | 12.3 | -0.24 ± 0.21 |
| Hand error within 30 frames before a grasp or release (mm) | 7.6 | 7.1 | -0.5 ± 0.8 |
| Executed-8 joint MAE, all queries (deg) | 1.91 | 1.97 | +0.06 ± 0.03 |

The homing distances were found on 6 of the 10 held-out episodes; on the other 4 the hand error with a measured
target falls by 0.9 mm.

With the model's own gaze and the colour locators (`self`) the target is measured on 94% of the cube queries, 0.3-0.7
px from the label - and the client has to move its box the way the training windows moved. Those go to the next
target over 30 frames, so in training a foveal image of the target means that the hand is nearly there; a
`GazeController` puts the box on a measured target at once, and at the first query of a reach for the blue cube the
hand error is then about 50 mm (about 10 mm with the crops of the labels). `glide=3.75` (30 frames in queries)
removes that. Same action noise per query in every run (`--noise-seed 0`), differences to `foveavla_so101_task2` in
mm, per-episode mean ± standard error:

| `self`, hand error against task2 (mm) | `search=False` | whole-view search | search, `glide=3.75` |
|---|---|---|---|
| First query after the focus went to a cube (15) | +0.1 ± 1.1 | +7.9 ± 3.0 | +0.1 ± 0.9 |
| Queries with a target label (375) | +0.0 ± 0.7 | +0.0 ± 0.5 | -0.3 ± 0.6 |
| All queries (1,131; task2: 12.7) | +0.1 ± 0.3 | +0.1 ± 0.2 | -0.0 ± 0.2 |

Open points: on the queries without a measured target (two thirds) the joint MAE is 0.07° higher than the
baseline's; in the first second of a reach for a cube the model is still 2-3 mm worse than the baseline with its own
gaze; and that the hand follows a displaced target is shown by editing images, not yet on the robot.

`foveavla_so101_task2_saccade` is the same model trained on windows that are on the next target from the first frame
of a subtask (`build_focus_boxes.py --saccade 1`, a store of its own; states, actions and target labels are those of
the reach config, so are the norm stats): the eye is on the target before the hand leaves for it, which is what the
controller does without `glide`.

```bash
python examples/so101/build_focus_boxes.py ... --saccade 1 --out boxes_focus5
python examples/so101/build_store.py --root $DATA --boxes boxes_focus5 --out $FOVEAVLA_SO101_TASK2_SACCADE_STORE \
    --key-prefix so101_task3 --no-wrist
cp -r assets/foveavla_so101_task2_reach assets/foveavla_so101_task2_saccade
python scripts/train_pytorch.py foveavla_so101_task2_saccade --exp-name task2_saccade_bs128_6k \
    --pytorch-weight-path /path/to/pi05_base_pytorch --no-wandb-enabled
python examples/so101/eval_foveavla.py ... --boxes boxes_focus5 --config foveavla_so101_task2_saccade --noise-seed 0
```

Result (6,000 steps, same 10 held-out episodes, same action noise per query): no gain, and a loss where the gain was
expected. Hand error against `foveavla_so101_task2_reach` with `glide=3.75` in mm (`self`; with the crops of the
labels the numbers are the same within the errors):

| `foveavla_so101_task2_saccade` against the reach model | hand error (mm) |
|---|---|
| First query after the focus went to a cube (15) | +7.5 ± 3.6 |
| First query after the focus went to another target (10) | +7.8 ± 4.8 |
| Queries with a target label (375) | +0.4 ± 0.3 |
| All queries (1,131) | +0.1 ± 0.2 |

A window that jumps at the boundary no longer shows the hand finishing the grasp or release, and no longer tells
how long ago the subtask began, as a window that moves for 30 frames does. The cube-shift test is unchanged (0.69 ±
0.04 of the shift against 0.66 ± 0.03). Use `foveavla_so101_task2_reach` with `glide=3.75`.

On the robot (the focus indices are those of `so101_policy.FOCI`):

```python
from foveavla_client import gaze, image_tools
# glide=3.75 for foveavla_so101_task2_reach (windows that move for 30 frames); none for ..._saccade
controller = gaze.GazeController({1: gaze.RED, 2: gaze.BLUE}, use_foveal_box=False, glide=3.75)
box = None                                                      # controller.reset() at the start of an episode
...
crop = frame_224 if box is None else image_tools.extract_foveal_crop_direct(frame, box)
point = controller.measured                                     # where the target was measured at the last query
out = policy.infer({..., "observation/foveal_image": crop,
                    "observation/gaze_point": np.full(2, np.nan, np.float32) if point is None else point})
box = controller.update(frame, int(out["focus"]), out["future_interaction_box"])
actions = out["actions"]                                        # absolute joint targets; execute the first 8
```
