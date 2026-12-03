"""Robot-frame 3D for the SO101 arm and its external camera: where the hand is, and where it is relative to the gaze.

Two pieces, plain numpy:
* forward kinematics of the SO101 follower (the chain of TheRobotStudio's `so101_new_calib.urdf`): arm joints in
  degrees -> the tool point in the robot base frame, in metres;
* a pinhole camera calibrated against that frame (`Calibration`, fitted by examples/so101/calibrate_camera.py): base
  point <-> pixel of the external RGB view.

`spatial_state` packs what the policy gets: the hand position (from the joints alone: the arm knows where its hand is
without seeing it), and the gaze offset - the shortest move that puts the hand on the line of sight through the centre
of the foveal box. The offset shrinks to the calibration error (~2 cm) when the hand reaches what the fovea looks at.
It uses no depth on purpose: placing the gaze point in 3D with the depth of the box was tried and was off by more
than 15 cm in a tenth of the cases (the arm in front of the target, translucent drawers); where along the line of
sight the target lies is left to the depth streams the model already has.

`encode_reach` / `decode_reach` go one step further, for a target whose pixel is measured (a locator on the client,
not the model): next to the usual joint deltas the action says where the commanded hand is relative to the line of
sight through that pixel, so every reach for the target ends at the same numbers wherever the target lies. Decoding
starts each chunk on the joint deltas and moves onto the anchored path over the steps that get executed: joint deltas
are the more accurate for the next few steps (they start from where the arm is; the anchored numbers are off by the
same 1-2 cm at every step), and the anchored path is the one that moves with the measured pixel. Without a measured
target the action is the usual joint delta.
"""

import dataclasses
import json
import pathlib

import numpy as np

SPATIAL_STATE_DIM = 7  # hand xyz, gaze offset xyz, has_gaze
REACH_STATE_DIM = 3  # the hand's offset from the line of sight to the target (camera x, y; metres), has_target
# A reach action: joint deltas of the three positioning joints | the commanded hand's offset from the line of sight
# (camera x, y) and its move along the optical axis (metres; zero without a target) | wrist flex and roll deltas,
# gripper.
REACH_ACTION_DIM = 9
# Decoding is fully on the anchored path from this step of the chunk on (the number of steps executed per query).
REACH_BLEND_STEPS = 8


def _transform(xyz, rpy) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    matrix[:3, 3] = xyz
    return matrix


# Joint origins of so101_new_calib.urdf, base -> shoulder_pan -> shoulder_lift -> elbow_flex -> wrist_flex ->
# wrist_roll; every joint turns about its local z axis.
_CHAIN = (
    _transform([0.0388353, 0.0, 0.0624], [3.14159, 0.0, -3.14159]),
    _transform([-0.0303992, -0.0182778, -0.0542], [-1.5708, -1.5708, 0.0]),
    _transform([-0.11257, -0.028, 0.0], [0.0, 0.0, 1.5708]),
    _transform([-0.1349, 0.0052, 0.0], [0.0, 0.0, -1.5708]),
    _transform([0.0, -0.0611, 0.0181], [1.5708, 0.0486795, 3.14159]),
)
# gripper_frame_link in the gripper link: the point between the jaw tips.
URDF_TOOL = (-0.0079, -0.000218121, -0.0981274)


def forward_kinematics(joints_rad: np.ndarray, tool: np.ndarray) -> np.ndarray:
    """[..., 5] URDF joint angles -> [..., 3] position of `tool` (a point in the gripper link) in the base frame."""
    joints_rad = np.asarray(joints_rad, np.float64)
    pose = np.broadcast_to(np.eye(4), (*joints_rad.shape[:-1], 4, 4))
    for j, origin in enumerate(_CHAIN):
        c, s = np.cos(joints_rad[..., j]), np.sin(joints_rad[..., j])
        turn = np.zeros((*joints_rad.shape[:-1], 4, 4))
        turn[..., 0, 0], turn[..., 0, 1], turn[..., 1, 0], turn[..., 1, 1] = c, -s, s, c
        turn[..., 2, 2] = turn[..., 3, 3] = 1.0
        pose = pose @ origin @ turn
    return pose[..., :3, :3] @ np.asarray(tool, np.float64) + pose[..., :3, 3]


@dataclasses.dataclass(frozen=True)
class Calibration:
    """Robot state -> URDF joints, and the camera in the base frame (x_cam = rotation @ x_base + translation)."""

    joint_sign: tuple[float, ...]
    joint_offset_deg: tuple[float, ...]
    tool: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], ...]
    translation: tuple[float, float, float]
    focal: float
    center: tuple[float, float]
    image_size: tuple[int, int]  # width, height of the view the pixels refer to

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Calibration":
        data = json.loads(pathlib.Path(path).read_text())
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: _freeze(v) for k, v in data.items() if k in fields})

    def hand(self, joints_deg: np.ndarray) -> np.ndarray:
        """[..., 5] arm joints as the robot reports them (degrees) -> [..., 3] tool point in the base frame (m)."""
        joints = np.asarray(joints_deg, np.float64)[..., :5] * np.asarray(self.joint_sign) + np.asarray(
            self.joint_offset_deg
        )
        return forward_kinematics(np.deg2rad(joints), np.asarray(self.tool))

    def project(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """[..., 3] base points -> ([..., 2] pixels, [...] depth along the optical axis)."""
        cam = np.asarray(point, np.float64) @ np.asarray(self.rotation).T + np.asarray(self.translation)
        return self.focal * cam[..., :2] / cam[..., 2:3] + np.asarray(self.center), cam[..., 2]

    def backproject(self, pixel: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """[..., 2] pixels and [...] metric depth along the optical axis -> [..., 3] base points."""
        pixel, depth = np.asarray(pixel, np.float64), np.asarray(depth, np.float64)
        cam = np.concatenate([(pixel - np.asarray(self.center)) / self.focal, np.ones_like(depth)[..., None]], -1)
        return (cam * depth[..., None] - np.asarray(self.translation)) @ np.asarray(self.rotation)

    def on_height(self, pixel: np.ndarray, height: float) -> np.ndarray:
        """The base point at z = `height` that the camera sees at `pixel`."""
        rotation = np.asarray(self.rotation)
        origin = -rotation.T @ np.asarray(self.translation)
        ray = rotation.T @ np.array([*(np.asarray(pixel, np.float64) - np.asarray(self.center)) / self.focal, 1.0])
        return origin + ray * (height - origin[2]) / ray[2]


def _freeze(value):
    return tuple(_freeze(v) for v in value) if isinstance(value, list) else value


def gaze_offset(calibration: Calibration, hand: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    """From `hand` (base frame) to the nearest point of the camera ray through `pixel` of the calibrated view."""
    rotation = np.asarray(calibration.rotation)
    origin = -rotation.T @ np.asarray(calibration.translation)
    ray = rotation.T @ np.array(
        [*(np.asarray(pixel, np.float64) - np.asarray(calibration.center)) / calibration.focal, 1.0]
    )
    ray /= np.linalg.norm(ray)
    return origin + ray * ((hand - origin) @ ray) - hand


def spatial_state(calibration: Calibration, joints_deg: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """[hand xyz, gaze offset xyz, has_gaze] in metres, float32.

    `box` is the foveal box, xyxy normalized to the calibrated view; without one (None, NaN, empty) there is no gaze:
    the offset is zero and the flag 0.
    """
    hand = calibration.hand(joints_deg)
    box = None if box is None else np.asarray(box, np.float64)
    has_gaze = (
        box is not None and box.shape == (4,) and bool(np.all(np.isfinite(box))) and box[2] > box[0] and box[3] > box[1]
    )
    offset = np.zeros(3)
    if has_gaze:
        width, height = calibration.image_size
        offset = gaze_offset(calibration, hand, [(box[0] + box[2]) / 2 * width, (box[1] + box[3]) / 2 * height])
    return np.concatenate([hand, offset, [float(has_gaze)]]).astype(np.float32)


def solve_arm(
    calibration: Calibration, hand: np.ndarray, joints_deg: np.ndarray, *, iterations: int = 30, tolerance: float = 1e-7
) -> np.ndarray:
    """Inverse of `Calibration.hand` for the three positioning joints (pan, lift, elbow).

    [..., 3] hand points (base frame, metres) and [..., 5] joints (degrees) -> [..., 5] joints whose hand is at
    `hand`: the wrist joints are those of `joints_deg`, and the search for the other three starts there (damped
    Gauss-Newton, so of the elbow-up and elbow-down answers it finds the one on that side). A point out of reach
    gives the nearest pose.
    """
    hand = np.asarray(hand, np.float64)
    joints = np.array(np.broadcast_to(np.asarray(joints_deg, np.float64)[..., :5], (*hand.shape[:-1], 5)))
    step = 1e-3  # degrees, for the numerical Jacobian
    for _ in range(iterations):
        error = hand - calibration.hand(joints)
        if np.max(np.abs(error), initial=0.0) < tolerance:
            break
        jacobian = np.empty((*hand.shape[:-1], 3, 3))
        for j in range(3):
            shifted = joints.copy()
            shifted[..., j] += step
            ahead = calibration.hand(shifted)
            shifted[..., j] -= 2 * step
            jacobian[..., j] = (ahead - calibration.hand(shifted)) / (2 * step)
        transposed = np.swapaxes(jacobian, -1, -2)
        normal = transposed @ jacobian + 1e-12 * np.eye(3)
        move = np.linalg.solve(normal, (transposed @ error[..., None]))[..., 0]
        joints[..., :3] += np.clip(move, -15.0, 15.0)
    return joints


def _camera(calibration: Calibration, joints_deg: np.ndarray) -> np.ndarray:
    """[..., 5] joints -> [..., 3] hand in the camera frame (x right, y down, z along the optical axis)."""
    return calibration.hand(joints_deg) @ np.asarray(calibration.rotation).T + np.asarray(calibration.translation)


def _sight(
    calibration: Calibration, target: np.ndarray | None, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """`target` ([..., 2], xy normalized to the calibrated view; None or NaN: no target) -> the slope of its line of
    sight ([..., 2]: camera x and y per metre of z; zero without a target) and whether there is one ([...])."""
    target = np.full((*shape, 2), np.nan) if target is None else np.asarray(target, np.float64)
    target = np.broadcast_to(target, (*shape, 2))
    has = np.all(np.isfinite(target), -1)
    pixel = np.where(has[..., None], target, 0.0) * np.asarray(calibration.image_size)
    slope = (pixel - np.asarray(calibration.center)) / calibration.focal
    return np.where(has[..., None], slope, 0.0), has


def reach_state(calibration: Calibration, joints_deg: np.ndarray, target: np.ndarray | None) -> np.ndarray:
    """[..., REACH_STATE_DIM] float32: how far the hand is from the line of sight to `target` (camera x and y,
    metres) and whether there is a target; zeros without one."""
    joints = np.asarray(joints_deg, np.float64)[..., :5]
    slope, has = _sight(calibration, target, joints.shape[:-1])
    hand = _camera(calibration, joints)
    offset = np.where(has[..., None], hand[..., :2] - hand[..., 2:] * slope, 0.0)
    return np.concatenate([offset, has[..., None]], -1).astype(np.float32)


def encode_reach(
    calibration: Calibration, joints_deg: np.ndarray, actions: np.ndarray, target: np.ndarray | None
) -> np.ndarray:
    """[..., 5+] current joints and [..., H, 6] absolute joint targets (five arm joints, gripper) -> [..., H,
    REACH_ACTION_DIM] reach actions: joint deltas, and where there is a `target` the same hand positions relative to
    the line of sight to it."""
    joints = np.asarray(joints_deg, np.float64)[..., None, :5]
    actions = np.asarray(actions, np.float64)
    slope, has = _sight(calibration, target, joints.shape[:-2])
    slope, has = slope[..., None, :], has[..., None, None]
    delta = actions[..., :5] - joints
    hand = _camera(calibration, actions[..., :5])
    reach = np.concatenate(
        [hand[..., :2] - hand[..., 2:] * slope, hand[..., 2:] - _camera(calibration, joints)[..., 2:]], -1
    )
    return np.concatenate([delta[..., :3], np.where(has, reach, 0.0), delta[..., 3:], actions[..., 5:6]], -1).astype(
        np.float32
    )


def decode_reach(
    calibration: Calibration,
    state: np.ndarray,
    reach: np.ndarray,
    *,
    blend_steps: int = REACH_BLEND_STEPS,
    homing: tuple[float, float] | None = None,
) -> np.ndarray:
    """Inverse of `encode_reach`. `state`: [..., 6 + REACH_STATE_DIM], the joints and gripper followed by
    `reach_state` (the line of sight is read back from it); `reach`: [..., H, REACH_ACTION_DIM+]. Returns [..., H, 6]
    absolute joint targets.

    With a target the hand goes from the path of the joint deltas (first step) onto the anchored path (step
    `blend_steps` and later), linearly in between, and the three positioning joints are solved for it. Both paths
    are the same for actions that come from `encode_reach`; for a model's they differ by its errors, and by how far
    the target is from where the model expects it.

    `homing` (near, far; metres) keeps the anchored path for the end of a reach: a step counts fully where the
    anchored hand is within `near` of the line of sight, not at all beyond `far`, linearly in between. A model's
    anchored offsets are as coarse as their range is wide, so far from the target the joint deltas are the better
    path, and near it the anchored one is."""
    state, reach = np.asarray(state, np.float64), np.asarray(reach, np.float64)
    joints = state[..., :5]
    has = state[..., 8] > 0.5
    actions = np.concatenate([joints[..., None, :] + reach[..., [0, 1, 2, 6, 7]], reach[..., 8:9]], -1)
    if np.any(has):
        now = _camera(calibration, joints)
        slope = (now[..., :2] - state[..., 6:8]) / now[..., 2:]
        depth = now[..., None, 2:] + reach[..., 5:6]
        camera = np.concatenate([reach[..., 3:5] + depth * slope[..., None, :], depth], -1)
        anchored = (camera - np.asarray(calibration.translation)) @ np.asarray(calibration.rotation)
        recalled = calibration.hand(actions[..., :5])
        weight = np.clip(np.arange(reach.shape[-2]) / max(blend_steps - 1, 1), 0.0, 1.0)[:, None]
        if homing is not None:
            near, far = homing
            away = np.linalg.norm(reach[..., 3:5], axis=-1, keepdims=True)
            weight = weight * np.clip((far - away) / max(far - near, 1e-9), 0.0, 1.0)
        solved = solve_arm(calibration, recalled + weight * (anchored - recalled), actions[..., :5])
        actions[..., :3] = np.where(has[..., None, None], solved[..., :3], actions[..., :3])
    return actions.astype(np.float32)
