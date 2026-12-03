"""Reach actions (foveavla.shared.spatial): exact inverse, and the decoded hand follows the measured target."""

import numpy as np

from foveavla.policies import so101_policy
from foveavla.shared import spatial

CALIBRATION = spatial.Calibration.load(so101_policy.LEFTARM_CALIBRATION)


def _chunk(rng, steps=16):
    """A pose inside the workspace of the left-arm tasks and a smooth chunk of joint targets from it."""
    state = np.array([5.0, -20.0, 25.0, 70.0, 0.0, 20.0]) + rng.uniform(-15, 15, 6)
    drift = np.cumsum(rng.uniform(-1.5, 1.5, (steps, 6)), 0)
    return state.astype(np.float32), (state + drift).astype(np.float32)


def _state(state, target):
    return np.concatenate([state, spatial.reach_state(CALIBRATION, state, target)])


def test_round_trip_with_and_without_a_target():
    rng = np.random.default_rng(0)
    for _ in range(20):
        state, actions = _chunk(rng)
        for target in (rng.uniform(0.2, 0.8, 2), None, np.full(2, np.nan)):
            reach = spatial.encode_reach(CALIBRATION, state, actions, target)
            assert reach.shape == (16, spatial.REACH_ACTION_DIM)
            has = target is not None and bool(np.all(np.isfinite(target)))
            assert np.any(reach[:, 3:6] != 0) if has else np.all(reach[:, 3:6] == 0)
            decoded = spatial.decode_reach(CALIBRATION, _state(state, target), reach)
            np.testing.assert_allclose(decoded, actions, atol=2e-3)


def test_batched_as_single():
    rng = np.random.default_rng(1)
    states, chunks = map(np.stack, zip(*[_chunk(rng) for _ in range(4)], strict=True))
    targets = np.array([[0.3, 0.4], [np.nan, np.nan], [0.6, 0.5], [0.5, 0.7]])
    reach = spatial.encode_reach(CALIBRATION, states, chunks, targets)
    full = np.concatenate([states, spatial.reach_state(CALIBRATION, states, targets)], -1)
    decoded = spatial.decode_reach(CALIBRATION, full, reach)
    for i in range(4):
        np.testing.assert_allclose(
            reach[i], spatial.encode_reach(CALIBRATION, states[i], chunks[i], targets[i]), atol=1e-6
        )
        np.testing.assert_allclose(decoded[i], chunks[i], atol=2e-3)


def test_decoded_hand_follows_the_target():
    """The same reach actions decoded against a target seen 30 px to the right: the chunk starts where it did and
    is 30 px to the right from step REACH_BLEND_STEPS on."""
    rng = np.random.default_rng(2)
    state, actions = _chunk(rng)
    width = CALIBRATION.image_size[0]
    target = np.array([0.45, 0.5])
    moved = target + [30 / width, 0]
    reach = spatial.encode_reach(CALIBRATION, state, actions, target)
    decoded = spatial.decode_reach(CALIBRATION, _state(state, moved), reach)
    before, _ = CALIBRATION.project(CALIBRATION.hand(actions[:, :5]))
    after, _ = CALIBRATION.project(CALIBRATION.hand(decoded[:, :5]))
    share = np.clip(np.arange(16) / (spatial.REACH_BLEND_STEPS - 1), 0, 1)[:, None]
    np.testing.assert_allclose(after - before, share * [30.0, 0.0], atol=0.3)
    np.testing.assert_allclose(decoded[:, 3:], actions[:, 3:], atol=1e-4)  # wrist and gripper are not touched


def test_without_a_target_the_anchored_part_is_ignored():
    rng = np.random.default_rng(3)
    state, actions = _chunk(rng)
    reach = spatial.encode_reach(CALIBRATION, state, actions, None)
    reach[:, 3:6] = rng.normal(size=(16, 3))
    np.testing.assert_allclose(spatial.decode_reach(CALIBRATION, _state(state, None), reach), actions, atol=1e-4)


def test_homing_follows_the_target_only_near_its_line_of_sight():
    """With `homing`, a step follows a moved target by how near the anchored hand is to the line of sight: fully
    within `near`, not at all beyond `far`."""
    rng = np.random.default_rng(4)
    state, actions = _chunk(rng)
    width = CALIBRATION.image_size[0]
    target = np.array([0.45, 0.5])
    reach = spatial.encode_reach(CALIBRATION, state, actions, target)
    away = np.linalg.norm(reach[:, 3:5], axis=-1)
    moved = _state(state, target + [30 / width, 0])
    before, _ = CALIBRATION.project(CALIBRATION.hand(actions[:, :5]))
    for near, far in ((away.max() + 0.01, away.max() + 0.02), (0.0, away.min() / 2), (away.min(), away.max())):
        decoded = spatial.decode_reach(CALIBRATION, moved, reach, homing=(near, far))
        after, _ = CALIBRATION.project(CALIBRATION.hand(decoded[:, :5]))
        share = np.clip(np.arange(16) / (spatial.REACH_BLEND_STEPS - 1), 0, 1) * np.clip(
            (far - away) / (far - near), 0, 1
        )
        np.testing.assert_allclose(after - before, share[:, None] * [30.0, 0.0], atol=0.3)
