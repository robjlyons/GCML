"""Tests for PongPixelEnv: frame stacking, action reduction, seed reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from gcml_pong.env import (
    ACTION_DOWN,
    ACTION_NOOP,
    ACTION_UP,
    PongPixelEnv,
    _preprocess_frame,
)

# Mark all env tests as requiring the atari environment.
pytestmark = pytest.mark.gym_env


@pytest.fixture(scope="module")
def env() -> PongPixelEnv:
    env = PongPixelEnv(
        env_id="ALE/Pong-v5",
        frame_size=84,
        frame_stack=4,
        clip_rewards=True,
        noop_max=5,
        seed=0,
    )
    yield env
    env.close()


def test_env_creation(env: PongPixelEnv) -> None:
    assert env is not None
    assert env.action_space.n == 3
    assert env.observation_space.shape == (84, 84, 4)


def test_reset_returns_stacked_uint8(env: PongPixelEnv) -> None:
    obs, info = env.reset(seed=42)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (84, 84, 4)
    assert obs.dtype == np.uint8
    assert obs.min() >= 0 and obs.max() <= 255
    assert isinstance(info, dict)


def test_step_returns_valid_shapes_and_actions(env: PongPixelEnv) -> None:
    env.reset(seed=1)
    for action in (ACTION_NOOP, ACTION_UP, ACTION_DOWN):
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (84, 84, 4)
        assert obs.dtype == np.uint8
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)


def test_frame_stack_changes_over_time(env: PongPixelEnv) -> None:
    env.reset(seed=7)
    obs0 = env.reset(seed=7)[0]
    # Step many frames; the newest slice must differ from the previous one
    # eventually as the served ball and paddle move. The Pong serve takes a
    # number of frames before visible motion begins, so loop generously.
    obs_prev = obs0.copy()
    changed = False
    for _ in range(200):
        obs, _, _, _, _ = env.step(ACTION_NOOP)
        if not np.array_equal(obs[..., -1], obs_prev[..., -1]):
            changed = True
            break
        obs_prev = obs.copy()
    # The stack should update as the game progresses (ball/paddle move).
    assert changed


def test_reward_clipping(env: PongPixelEnv) -> None:
    env.reset(seed=0)
    rewards = []
    terminated = False
    truncated = False
    for _ in range(200):
        obs, reward, terminated, truncated, _ = env.step(ACTION_NOOP)
        rewards.append(reward)
        if terminated or truncated:
            break
    assert all(-1.0 <= r <= 1.0 for r in rewards)


def test_action_mapping() -> None:
    """Reduced actions map to ALE/Pong-v5 gym indices: NOOP, LEFT(up), RIGHT(down)."""
    assert PongPixelEnv.action_map(ACTION_NOOP) == 0
    assert PongPixelEnv.action_map(ACTION_UP) == 3   # LEFT  -> paddle up
    assert PongPixelEnv.action_map(ACTION_DOWN) == 2  # RIGHT -> paddle down


def test_seed_reproducibility() -> None:
    e1 = PongPixelEnv(seed=123, noop_max=0)
    e2 = PongPixelEnv(seed=123, noop_max=0)
    try:
        o1, _ = e1.reset(seed=123)
        o2, _ = e2.reset(seed=123)
        assert np.array_equal(o1, o2)

        for _ in range(5):
            a1, a2 = ACTION_UP, ACTION_UP
            o1, _, _, _, _ = e1.step(a1)
            o2, _, _, _, _ = e2.step(a2)
            assert np.array_equal(o1, o2)
    finally:
        e1.close()
        e2.close()


def test_preprocess_frame_shape() -> None:
    rgb = np.random.randint(0, 256, size=(210, 160, 3), dtype=np.uint8)
    gray = _preprocess_frame(rgb, size=84)
    assert gray.shape == (84, 84)
    assert gray.dtype == np.uint8