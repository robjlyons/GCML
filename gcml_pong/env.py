"""Pixel-only Pong environment wrapper.

Wraps Gymnasium ``ALE/Pong-v5`` to produce stacked 84x84 grayscale uint8
frames with a reduced action space (Noop / Up / Down). No ALE RAM is accessed;
everything is derived from pixel frames.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# Import ale_py eagerly so it registers the ALE/{Game}-v5 environments with
# gymnasium (needed when the plugin entry-point discovery is unavailable).
import ale_py  # noqa: F401
import gymnasium as gym
from gymnasium import spaces

# Action indices in the reduced space
ACTION_NOOP = 0
ACTION_UP = 1
ACTION_DOWN = 2

# Map reduced action -> gymnasium ALE/Pong-v5 action index.
# With `full_action_space=False`, the env action space is Discrete(6) whose
# indices correspond to the minimal action set:
#   0 = NOOP, 1 = FIRE, 2 = RIGHT, 3 = LEFT, 4 = RIGHTFIRE, 5 = LEFTFIRE
# In Pong, RIGHT moves the right (agent) paddle DOWN and LEFT moves it UP.
_REDUCED_TO_ALE = {
    ACTION_NOOP: 0,  # NOOP
    ACTION_UP: 3,  # LEFT  -> right paddle up
    ACTION_DOWN: 2,  # RIGHT -> right paddle down
}
_ALE_TO_REDUCED = {v: k for k, v in _REDUCED_TO_ALE.items()}


def _preprocess_frame(frame: np.ndarray, size: int = 84) -> np.ndarray:
    """Convert an RGB Atari frame to 84x84 grayscale uint8."""
    # Gymnasium atari uses (210, 160, 3) RGB frames by default.
    # Convert to grayscale via luminance weights, then crop to square and resize.
    if frame.ndim == 3 and frame.shape[-1] == 3:
        gray = (
            0.299 * frame[..., 0] + 0.587 * frame[..., 1] + 0.114 * frame[..., 2]
        )
    else:
        gray = frame.astype(np.float32)
    # Crop the central 160x160 region (removes side borders) then resize.
    top = (210 - 160) // 2  # 25
    cropped = gray[top : top + 160, :160]
    # Simple bilinear-ish resize via np polynomial-free indexing: use PIL-free
    # approach with indexing; for exact resize we rely on cv2 if available.
    try:
        import cv2

        resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    except ImportError:
        # Fallback: coarse nearest-neighbour resize.
        h, w = cropped.shape
        ys = (np.arange(size) * h) // size
        xs = (np.arange(size) * w) // size
        resized = cropped[np.ix_(ys, xs)]
    return np.clip(np.round(resized), 0, 255).astype(np.uint8)


class PongPixelEnv(gym.Wrapper):
    """Pong environment exposing stacked 84x84 grayscale uint8 observations.

    Observation space: ``Box(0, 255, (84, 84, 4), uint8)`` — 4 most recent
    frames stacked along the last axis (frame ``t-3`` ... frame ``t``).
    Action space: ``Discrete(3)`` — {0: Noop, 1: Up, 2: Down}.
    """

    def __init__(
        self,
        env_id: str = "ALE/Pong-v5",
        frame_size: int = 84,
        frame_stack: int = 4,
        clip_rewards: bool = True,
        max_episode_steps: Optional[int] = None,
        noop_max: int = 30,
        seed: Optional[int] = None,
    ) -> None:
        env = gym.make(
            env_id,
            frameskip=4,
            repeat_action_probability=0.0,
            full_action_space=False,
            render_mode=None,
            max_episode_steps=max_episode_steps,
        )
        super().__init__(env)
        self.env_id = env_id
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.clip_rewards = clip_rewards
        self.noop_max = noop_max
        self._seed = seed

        # Reduce the action space: API supports both Discrete(3) and Discrete(6);
        # we wrap with the reduced space.
        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.frame_size, self.frame_size, self.frame_stack),
            dtype=np.uint8,
        )

        self._frames: Optional[np.ndarray] = None  # (H, W, stack)
        self._frames_list: list = []

        # Instance-level action map (mutable for control-inversion mutation).
        self._action_map: dict = dict(_REDUCED_TO_ALE)

        if seed is not None:
            self._seed_env(seed)

    def _seed_env(self, seed: int) -> None:
        # ALE-specific seeding (available on ale-py >= 0.8 AtariEnv).
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, "seed_game"):
            unwrapped.seed_game(seed)
        # Gymnasium-standard reset seeding (handles np_random for no-op reset).
        self.env.reset(seed=seed)

    @staticmethod
    def action_map(action: int) -> int:
        """Map a reduced action to the underlying ALE action (default map)."""
        return _REDUCED_TO_ALE[int(action)]

    def map_action(self, action: int) -> int:
        """Map a reduced action using the (possibly mutated) instance map."""
        return self._action_map[int(action)]

    def _render_and_preprocess(self) -> np.ndarray:
        """Get the current RGB frame, preprocess to 84x84 grayscale."""
        frame = self.env.render()
        if frame is None:
            # ALE can be queried directly via the underlying screen RGB.
            rgb = self.env.unwrapped.ale.getScreenRGB()
            frame = rgb.reshape(210, 160, 3)
        return _preprocess_frame(np.asarray(frame), self.frame_size)

    def _update_frames(self, new_frame: np.ndarray) -> None:
        self._frames_list.append(new_frame)
        self._frames_list = self._frames_list[-self.frame_stack :]
        # Pad the oldest frames by repeating the first available frame so the
        # stack is always full-length.
        while len(self._frames_list) < self.frame_stack:
            self._frames_list.insert(0, self._frames_list[0].copy())
        self._frames = np.stack(self._frames_list, axis=-1)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Reset the environment with up to `noop_max` no-op start steps."""
        if seed is None:
            seed = self._seed
        self.env.reset(seed=seed)

        self._frames_list = []

        # Launch the ball with FIRE (ALE action 1) so the game is in play;
        # the agent's reduced action space has no FIRE, so the env serves.
        obs, _, terminated, truncated, info = self.env.step(1)
        self._update_frames(_preprocess_frame(obs, self.frame_size))
        if terminated or truncated:
            obs, _, terminated, truncated, info = self.env.reset(seed=seed)
            obs, _, terminated, truncated, info = self.env.step(1)
            self._update_frames(_preprocess_frame(obs, self.frame_size))

        # No-op reset: sample N random no-ops to vary episode starts.
        n_noops = self.env.np_random.integers(0, self.noop_max + 1)
        for _ in range(n_noops):
            obs, _, terminated, truncated, info = self.env.step(0)
            self._update_frames(_preprocess_frame(obs, self.frame_size))
            if terminated or truncated:
                obs, _, terminated, truncated, info = self.env.reset(seed=seed)
                obs, _, terminated, truncated, info = self.env.step(1)
                self._update_frames(_preprocess_frame(obs, self.frame_size))

        return self._frames.copy(), info

    def _render_and_preprocess_to_stack(self) -> None:
        """Build the initial frame stack from rendered frames after reset."""
        if self._frames is None:
            self._render_and_preprocess_to_stack_from_env()

    def _render_and_preprocess_to_stack_from_env(self) -> None:
        frame = self._render_and_preprocess()
        self._update_frames(frame)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Step the environment; returns (obs, reward, terminated, truncated, info)."""
        ale_action = self.map_action(action)
        obs, reward, terminated, truncated, info = self.env.step(ale_action)

        frame = _preprocess_frame(obs, self.frame_size)
        self._update_frames(frame)

        if self.clip_rewards:
            reward = float(np.clip(reward, -1.0, 1.0))
        else:
            reward = float(reward)

        return self._frames.copy(), reward, bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()

    def seed(self, seed: Optional[int] = None) -> None:
        self._seed = seed
        self._seed_env(seed)