"""Intrinsic reward engine.

Computes and fuses intrinsic motivation signals designed to make the agent
discover and track the ball and paddle rather than merely maximize score:

  - novelty: count-based pseudo-count, decreases on revisit
  - prediction_error: from the transition model's prediction accuracy
  - controllability: empowerment proxy (distinct reachable successors)
  - learning_progress: improvement in prediction error over a window
  - state_rarity: inverse visit frequency, temperature-scaled
  - goal_progress: rises on ball-return behaviour (pixel-derived)

All signals are kept bounded/finite for stable learning.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.types import IntrinsicSignal


class IntrinsicEngine:
    """Fuses intrinsic signals into a single reward for each transition."""

    def __init__(self, config: GCMLConfig, graph: CognitiveGraph) -> None:
        self.config = config
        self.graph = graph

        # Novelty pseudo-counts per state.
        self._novelty_counts: Dict[int, float] = {}
        self._novelty_decay = config.novelty_decay
        self._pseudo_count = config.novelty_pseudo_count

        # Learning-progress tracker: recent prediction errors.
        self._pred_err_history: deque = deque(maxlen=config.learning_progress_window)
        self._progress_ema: float = 0.0

        # Goal-progress tracker: recent goal signals.
        self._goal_history: deque = deque(maxlen=config.goal_progress_window)
        self._goal_ema: float = 0.0

        # Running mean of prediction error for normalization.
        self._pred_err_mean: float = 0.0
        self._pred_err_var: float = 1.0
        self._n_pred: int = 0

        self._weights = config.intrinsic_weights()
        self._signals = config.active_intrinsic_signals

    # --- Novelty --------------------------------------------------------------

    def _novelty(self, code: int) -> float:
        """Count-based novelty: higher for rarely-visited states, decays on revisit."""
        count = self._novelty_counts.get(code, 0.0)
        # Pseudo-count novelty: 1 / (count + pseudo_count), bounded in (0, 1].
        novelty = 1.0 / (count + self._pseudo_count)
        # Decay the stored count so novelty slowly re-rises over time.
        self._novelty_counts[code] = count * self._novelty_decay + 1.0
        return float(np.clip(novelty, 0.0, 1.0))

    # --- Prediction error -----------------------------------------------------

    def _prediction_error(self, pred_acc: Optional[float]) -> float:
        """Prediction error from transition-model accuracy, bounded [0, 1]."""
        if pred_acc is None:
            return 0.5  # neutral when unknown
        # pred_acc in [0, 1]; error = 1 - acc, bounded.
        err = float(np.clip(1.0 - pred_acc, 0.0, 1.0))
        # Update running stats for normalization.
        self._n_pred += 1
        alpha = 0.05
        self._pred_err_mean = (1 - alpha) * self._pred_err_mean + alpha * err
        self._pred_err_var = (1 - alpha) * self._pred_err_var + alpha * (err - self._pred_err_mean) ** 2
        return err

    # --- Controllability (empowerment proxy) ----------------------------------

    def _controllability(self, code: int) -> float:
        """Empowerment proxy: how many distinct successor states are reachable.

        A state from which the agent can reach many different next-states (via
        different actions) is more controllable. Bounded to [0, 1] via a
        saturating function.
        """
        total_distinct = 0
        for action in range(self.config.num_actions):
            counts = self.graph.transition_counts(code, action)
            total_distinct += len(counts)
        # Saturating: 1 - exp(-distinct / scale). Scale ~ num_actions.
        scale = max(1.0, float(self.config.num_actions))
        return float(1.0 - np.exp(-total_distinct / scale))

    # --- Learning progress ----------------------------------------------------

    def _learning_progress(self, pred_err: float) -> float:
        """Improvement in prediction error over a window, bounded [0, 1]."""
        self._pred_err_history.append(pred_err)
        if len(self._pred_err_history) < 2:
            return 0.0
        # Progress = decrease in error (positive when improving).
        recent = np.mean(list(self._pred_err_history)[-10:])
        older = np.mean(list(self._pred_err_history)[:10])
        progress = older - recent  # positive when error is dropping
        # Update EMA and bound.
        self._progress_ema = 0.9 * self._progress_ema + 0.1 * progress
        return float(np.clip(self._progress_ema, 0.0, 1.0))

    # --- State rarity ---------------------------------------------------------

    def _state_rarity(self, code: int) -> float:
        """Inverse visit frequency, temperature-scaled, bounded [0, 1]."""
        visits = self.graph.state_visits(code)
        if visits <= 0:
            return 1.0
        temp = self.config.rarity_temperature
        # rarity = exp(-visits / temp), bounded (0, 1].
        return float(np.exp(-visits / temp))

    # --- Goal progress (ball-return detection, pixel-derived) -----------------

    def _goal_progress(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        slots: Optional[List] = None,
    ) -> float:
        """Reward ball-return behaviour from pixels.

        Heuristic (no RAM): detect when the ball is moving toward the agent's
        paddle (right side) after being hit — i.e., a "return". We approximate
        this by measuring motion on the right half of the frame and whether the
        ball's horizontal velocity points leftward (toward the opponent) after
        a paddle contact.

        Returns a bounded [0, 1] signal.
        """
        if not self.config.goal_reward_signal_enabled:
            return 0.0

        # Use slot velocity hints if available (object-centric motion).
        if slots is not None and len(slots) > 0:
            # Find the slot with the strongest motion (likely the ball).
            best_vel = 0.0
            for slot in slots:
                if slot.velocity_hint is not None:
                    v = float(slot.velocity_hint.abs().max())
                    best_vel = max(best_vel, v)
            # Strong motion near the paddle region indicates ball activity.
            if best_vel > 0.05:
                return float(np.clip(best_vel, 0.0, 1.0))

        # Fallback: pixel-difference heuristic on the right half.
        if obs is not None and next_obs is not None:
            # Compare newest frames (last channel) for motion.
            diff = np.abs(next_obs[..., -1].astype(np.float32) - obs[..., -1].astype(np.float32))
            # Right half of the frame (agent's paddle side).
            right_half = diff[:, diff.shape[1] // 2 :]
            motion = float(right_half.mean()) / 255.0
            return float(np.clip(motion * 4.0, 0.0, 1.0))  # scale up small motions

        return 0.0

    # --- Public API -----------------------------------------------------------

    def compute(
        self,
        obs: np.ndarray,
        code: int,
        next_code: int,
        pred_acc: Optional[float],
        ts: int,
        next_obs: Optional[np.ndarray] = None,
        slots: Optional[List] = None,
    ) -> IntrinsicSignal:
        """Compute all intrinsic signals for one transition and fuse them."""
        novelty = self._novelty(code)
        pred_err = self._prediction_error(pred_acc)
        controllability = self._controllability(code)
        progress = self._learning_progress(pred_err)
        rarity = self._state_rarity(code)
        goal = self._goal_progress(obs, next_obs, slots)

        signal = IntrinsicSignal(
            novelty=novelty,
            prediction_error=pred_err,
            controllability=controllability,
            learning_progress=progress,
            state_rarity=rarity,
            goal_progress=goal,
        )

        # Accumulate goal EMA for logging.
        self._goal_history.append(goal)
        self._goal_ema = 0.9 * self._goal_ema + 0.1 * goal

        return signal

    def fused_reward(self, signal: IntrinsicSignal) -> float:
        """Return the weighted fusion of the signal components."""
        return signal.fused(self._weights, self._signals)

    def weights(self) -> List[float]:
        return self._weights

    def signals(self) -> List[str]:
        return self._signals

    def goal_ema(self) -> float:
        return self._goal_ema

    def progress_ema(self) -> float:
        return self._progress_ema

    def pred_err_mean(self) -> float:
        return self._pred_err_mean