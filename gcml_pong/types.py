"""Core data types for the GCML Pong agent.

Defines the discrete categorical latent state (VQ codes), the cognitive graph
node/transition bookkeeping, object-centric slots, and composed intrinsic
reward signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Action alias: 0 = Noop, 1 = Up, 2 = Down
Action = int


@dataclass
class StateNode:
    """Node metadata in the cognitive graph."""

    id: int
    visits: int = 1
    first_seen_step: int = 0
    predictive_uncertainty: float = 1.0  # running avg of transition prediction error
    prototype_image: Optional[np.ndarray] = None  # optional diagnostic (84x84 uint8)
    code: int = -1  # VQ codebook index this node represents


@dataclass
class CategoricalState:
    """A discrete state in the cognitive map (a VQ code)."""

    code_idx: int
    embedding: Optional[torch.Tensor] = None  # shared codebook centroid [D]


@dataclass
class Slot:
    """Object-centric latent produced by the SlotEncoder."""

    code: int = -1
    presence: float = 0.0
    position: Optional[torch.Tensor] = None  # [D_emb] soft spatial features
    velocity_hint: Optional[torch.Tensor] = None  # [T] frame-difference hint


@dataclass
class IntrinsicSignal:
    """Composed intrinsic reward components for one transition."""

    novelty: float = 0.0
    prediction_error: float = 0.0
    controllability: float = 0.0
    learning_progress: float = 0.0
    state_rarity: float = 0.0
    goal_progress: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "novelty": self.novelty,
            "prediction_error": self.prediction_error,
            "controllability": self.controllability,
            "learning_progress": self.learning_progress,
            "state_rarity": self.state_rarity,
            "goal_progress": self.goal_progress,
        }

    def fused(self, weights: List[float], signals: List[str]) -> float:
        """Weighted fusion over the listed signals (weights must sum to 1)."""
        total = 0.0
        table = self.as_dict()
        for weight, sig in zip(weights, signals):
            total += weight * table[sig]
        return float(total)


@dataclass
class TransitionTuple:
    """One stored transition in the replay buffer."""

    obs: np.ndarray  # stacked uint8 frames [84,84,4]
    action: int
    reward_intrinsic: float
    next_obs: np.ndarray  # stacked uint8 frames [84,84,4]
    done: bool
    code: Optional[int] = None
    next_code: Optional[int] = None
    predicted_logits: Optional[torch.Tensor] = None
    prediction_accuracy: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "obs": self.obs.copy(),
            "action": self.action,
            "reward_intrinsic": self.reward_intrinsic,
            "next_obs": self.next_obs.copy(),
            "done": self.done,
            "code": self.code,
            "next_code": self.next_code,
            "prediction_accuracy": self.prediction_accuracy,
        }


class CognitiveGraph:
    """Placeholder declaration stub per plan; full implementation lives in graph.py.

    The plan lists `CognitiveGraph` in both `types.py` (stubs) and `graph.py`
    (implementation). To avoid duplication we forward to graph.py.
    """


# --- Validation helpers -------------------------------------------------------


def validate_code(idx: int, codebook_size: int) -> bool:
    """Return True if `idx` is a valid VQ code index."""
    return 0 <= idx < codebook_size


def validate_weights(weights: List[float]) -> bool:
    """Return True if weights are non-negative and sum to 1 (within eps)."""
    w = np.asarray(weights, dtype=np.float64)
    return bool((w >= 0).all() and np.isclose(w.sum(), 1.0, atol=1e-4))