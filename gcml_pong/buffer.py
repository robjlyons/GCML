"""Replay buffer for TransitionTuples."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional

import numpy as np

from gcml_pong.config import GCMLConfig
from gcml_pong.types import TransitionTuple


class ReplayBuffer:
    """A fixed-capacity deque of TransitionTuples.

    Supports random sampling of batches for the agent's learning step.
    """

    def __init__(self, config: GCMLConfig) -> None:
        self.config = config
        self.capacity = config.buffer_capacity
        self._buffer: Deque[TransitionTuple] = deque(maxlen=self.capacity)

    def push(self, transition: TransitionTuple) -> None:
        """Add a transition to the buffer."""
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> List[TransitionTuple]:
        """Randomly sample a batch of transitions without replacement."""
        n = min(batch_size, len(self._buffer))
        if n == 0:
            return []
        indices = np.random.choice(len(self._buffer), size=n, replace=False)
        items = list(self._buffer)
        return [items[i] for i in indices]

    def __len__(self) -> int:
        return len(self._buffer)

    def is_ready(self, batch_size: int) -> bool:
        """True if the buffer has at least `batch_size` transitions."""
        return len(self._buffer) >= batch_size

    def clear(self) -> None:
        self._buffer.clear()

    def capacity(self) -> int:
        return self.capacity