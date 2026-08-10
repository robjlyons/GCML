"""Cognitive graph: the core GCML cognitive map.

Stores visited categorical states (VQ codes), transition counts, backward
successor counts (for control-inversion adaptivity), and accumulated intrinsic
potential per state.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from gcml_pong.config import GCMLConfig
from gcml_pong.types import StateNode


class CognitiveGraph:
    """A graph of discrete categorical states and their transitions.

    Nodes are identified by their VQ code index (0..K-1). The graph tracks:
      - visit counts per state
      - forward transition counts: (code, action) -> Counter(next_code)
      - backward successor counts: (next_code, action) -> Counter(prev_code)
      - accumulated intrinsic potential per state
      - per-node predictive uncertainty (running avg of prediction error)
    """

    def __init__(self, config: GCMLConfig) -> None:
        self.config = config
        self.max_states = config.max_states
        self.state_cap_eviction = config.state_cap_eviction

        # code_idx -> StateNode
        self.states: Dict[int, StateNode] = {}
        # (code_idx, action) -> Counter(next_code)
        self.transitions: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        # (next_code, action) -> Counter(prev_code)  (backward / control-inversion)
        self.successor_backward: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        # code_idx -> accumulated intrinsic potential
        self.intrinsic: Dict[int, float] = defaultdict(float)
        # code_idx -> visit count
        self.visit_counts: Dict[int, int] = defaultdict(int)

        self._step_counter = 0

    # --- State management -----------------------------------------------------

    def visit(self, code: int, step: Optional[int] = None) -> StateNode:
        """Register a visit to a state; create the node if new.

        Returns the (possibly newly created) StateNode.
        """
        if step is None:
            step = self._step_counter
        self._step_counter = max(self._step_counter, step + 1)

        if code not in self.states:
            if len(self.states) >= self.max_states:
                self._evict_least_visited()
            self.states[code] = StateNode(
                id=len(self.states),
                visits=0,
                first_seen_step=step,
                code=code,
            )
        node = self.states[code]
        node.visits += 1
        self.visit_counts[code] += 1
        return node

    def _evict_least_visited(self) -> None:
        """Evict the N least-visited states when the graph is at capacity."""
        if not self.states:
            return
        n = self.state_cap_eviction
        # Sort by visit count ascending; evict the least visited.
        sorted_codes = sorted(self.states.keys(), key=lambda c: self.states[c].visits)
        evict = sorted_codes[:n]
        for code in evict:
            self._remove_state(code)

    def _remove_state(self, code: int) -> None:
        """Remove a state and all transitions referencing it."""
        self.states.pop(code, None)
        self.visit_counts.pop(code, None)
        self.intrinsic.pop(code, None)
        # Remove forward transitions from this state.
        for action in range(self.config.num_actions):
            self.transitions.pop((code, action), None)
        # Remove transitions into this state (both forward and backward).
        for key in list(self.transitions.keys()):
            self.transitions[key].pop(code, None)
        for key in list(self.successor_backward.keys()):
            self.successor_backward[key].pop(code, None)

    # --- Transitions ----------------------------------------------------------

    def record_transition(self, code: int, action: int, next_code: int) -> None:
        """Record a forward transition (code, action) -> next_code."""
        self.transitions[(code, action)][next_code] += 1
        # Backward successor count for control-inversion adaptivity.
        self.successor_backward[(next_code, action)][code] += 1

    def transition_counts(self, code: int, action: int) -> Counter:
        """Return the Counter of next-state counts for (code, action)."""
        return self.transitions.get((code, action), Counter())

    def transition_probability(self, code: int, action: int, next_code: int) -> float:
        """Empirical probability P(next_code | code, action) from counts."""
        counts = self.transition_counts(code, action)
        total = sum(counts.values())
        if total == 0:
            return 0.0
        return counts.get(next_code, 0) / total

    def total_transition_count(self, code: int, action: int) -> int:
        """Total number of observed transitions from (code, action)."""
        return sum(self.transition_counts(code, action).values())

    def backward_counts(self, next_code: int, action: int) -> Counter:
        """Return the Counter of predecessor states for (next_code, action)."""
        return self.successor_backward.get((next_code, action), Counter())

    # --- Intrinsic accumulation ----------------------------------------------

    def add_intrinsic(self, code: int, value: float) -> None:
        """Accumulate intrinsic potential onto a state."""
        self.intrinsic[code] += float(value)

    def get_intrinsic(self, code: int) -> float:
        """Return the accumulated intrinsic potential of a state."""
        return self.intrinsic.get(code, 0.0)

    def set_predictive_uncertainty(self, code: int, uncertainty: float) -> None:
        """Update a state's running predictive uncertainty (EMA)."""
        node = self.states.get(code)
        if node is None:
            return
        alpha = self.config.pred_err_ema_alpha
        node.predictive_uncertainty = (
            alpha * node.predictive_uncertainty + (1 - alpha) * float(uncertainty)
        )

    def get_predictive_uncertainty(self, code: int) -> float:
        """Return a state's predictive uncertainty (default 1.0 if unseen)."""
        node = self.states.get(code)
        return node.predictive_uncertainty if node is not None else 1.0

    # --- Queries --------------------------------------------------------------

    def num_states(self) -> int:
        return len(self.states)

    def num_transitions(self) -> int:
        return sum(len(c) for c in self.transitions.values())

    def known_actions(self, code: int) -> List[int]:
        """Actions for which we have at least one observed transition from `code`."""
        return [
            a
            for a in range(self.config.num_actions)
            if self.total_transition_count(code, a) > 0
        ]

    def successors(self, code: int, action: int) -> List[int]:
        """List of next-states reachable from (code, action)."""
        return list(self.transition_counts(code, action).keys())

    def is_known(self, code: int) -> bool:
        return code in self.states

    def get_node(self, code: int) -> Optional[StateNode]:
        return self.states.get(code)

    def state_visits(self, code: int) -> int:
        return self.visit_counts.get(code, 0)

    def all_codes(self) -> List[int]:
        return list(self.states.keys())

    def step(self) -> int:
        """Return the current internal step counter."""
        return self._step_counter