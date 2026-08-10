"""Neural-sampling generative planner.

Samples imagined trajectories over the cognitive map using temperature-softmax
sampling (with the GRU auxiliary transition model when the map is sparse),
scores them by intrinsic potential + reachability, and returns the next action.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.transition import TransitionModel
from gcml_pong.types import Slot


class NeuralSamplerPlanner:
    """Stochastically samples imagined trajectories over the cognitive graph.

    For each candidate first action, we sample ``n_samples`` rollouts of
    ``horizon`` steps using the transition model (table + GRU). Each rollout is
    scored by the accumulated intrinsic potential of the visited states plus a
    reachability bonus. The action with the best expected score is selected.
    """

    def __init__(
        self,
        config: GCMLConfig,
        graph: CognitiveGraph,
        transition_model: TransitionModel,
    ) -> None:
        self.config = config
        self.graph = graph
        self.transition_model = transition_model
        self.horizon = config.plan_horizon
        self.n_samples = config.plan_n_samples
        self.temperature = config.plan_temperature
        self.top_k = config.plan_top_k
        self.sample_temp_min = config.plan_sample_temp_min
        self.random_action_prob = config.plan_random_action_prob
        self.num_actions = config.num_actions
        self.rng = np.random.default_rng(config.seed)

    def _sample_next_code(
        self, code: int, action: int, slots: Optional[List[Slot]] = None
    ) -> int:
        """Sample a next code from the transition model's distribution.

        Uses temperature-softmax over the model logits. When the graph has
        observed transitions for (code, action), we sample from the empirical
        distribution; otherwise we fall back to the GRU logits.
        """
        logits = self.transition_model.logits(code, action, slots)
        # Temperature-softmax sampling (detach: sampling is not differentiable).
        temp = max(self.temperature, self.sample_temp_min)
        probs = torch.softmax(logits.detach() / temp, dim=0).cpu().numpy()
        probs = np.clip(probs, 1e-8, None)
        probs = probs / probs.sum()
        return int(self.rng.choice(len(probs), p=probs))

    def _score_rollout(self, codes: List[int]) -> float:
        """Score an imagined trajectory by intrinsic potential + reachability.

        Intrinsic potential: sum of accumulated intrinsic values of visited
        states. Reachability bonus: reward states with many known transitions
        (more controllable / explorable).
        """
        score = 0.0
        for code in codes:
            score += self.graph.get_intrinsic(code)
            # Reachability bonus: states with more known transitions are more
            # promising for further exploration.
            known_actions = self.graph.known_actions(code)
            score += 0.1 * len(known_actions)
        return score

    def _rollout(
        self, start_code: int, first_action: int, slots: Optional[List[Slot]] = None
    ) -> Tuple[List[int], float]:
        """Sample one imagined trajectory starting with `first_action`."""
        codes = [start_code]
        code = start_code
        action = first_action
        for _ in range(self.horizon):
            next_code = self._sample_next_code(code, action, slots)
            codes.append(next_code)
            code = next_code
            # Sample next action uniformly (imagined exploration).
            action = int(self.rng.integers(0, self.num_actions))
        return codes, self._score_rollout(codes)

    def plan(
        self,
        code: int,
        slots: Optional[List[Slot]] = None,
        horizon: Optional[int] = None,
        n_samples: Optional[int] = None,
    ) -> int:
        """Return the best next action for the current state.

        Args:
            code: current categorical state (VQ code).
            slots: optional object-centric slots for the transition model.
            horizon: optional override of the planning horizon.
            n_samples: optional override of the number of samples per action.

        Returns:
            An action index in [0, num_actions).
        """
        horizon = horizon or self.horizon
        n_samples = n_samples or self.n_samples

        # With some probability, act randomly to encourage exploration.
        if self.rng.random() < self.random_action_prob:
            return int(self.rng.integers(0, self.num_actions))

        # Score each candidate first action by sampling rollouts.
        action_scores = np.zeros(self.num_actions)
        for action in range(self.num_actions):
            total = 0.0
            for _ in range(n_samples):
                _, score = self._rollout(code, action, slots)
                total += score
            action_scores[action] = total / n_samples

        # Select the best action (with a small tie-break toward exploration).
        best = int(np.argmax(action_scores))
        return best

    def plan_top_k(
        self,
        code: int,
        slots: Optional[List[Slot]] = None,
        k: Optional[int] = None,
    ) -> List[int]:
        """Return the top-k actions ranked by expected rollout score."""
        k = k or self.top_k
        horizon = self.horizon
        n_samples = self.n_samples

        action_scores = np.zeros(self.num_actions)
        for action in range(self.num_actions):
            total = 0.0
            for _ in range(n_samples):
                _, score = self._rollout(code, action, slots)
                total += score
            action_scores[action] = total / n_samples

        # Rank actions by score descending.
        ranked = np.argsort(action_scores)[::-1]
        return [int(a) for a in ranked[:k]]