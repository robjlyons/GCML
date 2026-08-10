"""GCMLAgent: orchestrates obs -> latent -> graph -> plan -> act, and learning.

Composes the visual encoder, slot encoder, cognitive graph, intrinsic engine,
transition model, neural-sampling planner, and replay buffer.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from gcml_pong.buffer import ReplayBuffer
from gcml_pong.config import GCMLConfig
from gcml_pong.encoder import SlotEncoder, VisualEncoder
from gcml_pong.graph import CognitiveGraph
from gcml_pong.intrinsic import IntrinsicEngine
from gcml_pong.planner import NeuralSamplerPlanner
from gcml_pong.transition import TransitionModel
from gcml_pong.types import IntrinsicSignal, Slot, TransitionTuple


class GCMLAgent:
    """The GCML agent: encodes pixels, maintains a cognitive map, plans, acts.

    Public interface:
      - ``act(obs) -> int``: encode, update graph, plan, optionally explore.
      - ``learn(batch) -> dict``: update encoder, transition model, graph,
        intrinsic stats from a replay batch.
      - ``train_steps()``: outer training loop (used by train.py).
    """

    def __init__(self, config: GCMLConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)

        # Core components.
        self.encoder = VisualEncoder(config).to(self.device)
        self.slot_encoder = SlotEncoder(config).to(self.device)
        self.graph = CognitiveGraph(config)
        self.intrinsic = IntrinsicEngine(config, self.graph)
        self.transition_model = TransitionModel(config, self.graph).to(self.device)
        self.planner = NeuralSamplerPlanner(config, self.graph, self.transition_model)
        self.buffer = ReplayBuffer(config)

        # Optimizers.
        self.encoder_opt = torch.optim.Adam(
            self.encoder.parameters(), lr=config.encoder_lr
        )
        self.transition_opt = torch.optim.Adam(
            self.transition_model.parameters(), lr=config.transition_lr
        )

        # Epsilon-greedy exploration schedule.
        self.epsilon = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay_steps = config.epsilon_decay_steps
        self.step_count = 0

        # Training state.
        self.train_mode = True
        self._last_code: Optional[int] = None
        self._last_obs: Optional[np.ndarray] = None
        self._last_slots: Optional[List[Slot]] = None

    # --- Action selection -----------------------------------------------------

    def _epsilon(self) -> float:
        """Current epsilon value (annealed over steps)."""
        frac = min(1.0, self.step_count / max(1, self.epsilon_decay_steps))
        return self.epsilon_end + (self.config.epsilon_start - self.epsilon_end) * (1.0 - frac)

    def _encode_obs(self, obs: np.ndarray) -> Tuple[int, torch.Tensor, List[Slot]]:
        """Encode a stacked observation into (code, z, slots)."""
        # obs: (84, 84, 4) uint8 -> (1, 4, 84, 84) float [0,1]
        stack = torch.from_numpy(obs).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        stack = stack.to(self.device)

        with torch.set_grad_enabled(self.train_mode):
            z_logits, z, code_idx, _ = self.encoder(stack)
            code = int(code_idx.item())

            slots: List[Slot] = []
            if self.config.use_slot_encoder:
                feats = self.encoder.conv_stack(stack)
                slots_list, _ = self.slot_encoder(feats, stack)
                slots = slots_list[0] if slots_list else []

        return code, z, slots

    def act(self, obs: np.ndarray) -> int:
        """Select an action for the given observation.

        Updates the cognitive graph with the current state, then plans over
        the map (with epsilon-greedy exploration).
        """
        self.step_count += 1
        code, z, slots = self._encode_obs(obs)

        # Update the graph with the current state.
        self.graph.visit(code, step=self.step_count)

        # Epsilon-greedy exploration.
        if np.random.random() < self._epsilon():
            action = int(np.random.randint(0, self.config.num_actions))
        else:
            action = self.planner.plan(code, slots)

        # Store state for the next transition.
        self._last_code = code
        self._last_obs = obs.copy()
        self._last_slots = slots

        return action

    # --- Learning -------------------------------------------------------------

    def _prepare_batch(
        self, batch: List[TransitionTuple]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[Slot]]]:
        """Convert a batch of transitions into tensors for learning."""
        codes = torch.tensor(
            [t.code for t in batch], dtype=torch.int64, device=self.device
        )
        actions = torch.tensor(
            [t.action for t in batch], dtype=torch.int64, device=self.device
        )
        next_codes = torch.tensor(
            [t.next_code for t in batch], dtype=torch.int64, device=self.device
        )
        # Slots are not stored in the buffer; we re-encode obs for slot features.
        slots_batch: List[List[Slot]] = []
        for t in batch:
            stack = (
                torch.from_numpy(t.obs).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            ).to(self.device)
            with torch.no_grad():
                feats = self.encoder.conv_stack(stack)
                slots_list, _ = self.slot_encoder(feats, stack)
            slots_batch.append(slots_list[0] if slots_list else [])
        return codes, actions, next_codes, slots_batch

    def learn(self, batch: List[TransitionTuple]) -> Dict[str, float]:
        """Update encoder, transition model, graph, and intrinsic stats.

        Args:
            batch: list of TransitionTuples sampled from the replay buffer.

        Returns:
            dict of loss/accuracy metrics.
        """
        if not batch:
            return {}

        codes, actions, next_codes, slots_batch = self._prepare_batch(batch)

        # --- Transition model loss ---
        self.transition_opt.zero_grad()
        trans_loss = self.transition_model.loss(codes, actions, next_codes, slots_batch)
        trans_loss.backward()
        self.transition_opt.step()

        # --- Encoder loss (commitment + reconstruction proxy) ---
        self.encoder_opt.zero_grad()
        enc_loss = torch.tensor(0.0, device=self.device)
        for t in batch:
            stack = (
                torch.from_numpy(t.obs).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            ).to(self.device)
            _, _, _, commitment = self.encoder(stack)
            enc_loss = enc_loss + commitment
        enc_loss = enc_loss / max(1, len(batch))
        enc_loss.backward()
        self.encoder_opt.step()

        # --- Update graph predictive uncertainty from prediction accuracy ---
        acc = self.transition_model.accuracy(codes, actions, next_codes, slots_batch)
        for t in batch:
            if t.code is not None:
                self.graph.set_predictive_uncertainty(t.code, 1.0 - acc)

        # --- Update intrinsic stats from the batch ---
        for t in batch:
            if t.code is not None and t.next_code is not None:
                signal = self.intrinsic.compute(
                    t.obs,
                    t.code,
                    t.next_code,
                    t.prediction_accuracy,
                    self.step_count,
                    next_obs=t.next_obs,
                )
                self.graph.add_intrinsic(t.code, self.intrinsic.fused_reward(signal))

        return {
            "transition_loss": float(trans_loss.item()),
            "encoder_loss": float(enc_loss.item()),
            "prediction_accuracy": acc,
            "goal_ema": self.intrinsic.goal_ema(),
            "progress_ema": self.intrinsic.progress_ema(),
        }

    def train_steps(self, num_steps: int) -> Dict[str, float]:
        """Run a number of learning steps on the replay buffer.

        Returns aggregated metrics.
        """
        metrics: Dict[str, float] = {}
        for _ in range(num_steps):
            if not self.buffer.is_ready(self.config.batch_size):
                break
            batch = self.buffer.sample(self.config.batch_size)
            m = self.learn(batch)
            for k, v in m.items():
                metrics[k] = metrics.get(k, 0.0) + v
        if metrics:
            n = num_steps
            for k in metrics:
                metrics[k] /= n
        return metrics

    # --- Mode / state management ----------------------------------------------

    def train(self) -> None:
        self.train_mode = True
        self.encoder.train()
        self.slot_encoder.train()
        self.transition_model.train()

    def eval(self) -> None:
        self.train_mode = False
        self.encoder.eval()
        self.slot_encoder.eval()
        self.transition_model.eval()

    def save(self, path: str) -> None:
        """Save the agent's state to disk."""
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "slot_encoder": self.slot_encoder.state_dict(),
                "transition_model": self.transition_model.state_dict(),
                "graph": self.graph,
                "step_count": self.step_count,
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load the agent's state from disk.

        Uses ``weights_only=False`` because the checkpoint contains a custom
        ``CognitiveGraph`` object (trusted source: our own checkpoints).
        """
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(state["encoder"])
        self.slot_encoder.load_state_dict(state["slot_encoder"])
        self.transition_model.load_state_dict(state["transition_model"])
        self.graph = state["graph"]
        self.step_count = state["step_count"]
        self.epsilon = state["epsilon"]