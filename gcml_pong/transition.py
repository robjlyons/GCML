"""Transition model: faithful categorical table + GRU auxiliary.

Learns ``P(next_code | code, action)`` over the discrete categorical space.
The primary model is a count-based categorical table (from the cognitive
graph). A GRU auxiliary network emits logits when the table is sparse, to
correct for the sparse-map regime early in training.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.types import Slot


class TransitionModel(nn.Module):
    """Predicts the next categorical state given (code, action, slots).

    Combines:
      - a count-based categorical table (from the cognitive graph)
      - a GRU auxiliary network that maps (code embedding, action, slot
        features) to next-code logits, used when table counts are sparse.
    """

    def __init__(self, config: GCMLConfig, graph: CognitiveGraph) -> None:
        super().__init__()
        self.config = config
        self.graph = graph
        self.codebook_size = config.codebook_size
        self.num_actions = config.num_actions
        self.latent_dim = config.latent_dim
        self.gru_hidden_dim = config.gru_hidden_dim
        self.sparse_threshold = config.transition_table_sparse_threshold

        # GRU auxiliary: input = concat(code_embedding, action_onehot, slot_feats)
        input_dim = self.latent_dim + self.num_actions + config.slot_dim
        self.gru_cell = nn.GRUCell(input_dim, self.gru_hidden_dim)
        self.fc_out = nn.Linear(self.gru_hidden_dim, self.codebook_size)

        # A learned codebook embedding for the GRU (mirrors the VQ codebook).
        self.code_embedding = nn.Parameter(
            torch.randn(self.codebook_size, self.latent_dim) * 0.1
        )

    def _table_logits(self, code: int, action: int) -> Optional[torch.Tensor]:
        """Return logits from the count-based table, or None if too sparse."""
        counts = self.graph.transition_counts(code, action)
        total = sum(counts.values())
        if total < self.sparse_threshold:
            return None
        # Build a logits vector over the full codebook.
        logits = torch.zeros(self.codebook_size, device=self.code_embedding.device)
        for next_code, count in counts.items():
            if 0 <= next_code < self.codebook_size:
                logits[next_code] = float(count)
        # Normalize to a softmax-friendly scale (log-prob-like).
        logits = torch.log(logits + 1e-8)
        return logits

    def _gru_logits(
        self, code: int, action: int, slots: Optional[List[Slot]]
    ) -> torch.Tensor:
        """Emit next-code logits from the GRU auxiliary network."""
        # Code embedding.
        code_emb = self.code_embedding[code]  # (D,)
        # Action one-hot.
        action_oh = F.one_hot(
            torch.tensor(action, device=self.code_embedding.device),
            num_classes=self.num_actions,
        ).float()  # (A,)

        # Slot features: average slot vectors if provided.
        if slots is not None and len(slots) > 0:
            slot_vecs = []
            for slot in slots:
                if slot.position is not None:
                    # Use position (2,) + velocity hint (1,) padded to slot_dim.
                    pos = slot.position.float()
                    vel = (
                        slot.velocity_hint.float()
                        if slot.velocity_hint is not None
                        else torch.zeros(1, device=self.code_embedding.device)
                    )
                    feat = torch.cat([pos, vel])
                    # Pad/truncate to slot_dim.
                    if feat.shape[0] < self.config.slot_dim:
                        feat = F.pad(feat, (0, self.config.slot_dim - feat.shape[0]))
                    else:
                        feat = feat[: self.config.slot_dim]
                    slot_vecs.append(feat)
            if slot_vecs:
                slot_feat = torch.stack(slot_vecs).mean(dim=0)  # (slot_dim,)
            else:
                slot_feat = torch.zeros(self.config.slot_dim, device=self.code_embedding.device)
        else:
            slot_feat = torch.zeros(self.config.slot_dim, device=self.code_embedding.device)

        # GRU input.
        gru_input = torch.cat([code_emb, action_oh, slot_feat])  # (input_dim,)
        h = self.gru_cell(gru_input.unsqueeze(0), torch.zeros(1, self.gru_hidden_dim, device=self.code_embedding.device))
        logits = self.fc_out(h.squeeze(0))  # (K,)
        return logits

    def logits(
        self, code: int, action: int, slots: Optional[List[Slot]] = None
    ) -> torch.Tensor:
        """Return next-code logits, blending table and GRU.

        When the table is sparse, the GRU dominates; when the table is dense,
        the table dominates.
        """
        table_logits = self._table_logits(code, action)
        gru_logits = self._gru_logits(code, action, slots)

        if table_logits is None:
            return gru_logits

        # Blend: weight the table more as counts grow.
        total = self.graph.total_transition_count(code, action)
        table_weight = min(1.0, total / (self.sparse_threshold * 2.0))
        blended = table_weight * table_logits + (1.0 - table_weight) * gru_logits
        return blended

    def predict(
        self, code: int, action: int, slots: Optional[List[Slot]] = None
    ) -> int:
        """Return the argmax next-code prediction."""
        logits = self.logits(code, action, slots)
        return int(logits.argmax().item())

    def loss(
        self,
        codes: torch.Tensor,
        actions: torch.Tensor,
        next_codes: torch.Tensor,
        slots_batch: Optional[List[List[Slot]]] = None,
    ) -> torch.Tensor:
        """Cross-entropy loss over a batch of transitions.

        Args:
            codes: (B,) int64 current codes.
            actions: (B,) int64 actions.
            next_codes: (B,) int64 target next codes.
            slots_batch: optional list (per batch element) of slot lists.

        Returns:
            scalar cross-entropy loss.
        """
        logits_list = []
        for i in range(codes.shape[0]):
            slots = slots_batch[i] if slots_batch is not None else None
            logits_list.append(self.logits(int(codes[i]), int(actions[i]), slots))
        logits = torch.stack(logits_list)  # (B, K)
        loss = F.cross_entropy(logits, next_codes)
        return loss

    def accuracy(
        self,
        codes: torch.Tensor,
        actions: torch.Tensor,
        next_codes: torch.Tensor,
        slots_batch: Optional[List[List[Slot]]] = None,
    ) -> float:
        """Top-1 prediction accuracy over a batch."""
        with torch.no_grad():
            preds = []
            for i in range(codes.shape[0]):
                slots = slots_batch[i] if slots_batch is not None else None
                preds.append(self.predict(int(codes[i]), int(actions[i]), slots))
            preds_t = torch.tensor(preds, device=next_codes.device)
            acc = (preds_t == next_codes).float().mean().item()
        return float(acc)