"""Tests for VisualEncoder and SlotEncoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gcml_pong.config import GCMLConfig
from gcml_pong.encoder import SlotEncoder, VisualEncoder


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.device = "cpu"
    return cfg


@pytest.fixture
def stack() -> torch.Tensor:
    # Random stacked observation (B=2, 4, 84, 84) in [0, 1].
    return torch.rand(2, 4, 84, 84)


def test_visual_encoder_forward_shapes(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    z_logits, z, code_idx, commitment_loss = enc(stack)

    assert z_logits.shape == (2, config.latent_dim)
    assert z.shape == (2, config.latent_dim)
    assert code_idx.shape == (2,)
    assert code_idx.dtype == torch.int64
    assert commitment_loss.ndim == 0
    assert torch.isfinite(commitment_loss)


def test_code_idx_in_range(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    _, _, code_idx, _ = enc(stack)
    assert (code_idx >= 0).all() and (code_idx < config.codebook_size).all()


def test_commitment_loss_finite_and_nonneg(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    enc.train()
    _, _, _, commitment_loss = enc(stack)
    assert torch.isfinite(commitment_loss)
    assert commitment_loss.item() >= 0.0


def test_ema_updates_codebook(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    enc.train()
    before = enc.codebook.clone()
    enc(stack)
    after = enc.codebook
    # EMA should have moved the centroids (at least some).
    assert not torch.allclose(before, after, atol=1e-6)


def test_slot_encoder_shapes(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    slot_enc = SlotEncoder(config)

    # Get CNN features from the visual encoder's conv stack.
    feats = enc.conv_stack(stack)  # (B, C, H, W)
    slots_list, masks = slot_enc(feats, stack)

    assert len(slots_list) == 2  # batch size
    assert len(slots_list[0]) == config.num_slots
    assert masks.shape == (2, config.num_slots, feats.shape[2] * feats.shape[3])

    slot0 = slots_list[0][0]
    assert slot0.position is not None
    assert slot0.position.shape == (2,)
    assert slot0.velocity_hint is not None
    assert slot0.velocity_hint.shape == (1,)
    assert 0.0 <= slot0.presence <= 1.0 + 1e-6


def test_slot_positions_normalized(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    slot_enc = SlotEncoder(config)
    feats = enc.conv_stack(stack)
    slots_list, _ = slot_enc(feats, stack)
    for batch in slots_list:
        for slot in batch:
            assert slot.position is not None
            assert (slot.position >= 0.0).all() and (slot.position <= 1.0).all()


def test_encoder_gradients_flow(config: GCMLConfig, stack: torch.Tensor) -> None:
    enc = VisualEncoder(config)
    enc.train()
    z_logits, z, code_idx, commitment_loss = enc(stack)
    # Total loss: commitment + a small push on z.
    loss = commitment_loss + z.pow(2).mean()
    loss.backward()
    assert enc.fc.weight.grad is not None
    assert torch.isfinite(enc.fc.weight.grad).all()