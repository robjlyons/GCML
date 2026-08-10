"""Tests for TransitionModel."""

from __future__ import annotations

import pytest
import torch

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.transition import TransitionModel
from gcml_pong.types import Slot


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.num_actions = 3
    cfg.codebook_size = 16
    cfg.latent_dim = 8
    cfg.slot_dim = 8
    cfg.transition_table_sparse_threshold = 5
    return cfg


@pytest.fixture
def graph(config: GCMLConfig) -> CognitiveGraph:
    return CognitiveGraph(config)


@pytest.fixture
def model(config: GCMLConfig, graph: CognitiveGraph) -> TransitionModel:
    return TransitionModel(config, graph)


def _make_slots() -> list:
    return [
        Slot(
            code=-1,
            presence=0.5,
            position=torch.tensor([0.3, 0.7]),
            velocity_hint=torch.tensor([0.2]),
        )
    ]


def test_logits_shape(model: TransitionModel) -> None:
    logits = model.logits(0, 0)
    assert logits.shape == (model.codebook_size,)
    assert torch.isfinite(logits).all()


def test_logits_with_slots(model: TransitionModel) -> None:
    logits = model.logits(0, 1, _make_slots())
    assert logits.shape == (model.codebook_size,)
    assert torch.isfinite(logits).all()


def test_predict_returns_valid_code(model: TransitionModel) -> None:
    pred = model.predict(0, 0)
    assert 0 <= pred < model.codebook_size


def test_table_dominates_when_dense(config: GCMLConfig, graph: CognitiveGraph, model: TransitionModel) -> None:
    # Populate the table densely for (code=0, action=0) -> mostly next_code=3.
    for _ in range(20):
        graph.record_transition(0, 0, 3)
    graph.record_transition(0, 0, 4)
    # With dense counts, the table should dominate and predict 3.
    pred = model.predict(0, 0)
    assert pred == 3


def test_gru_dominates_when_sparse(model: TransitionModel) -> None:
    # No table counts -> GRU only. Should still return a valid code.
    pred = model.predict(0, 0)
    assert 0 <= pred < model.codebook_size


def test_loss_finite_and_backward(config: GCMLConfig, graph: CognitiveGraph, model: TransitionModel) -> None:
    model.train()
    codes = torch.tensor([0, 1, 2], dtype=torch.int64)
    actions = torch.tensor([0, 1, 2], dtype=torch.int64)
    next_codes = torch.tensor([3, 4, 5], dtype=torch.int64)
    loss = model.loss(codes, actions, next_codes)
    assert torch.isfinite(loss)
    loss.backward()
    # GRU params should have gradients.
    assert model.gru_cell.weight_ih.grad is not None
    assert torch.isfinite(model.gru_cell.weight_ih.grad).all()


def test_accuracy_bounded(model: TransitionModel) -> None:
    codes = torch.tensor([0, 1], dtype=torch.int64)
    actions = torch.tensor([0, 0], dtype=torch.int64)
    next_codes = torch.tensor([3, 4], dtype=torch.int64)
    acc = model.accuracy(codes, actions, next_codes)
    assert 0.0 <= acc <= 1.0


def test_loss_with_slots(config: GCMLConfig, graph: CognitiveGraph, model: TransitionModel) -> None:
    model.train()
    codes = torch.tensor([0, 1], dtype=torch.int64)
    actions = torch.tensor([0, 1], dtype=torch.int64)
    next_codes = torch.tensor([3, 4], dtype=torch.int64)
    slots_batch = [_make_slots(), _make_slots()]
    loss = model.loss(codes, actions, next_codes, slots_batch)
    assert torch.isfinite(loss)