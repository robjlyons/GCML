"""Tests for NeuralSamplerPlanner."""

from __future__ import annotations

import pytest

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.planner import NeuralSamplerPlanner
from gcml_pong.transition import TransitionModel


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.num_actions = 3
    cfg.codebook_size = 16
    cfg.latent_dim = 8
    cfg.slot_dim = 8
    cfg.plan_horizon = 4
    cfg.plan_n_samples = 8
    cfg.plan_temperature = 1.0
    cfg.plan_random_action_prob = 0.0  # deterministic for tests
    cfg.seed = 42
    return cfg


@pytest.fixture
def graph(config: GCMLConfig) -> CognitiveGraph:
    return CognitiveGraph(config)


@pytest.fixture
def transition_model(config: GCMLConfig, graph: CognitiveGraph) -> TransitionModel:
    return TransitionModel(config, graph)


@pytest.fixture
def planner(
    config: GCMLConfig,
    graph: CognitiveGraph,
    transition_model: TransitionModel,
) -> NeuralSamplerPlanner:
    return NeuralSamplerPlanner(config, graph, transition_model)


def test_plan_returns_valid_action(planner: NeuralSamplerPlanner) -> None:
    action = planner.plan(0)
    assert 0 <= action < planner.num_actions


def test_plan_deterministic_for_fixed_seed(
    config: GCMLConfig,
    graph: CognitiveGraph,
    transition_model: TransitionModel,
) -> None:
    p1 = NeuralSamplerPlanner(config, graph, transition_model)
    p2 = NeuralSamplerPlanner(config, graph, transition_model)
    a1 = p1.plan(0)
    a2 = p2.plan(0)
    assert a1 == a2


def test_plan_top_k_returns_valid_actions(planner: NeuralSamplerPlanner) -> None:
    top_k = planner.plan_top_k(0, k=2)
    assert len(top_k) == 2
    assert all(0 <= a < planner.num_actions for a in top_k)


def test_plan_with_intrinsic_preference(
    config: GCMLConfig,
    graph: CognitiveGraph,
    transition_model: TransitionModel,
) -> None:
    """The planner should prefer actions leading to high-intrinsic states."""
    # Give state 0 high intrinsic potential via action 1.
    graph.visit(0)
    graph.add_intrinsic(0, 10.0)
    # Populate transitions so action 1 leads to state 0 (high intrinsic).
    for _ in range(20):
        graph.record_transition(0, 1, 0)
    planner = NeuralSamplerPlanner(config, graph, transition_model)
    # With high intrinsic on the reachable state, action 1 should be preferred.
    action = planner.plan(0)
    assert action == 1


def test_plan_random_action_prob(
    config: GCMLConfig,
    graph: CognitiveGraph,
    transition_model: TransitionModel,
) -> None:
    config.plan_random_action_prob = 1.0  # always random
    planner = NeuralSamplerPlanner(config, graph, transition_model)
    for _ in range(20):
        action = planner.plan(0)
        assert 0 <= action < planner.num_actions


def test_rollout_scores_finite(planner: NeuralSamplerPlanner) -> None:
    codes, score = planner._rollout(0, 0)
    assert len(codes) == planner.horizon + 1
    assert score >= 0.0