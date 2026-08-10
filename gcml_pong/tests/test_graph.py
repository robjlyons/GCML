"""Tests for CognitiveGraph."""

from __future__ import annotations

import pytest

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.num_actions = 3
    cfg.max_states = 100
    return cfg


@pytest.fixture
def graph(config: GCMLConfig) -> CognitiveGraph:
    return CognitiveGraph(config)


def test_visit_creates_state(graph: CognitiveGraph) -> None:
    node = graph.visit(5)
    assert graph.is_known(5)
    assert graph.num_states() == 1
    assert node.visits == 1
    assert graph.state_visits(5) == 1


def test_visit_increments_counts(graph: CognitiveGraph) -> None:
    graph.visit(5)
    graph.visit(5)
    graph.visit(5)
    assert graph.state_visits(5) == 3
    assert graph.num_states() == 1
    node = graph.get_node(5)
    assert node is not None
    assert node.visits == 3


def test_record_transition_increments(graph: CognitiveGraph) -> None:
    graph.visit(1)
    graph.visit(2)
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 0, 3)

    counts = graph.transition_counts(1, 0)
    assert counts[2] == 2
    assert counts[3] == 1
    assert graph.total_transition_count(1, 0) == 3
    assert graph.num_transitions() == 2


def test_transition_probability(graph: CognitiveGraph) -> None:
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 0, 3)
    assert graph.transition_probability(1, 0, 2) == pytest.approx(2 / 3)
    assert graph.transition_probability(1, 0, 3) == pytest.approx(1 / 3)
    # Unseen transition -> 0
    assert graph.transition_probability(1, 1, 2) == 0.0


def test_backward_counter_symmetry(graph: CognitiveGraph) -> None:
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 0, 2)
    graph.record_transition(3, 0, 2)
    # Backward: (next=2, action=0) -> {1: 2, 3: 1}
    back = graph.backward_counts(2, 0)
    assert back[1] == 2
    assert back[3] == 1


def test_intrinsic_accumulation(graph: CognitiveGraph) -> None:
    graph.visit(7)
    graph.add_intrinsic(7, 1.5)
    graph.add_intrinsic(7, 0.5)
    assert graph.get_intrinsic(7) == pytest.approx(2.0)
    # Unseen state -> 0
    assert graph.get_intrinsic(99) == 0.0


def test_predictive_uncertainty_ema(graph: CognitiveGraph) -> None:
    graph.visit(4)
    graph.set_predictive_uncertainty(4, 0.5)
    # Default uncertainty is 1.0; EMA with alpha=0.95 -> 0.95*1.0 + 0.05*0.5
    assert graph.get_predictive_uncertainty(4) == pytest.approx(0.95 * 1.0 + 0.05 * 0.5)
    # Unseen state -> default 1.0
    assert graph.get_predictive_uncertainty(999) == 1.0


def test_known_actions_and_successors(graph: CognitiveGraph) -> None:
    graph.record_transition(1, 0, 2)
    graph.record_transition(1, 2, 3)
    assert set(graph.known_actions(1)) == {0, 2}
    assert set(graph.successors(1, 0)) == {2}
    assert set(graph.successors(1, 2)) == {3}
    # No transitions for action 1
    assert graph.known_actions(1) == [0, 2]


def test_eviction_at_capacity(config: GCMLConfig) -> None:
    config.max_states = 5
    config.state_cap_eviction = 1
    g = CognitiveGraph(config)
    # Visit states 0..4 (5 states, at capacity).
    for c in range(5):
        g.visit(c)
    assert g.num_states() == 5
    # Visit state 0 many times so it's not the least visited.
    for _ in range(10):
        g.visit(0)
    # Add a new state -> evicts the least visited (one of 1..4).
    g.visit(100)
    assert g.num_states() == 5
    assert g.is_known(100)
    # State 0 (most visited) must survive.
    assert g.is_known(0)