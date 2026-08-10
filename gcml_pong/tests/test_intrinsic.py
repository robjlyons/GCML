"""Tests for IntrinsicEngine."""

from __future__ import annotations

import numpy as np
import pytest

from gcml_pong.config import GCMLConfig
from gcml_pong.graph import CognitiveGraph
from gcml_pong.intrinsic import IntrinsicEngine
from gcml_pong.types import IntrinsicSignal


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.num_actions = 3
    cfg.active_intrinsic_signals = [
        "novelty",
        "prediction_error",
        "controllability",
        "learning_progress",
        "state_rarity",
        "goal_progress",
    ]
    return cfg


@pytest.fixture
def graph(config: GCMLConfig) -> CognitiveGraph:
    return CognitiveGraph(config)


@pytest.fixture
def engine(config: GCMLConfig, graph: CognitiveGraph) -> IntrinsicEngine:
    return IntrinsicEngine(config, graph)


def _dummy_obs() -> np.ndarray:
    return np.zeros((84, 84, 4), dtype=np.uint8)


def test_weights_sum_to_one(engine: IntrinsicEngine) -> None:
    weights = engine.weights()
    assert len(weights) == len(engine.signals())
    assert sum(weights) == pytest.approx(1.0)
    assert all(w >= 0 for w in weights)


def test_novelty_decreases_on_revisit(engine: IntrinsicEngine) -> None:
    engine.graph.visit(5)
    s1 = engine.compute(_dummy_obs(), 5, 6, 0.5, 0)
    s2 = engine.compute(_dummy_obs(), 5, 6, 0.5, 1)
    # Novelty should be lower on the second visit.
    assert s2.novelty < s1.novelty
    assert 0.0 < s1.novelty <= 1.0
    assert 0.0 < s2.novelty <= 1.0


def test_prediction_error_finite(engine: IntrinsicEngine) -> None:
    s = engine.compute(_dummy_obs(), 1, 2, 0.3, 0)
    assert np.isfinite(s.prediction_error)
    assert 0.0 <= s.prediction_error <= 1.0
    # pred_acc=0.3 -> error=0.7
    assert s.prediction_error == pytest.approx(0.7)


def test_prediction_error_none_neutral(engine: IntrinsicEngine) -> None:
    s = engine.compute(_dummy_obs(), 1, 2, None, 0)
    assert s.prediction_error == pytest.approx(0.5)


def test_controllability_bounded(engine: IntrinsicEngine) -> None:
    # No transitions -> low controllability.
    s = engine.compute(_dummy_obs(), 1, 2, 0.5, 0)
    assert 0.0 <= s.controllability <= 1.0
    # Add many distinct successors -> higher controllability.
    for a in range(3):
        for ns in range(5):
            engine.graph.record_transition(1, a, ns)
    s2 = engine.compute(_dummy_obs(), 1, 2, 0.5, 1)
    assert s2.controllability > s.controllability
    assert s2.controllability <= 1.0


def test_state_rarity_bounded(engine: IntrinsicEngine) -> None:
    engine.graph.visit(3)
    s = engine.compute(_dummy_obs(), 3, 4, 0.5, 0)
    assert 0.0 < s.state_rarity <= 1.0
    # More visits -> lower rarity.
    engine.graph.visit(3)
    engine.graph.visit(3)
    s2 = engine.compute(_dummy_obs(), 3, 4, 0.5, 1)
    assert s2.state_rarity < s.state_rarity


def test_goal_progress_from_motion(engine: IntrinsicEngine) -> None:
    # Create motion on the right half of the frame.
    obs = np.zeros((84, 84, 4), dtype=np.uint8)
    next_obs = np.zeros((84, 84, 4), dtype=np.uint8)
    next_obs[40:44, 60:64, -1] = 255  # bright blob on right half
    s = engine.compute(obs, 1, 2, 0.5, 0, next_obs=next_obs)
    assert s.goal_progress > 0.0
    assert s.goal_progress <= 1.0


def test_goal_progress_zero_without_motion(engine: IntrinsicEngine) -> None:
    obs = np.zeros((84, 84, 4), dtype=np.uint8)
    next_obs = np.zeros((84, 84, 4), dtype=np.uint8)
    s = engine.compute(obs, 1, 2, 0.5, 0, next_obs=next_obs)
    assert s.goal_progress == 0.0


def test_fused_reward_finite(engine: IntrinsicEngine) -> None:
    s = engine.compute(_dummy_obs(), 1, 2, 0.5, 0)
    r = engine.fused_reward(s)
    assert np.isfinite(r)
    assert 0.0 <= r <= 1.0


def test_all_signals_finite(engine: IntrinsicEngine) -> None:
    s = engine.compute(_dummy_obs(), 1, 2, 0.5, 0)
    for name, val in s.as_dict().items():
        assert np.isfinite(val), f"{name} not finite"
        assert 0.0 <= val <= 1.0, f"{name} out of range: {val}"


def test_goal_ema_accumulates(engine: IntrinsicEngine) -> None:
    obs = np.zeros((84, 84, 4), dtype=np.uint8)
    next_obs = np.zeros((84, 84, 4), dtype=np.uint8)
    next_obs[40:44, 60:64, -1] = 255
    for _ in range(5):
        engine.compute(obs, 1, 2, 0.5, 0, next_obs=next_obs)
    assert engine.goal_ema() > 0.0