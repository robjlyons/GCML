"""Tests for GCMLAgent: end-to-end act + learn on dummy observations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gcml_pong.agent import GCMLAgent
from gcml_pong.config import GCMLConfig
from gcml_pong.types import TransitionTuple


@pytest.fixture
def config() -> GCMLConfig:
    cfg = GCMLConfig()
    cfg.device = "cpu"
    cfg.num_actions = 3
    cfg.codebook_size = 64
    cfg.latent_dim = 32
    cfg.slot_dim = 32
    cfg.batch_size = 4
    cfg.buffer_capacity = 100
    cfg.epsilon_start = 0.0  # deterministic for tests
    cfg.epsilon_end = 0.0
    cfg.plan_random_action_prob = 0.0
    cfg.use_slot_encoder = True
    return cfg


@pytest.fixture
def agent(config: GCMLConfig) -> GCMLAgent:
    return GCMLAgent(config)


def _dummy_obs() -> np.ndarray:
    return np.random.randint(0, 256, size=(84, 84, 4), dtype=np.uint8)


def test_act_returns_valid_action(agent: GCMLAgent) -> None:
    action = agent.act(_dummy_obs())
    assert 0 <= action < agent.config.num_actions


def test_act_updates_graph(agent: GCMLAgent) -> None:
    obs = _dummy_obs()
    agent.act(obs)
    assert agent.graph.num_states() >= 1


def test_learn_on_dummy_batch(agent: GCMLAgent) -> None:
    # Build a small batch of transitions.
    batch = []
    for _ in range(agent.config.batch_size):
        obs = _dummy_obs()
        next_obs = _dummy_obs()
        code = agent.act(obs)
        # Simulate a transition: next code from a fresh encode.
        next_code = agent.act(next_obs)
        batch.append(
            TransitionTuple(
                obs=obs,
                action=0,
                reward_intrinsic=0.5,
                next_obs=next_obs,
                done=False,
                code=code,
                next_code=next_code,
                prediction_accuracy=0.5,
            )
        )
    metrics = agent.learn(batch)
    assert "transition_loss" in metrics
    assert "encoder_loss" in metrics
    assert np.isfinite(metrics["transition_loss"])
    assert np.isfinite(metrics["encoder_loss"])
    assert 0.0 <= metrics["prediction_accuracy"] <= 1.0


def test_learn_no_nans(agent: GCMLAgent) -> None:
    batch = []
    for _ in range(agent.config.batch_size):
        obs = _dummy_obs()
        next_obs = _dummy_obs()
        code = agent.act(obs)
        next_code = agent.act(next_obs)
        batch.append(
            TransitionTuple(
                obs=obs,
                action=1,
                reward_intrinsic=0.3,
                next_obs=next_obs,
                done=False,
                code=code,
                next_code=next_code,
                prediction_accuracy=0.7,
            )
        )
    metrics = agent.learn(batch)
    for k, v in metrics.items():
        assert np.isfinite(v), f"{k} not finite: {v}"


def test_train_steps_with_buffer(agent: GCMLAgent) -> None:
    # Populate the buffer.
    obs = _dummy_obs()
    for _ in range(10):
        code = agent.act(obs)
        next_obs = _dummy_obs()
        next_code = agent.act(next_obs)
        agent.buffer.push(
            TransitionTuple(
                obs=obs,
                action=0,
                reward_intrinsic=0.1,
                next_obs=next_obs,
                done=False,
                code=code,
                next_code=next_code,
                prediction_accuracy=0.5,
            )
        )
        obs = next_obs
    metrics = agent.train_steps(2)
    assert metrics  # non-empty
    for v in metrics.values():
        assert np.isfinite(v)


def test_save_load_roundtrip(agent: GCMLAgent, tmp_path) -> None:
    agent.act(_dummy_obs())
    path = str(tmp_path / "agent.pt")
    agent.save(path)
    agent2 = GCMLAgent(agent.config)
    agent2.load(path)
    assert agent2.step_count == agent.step_count
    assert agent2.graph.num_states() == agent.graph.num_states()