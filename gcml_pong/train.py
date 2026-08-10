"""Training loop wiring env + agent with logging, checkpoints, and mutation hooks."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from gcml_pong.agent import GCMLAgent
from gcml_pong.config import GCMLConfig
from gcml_pong.env import PongPixelEnv
from gcml_pong.types import TransitionTuple


class Trainer:
    """Runs the GCML agent against the Pong environment."""

    def __init__(self, config: GCMLConfig) -> None:
        self.config = config
        self.agent = GCMLAgent(config)
        self.env = PongPixelEnv(
            env_id=config.env_id,
            frame_size=config.frame_size,
            frame_stack=config.frame_stack,
            clip_rewards=config.clip_rewards,
            max_episode_steps=config.max_episode_steps,
            noop_max=config.noop_max,
            seed=config.seed,
        )
        self.log_dir = config.log_dir
        self.checkpoint_dir = config.checkpoint_dir
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # Logging accumulators.
        self.log_history: List[Dict[str, float]] = []
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_opponent_points: List[int] = []

        # Mutation state.
        self.mutation_applied = False

    # --- Environment interaction ----------------------------------------------

    def _run_episode(self, train: bool = True) -> Dict[str, float]:
        """Run one episode; returns summary stats."""
        if train:
            self.agent.train()
        else:
            self.agent.eval()

        obs, _ = self.env.reset(seed=self.config.seed)
        total_reward = 0.0
        total_intrinsic = 0.0
        steps = 0
        opponent_points = 0
        done = False

        while not done:
            action = self.agent.act(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Compute intrinsic reward for this transition.
            code = self.agent._last_code
            next_code = self.agent._encode_obs(next_obs)[0]
            signal = self.agent.intrinsic.compute(
                obs,
                code,
                next_code,
                None,  # prediction accuracy computed during learn
                self.agent.step_count,
                next_obs=next_obs,
                slots=self.agent._last_slots,
            )
            intrinsic_reward = self.agent.intrinsic.fused_reward(signal)

            # Store transition in the buffer.
            self.agent.buffer.push(
                TransitionTuple(
                    obs=obs,
                    action=action,
                    reward_intrinsic=intrinsic_reward,
                    next_obs=next_obs,
                    done=done,
                    code=code,
                    next_code=next_code,
                    prediction_accuracy=None,
                )
            )

            # Accumulate stats.
            total_reward += reward
            total_intrinsic += intrinsic_reward
            steps += 1
            if reward < 0:
                opponent_points += 1

            # Learn periodically.
            if train and steps % self.config.learn_every == 0:
                self.agent.train_steps(self.config.learn_steps)

            obs = next_obs

        return {
            "reward": total_reward,
            "intrinsic": total_intrinsic,
            "length": steps,
            "opponent_points": opponent_points,
        }

    # --- Mutation hooks -------------------------------------------------------

    def _apply_mutation_if_due(self, step: int) -> None:
        """Apply control-inversion mutation at the configured step."""
        if (
            self.config.mutation_enabled
            and not self.mutation_applied
            and step >= self.config.mutation_step
        ):
            # Flip the action mapping: Up <-> Down (control inversion).
            self.env._action_map = {
                0: 0,  # Noop stays
                1: 2,  # Up    -> RIGHT (down)
                2: 3,  # Down  -> LEFT  (up)
            }
            self.mutation_applied = True
            print(f"[mutation] Control-inversion applied at step {step}")

    # --- Logging --------------------------------------------------------------

    def _log(self, step: int, metrics: Dict[str, float]) -> None:
        entry = {"step": step, **metrics}
        self.log_history.append(entry)
        # Write incremental JSON log.
        log_path = os.path.join(self.log_dir, "metrics.jsonl")
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _checkpoint(self, step: int) -> None:
        path = os.path.join(self.checkpoint_dir, f"agent_step_{step}.pt")
        self.agent.save(path)
        print(f"[checkpoint] Saved {path}")

    # --- Main loop ------------------------------------------------------------

    def train(self, num_steps: Optional[int] = None) -> None:
        """Run the training loop for `num_steps` environment steps."""
        num_steps = num_steps or self.config.total_steps
        step = 0
        episode_idx = 0
        pbar = tqdm(total=num_steps, desc="GCML training")

        while step < num_steps:
            self._apply_mutation_if_due(step)
            stats = self._run_episode(train=True)
            episode_idx += 1
            step += stats["length"]

            self.episode_rewards.append(stats["reward"])
            self.episode_lengths.append(stats["length"])
            self.episode_opponent_points.append(stats["opponent_points"])

            # Periodic logging.
            if episode_idx % self.config.log_every == 0 or step >= num_steps:
                metrics = {
                    "episode": episode_idx,
                    "episode_reward": stats["reward"],
                    "episode_length": stats["length"],
                    "opponent_points": stats["opponent_points"],
                    "intrinsic_total": stats["intrinsic"],
                    "goal_ema": self.agent.intrinsic.goal_ema(),
                    "progress_ema": self.agent.intrinsic.progress_ema(),
                    "num_states": self.agent.graph.num_states(),
                    "num_transitions": self.agent.graph.num_transitions(),
                    "epsilon": self.agent._epsilon(),
                }
                self._log(step, metrics)
                pbar.set_postfix(
                    {
                        "ep": episode_idx,
                        "len": stats["length"],
                        "opp": stats["opponent_points"],
                        "goal": f"{self.agent.intrinsic.goal_ema():.3f}",
                    }
                )

            # Periodic checkpointing.
            if step % self.config.checkpoint_every < stats["length"]:
                self._checkpoint(step)

            pbar.update(stats["length"])

        pbar.close()
        self._checkpoint(step)
        print(f"Training complete: {episode_idx} episodes, {step} steps")

    def evaluate(self, num_episodes: int = 5) -> Dict[str, float]:
        """Evaluate the agent (no learning) and return summary stats."""
        self.agent.eval()
        rewards = []
        lengths = []
        opponent_points = []
        for _ in range(num_episodes):
            stats = self._run_episode(train=False)
            rewards.append(stats["reward"])
            lengths.append(stats["length"])
            opponent_points.append(stats["opponent_points"])
        return {
            "mean_reward": float(np.mean(rewards)),
            "mean_length": float(np.mean(lengths)),
            "mean_opponent_points": float(np.mean(opponent_points)),
        }

    def close(self) -> None:
        self.env.close()