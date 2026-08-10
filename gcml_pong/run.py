"""CLI entrypoint for the GCML Pong agent.

Usage:
    python -m gcml_pong.run --steps 1000
    python -m gcml_pong.run --steps 50000 --intrinsic novelty,prediction_error
"""

from __future__ import annotations

import argparse
import os
import random
from typing import List, Optional

import numpy as np
import torch

from gcml_pong.config import GCMLConfig
from gcml_pong.train import Trainer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GCML (Goal-Conditioned Cognitive Map Learning) Pong agent"
    )
    parser.add_argument("--steps", type=int, default=None,
                        help="Number of environment steps to run (default: config.total_steps)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: config.seed)")
    parser.add_argument("--intrinsic", type=str, default=None,
                        help="Comma-separated intrinsic signals to enable, e.g. "
                             "novelty,prediction_error,controllability,learning_progress,"
                             "state_rarity,goal_progress")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory for checkpoints")
    parser.add_argument("--log-dir", type=str, default=None,
                        help="Directory for logs")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cpu or cuda")
    parser.add_argument("--mutation", action="store_true",
                        help="Enable control-inversion mutation mid-training")
    parser.add_argument("--mutation-step", type=int, default=None,
                        help="Step at which to apply control-inversion mutation")
    parser.add_argument("--eval", action="store_true",
                        help="Run evaluation only (no learning)")
    parser.add_argument("--eval-episodes", type=int, default=5,
                        help="Number of evaluation episodes")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a checkpoint to load before running")
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_config(args: argparse.Namespace) -> GCMLConfig:
    config = GCMLConfig()
    if args.seed is not None:
        config.seed = args.seed
    if args.steps is not None:
        config.total_steps = args.steps
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir
    if args.log_dir is not None:
        config.log_dir = args.log_dir
    if args.device is not None:
        config.device = args.device
    elif torch.cuda.is_available():
        config.device = "cuda"
    if args.mutation:
        config.mutation_enabled = True
    if args.mutation_step is not None:
        config.mutation_step = args.mutation_step
    if args.intrinsic is not None:
        signals = [s.strip() for s in args.intrinsic.split(",") if s.strip()]
        valid = {
            "novelty",
            "prediction_error",
            "controllability",
            "learning_progress",
            "state_rarity",
            "goal_progress",
        }
        for s in signals:
            if s not in valid:
                raise ValueError(f"Unknown intrinsic signal: {s}")
        config.active_intrinsic_signals = signals
    return config


def run(args: argparse.Namespace) -> None:
    """Set seeds, build env/agent, loop train/eval, checkpoint, apply mutations."""
    config = _build_config(args)
    _set_seed(config.seed)

    trainer = Trainer(config)

    if args.checkpoint is not None:
        trainer.agent.load(args.checkpoint)
        print(f"[run] Loaded checkpoint: {args.checkpoint}")

    try:
        if args.eval:
            stats = trainer.evaluate(num_episodes=args.eval_episodes)
            print(f"[eval] {stats}")
        else:
            trainer.train(num_steps=args.steps)
            # Final evaluation.
            stats = trainer.evaluate(num_episodes=args.eval_episodes)
            print(f"[eval] {stats}")
    finally:
        trainer.close()


def main() -> None:
    args = _parse_args()
    run(args)


if __name__ == "__main__":
    main()