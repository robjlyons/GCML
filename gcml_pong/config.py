"""GCML configuration dataclass and default hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class GCMLConfig:
    """Central hyperparameter container for the GCML Pong agent.

    All values are defaults; individual experiments can override.
    """

    # --- Environment ---
    env_id: str = "ALE/Pong-v5"
    frame_size: int = 84
    frame_stack: int = 4
    num_actions: int = 3  # Noop, Up, Down
    grayscale: bool = True
    clip_rewards: bool = True
    max_episode_steps: int = 10_000
    noop_max: int = 30  # no-op reset steps

    # --- Visual encoder (CNN + VQ-VAE) ---
    latent_dim: int = 64
    codebook_size: int = 256  # K discrete codes
    cnn_channels: Tuple[int, int, int, int] = (32, 64, 64, 64)
    cnn_kernels: Tuple[int, int, int, int] = (8, 4, 3, 3)
    cnn_strides: Tuple[int, int, int, int] = (4, 2, 1, 1)
    feature_dim: int = 64  # output channels of last conv
    commitment_beta: float = 0.25
    codebook_ema_decay: float = 0.99
    codebook_ema_epsilon: float = 1e-5

    # --- Slot encoder ---
    num_slots: int = 4
    slot_dim: int = 64
    slot_iterations: int = 3
    use_slot_encoder: bool = True

    # --- Cognitive graph ---
    max_states: int = 20_000  # hard cap on categorical states
    state_cap_eviction: int = 1  # evict N least-visited states when full

    # --- Transition model ---
    transition_table_sparse_threshold: int = 5  # min counts before GRU dominates
    gru_hidden_dim: int = 128
    transition_lr: float = 1e-3

    # --- Planning ---
    plan_horizon: int = 8
    plan_n_samples: int = 64
    plan_temperature: float = 1.0
    plan_top_k: int = 5
    plan_sample_temp_min: float = 0.5  # annealing floor for sampling temperature
    plan_random_action_prob: float = 0.1  # stochasticity during planning

    # --- Intrinsic rewards ---
    intrinsic_novelty_w: float = 0.20
    intrinsic_pred_err_w: float = 0.20
    intrinsic_control_w: float = 0.20
    intrinsic_progress_w: float = 0.20
    intrinsic_rarity_w: float = 0.10
    intrinsic_goal_w: float = 0.10
    # weights are normalized to sum to 1 at runtime
    novelty_pseudo_count: float = 1.0
    novelty_decay: float = 0.999
    pred_err_ema_alpha: float = 0.95
    learning_progress_window: int = 100
    rarity_temperature: float = 1.0
    goal_progress_window: int = 50
    goal_reward_signal_enabled: bool = True

    # --- Agent / RL ---
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 200_000
    epsilon_noop_prob: float = 0.1
    gamma: float = 0.99
    lr: float = 1e-3
    encoder_lr: float = 1e-3
    encoder_target_update_freq: int = 500
    batch_size: int = 32
    buffer_capacity: int = 100_000
    learn_every: int = 4
    learn_steps: int = 1
    reward_intrinsic_gamma: float = 0.99  # for intrinsic return accumulation
    use_external_reward: bool = True

    # --- Training loop ---
    total_steps: int = 2_000_000
    eval_every: int = 50_000
    eval_episodes: int = 5
    log_every: int = 1_000
    checkpoint_every: int = 200_000
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    seed: int = 0

    # --- Device ---
    device: str = "cpu"  # set to "cuda" if available

    # --- Mutation hooks (control-inversion adaptivity) ---
    mutation_enabled: bool = False
    mutation_step: int = 1_000_000  # flip control sense at this step (if enabled)

    # --- Misc ---
    debug_nan_check: bool = True

    # --- Derived / optional UI fields kept for compatibility ---
    # Which intrinsic signals to compute (subset selection).
    active_intrinsic_signals: List[str] = field(
        default_factory=lambda: [
            "novelty",
            "prediction_error",
            "controllability",
            "learning_progress",
            "state_rarity",
            "goal_progress",
        ]
    )

    def intrinsic_weights(self) -> List[float]:
        """Return the intrinsic weight vector aligned with `active_intrinsic_signals`.

        Weights are read from the named fields and normalized to sum to 1.
        """
        named = {
            "novelty": self.intrinsic_novelty_w,
            "prediction_error": self.intrinsic_pred_err_w,
            "controllability": self.intrinsic_control_w,
            "learning_progress": self.intrinsic_progress_w,
            "state_rarity": self.intrinsic_rarity_w,
            "goal_progress": self.intrinsic_goal_w,
        }
        weights = [named[sig] for sig in self.active_intrinsic_signals]
        total = sum(weights)
        if total <= 0:
            return [0.0] * len(weights)
        return [w / total for w in weights]