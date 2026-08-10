# GCML Pong — Goal-Conditioned Cognitive Map Learning Agent

A faithful PyTorch reimplementation of the GCML (Goal-Conditioned Cognitive Map
Learning) ideas from the Nature Machine Intelligence 2026 paper, applied to
Atari Pong with **pixel-only observations**.

This agent learns to play Pong by building a **cognitive map** — a categorical
graph of VQ-quantized latent states and transition counts — and by planning over
that map with **neural sampling** (stochastic imagination of trajectories),
driven primarily by **intrinsic motivation** (novelty, prediction error,
controllability, learning progress, state rarity, goal progress). The agent
discovers and tracks the ball and paddle through its intrinsic rewards rather
than merely maximizing score. **No ALE RAM access**: everything is derived from
pixels.

## Architecture

```
pixels (84x84 grayscale, 4-frame stack)
        │
        ▼
VisualEncoder ──► z (latent) ──VQ──► code_idx  (categorical state)
        │                                     │
        ▼                                     ▼
SlotEncoder ──► slots (object-centric)   CognitiveGraph (transitions, visits)
                    │                        ▲
                    ▼                        │
         TransitionModel (categorical    NeuralSamplerPlanner
         table + GRU auxiliary)          (imagined trajectories over graph)
                    │                        │
                    ▼                        ▼
        IntrinsicEngine ◄── fused intrinsic reward ──► action
```

### Modules

| File | Responsibility |
|------|----------------|
| `config.py` | `GCMLConfig` dataclass with all hyperparameters |
| `types.py` | `CategoricalState`, `StateNode`, `Slot`, `IntrinsicSignal`, `TransitionTuple` |
| `env.py` | `PongPixelEnv` — Gymnasium `ALE/Pong-v5` wrapper (84x84, 4-stack, 3 actions) |
| `encoder.py` | `VisualEncoder` (CNN + VQ-VAE codebook with EMA), `SlotEncoder` (slot attention) |
| `graph.py` | `CognitiveGraph` — visited states, transition counters, backward counts, intrinsic accumulation |
| `intrinsic.py` | `IntrinsicEngine` — novelty, prediction error, controllability, learning progress, rarity, goal progress |
| `transition.py` | `TransitionModel` — categorical table `P(next_code | code, action)` + GRU auxiliary |
| `planner.py` | `NeuralSamplerPlanner` — temperature-softmax trajectory sampling + scoring |
| `buffer.py` | `ReplayBuffer` for `TransitionTuple`s |
| `agent.py` | `GCMLAgent` — orchestrates obs→latent→graph→plan→act and learning |
| `train.py` / `run.py` | Training loop, CLI entrypoint, logging, checkpoints, mutation hooks |

## Installation

```bash
cd gcml_pong
pip install -r requirements.txt
```

## Usage

Run a short training/rollout (e.g. 1000 steps smoke test):

```bash
python -m gcml_pong.run --steps 1000
```

### GPU training (Kaggle / Google Colab)

A ready-to-run, GPU-accelerated notebook is included: **`GCML_Pong_GPU_Training.ipynb`**. It works on both **Kaggle** (GPU) and **Google Colab** (Runtime -> Change runtime type -> T4 GPU). It clones the repo, installs dependencies, auto-detects CUDA, trains via `run.py`, and plots the intrinsic / rally metrics.

- **In this repo:** open `GCML_Pong_GPU_Training.ipynb` in Kaggle/Colab.
- **Directly in Colab** (after pushing to GitHub): `https://colab.research.google.com/github/robjlyons/GCML/blob/main/gcml_pong/GCML_Pong_GPU_Training.ipynb`
- Set `TOTAL_STEPS` (e.g. `30000` for a demo, `200000+` for meaningful learning) and optionally enable `ENABLE_MUTATION` for the control-inversion adaptivity test.
- Checkpoints and `logs/metrics.jsonl` are saved to `/content` (Colab) or `/kaggle/working` (Kaggle).

Run with selected intrinsic signals:

```bash
python -m gcml_pong.run --steps 50000 --intrinsic novelty,prediction_error
```

CLI options (see `train.py`/`run.py`): `--steps`, `--seed`, `--intrinsic`,
`--checkpoint-dir`, `--device`, `--mutation`, `--log-dir`.

## Testing

```bash
cd gcml_pong
python -m pytest tests/ -v
```

## Verification (behavioural)

Formal object-correspondence evals are intentionally skipped (user decision).
Acceptance is behavioural:

1. **Longer rallies** — the trained agent keeps the ball in play longer
   (fewer opponent points per episode) than a random-action baseline.
2. **Rising intrinsic curves** — `goal_progress` / `controllability` rise on
   ball-return behaviour, indicating genuine ball/paddle tracking rather than
   score hacking.

Both are verified via logged intrinsic curves and episode-length statistics in
`log_dir`.

## Design Notes

- The planner operates over a **categorical latent graph** (faithful GCML),
  not a pure continuous neural world model.
- A GRU auxiliary transition model compensates for sparse-map regimes early in
  training.
- The intrinsic engine keeps all signals bounded/finite for stable learning.
- Control-inversion adaptivity (mutating the action mapping mid-training) is
  supported via `--mutation` and documented in `operators.md`.
- **Action mapping:** With `full_action_space=False`, `ALE/Pong-v5` exposes a
  `Discrete(6)` space over the minimal action set
  `[NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE]`. In Pong, `RIGHT` moves the
  right (agent) paddle **down** and `LEFT` moves it **up**; we remap these to
  the reduced `{Up, Down}` control space (see `env.py` and `operators.md`).
- The Atari envs are registered with gymnasium via an explicit `import ale_py`
  in `env.py`, since plugin entry-point discovery may be unavailable; `reset`
  also auto-serves the ball with FIRE so the game starts in play.
- **Known environment quirk:** because `gcml_pong/types.py` shadows the Python
  stdlib `types` module if the package directory is placed directly on
  `PYTHONPATH`, always run against the **parent** of `gcml_pong/` (e.g.
  `python -m gcml_pong.run` from `/Users/rob/Documents/Cline`), or install the
  package properly (see `requirements.txt` / a `pip install -e .`).
