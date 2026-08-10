# Operators & Control-Inversion Adaptivity

This document describes the behavioural "operators" the GCML agent uses to act
and adapt, and how to exercise them via the CLI.

## Action Space (Pong)

The environment exposes three reduced actions for the agent:

| Reduced index | Semantics          | ALE/Pong-v5 gym index |
|---------------|--------------------|-----------------------|
| 0             | Noop (hold)        | 0 (NOOP)              |
| 1             | Move paddle **up** | 3 (LEFT)              |
| 2             | Move paddle **down**| 2 (RIGHT)            |

> Note: With `full_action_space=False`, the ALE/Pong-v5 `Discrete(6)` indices
> map to the minimal action set `[NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE,
> LEFTFIRE]`. In Pong, `RIGHT` moves the right (agent) paddle **down** and
> `LEFT` moves it **up**. We remap these to the reduced `{Up, Down}` space so
> the learning algorithm reasons over an intuitive control.

## The Cognitive Map as an Operator Graph

The cognitive graph (`CognitiveGraph`) is the set of "operators": state nodes
(categorical VQ codes) connected by directed, weighted transitions
`(code, action) -> next_code`. Each action is an operator that, when applied in
a state, samples a successor. The graph also stores backward successor counts
(`successor_backward`) which support **control-inversion** analysis: if the
action semantics flip mid-training, the backward counts reveal which action
actually produced a given transition, enabling recovery.

## Intrinsic Operators

The `IntrinsicEngine` defines six intrinsic "operators" (signals) that score
each transition:

- `novelty` — count-based pseudo-count; high for rare states.
- `prediction_error` — 1 minus transition-model accuracy.
- `controllability` — empowerment proxy: how many distinct successors are
  reachable from a state.
- `learning_progress` — improvement in prediction error over a window.
- `state_rarity` — inverse visit frequency (temperature-scaled).
- `goal_progress` — pixel-derived ball-return activity (right-half motion).

These are fused by configurable weights (defaults sum to 1) into a single
intrinsic reward that drives the planner's imagined-trajectory scoring.

## Control-Inversion Mutation (Behavioural Operator)

The trainer supports a **control-inversion** mutation: at a configured step, the
reduced `Up`/`Down` actions are swapped (Up -> DOWN, Down -> UP). This simulates
a change in the control semantics the agent must adapt to.

Enable it via:

```bash
python -m gcml_pong.run --mutation --mutation-step 100000 --steps 200000
```

When the mutation fires, `Trainer._apply_mutation_if_due` swaps the instance
action map. The agent can exploit the backward successor counts
(`successor_backward`) to detect and adapt to the inverted mapping.

## CLI Recap

```bash
# 1000-step smoke run
python -m gcml_pong.run --steps 1000

# Selected intrinsic signals
python -m gcml_pong.run --steps 50000 --intrinsic novelty,prediction_error

# Control-inversion adaptivity
python -m gcml_pong.run --steps 200000 --mutation --mutation-step 100000

# Evaluation only
python -m gcml_pong.run --eval --eval-episodes 10
```

## Verification Strategy

Because formal object-correspondence evals are intentionally skipped (user
decision), acceptance is behavioural:

1. **Longer rallies** — mean opponent points per episode drops versus a random
   baseline (fewer opponent scores ⇒ ball kept in play longer).
2. **Rising intrinsic curves** — `goal_progress` / `controllability` EMA values
   rise on ball-return behaviour, indicating ball/paddle tracking rather than
   score hacking.

These are observable in `logs/metrics.jsonl` (`goal_ema`, `progress_ema`,
`opponent_points`, `episode_length`).