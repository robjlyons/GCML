# Implementation Plan
## GCML Agent for Pixel-Observation Pong with Intrinsic Rewards

> **Framework note:** This is a pure Python/PyTorch reimplementation of the GCML (Goal-Conditioned Cognitive Map Learning) ideas from the Nature Machine Intelligence 2026 paper — **not** the original POWER-KI language. PyTorch powers the visual encoder. **No RAM access** means we derive everything from pixel frames; we never read ALE RAM or game-state memory.

[Overview] Implementing a faithful GCML (Cognitive Map Learning) agent that plays Atari Pong from pixels using a learned categorical (VQ) latent state, a cognitive transition map, neural-sampling generative planning, and intrinsic rewards designed to make the agent discover and track the ball and paddle rather than merely maximize score.

This is a greenfield project in an empty working directory (`/Users/rob/Documents/Cline`). We reproduce GCML's core ideas—cognitive maps, latent state discovery, generative imagination, and intrinsic motivation—as a clean, runnable PyTorch package. The agent's only contract with the environment is `obs: image -> action: discrete`. All state, object, and motion information is inferred from pixels, never from RAM. Pong is the first benchmark; the architecture generalizes to other pixel-observation envs without environment-specific code beyond an env wrapper.

The system comprises: (1) a **pixel visual encoder** compressing a frame-stack into a compact latent plus object-centric slots; (2) an **episodic/cognitive graph** storing visited categorical states with transition counts and intrinsic statistics; (3) a **transition model** learning `P(z_{t+1} | z_t, a)` over the discrete categorical space with a GRU auxiliary for sparse-map correction; (4) a **neural-sampling planner** that stochastically samples imagined trajectories over the cognitive map to score action sequences; and (5) an **intrinsic reward engine** fusing novelty, prediction error, controllability, learning-progress, and state-rarity signals so ball/paddle behaviour is attractive before external reward is understood. Because the user chose the "faithful" path, the planner operates over a categorical latent graph rather than a pure continuous neural world model.

[Types] The type system defines the discrete categorical latent state (VQ codes), the cognitive graph, and the composed intrinsic reward.

**Data structures:**

- `CategoricalState` — a discrete state in the cognitive map.
  - `code_idx: int` — VQ codebook index (0..K-1).
  - `embedding: torch.Tensor[K, D]` — shared codebook of continuous centroids.
  - Position/velocity/object fields are *learned* macro-features of the state, not hard-coded.

- `CognitiveGraph` — the core GCML cognitive map.
  - `states: Dict[int, StateNode]`
  - `transitions: Dict[Tuple[int,int], Counter]` — `(code_idx, action) -> counts of next state ids`.
  - `intrinsic: Dict[int, float]` — accumulated intrinsic potential per state.
  - `visit_counts: Dict[int, int]`
  - `successor_backward: Dict[Tuple[int,int], Counter]` — used for control-inversion adaptivity.

- `StateNode` — node metadata.
  - `id: int`, `visits: int`, `first_seen_step: int`
  - `predictive_uncertainty: float` (running avg of transition prediction error)
  - `prototype_image: torch.Tensor | None` (optional diagnostic)

- `Slot` — object-centric latent.
  - `code: int`, `presence: float`
  - `position: torch.Tensor[D_emb]` (soft spatial features from CNN maps)
  - `velocity_hint: torch.Tensor[T]` (difference across temporal stack)

- `TransitionModel` — faithful categorical table `P(next_code | code, action)` plus a GRU auxiliary that emits logits when table is sparse.

- `IntrinsicSignal` — named components: `novelty`, `prediction_error`, `controllability`, `learning_progress`, `state_rarity`, `goal_progress`.

- `GCMLConfig` — dataclass holding all hyperparameters (see Functions).

- `TransitionTuple` — `(obs, action, reward_intrinsic, next_obs, done, code, next_code, predicted_logits, prediction_accuracy)`.

**Validation rules:** code indices are bounded `[0, K)`; transition counts are non-negative integers; intrinsic weights are non-negative floats summing to 1 (for the weighted combination); all tensors are on the configured device.

[Files] All files are new under the project root `/Users/rob/Documents/Cline/gcml_pong/`; no existing files are modified, deleted, or moved.

- `gcml_pong/requirements.txt` — pinned dependencies.
- `gcml_pong/README.md` — usage and architecture summary.
- `gcml_pong/config.py` — `GCMLConfig` dataclass and default values.
- `gcml_pong/types.py` — `CategoricalState`, `StateNode`, `Slot`, `IntrinsicSignal`, `TransitionTuple`, `CognitiveGraph` stubs.
- `gcml_pong/env.py` — `PongPixelEnv`: Gymnasium `ALE/Pong-v5` wrapper producing 84x84 grayscale frames, frame-stacking (4), no-op reset, action-space reduction to Noop/Up/Down, reward clipping option, and `reset/step` yielding stacked uint8 arrays.
- `gcml_pong/encoder.py` — `VisualEncoder` (CNN + VQ-VAE codebook) and `SlotEncoder` (slot attention over CNN features).
- `gcml_pong/transition.py` — `TransitionModel` (categorical table + GRU auxiliary) and its loss.
- `gcml_pong/graph.py` — `CognitiveGraph` implementation: add/visit state, record transition, backward successor counts, intrinsic accumulation.
- `gcml_pong/intrinsic.py` — `IntrinsicEngine`: computes novelty (count-based), prediction_error, controllability (empowerment proxy), learning_progress, state_rarity; weighted fusion; `goal_progress` hooks.
- `gcml_pong/planner.py` — `NeuralSamplerPlanner`: samples imagined trajectories over the graph with temperature-softmax, scores by intrinsic potential + reachability, selects top-`k` action sequences, returns next action.
- `gcml_pong/agent.py` — `GCMLAgent`: orchestrates obs->latent->graph->plan->act, and `learn()` updates encoder, transition model, graph, and intrinsic stats from a replay buffer.
- `gcml_pong/buffer.py` — `ReplayBuffer` for `TransitionTuple`s.
- `gcml_pong/train.py` — training loop wiring env + agent; periodic eval, logging, checkpointing, and mutation hooks (control-inversion test).
- `gcml_pong/run.py` — CLI entrypoint (`python -m gcml_pong.run --env Pong --intrinsic novelty,prediction_error`).

[Functions] New functions designed to be called behind the `GCMLAgent` interface `agent.act(obs)` / `agent.learn(...)`; no existing functions exist.

- `PongPixelEnv.reset() -> np.ndarray` — returns stacked, grayscale, 84x84 frames. `step(a) -> (obs, reward, done, info)`.
- `VisualEncoder.encode(stack) -> torch.Tensor[D]` — CNN -> latent `z_t`. `quantize(z) -> (code_idx, commitment_loss)` — VQ codebook lookup with EMA update.
- `SlotEncoder.slots(features) -> List[Slot]` — slot attention producing object-centric latents with soft positions and velocity hints.
- `TransitionModel.logits(code, action, slots) -> torch.Tensor[K]` — predicts next code distribution. `loss(...) -> Tensor`.
- `CognitiveGraph.visit(code)` — increments visits; `record_transition(s,a,ns)` — updates forward/backward counters; `get_intrinsic(code) -> float`.
- `IntrinsicEngine.compute(obs, code, next_code, pred_acc, ts) -> IntrinsicSignal` — evaluates each signal and fuses weighted.
- `NeuralSamplerPlanner.plan(code, horizon, n_samples) -> int action` — samples trajectories, scores, returns action (see Implementation Order for restriction).
- `GCMLAgent.act(obs) -> int` — encode, update graph, plan, optionally epsilon-explore. `GCMLAgent.learn(batch) -> dict` of losses; `GCMLAgent.train_steps()` outer loop.
- `run(argparse.Namespace)` — sets seeds, builds env/agent, loops train/eval, checkpoints, applies scheduled mutations.

[Classes] All classes are new.

- `VisualEncoder(nn.Module)` — CNN(s); `forward(stack) -> (z_logits, z, code_idx, commitment_loss)`; codebook `learned_embeddings` with EMA.
- `SlotEncoder(nn.Module)` — slot attention over `VisualEncoder` features; `forward(features) -> (slots, masks)`.
- `TransitionModel(nn.Module)` — `logits_table` (K x A x K) + `GRUCell` auxiliary; `forward(code, action, slots) -> logits`; `loss(logits, next_code)`.
- `CognitiveGraph` — plain class; methods per Functions.
- `IntrinsicEngine` — plain class; holds config, running means, learning-progress tracker.
- `NeuralSamplerPlanner` — plain class; sampling + scoring (variance-aware).
- `ReplayBuffer` — deque of `TransitionTuple`.
- `GCMLAgent` — orchestrator composing the above; train/eval modes.
- `PongPixelEnv(gym.Wrapper)` — wraps `ALE/Pong-v5`; `observation_space=Box(0,255,(84,84,4),uint8)`; `action_space=Discrete(3)`.
- `run` module-level in `train.py`/`run.py` (see Files).

[Classes] (continued — inheritance) `VisualEncoder`, `SlotEncoder`, `TransitionModel` inherit `torch.nn.Module`. `PongPixelEnv` inherits `gymnasium.Wrapper`. `GCMLAgent` composes (no heavy inheritance). All are in the files listed under [Files].

[Dependencies] New dependencies pinned in `gcml_pong/requirements.txt`.

- `torch>=2.1` — encoder, transition GRU, VQ codebook.
- `gymnasium[atari]>=0.29` — `ALE/Pong-v5` environment.
- `ale-py>=0.8` — Atari Learning Environment backend (still pixel-only; we do not read RAM).
- `opencv-python-headless` — resizing/preprocessing frames to 84x84 grayscale.
- `numpy>=1.24`
- `tqdm` — training progress/logging.
- Optional: `tensorboard` or `wandb` for reward/loss curve logging (kept optional).

[Testing] A lightweight validation strategy; the user opted out of formal object-correspondence evals, so verification is behavioural.

- `gcml_pong/tests/test_env.py` — env returns stacked 84x84 uint8; action reduction; seed reproducibility.
- `gcml_pong/tests/test_encoder.py` — forward shapes; `code_idx in [0,K)`; commitment loss scalar and finite.
- `gcml_pong/tests/test_graph.py` — transition counts increment; visit counts; backward counter symmetry.
- `gcml_pong/tests/test_intrinsic.py` — novelty decreases on revisit; prediction-error signal finite; weights sum to 1.
- `gcml_pong/tests/test_planner.py` — returns valid action index; deterministic for fixed seed.
- `gcml_pong/tests/test_agent.py` — one `act`+`learn` step runs end-to-end on a dummy or short Pong episode; no NaNs; losses finite.
- `gcml_pong/tests/test_smoke.py` — `python -m gcml_pong.run --steps 1000` executes without error.
- **Behavioural acceptance:** after training, the agent should (a) keep the ball in play longer (fewer opponent points per episode) than a random agent baseline, and (b) show rising intrinsic `goal_progress`/`controllability` on ball-return events, indicating ball/paddle tracking — NOT simply a higher score. We verify via logged intrinsic curves and episode-length stats, per the user's decision to skip formal object-correspondence evals.

[Implementation Order] Implement in dependency order so each module is testable before integration.

1. Scaffold project dirs, `requirements.txt`, `config.py`, `types.py`, `README.md`.
2. Implement `env.py` (`PongPixelEnv`) + `test_env.py`; verify frames/actions.
3. Implement `encoder.py` (`VisualEncoder`, `SlotEncoder`) + tests.
4. Implement `graph.py` (`CognitiveGraph`) + tests.
5. Implement `intrinsic.py` (`IntrinsicEngine`) + tests.
6. Implement `transition.py` (`TransitionModel`) + tests.
7. Implement `planner.py` (`NeuralSamplerPlanner`) + tests.
8. Implement `buffer.py` (`ReplayBuffer`).
9. Implement `agent.py` (`GCMLAgent`) + `test_agent.py`.
10. Implement `train.py`/`run.py` (CLI, logging, checkpoints, mutation hooks) + `test_smoke.py`.
11. Add `gcml_pong/operators.md` (optional notes on control-inversion support); final end-to-end smoke run and README polish.