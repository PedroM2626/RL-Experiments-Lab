# The JAX Port of ProcGen

> Part of the study's documentation — start at the [README](../README.md). Sections 13–16: scope note, trajectory, status, parity, the full grid, MARL and temporal results, process references. Section numbers are the README's original ones, so every `§x.y` reference in the code, tests and other pages still names the same section.

## 13. Scope and Restoration Note (04/09/2026) — Why this README was Restored

### 13.1. Background Context

This repository transitioned through three distinct phases, all preserved within Git commit history for auditing:

1. **ProcGen/SB3 Phase (this study, commit `4f84ed3`).** The original systematic benchmark on real `ProcGen` using `Stable-Baselines3`/`PyTorch` — sections 1–12 above. This constitutes the scientific core of the project.
2. **JAX/Craftax/Brax/MARL Phase (commits `5e88c16`–`6d450fa`).** An exploration rewriting environments in `JAX`/`Flax`/`Optax` featuring `Craftax`, `Brax`, `MPE`, offline boxing, and combinatorial grids. Protocols, budgets, metrics, and dynamics differed substantially from the ProcGen study (e.g., symbolic Craftax episodic return vs pixel ProcGen reward; `8M` steps vs `100k`; throughput measured on non-comparable workloads).
3. **JAX-Port-of-ProcGen Phase (Sep/2026).** A systematic initiative to reconstruct the **exact** study in `JAX` to reproduce the identical experimental design at substantially higher throughput (detailed in section 14).

On `04/09/2026`, by explicit design decision, **all phase 2–3 exploration scaffolding outside the study scope was removed from the working tree**, and **the repository was restored to the exact state of commit `4f84ed3`**. Sections 1–12 above are, therefore, **the byte-for-byte documentation of the original ProcGen study** — no numbers, tables, or conclusions were altered in this restoration.

### 13.1.1. Methodological Rationale for Returning to ProcGen

Through empirical profiling, training wall-clock time in Craftax was found to be **virtually identical to ProcGen** (runs requiring millions of steps, multi-hour grids), yet with **significantly reduced academic depth** — lacking the published generalization protocol (`200` train vs `0` unseen), lacking the 16 architectures × 5 games × 5 seeds grid, and without CI/Cohen's d/AUC/dual-eval/budget-scaling rigor. Computational resources were being expended for a fraction of the scientific rigor. Consequently, the optimal methodological path was **returning to ProcGen and accelerating it** — maintaining the rigorous study while resolving its sole bottleneck (throughput) via a faithful JAX port, rather than compromising on experimental depth. Sections 14–16 document this work.

### 13.2. Academic Justification for Scaffolding Removal

Removal is framed not as lost effort, but as an essential measure of internal validity:

- **Construct Validity.** Aggregating two benchmarks with divergent reward semantics, episode horizons, and budgets (`Craftax 8M` vs `ProcGen 100k`) within a single `README`/`results/` invites invalid comparisons between incommensurable quantities. Generalization literature in RL (Cobbe et al., ProcGen) mandates a fixed protocol per study.
- **Reproducibility.** The ProcGen study relies strictly on `Python ≤3.10` + `procgen 0.10.7` + `gym 0.26.2` + `torch cu121` (section 5 and `requirements.txt`), whereas the exploratory JAX suite required `Python 3.12` + `jax 0.11` + `craftax`/`brax`. Maintaining both within the same virtual environment breaks dependency resolution on both sides (the `numpy<2` vs `numpy 2.x` conflict in section 14.3 is a direct example).
- **Traceability.** All excised code remains fully retrievable via Git history (`git log --oneline`, `git show 5e88c16:...`, `git show 6d450fa:...`). History was not rewritten; the working tree was simply aligned with the study's scope.

### 13.3. Inventory of Restored and Archived Components

**Archived from the working tree (preserved in Git history):** `src/` (JAX trainers: `ppo.py`, `dqn.py`, `marl_*`, `continuous_rl.py`, `offline_rl.py`, `recurrent_ppo.py`, `eval_utils.py`, `procgen_parity_modules.py`, `procgen_env.py`, `procgen_ppo.py`), `experiments/` (12 JAX/Craftax/Brax/MARL benchmarks), `figures/` (9 JAX figures), `results/` JAX artifacts (`*_benchmarks_results.json`, `boxing_*`, `dataset_boxing_expert.npz`, `procgen_parity_master_results.json`, `combinatorial_grid_results.json`, `results/logs/`, `boxing_final_results.txt`), standalone scripts (`run_all_procgen_combinations.py`, `run_combinatorial_grid.py`, `run_convergence_*.sh`, `run_full_benchmark.py`, `run_smoke_test.py`, `bench_*.py`, `smoke_procgen.py`, `diag_env.sh`, `probe_procgen.sh`, `setup_procgen_env.sh`, `_verify_pg.py`, `_probe_pg3.py`), and build caches (`.jax_compile_cache/`, `__pycache__/`).

**Restored to state `4f84ed3`:** All root `compare_*.py` scripts, `models/` (`sb3_extractors.py`, `cnn_attention.py`, `cnn_classic.py`, `combined_extractors.py`, `world_model_extractors.py`), `core/procgen_wrapper.py`, `*_analysis.py`, `re_eval_*.py`, `visualize_*.py`, pinned `requirements.txt` (ProcGen), original `.gitignore`, and original `results/` (JSONs + PNGs for sections 3–12).

> **Accuracy note (23/09/2026):** "preserved in Git history" holds for the bulk of the inventory — `git log --all --diff-filter=A --name-only` confirms 29 `src/` modules, 20+ `experiments/` benchmarks and the JAX `results/*.json` artifacts are retrievable (e.g. `git show 5e88c16:src/ppo.py`). It does **not** hold for every name in the list above: the throwaway helper scripts `setup_procgen_env.sh`, `probe_procgen.sh`, `diag_env.sh`, `smoke_procgen.py`, `_verify_pg.py` and `_probe_pg3.py`, plus `boxing_final_results.txt` and `combinatorial_grid_results.json`, were never committed and are gone. They were scratch tooling and one duplicate of `combinatorial_matrix_results.json`, so nothing in sections 1–19 depends on them.

### 13.4. Purpose of Sections 14–16

Sections 1–12 remain frozen as the scientific record of the completed study. Sections 14–16 serve as the **methodological research log**: documenting, with identical academic rigor, **the trajectory, decisions, architectural choices, and adaptations** encountered while porting this study to JAX — including verified milestones (Gates PA0 and PA1 cleared, §14.3 and §15.1), discarded paths, and open objectives. No metrics in sections 1–12 are altered here; this constitutes meta-documentation of process, not new study outcomes.

## 14. Trajectory of the JAX-Port-of-ProcGen — Objective, Decisions, and Gate PA0

### 14.1. Core Objective and Selected Route (Path A)

The objective was never "accumulate disparate benchmarks in JAX", but rather **"the ProcGen study, executed faster"**. Among possible alternatives, **Path A — faithful porting of the ProcGen study to JAX** — was explicitly chosen:

> Reconstruct the **exact** study in JAX: Authentic ProcGen (`envpool`/CPU) + **16 architectures × 5 games × 5 seeds × 100k steps** + **95% CI / Cohen's d / AUC / dual-evaluation (stoch+det) / budget-scaling**. Expected speedup: ~**10×** over SB3 throughput (~`300 FPS` legacy on `cuda`), preserving identical experimental design.

Rejected alternatives included: (B) substituting ProcGen with JAX/Craftax — rejected because symbolic/pixel Craftax and pixel ProcGen possess divergent observation spaces, transition dynamics, and generalization regimes, meaning "PPO ≫ DQN on Craftax" fails to answer "which visual extractor generalizes best on ProcGen"; and (C) reimplementing ProcGen natively in pure JAX — rejected as intractable (ProcGen is C++/OpenGL with proprietary procedural generation; rewriting it introduces a different environment rather than accelerating the existing benchmark).

Path A necessitated a hybrid architecture: **CPU environment pipeline + JAX GPU learner** — vectorized ProcGen environments hosted on CPU feeding a batched PPO learner implemented in JAX on the GPU.

### 14.2. Phased Roadmap and Resource Constraints

Prior to implementing learner logic, a phased plan with strict viability gates was established:

- **PA0 (Compatibility):** Prove that `procgen 0.10.7` and `jax[cuda12]` coexist and operate (env simulation + GPU acceleration) within the same interpreter environment. Exit criterion: `PROCGEN_JAX_OK` — initialize headless `coinrun` and execute a JAX kernel on `cuda:0` within the same virtual environment.
- **PA1 (Throughput):** Construct the vectorized CPU→GPU pipeline and measure empirical FPS against the ~`300 FPS` SB3 legacy baseline.
- **PA2+ (Fidelity):** Implement the 16 extractors and the full evaluation suite (CI/Cohen/AUC/dual-eval/budget-scaling), validating numerical parity on a subset before launching the full grid.

As a prerequisite for PA0, running background workloads were safely terminated (caching intermediate JSONs) to release GPU VRAM, and the host environment was profiled with `diag_env.sh`. Maintaining a single concurrent job on the 8 GB GPU prevents VRAM out-of-memory errors.

### 14.3. Gate PA0 — Diagnostics, Roadblocks, Probing, and Resolution

**Initial Diagnostic (Informative Failure).** The active environment had `Python 3.12` + `JAX 0.11.1` + operational `cuda:0`, but `pip` could not locate **any** compatible wheel for `procgen`: `procgen 0.10.7` distributes wheels up to `cp310`. The host lacked `Python 3.10` or conda toolchains, and ProcGen requires compiled C++ extensions. Compiling from source without `cmake` was error-prone. Resolving environment compatibility was a non-negotiable prerequisite.

**Feasibility Probing (`probe_procgen.sh`).** Two empirical questions were addressed: (1) Does a valid `manylinux` wheel for `procgen 0.10.7` exist for `cp310`? Yes — `procgen-0.10.7-cp310-cp310-manylinux...whl` installs cleanly without local compilation. (2) Can `Python 3.10` be acquired on `Ubuntu 24.04` via reputable packaging channels? Yes, via the `deadsnakes` PPA. Verdict: **VIABLE**.

**Environment Setup (`setup_procgen_env.sh`).** Executed pipeline: `Python 3.10` (deadsnakes) + dedicated virtual environment + `procgen` (wheel) + `jax[cuda12]`. Interpreter and venv configuration completed rapidly; JAX CUDA wheel installation was the primary I/O bottleneck. Initial validation revealed two specific issues, resolved and documented below:

| # | Diagnostic Symptom | Root Cause | Implemented Resolution |
|---|---|---|---|
| 1 | `numpy` ABI conflict: `procgen` requires `numpy<2.0`, but default JAX installation pulled `numpy 2.2.6` | Divergent dependency bounds (legacy C++ extension vs modern JAX ecosystem) | Pinned `numpy==1.26.4` in the port venv; residual `ml-dtypes` warning is harmless (GPU test kernel executed successfully) |
| 2 | Initial test script targeted `gymnasium`, but ProcGen registers within `gym 0.26.2` (legacy 4-tuple `step` API) | Original study bridges this via wrapper (`core/procgen_wrapper.py`); probe script attempted direct lookup in the wrong namespace | Updated verification script (`_verify_pg.py`) to legacy `gym` API; explored vectorized C++ interface in `_probe_pg3.py` (`gym3`) |

**Validation (Gate Cleared, Re-verified on 04/09/2026).** Following adjustments, `PROCGEN_JAX_OK` was achieved in headless WSL2 under `py3.10`: `coinrun` initializes with observation shape `(64,64,3)` `uint8` and `Discrete(15)` action space, and JAX executes on `cuda:0` (verified: `jax 0.6.2`, `devices=[CudaDevice(id=0)]`, matmul reduction produces `1073741824.0`). Verified stack: `JAX 0.6.2` + `flax 0.10.7` + `optax 0.2.8` + `numpy 1.26.4` + `procgen 0.10.7` (with `gym 0.26.2`, `gymnasium 1.3.0`, `gym3 0.3.3`).

### 14.4. Summary of Design Decisions and Technical Adjustments

| Decision / Adjustment | Alternative Considered | Criteria and Outcome |
|---|---|---|
| Path A (faithful port) vs B (Craftax substitute) vs C (native JAX rewrite) | Path B was computationally cheaper; C was "pure JAX" | Experimental fidelity took priority: only Path A addresses the research question without altering environment dynamics |
| Terminate Craftax grid prior to PA0 | Run setup concurrently | 8 GB VRAM cannot safely sustain concurrent GPU training and compilation; clean termination with serialized JSON |
| `deadsnakes` + dedicated `py3.10` venv | Compile ProcGen under `py3.12`, or conda/pyenv | `cp310` wheel is pre-built; dedicated venv isolates the `numpy` version conflict from the SB3 study environment |
| Pin `numpy 1.26.4` | Force `numpy 2.x` | Strict requirement of ProcGen C++ extension (`<2`); JAX operates nominally on `1.26` |
| Validate via `gym 0.26.2` (and probe `gym3`) rather than direct `gymnasium` | Uniformly enforce `gymnasium` | ProcGen environment registry is natively `gym`; the port preserves the established wrapping boundary |
| Archive exploratory JAX scaffolding from working tree (section 13) | Keep setup scripts alongside main study | Cleanliness of repository and dependencies: SB3 study remains reproducible with a single `requirements.txt`; scaffolding is preserved in Git history |

## 15. Current Status, Boundaries, and Full Grid Completion (PA2-Speed Complete; Parity Complete)

**Current Status.** The primary working tree remains the fully reproducible ProcGen/SB3 study (sections 1–12; reproduction commands in section 5). The JAX port, co-located on `main` under `jax_port/` (without modifying root study files), spans the full experimental design: 13 backbones, PPO/A2C, DQN/QR-DQN, ICM/RND/NGU, data augmentations, 4-arm HRL, stoch+det+gap evaluation, statistical metrics (CI/Cohen/AUC), and the full 615-cell multi-seed parity grid — completely executed and serialized in `jax_port/artifacts/analysis_full.json` (§15.4.2).

> **Evidence note (23/09/2026):** the raw per-cell grid outputs are git-ignored, so `jax_port/artifacts/cells_summary.json` (897 cells = 865 evaluated + 32 MARL) is the committed record they were reduced to. `python -m jax_port.analyze_grade --from_summary jax_port/artifacts/cells_summary.json` regenerates `analysis_full.json` from that record alone, and `tests/test_grid_analysis.py` fails if the two drift apart. `analyze_grade.py` resolves its own paths and refuses to overwrite a richer analysis with a thinner one (previously a fresh clone silently rewrote the aggregate into an empty file). The top-1-vs-top-2 `overlap` flag in `jax_port/stats.py` is also corrected: its condition was inverted in a way that reported non-overlap almost always, overstating significance — the rankings themselves are unchanged and the regenerated aggregate matches the published one.

### 15.1. PA1 — Pipeline and Measured Throughput (04/09/2026, venv `/root/procgen-jax`, WSL2, `coinrun`, Random Actions, 3000 Steps)

Reproducible command (executed via WSL, without torch/sb3/cv2 dependencies in the port venv):

```bash
wsl -e env PYTHONPATH=/mnt/c/Users/Acer/Downloads/MLE \
  /root/procgen-jax/bin/python \
  /mnt/c/Users/Acer/Downloads/MLE/jax_port/bench_throughput.py \
  --game coinrun --num-envs 1 4 16 --steps 3000 --seed 42 \
  --out /mnt/c/Users/Acer/Downloads/MLE/jax_port/artifacts/pa1_throughput.json
```

| `num_envs` | Raw Env FPS (CPU, autoreset) | Env→GPU FPS (Transfer + `JIT uint8→float32 /255` with step synchronization) |
|---:|---:|---:|
| 1 | 12,618.2 | 301.5 |
| 4 | 13,272.9 | 910.1 |
| 16 | 18,695.5 | 3,023.8 |

Source: `jax_port/artifacts/pa1_throughput.json`. Standard `gym`/`np.bool8` deprecation warnings during execution are expected due to legacy ProcGen bindings.

> **Empirical Interpretation:** (1) Raw CPU simulation exhibits sub-linear scaling from 1→16 envs (12.6k→18.7k) due to Python single-process synchronous step loops; multi-process C++ wrappers (`gym3`) offer headroom. (2) Step-by-step synchronization (`asarray` + JIT + `block_until_ready` per step) dominates overhead: with 1 env, the pipeline sustains ~`300 FPS`, matching the legacy SB3 training baseline (~`300 FPS`, section 1.4) — but here **without network updates**. (3) Vectorized batching amortizes host-to-device synchronization: 16 envs yield ~`3k FPS` pre-learner, representing a ~`10×` headroom margin before accounting for PPO backpropagation. Path A throughput was subsequently measured with active gradient updates (§15.2), surpassing this 3k benchmark.

**Grid Execution Status.** Full execution of `run_grade.py` across 10 suites with 5 seeds and `--eval-full` was completed on 06/09/2026 (615/615 cells completed), benchmarking ranking consistency against sections 3–12 and confirming statistical parity within inter-seed variance (§15.4.2).

### 15.2. PA2-Speed — Active PPO Training at 7.0–8.6k SPS (04/09/2026, `/root/procgen-jax`, WSL2, RTX 4070 Laptop)

Learner components: `jax_port/networks.py` (NatureCNN matching `models/sb3_extractors.py:8`, NHWC layout), `jax_port/ppo.py` (clipped surrogate objective, value clipping, entropy bonus; lr 3e-4, γ 0.99, λ 0.95, clip 0.2, 3 epochs, vf 0.5, ent 0.01, grad clip 0.5, adv norm — matching study hyperparameters in `experiments/compare_suite.py:26`), `jax_port/train.py` (64 C++ `gym3` environments, rollout 128, minibatch 1024).

```bash
wsl -e env PYTHONPATH=/mnt/c/Users/Acer/Downloads/MLE \
  /root/procgen-jax/bin/python \
  /mnt/c/Users/Acer/Downloads/MLE/jax_port/train.py \
  --game coinrun --timesteps 100000 --seed 42 --num-envs 64
```

| Game | Steps | Training Wall-Clock | **Training SPS** | Train Return | Eval Unseen (10 eps) | SB3 Baseline |
|---|---|---:|---:|---:|---:|---|
| `coinrun` seed 42 | 106,496 | 12.3 s | **8,647** | 7.50 | 3.0 | ~120–300 (≈7 min/50k, §2) → **~30–70×** |
| `starpilot` seed 42 | 106,496 | 14.6 s | **7,281** | 2.05 | 1.9 | ~167 (≈10 min/100k, §1.4) → **~40×** |

Sources: `jax_port/artifacts/pa2_coinrun_100k.json`, `jax_port/artifacts/pa2_starpilot_100k.json`.

> **Empirical Interpretation:** (1) The initial 3–5k SPS target was exceeded during full gradient updates — executing 100k steps in ~12–15 s vs ~7–10 min in single-env SB3. (2) Controlled comparison against equally parallelized SB3 is documented in §15.3, attributing ~1.1× to framework execution. (3) One-time startup costs: XLA compilation and kernel autotuning (~3.5 min, cached under `/tmp/jax_port_cache`) + GPU context allocation (~4 s). (4) Returns demonstrate active policy convergence. (5) Host-side minibatch slicing avoids device gather latency (~40× faster).

**Parity Considerations.** Acceptance criteria for the JAX port: **reproduce ranking orders and statistical error bounds within inter-seed variance**, rather than maximizing throughput in isolation.

**Artifact Organization.** Port implementation resides within `jax_port/`: core modules (`vector_env.py`, `bench_throughput.py`, `networks.py`, `backbones.py`, `ppo.py`, `dqn.py`, `augment.py`, `exploration.py`), trainers (`train.py`, `train_dqn.py`, `train_hrl.py`), verification suite (`stats.py`, `run_grade.py`, `tests/`), controlled benchmark scripts (`experiments/bench_sb3_paired.py` + `artifacts/paired_*.json`), shell drivers in `scripts/`, and committed outputs in `artifacts/` (`pa1_*`, `pa2_*`, ...); both folders were split out of `jax_port/` on 03/12/2026, so a bare file name in the older text lives in one of them. Root study files (`models/`, `results/`) remain intact.

### 15.3. Controlled Benchmark Comparison — Identical System, Same Day (05/09/2026, `coinrun`, 100k Steps, Seed 42)

Benchmarking conditions: Training loop wall-clock time isolated (excluding environment initialization, evaluation callbacks, and disk serialization); identical PPO hyperparameters (lr 3e-4, n_steps 256, 3 epochs, γ 0.99, λ 0.95, clip 0.2); sequential execution on the same RTX 4070 Laptop. Configurations: **A** SB3 matching original study (`DummyVecEnv` n=1, batch 64, `experiments/bench_sb3_paired.py`); **B** Parallel SB3 (`SubprocVecEnv` n=64, batch 1024); **C** JAX (`jax_port/train.py`, 64 envs `gym3`, batch 1024).

| Arm | Steps | Training Wall-Clock | **SPS** | Source |
|---|---|---:|---:|---|
| A: SB3 n=1 / batch 64 (Original Study) | 100,096 | 175.5 s | **570** | `jax_port/artifacts/paired_sb3_n1.json` |
| B: SB3 n=64 / batch 1024 | 114,688 | 16.8 s | **6,838** | `jax_port/artifacts/paired_sb3_n64.json` |
| C: JAX n=64 / batch 1024 | 106,496 | 14.2 s | **7,506** | `jax_port/artifacts/pa2_coinrun_100k_rerun.json` |

> **Throughput Decomposition (~30–70× vs ~120–170 SPS reported):** (1) ~4× stems from removing logging/callback overhead present during full benchmark runs (570 paired vs ~120–170 reported in config A). (2) ~12× is driven by environment parallelism — transitioning A→B (570→6,838), attainable in either framework. (3) **~1.1× represents framework and environment bindings** — comparing B→C (6,838→7,506), PyTorch/`SubprocVecEnv` vs JAX/`gym3` C++ bindings. While JAX is ~15× faster than the original single-env study configuration under controlled conditions (7,506 vs 570), it is only ~10% faster than an equally parallelized SB3 setup — demonstrating that batch parallelization accounts for the vast majority of throughput gains.

### 15.4. Comprehensive Port — Coverage Map and Test Evidence (05/09/2026)

> **Scope note (11/10/2026):** the study proper is Procgen (sections 1-14). Everything under §15.4 is the
> JAX port and its appendices. The multi-agent work in §15.4.5 was originally described here as a negative
> result about the port's code path; since 02/12/2026 (§15.6) it is a *retracted* result — its win-rates came
> from an evaluation-adapter defect — and §15.6 is the section to read for MARL.

Each component of the original study corresponds to a JAX module in `jax_port/`, with test coverage:

| Primary Study (sections 1–12) | JAX Port Implementation | Executed Verification Test |
|---|---|---|
| 16-Architecture Suite (`compare_suite/new_archs/combined`, §3) | `backbones.py` (13 extractors) + `train.py --extractor` | Zoo 13/13 shapes+parameters (§15.4.1); smoke training 8/8; mini-grid 16 cells OK |
| `mlp_vector` (`core/procgen_wrapper.py:55`, §3.12) | `--obs vector` mode (luminance + mean pooling, no cv2 dependency) | Smoke training verified; `test_smoke` suite uses this pipeline |
| Augmentations: crop/color/noise (§3.3/3.11) | `augment.py` (p=0.5/float) + `--augment` | Smoke crop and contrastive+noise verified |
| ICM/RND/NGU (`experiments/compare_maze_heist.py:16`, §3.6) | `exploration.py` (beta=0.01, online/step, inverse dynamics behavior documented) | Smoke maze-ICM/RND/NGU + heist-RND verified |
| LSTM-Attention stateless (§3.5) | `LSTMAttention` (repeat-4 + BiLSTM + MHA) | Output shapes and smoke training verified |
| VAE/AE/Recon/Contrastive (§3.2) | `VAEBackbone` (reparameterization) + twins `ae`/`recon` ≡ classic + `contrastive` ≡ classic+noise | Smoke vae/ae/contrastive+noise verified |
| PPO/A2C/DQN/QR-DQN (§12) | `train.py --algo`, `dqn.py` + `train_dqn.py` (100k buffer, eps 1→0.05 over 25%, lr 1e-4, QR-200, `--lr` sensitivity) | Smoke dqn/qrdqn/a2c verified |
| HRL flat/skip4/hrl/hrl_learned (§11) | `train_hrl.py` (exact skill mapping, DUR=4, frame-based budget, low-level `π(a\|obs, z)`; published `flat` cells ran as `skip4` and every arm's last update held an unwritten row, both fixed 03/12/2026, §15.4.2) | Smoke across all 4 arms verified |
| Evaluation: 100+100+15, generalization gap (§3.10–12) | `--eval-eps/--eval-det-eps/--eval-train-eps` + `gen_gap` across 3 trainers | Regression tested across PPO/DQN/HRL |
| Statistics: CI/Cohen/AUC (§3.8–3.9) | `stats.py` (Student's t, Cohen's d, trapezoidal integration) | `test_stats` validated against analytical values |
| Grids + budget scaling + hard + pilot + extensions (§2–3.13) | `run_grade.py` (suites: main/exploration/algo/hrl/budget/hard/pilot/spr/gnn/aux, `--distribution`, resume via `master.json`) + `spr.py` + `contrast.py` | Mini-grid 26/26 cells verified (§15.4.1) |
| Controlled SB3 vs JAX Benchmark (§15.3) | `experiments/bench_sb3_paired.py` + `jax_port/artifacts/paired_*.json` | Arms A/B/C empirically profiled |
| Cross-game response measure (§3.6.2, §0.1) | `jax_port/response.py` + `train.py --response` (added 24/10/2026) | `test_response`: TV helper + full-measure smoke on a built policy (§19); in-venv smoke: `classic`/maze 20k steps → TV `0.139`, `2` argmax, responsive |

#### 15.4.1. Empirical Test Evidence (05/09/2026, `/root/procgen-jax`, RTX 4070)
- `test_stats`: `STATS_OK` across both environments (Win py3.10 and Linux venv).
- `test_parity`: `gym3` batching matches single-instance `gym` step-for-step across 200 steps with 0 numerical discrepancies (`PARITY_OK`).
- `test_zoo`: 13/13 forward passes pass shape checks; classic CNN parameter count matches at 608,944 (~600k in study); identical backbones verified (`ZOO_OK`).
- `test_smoke`: End-to-end MLP training loop verified (`SMOKE_OK`).
- Addressed bugs and edge cases: Flax default SAME padding inflating parameters to 2.1M (corrected to VALID); `stop_gradient` syntax; DQN entrypoint hook; device-side gather latency; `np.trapezoid` compatibility under `numpy 1.26`.
- Mini-grid execution: 26/26 cells (HRL 4 + main 16 + algo 6) completed in ~6 min; resume functionality verified via `master.json`.
- Test execution: `wsl -e env PYTHONPATH=... /root/procgen-jax/bin/python -m jax_port.tests.run_tests` (stats+parity+zoo+smoke, ~3 min); full grid executed via `run_grade.py --suite <s> --games <g> --seeds 42-46 --timesteps 100000 --eval-full` (10 suites, 615/615 cells completed, documented in `analysis_full.json`).
- **Path conventions (updated 23/09/2026):** every `jax_port/` module resolves its own package directory, so `run_grade.py` writes into `jax_port/results_grade/` and `analyze_grade.py` / `analyze_temporal_hard.py` read and write inside `jax_port/` regardless of the current working directory. No source file hardcodes `/mnt/c/...` or `C:\Users\...` any more (the literal commands quoted in sections 14-15 are kept as the historical record of what was executed); a WSL invocation is just `PYTHONPATH=<checkout> <venv>/bin/python -m jax_port.<module>`. The orchestration scripts take overrides instead of literals: `marl_10m_run.sh` / `marl_2s3z_run.sh` honor `REPO`, `PY`, `SEEDS`, `LR`, `ENT`; `continue_grade.ps1` honors `REPO` and `PROCGEN_JAX_VENV` (default `/root/procgen-jax`). `.gitattributes` pins `*.sh` to LF because those scripts are executed inside WSL from the Windows checkout.
- **Figures:** `jax_port/figures/01-06.png` (global CI, paired speedup, budget scaling, HRL, algorithm families, top-10 n=10) generated programmatically by `make_figures.py` directly from serialized JSON results. (The `flat` bar of the HRL figure is a second `skip4` run, §15.4.2.)
- **`hrl_learned` at 500k Steps:** On `plunder` across 3 seeds: learned achieves 4.19 vs fixed 3.42 (at 100k: 4.23 vs 3.19). Advantage persists stably; co-training sustains performance without divergence under 5× budget. *(Corrected 03/12/2026: `4.19` is not distinguishable from a random action on every frame, and the re-run after two fixes is below it, see the floor check after §15.4.2.)*
- **Dreams Reconstruction (VAE/AE):** `jax_port/dream.py` (mirrored decoders with SAME padding for exact 64×64 reconstruction) — 20k frames on `bossfight`: VAE BCE 0.37 / KL 0.02, AE 0.32 (~30 s each); generated `jax_port/dreams/dreams_panel.png` + `bossfight_dreams.gif` (300 steps, structured visual dreams: pixel std 44–60 vs 57 ground truth). Rendered as GIF due to upstream `imageio-ffmpeg` audio argument incompatibility in the venv.
- **Full Dreamer 1M Steps:** `dreamer.py` + `train_dreamer.py` — `coinrun` seed 42, 1M frames in 656 s (**1,524 SPS**, ~10× SB3; lower than PPO-JAX due to sequence-level world model updates and imagination rollouts). World model converged (`dreamer_imagined.gif` visual std 61.7 vs 0.7 at initialization), while policy actor plateaued at 0.0 return without reward symlog normalization.
- **Dreamer Actor Tuning (Sweep B/C/D):** Baseline A (raw rewards, entropy 3e-4) returned 0.0; **B (symlog rewards, entropy 3e-4) reached 3.0 return**; C (symlog, entropy 1e-3) reached 2.5; D (raw, entropy 1e-3) reached 0.5. Verdict: **Symlog reward transformation resolves the actor bottleneck**; default updated in `train_dreamer.py`. Artifacts in `sweep.json` and `jax_port/dreams/`. *(Qualified 03/12/2026: these are training returns; see the floor check after §15.4.2.)*
- **Dreamer reached by the grid runner (27/09/2026):** the `dreamer` suite was wired into `run_grade.py`'s cell builder on 25/09 but never added to `--suite`'s argparse `choices`, so `--suite dreamer` exited with `invalid choice` and the branch had executed **zero** cells — `results_grade/dreamer/` did not exist. The published Dreamer rows above come from `train_dreamer.py` directly, which is why the dead branch stayed invisible while looking integrated. With the choice registered, one cell was smoked end-to-end through the grid path (`JAX_PLATFORMS=cpu`, `coinrun` seed 42, 20k frames, 8 envs, 3 eval eps): 424 s at 47 SPS, `train_ret_mean20` 3.0, `eval_unseen` 3.33, and `analyze_grade.py`'s `Loader` parses the cell it wrote (`_cfg=dreamer`, `eval_unseen.mean` present, 0 unreadable, 0 no-eval). The artifact is deliberately parked in `results_grade/dreamer_smoke/` rather than `results_grade/dreamer/`: `dreamer` is in `RANKING_SUITES`, so a 20k-frame plumbing cell left in the graded directory would be folded into `cells_summary.json` and into everything downstream of it.

#### 15.4.2. Full Grid Evaluation Verdict (05–06/09/2026, 615 Cells, Eval 100+100+15)

Full execution: main 240 + exploration 40 + algo 70 + hrl 40 + budget 60 + hard 55 + pilot 20 + spr 30 + gnn 15 + aux 45. Academic analysis:

- **Parity Confirmed on Core Findings.** Global top-6 clustered at 1.32–1.24 with overlapping confidence intervals (`d=0.27`) — replicating the primary study finding (top tier statistically indistinguishable, §3.12). Algorithm families replicate closely: policy-based > value-based across all 3 games, `qrdqn` leads `bossfight`, `a2c ≈ ppo`, learning rate sensitivity is minimal. On `plunder`, `hrl_learned` leads (4.23), matching the study. Exploration shows an empirical tie: `ppo ≈ icm ≈ rnd ≈ ngu`, replicating the definitive protocol.
- **Top-1 per Game Variations within Expected Variance.** Port top configurations (`aug_noise` global, `contrastive` starpilot, `resnet18` bossfight) differ from SB3 study top models (`mlp_vector`, `mlp`, `aug_crop`), but all pairwise comparisons show `d ≤ 0.4` with overlapping CIs — reinforcing section 3.8: with 5 seeds, top-spot swaps reflect sample variance rather than methodological divergence.
- **Absolute Discrepancy Disentanglement.** Controlled isolation experiments showed: (1) JAX with SB3-sized batches (4 envs, minibatch 64) produced identical returns to large-batch JAX; (2) SB3 scaled to large batches (32 envs, minibatch 1024) increased `maze` performance to **5.33** (vs 2.80 in single-env SB3). Conclusion: Discrepancies stem from **parallel rollout batch dynamics**, not framework differences. Documented in `paired_sb3_big_maze.json`.
- **Environment Reproducibility.** Pinned via `jax_port/requirements-jax.txt` and documented in `jax_port/SETUP_VENV.md`.
- **Budget Scaling (§3.13):** `mlp` exhibits modest gains (2.04→2.74 in `starpilot`), while `resnet18` remains flat — confirming that expanded budgets do not alter architectural conclusions.
- **Top Cluster Expanded Evaluation (n=10 Seeds):** Sample size doubled across top 5 configurations (seeds 42–51, full evaluation): `bossfight` `impoola` 0.20 > `mlp` 0.09 (`d=0.73`, overlapping CIs); `starpilot` `aug_noise` 2.63 ≈ `impoola` 2.61 (`d=0.06`); `dodgeball` `impoola` 1.29 ≈ `mlp` 1.28 (`d=0.05`). Verdict: **Even with n=10, the top cluster remains statistically inseparable** — reinforcing section 3.8.
- **Extensions (No Baseline in Original Study):** `gat` achieves ~1.3 global return; `spr_aug > spr`; `acl > curl/cpc` across all 3 games; `hard` difficulty suppresses all returns to ~0.05.
- **Generalization Gap Re-Ranking (`gen_gap = eval_train − eval_unseen`):** Sorting by minimal generalization gap preserves relative order — top models: `aug_noise` (−0.47), `lstm_attention` (−0.45), `resnet18` (−0.44), `contrastive` (−0.41), with overlapping CIs throughout (`analysis_full.json`). High return correlates with strong generalization; models do not succeed via training-set memorization.

**Floor check and corrections (added 03/12/2026, `results/random_floor_audit.json`).** A uniform-random policy was run through the port's own evaluation loops (`jax_port/random_floor_port.py`: 8 environments, unseen levels, `seed+1000`, first 100 completed episodes; the HRL arms through `MacroGym3`, each choosing at random among its own macro-actions) and every cell paired with it by evaluation seed, with 95% t-intervals, uncorrected for multiplicity. `gym3` floors: `bossfight` 0.04, `starpilot` 1.56, `dodgeball` 0.49, `maze` 4.44, `heist` 3.32, `coinrun` 2.92, `bossfight` hard 0.01.

| Suite | `starpilot` above / arms | `dodgeball` above / arms | `bossfight` above / arms |
|---|---:|---:|---:|
| `main` | 16 / 16 | 16 / 16 | 0 / 16 |
| `algo` | 2 / 6 | 2 / 4 | 0 / 4 |
| `aux` | 2 / 3 | 3 / 3 | 0 / 3 |
| `gnn` | 1 / 1 | 1 / 1 | 0 / 1 |
| `spr` | 2 / 2 | 2 / 2 | 0 / 2 |
| `budget` | 6 / 6 | 5 / 6 | not run |
| n=10 top cluster | 5 / 5 | 5 / 5 | 2 / 5 |

- **The port's main grid learns on `starpilot` and `dodgeball`**: all sixteen configurations beat the random policy on both. Its `bossfight` column does not, in any suite or in `hard` mode (0 of 11), apart from two configurations at n=10 (`impoola` 0.20 and `spatial` 0.08 against 0.02).
- **Algorithm families:** on `starpilot` and `dodgeball`, `ppo` and `a2c` are above random and no value-based arm is, so "policy-based > value-based" holds there; **"`qrdqn` leads `bossfight`" is withdrawn** (no arm is above random). "`acl > curl/cpc` across all 3 games" holds at most on two.
- **Exploration:** on `heist` `icm`, `rnd` and `ngu` are below random and `ppo` is not distinguishable; on `maze` only `ppo` is above (+0.66 [0.19, 1.13]). The tie of `ppo ≈ icm ≈ rnd ≈ ngu` is a tie at or below random, and the β = 0 control of §15.4.4 moves within that band too (its 10-episode means, `6.4–7.6` on `maze` and `2.2–2.8` on `heist`, against `6.2` and `2.6` for random).
- **Coinrun pilot:** `classic`, `cbam` and `spatial` are above random, `mlp` is not distinguishable.
- **HRL, two defects in the port (found and fixed 03/12/2026).** (1) The `flat` arm was not flat: `train_hrl.py` sent it through `MacroGym3.step_macro`, which always held a primitive for 4 frames, in training and in evaluation, so **every published `flat` cell ran the `skip4` program** (trained returns `4.12`/`3.96` on `jumper` and `3.20`/`3.28` on `plunder`, as two runs of one program differ). (2) When the frame budget ran out in the middle of a rollout, the last update included one buffer row that had never been written (`np.empty`), in every arm of `train_hrl.py` and of `bench_action_repeat.py`; what that did to the action-repeat sweep is in §11.2. Published records are kept as they ran (`cells_summary.json`, `analysis_full.json`, the `04_hrl.png` figure, `results/action_repeat_results.json`). All 40 HRL cells at 100k, the 6 at 500k and the 24 action-repeat runs were trained again with both fixes (`jax_port/scripts/rerun_hrl_rows_fixed.sh`; HRL rows in `jax_port/artifacts/followup_cells.json`).

| Game | Arm (re-run, 100k) | Return | Its random policy | Arm − random |
|---|---|---:|---:|---:|
| `jumper` | `flat` | 3.46 | 3.30 | +0.16 [−0.46, 0.78] |
| `jumper` | `skip4` | 4.06 | 3.72 | +0.34 [−0.10, 0.78] |
| `jumper` | `hrl` | 4.98 | 4.86 | +0.12 [−0.43, 0.67] |
| `jumper` | `hrl_learned` | 3.76 | 3.54 | +0.22 [−0.29, 0.73] |
| `plunder` | `flat` | 4.24 | 4.35 | −0.11 [−0.61, 0.39] |
| `plunder` | `skip4` | 3.32 | 2.29 | +1.03 [0.76, 1.31] |
| `plunder` | `hrl` | 3.13 | 3.12 | +0.01 [−0.44, 0.46] |
| `plunder` | `hrl_learned` | 4.13 | 4.35 | −0.22 [−0.63, 0.20] |

| Against the real `flat`, paired by seed | `jumper` | `plunder` |
|---|---:|---:|
| `skip4` − `flat` | +0.60 [−0.14, 1.34] | −0.92 [−1.26, −0.58] |
| `hrl` − `flat` | +1.52 [0.41, 2.63] | −1.11 [−1.26, −0.96] |
| `hrl_learned` − `flat` | +0.30 [−0.33, 0.93] | −0.11 [−0.41, 0.20] |

- **HRL against random:** in `jumper` no arm is above its random policy; in `plunder` only `skip4` is. The differences between arms follow the random floors of their action spaces: in `jumper` holding a random action for 4 frames already scores more than a random action per frame (`3.72` against `3.30`; a random fixed skill `4.86`), and in `plunder` it is the reverse (`2.29` against `4.35`). So `hrl` "beats" `flat` on `jumper`, and `flat` "beats" `skip4` and `hrl` on `plunder`, where the only arm of the four that learned something is not the one with the highest return. **"On `plunder`, `hrl_learned` leads (4.23)" is withdrawn:** in the re-run the real `flat` scores 4.24 and `hrl_learned` 4.13, and neither beats a random primitive on every frame (`4.35`).
- **500k (§15.4.1):** the published `4.19` of `hrl_learned` is not distinguishable from its random policy (`4.45` on seeds 42–44, −0.26 [−1.71, 1.19]); the re-run gives 4.00, **below** it (−0.45 [−0.67, −0.22]), and `hrl` 3.28, not distinguishable from its own. No advantage persists because none was there.
- **What the unwritten row changed in the HRL cells:** paired by seed, re-run minus published, no `skip4`, `hrl` or `hrl_learned` difference excludes zero at 100k or 500k (`unwritten_row_effect` in the artifact; GPU nondeterminism is in those differences too).
- **Dreamer (§15.4.1):** the only seeded evaluation of the symlog actor (`coinrun`, 3 seeds, 30 episodes) is `2.33` against `2.56` for random. "Symlog resolves the actor bottleneck" rests on training returns and is not shown on unseen levels.
- **PA2 (§15.2):** the single `coinrun` evaluation (`3.0`, 10 episodes, one seed) equals the random policy's `3.0` on the same levels; the training return of `7.50` is on training levels.

The floor is robust to the estimator: replacing first completions by 40 episodes per environment (`equal_quota_sensitivity` in the artifact) moves no arm into `above`; it moves a few cells on `bossfight`, `heist` and `dodgeball` from `at` to `below`, and one arm each of `aux`/`dodgeball`, `main` with response/`dodgeball` and the n=10 cluster on `bossfight` from `above` to `at`.

#### 15.4.3. Sample Budget Viability: 50k vs 100k Steps (Probe 05/09/2026, Classic/MLP × Coinrun/Starpilot × Seeds 42–43, Eval 30/30/15)

| Game | Extractor | 50k (Eval Unseen) | 100k (Eval Unseen) | Δ |
|---|---|---:|---:|---:|
| `coinrun` | `classic` | 4.50 | 5.00 | +0.50 |
| `coinrun` | `mlp` | 2.50 | 3.00 | +0.50 |
| `starpilot` | `classic` | 2.02 | 3.05 | +1.03 |
| `starpilot` | `mlp` | 1.93 | 2.53 | +0.60 |

> **Verdict:** 50k steps preserves relative ranking order (`classic > mlp` across all 4 pairs), and deltas (+0.5–1.0) are smaller than seed-to-seed variance. Combined with §3.13 (stagnation from 100k→500k), the conclusion is: **50k steps suffices for relative ranking** (the study's objective), while **100k provides higher absolute scores and safety margin**. The full grid runs at 100k steps.

**Floor check (added 03/12/2026).** With two seeds and 30 episodes, no `coinrun` cell of this probe is distinguishable from the random policy (`3.00`; the `mlp` cells are at or below it), and on `starpilot` (`1.38`) only `classic` at 50k is. The probe is too small to show that its pairs learned, so it does not establish that 50k preserves a ranking of learners.

#### 15.4.4. Measured Runtime Reductions (Identical RTX 4070 Laptop)
- `coinrun` 50k, 1 model: SB3 ~7 min (§2) → JAX ~8 s training (**~50×**).
- 100k cell: SB3 ~10 min → JAX ~14 s training + ~40 s full evaluation ≈ 1 min end-to-end (**~10×**).
- 15 h SB3 run (~8M steps): → ~18 min at 7.5k SPS.
- Complete grid (615 cells, 10 suites × 5 seeds, full evaluation): SB3 estimated at multiple weeks → JAX completed in ~7–8 h end-to-end (**completed 06/09, `master_full.json` 615/615 verified**; serialized in `analysis_full.json`). Cumulative measured training time: **5.0 h** vs ~90–100 h estimated in original study → **~18× in training, ~12× end-to-end with comprehensive evaluation**.
- **SPR Extension:** `spr.py` — shared encoder + target EMA (τ=0.99) + transition MLP, MSE loss on normalized latents with crop augmentation, auxiliary Adam lr 1e-4. Smoke test verified.
- **GAT Extension:** `GATPatch` — graph over 64 8×8 patches, 2× GAT with 4 heads + residual/LayerNorm, mean-pool → FC512 (141k params). Smoke test on `coinrun`: return 6.0, verified.
- **CURL/CPC/ACL Extensions:** `contrast.py` — shared encoder + target EMA, InfoNCE τ=0.1 with minibatch negatives. Resolved gradient singularity on exact zero vectors via epsilon regularization `sqrt(sum + eps)`.
- **MARL/SMAX Integration (`jaxmarl 0.1.0`):** `jax_port/marl/` — 7 algorithms (ippo, mappo, vdn, qmix, mapoca, cte, tarmac) on map `3m` × 3 seeds × 1M steps (21/21 runs, 1.5–3.3k SPS). Outcome as first published: *win-rate evaluated at 0.0 across all flat feedforward implementations* (`analysis_full.json`). **Retracted on 02/12/2026 (section 15.6):** that 0.0 was produced by the evaluation adapter, not by the policies; the same code re-run with the adapter fixed wins about half of its `3m` episodes (`ippo` 0.50, `mappo` 0.51, `tarmac` 0.60, `cte` 0.35). `recurrent.py` (sequential BPTT over window T) was written on the strength of the retracted reading.
- **Exploration $\beta=0$ Control Suite (`jax_port/artifacts/exploration_control_summary.json`):** Evaluated all 30 control cells (3 arms × 2 games × 5 seeds at 100k steps with `--explore-beta 0.0` where the bonus network trains but nothing is injected into the reward). Outcome: the chaotic drift floor ($|arm@0 - ppo|$) exceeds the published delta ($|arm@0.01 - ppo|$) across all 6 groups (`heist_icm`: drift 0.22 vs effect -0.18; `heist_rnd`: drift 0.38 vs effect -0.18; `maze_ngu`: drift 2.50 vs effect -0.58). **Scientific Verdict:** The published $\pm 0.5$ exploration spread in the JAX port is entirely within chaotic run-to-run drift and not attributable to intrinsic curiosity mechanisms.

#### 15.4.5. Recurrent MARL at 10M Steps with GRU-128 — a Negative Result about this Port's Q-learning Path (06/09/2026, re-measured 24 and 27/09/2026)

> **RETRACTION (02/12/2026): every win-rate in this section is invalid, and the verdict at its end is withdrawn.**
> `SmaxVec` stepped with `MultiAgentEnv.step`, which auto-resets when an episode ends, and then read `unit_alive`
> from the state it got back, which is already the *new* episode. A won battle was therefore never visible:
> every win-rate this section reports (the 0.000 cells included) is `0.0` by construction, whatever the policy
> did. The reward gives the proof that did not need a re-run: damage is at most 1 per episode and the win bonus is
> 1.0, so a mean eval return `R` bounds the win-rate by `max(0, R-1) <= w <= min(1, R/2)`. The three IPPO-recurrent
> cells below return `1.61–1.93`, which puts their win-rate between `0.61` and `0.97`, not at `0.0`
> (`jax_port/artifacts/marl_control_grid.json`, `smax_published`). Section 15.6 has the fix, the positive control that exposed
> it, the re-run, and what survives. Read the text below as the history of a wrong conclusion: the Q-learning
> defects it describes were real (and a fourth was found, section 15.6), but "all 12 Q-learning cells at 0.000" and
> "off-policy Q-learning fails to coordinate" are not findings. The Q-learning cells' *returns* (0.0–0.5, far below
> IPPO's 1.4–1.9) were real and do show those arms learned much less than IPPO.

> **What this section is, and what it is not.** It is a measured negative result about *the JAX port's
> off-policy cooperative Q-learning path*: after the 21/09/2026 fixes (per-environment sequential
> buffer, terminal mask in the bootstrap, mixer target scaled by $r+\gamma(1-d)Q_{tot}^{\text{target}}$),
> **all 12** Q-learning cells — 9 on `3m` plus the 3 `2s3z` recurrent cells re-measured on 27/09 — reach
> their full budget and still return win-rate 0.000, with `delta_vs_published` 0.000. It is **not** a SMAX
> benchmark and must not be compared against published JaxMARL numbers: the recipe differs on the two
> axes the literature is sensitive to (32 parallel envs with 2 epochs here vs 8 envs with 4 epochs upstream, and
> full-episode TD windows vs length-32 sequence chunks). The on-policy arms (`ippo`, `mappo`, `mapoca`,
> `cte`, `tarmac`, `ippo-recurrent`) were never invalidated by those fixes and stand on their own.

Evaluated protocol: IPPO-rec and QMIX-rec on map `3m`, seeds 42–44, 10M steps each (~1h15 for IPPO at ~2.1k SPS; ~1h55 for QMIX at ~1.4k SPS per run). **All 6 runs reported a 0.0 evaluation win-rate; that column is the adapter's output, not a measurement (retraction above).** The returns are measurements.

| Algorithm | Mean Training Return | Eval Win-Rate as reported (adapter defect, invalid) | Eval Return |
|---|---:|---:|---:|
| IPPO-rec (3 seeds) | 1.6–1.9 | 0.0 | 1.6–1.9 |
| QMIX-rec (3 seeds) | ~0–0.3 | 0.0 | 0.0–0.3 |

**Failure modes checked at the time:** pipeline correctness (hidden state carry, agent-specific done masking, sequence slicing). The extended budget (10M) and map configuration adjustments (`--no-walls`) "yielded identical 0.0 win-rates" — which is what an adapter that cannot report a win produces under any configuration, so that line was never evidence of anything.

**Diagnosis as written (superseded):** IPPO-rec acquires "partial credit (eliminating 1–2 opposing units before defeat — stable return ~1.7)", while QMIX acquires minimal credit (~0), and partial-credit gradients were said to form a local optimum. A return of 1.7 cannot come from partial credit alone: it needs a won battle (bound `w >= 0.7`, section 15.6). The comparison that survives is the one between returns. The original text added: discrepancies relative to JaxMARL baseline literature stem from rollout batch composition (upstream uses 8 parallel envs with 4 epochs/rollout, vs 32 envs with 2 epochs here) and full-episode TD windows vs length-32 sequence chunks.

**"Positive Control" on `2s3z` (09/09, QMIX-rec 10M × 3 seeds), superseded:** this was a second map for the same arm, not a control: a control needs an algorithm known to learn there. Its returns (0.0–0.2) are real; its 0.0 win-rate and the conclusion drawn from it are not (section 15.6 runs an actual positive control). Checkpoint restoration functionality implemented under `--ckpt`/`--resume`. *(Status 27/09/2026: these three cells predated the 21/09 fixes by twelve days, so this sentence was originally an inference from a run whose mixer target never saw the external reward. They have since been re-measured under the corrected code with identical hyperparameters and the outcome did not move — see the re-measurement block below.)*

**Algorithmic Root Cause Resolution (21/09/2026):**
A deep algorithmic audit of `jax_port/marl/recurrent.py` identified a critical deficiency in `make_ql_seq_update`: the mixer target computation omitted the environment reward and discount terms during sequence Bellman target construction:
```python
# Previous buggy formulation:
ttot = mixer.apply(target_mixer_params, target_qs, states)
# Mathematically corrected Bellman target:
target_tot = rew + gamma * (1.0 - done) * mixer.apply(target_mixer_params, target_qs, next_states)
```
Without scaling by $r + \gamma(1-d) Q_{tot}^{target}$, the mixer loss $L = (Q_{tot} - target)^2$ was deprived of the external reward signal. In addition to repairing the Bellman target equation, we integrated Polyak soft target updates (`--tau`) and configurable update frequencies (`--target-update-interval`) into `jax_port/marl/train_ql.py`, verified via unit tests in `jax_port/tests/test_marl.py` (`MARL_TESTS_OK`). Correction (23/09/2026): this paragraph previously stated a `--tau` default of `0.005`; the actual default is `tau = 0.0`, which selects the hard target copy every `500` gradient steps, and no published MARL cell passed `--tau` — so every MARL result in section 15.4.5 was produced with hard target updates. `run_grade.py` now exposes both flags so the grid can reach them.

**Definitive Empirical Re-Measurement under Corrected Code (24/09/2026, `jax_port/artifacts/marl_remeasure_summary.json`):**  
To definitively resolve whether the 0.0 win-rate was caused by the code defects or fundamental optimization dynamics, all 9 Q-learning cells were re-measured from scratch via `jax_port/scripts/marl_ql_remeasure.sh` on map `3m` under the mathematically corrected codebase (verified contiguous sequential buffer, terminal masking, and target mixer scaling):
- `vdn` flat (1M steps × seeds 42–44): **0.000 eval win-rate** (returns 0.50–0.56)
- `qmix` flat (1M steps × seeds 42–44): **0.000 eval win-rate** (returns 0.00–0.49)
- `qmix-recurrent` (10M steps × seeds 42–44): **0.000 eval win-rate** (returns 0.00)

**The re-measurement was incomplete; it is now (27/09/2026, `jax_port/artifacts/marl_remeasure_2s3z_summary.json`):** the 24/09 sweep paid for 9 cells, but the published grid carries **12** invalidated Q-learning cells — the `qmix-recurrent` 10M positive control on `2s3z` above ran on 09/09 under all three defects, and its 0.0 win-rate was the evidence for the claim that the failure is about hyperparameter recipes rather than map mechanics or hidden-state handling. Those 3 cells were re-measured from scratch under the corrected code with otherwise identical settings (`MAPS=2s3z RUN_FLAT=0`, so no unpublished flat `2s3z` cells were invented alongside them; no `--tau`, hard target copy every 500 gradient steps), into their own directory and their own summary so the frozen `3m` numbers stay untouched: 10M steps × seeds 42–44 → **0.000 eval win-rate** (returns `0.00`, `0.00`, `0.12`), all three cells reaching their full budget and marked usable, `delta_vs_published` = 0.000 on each, 6.9 h wall (`10602 s` / `7416 s` / `6948 s`, at 943–1439 SPS).

> 🔬 ~~**Definitive Scientific Verdict**~~ **(withdrawn 02/12/2026, section 15.6).** This paragraph concluded that SMAX's 0.0 win-rate "is not an artifact" and that off-policy Q-learning "fails to converge to coordinated focus-firing", and it called the SMAX benchmark settled. The 0.0 *was* an artifact (of the adapter, not of the mixer or the buffer), and the Q-learning conclusion rested on win-rates that could not be anything but 0.0.

#### 15.4.6. Temporal Architecture Bake-Off — 10 Memory Models, 100k Steps, 5 Seeds (06–07/09/2026, Suite `temporal`)

Research question: In ProcGen with frame stack $k=4$, does explicit recurrent memory yield measurable advantage? Evaluated on `heist`, `maze`, and `jumper`. Full suite completed at **150/150 runs** (`master_temporal.json`):

| Game | 1st | 2nd | 3rd | Lowest | Distribution |
|---|---|---|---|---|---|
| `heist` | `s4` **3.10** | `cnn1d` 2.78 | `s5` 2.76 | `transformer_xl` 1.42 | Top-7 show overlapping 95% CIs |
| `jumper` | `s5` **3.56** | `mlp` 3.54 | `mamba` 3.44 | `transformer` 2.72 | Top-4 within 0.12 of each other |
| `maze` | `cnn1d` **5.14** | `tcn` 5.06 | `lstm` 4.94 | `transformer` 3.94 | Top-6 within ~0.4 of each other |

**Findings:** (1) *No recurrent memory architecture separates from simple 1D temporal convolution or stateless MLP* within 100k steps — replicating section 3.8: differences reflect sample variance rather than systematic superiority. (2) Consistent underperformers: `transformer` and `transformer_xl` — higher parameter counts (~1M) with self-attention struggle under a 100k step budget. (3) State space models (`s4`/`s5`/`mamba`) perform competitively without dominating feedforward baselines.

**Floor check (added 03/12/2026, `temporal_floor` in `jax_port/artifacts/memory_exploration_grid.json`).** A uniform-random policy under the same evaluation (`jax_port/memory_random_check.py`: 8 environments, unseen levels, `seed+1000`, the first 100 completed episodes, seeds 42–46) scores `heist` 3.32, `jumper` 3.30 and `maze` 4.44. Paired by evaluation seed, with 95% t-intervals: on `heist` none of the 10 architectures is above random and 3 are below it (`gru`, `lstm`, `transformer_xl`); on `jumper` none is above and 1 is below (`transformer`); on `maze` 3 are above (`cnn1d`, `lstm`, `tcn`, by 0.50 to 0.70) and 1 is below (`transformer`). The `heist` and `jumper` rows therefore rank policies that did not learn the task, and the findings above say something about architectures on `maze` only. The 30 intervals are not corrected for multiplicity. The anchor the repository already had for the RLiable normalization (`results/random_baselines.json`: one environment, 50 episodes, seed 1042; `heist` 2.80, `maze` 4.40) agrees on `maze` and is lower on `heist`, where the best temporal arm (`s4`, 3.10) is still within noise of it; it had not been applied to this section.

#### 15.4.7. Memory Models under Extended Budget (500k Steps) on Hard Regimes (07/09/2026, Suite `temporal_hard`)

Evaluated the same 10 architectures on `heist` (hard mode) and `bossfight` across 500k steps × 5 seeds with full evaluation (100/100 runs completed):

| `heist` hard | Mean Return | `bossfight` hard | Mean Return |
|---|---:|---|---:|
| `s5` | 2.02 | `s5` | 0.20 |
| `tcn` | 1.98 | `gru` | 0.17 |
| `s4` | 1.92 | `s4` | 0.15 |
| `gru` | 1.70 | `cnn1d` | 0.14 |
| `mlp` | 1.66 | `tcn` | 0.13 |
| `cnn1d` | 1.60 | `mamba` | 0.07 |
| `lstm` | 1.56 | `lstm` | 0.05 |
| `mamba` | 1.50 | `mlp` | 0.05 |
| **`transformer`** | **1.50** | `transformer` | 0.03 |
| `transformer_xl` | 1.46 | `transformer_xl` | 0.01 |

**Analysis:**
1. **Transformer models do not scale with budget:** Relative to the 100k baseline, `transformer` remains at the bottom tier in both environments. The hypothesis that "Transformers merely lacked budget" is rejected up to 500k steps.
2. **State space models (`s5`, `s4`, `mamba`) lead in hard heist,** consistent with 100k trends, though confidence intervals overlap with top convolutional baselines.
3. **`bossfight` suppresses all architectures** (0.0–0.2), offering no meaningful temporal differentiation.
4. **Conclusion:** Explicit temporal memory does not provide significant advantage over feedforward baselines in standard Procgen environments under 100k or 500k budgets.

**Floor check (added 03/12/2026).** In `hard` mode the uniform-random policy scores 2.14 on `heist` under the same evaluation: **all 10 architectures are below it** (means 1.46–2.02), 6 of them with an interval that excludes zero. The protocol itself moves the random score by about the size of that deficit (1.88 when every environment contributes the same 40 episodes instead of the first 100 to finish), so the safe reading is that **no architecture is clearly above a policy that never learned**. "State space models lead in hard heist" ranks such policies; analysis 2 is withdrawn as a statement about memory, and analysis 4 has no learned `heist` policy to rest on. On `bossfight` random scores 0.01; only `cnn1d` (0.14) and `s5` (0.20) are above it with an interval that excludes zero.

#### 15.4.8. Single-Frame Regime (`stack=1`): Audit and Paired Recurrent Memory Benchmark (20/09/2026, `starpilot`, 100k Steps, Seed 42)

A key methodological critique of the preceding bake-offs (§15.4.6 and §15.4.7) is their reliance on `stack=4`. Stacking 4 frames provides a first-order Markovian approximation (velocity via finite differences), potentially masking the necessity of explicit recurrent memory.

**Pre-Experiment Infrastructure Audit:**
Auditing `temporal.py` and `train.py` revealed that early temporal models (`LSTMStack`, `S5Stack`, etc.) operated recurrence **strictly within the 4 stacked frames**, remaining *stateless* across environment transition steps ($t \to t+1$, resetting hidden state carry per observation). Executing those implementations with `stack=1` would reduce them to sequence length 1 (effectively feedforward linear layers).

To rigorously evaluate memory under strict partial observability (POMDP) without frame stacking, true inter-step recurrence was implemented (`jax_port/recurrent_step.py`: `RecurrentLSTMBackbone` and `RecurrentS5Backbone`), with hidden state carries maintained across rollouts and reset strictly on `done`, evaluated via `jax_port/bench_temporal_stack1.py` on `starpilot` (where $k=1$ removes direct velocity observation):

| Model | Architecture | SPS | Wall (s) | Train (Last 20 eps) | Eval Unseen (20 eps) | 95% CI | Source |
|---|---|---:|---:|---:|---:|---|---|
| **`classic`** | NatureCNN feedforward (*stateless*, $k=1$) | **7,566** | **14.1 s** | 2.65 | **3.10** | [1.73, 4.47] | `results_stack1_bench_100k.json` |
| **`recurrent_s5`** | ClassicCNN + S5 SSM step-carry ($k=1$) | 5,088 | 20.9 s | 2.25 | **2.20** | [1.29, 3.11] | `results_stack1_bench_100k.json` |
| **`recurrent_lstm`** | ClassicCNN + LSTM cell step-carry ($k=1$) | 4,982 | 21.4 s | **3.20** | **1.45** | [0.64, 2.26] | `results_stack1_bench_100k.json` |

**Scientific Findings:**
1. **Simple feedforward policy (`classic`) superior in generalization:** Even under forced partial observability ($k=1$), stateless NatureCNN achieved the highest return on unseen levels (3.10), outperforming both recurrent architectures.
2. **Latent State Overfitting in LSTM:** `recurrent_lstm` attained the highest training return (3.20) but collapsed to 1.45 on unseen levels (generalization gap of −1.75). In small budgets (100k), recurrent capacity primarily memorized training trajectories across the 200 levels.
3. **Stability of State Space Models (S5):** `recurrent_s5` exhibited near-zero generalization gap (2.25 train $\to$ 2.20 unseen eval), though it did not outperform the feedforward baseline.
4. **Computational Throughput:** Step-by-step recurrent state tracking incurred a ~33–34% throughput penalty (~7.5k $\to$ ~5.0k SPS).
5. **Final Verdict:** Even without frame stacking, explicit sequential memory does not offset optimization complexity in the 100k step Procgen regime; feedforward policies remain more sample-robust.

**Floor check (added 03/12/2026).** Under this bench's protocol (16 environments, the first 20 completed episodes) a uniform-random policy scores 1.70 on `starpilot` at seed 42. The intervals of `recurrent_s5` [1.29, 3.11] and `recurrent_lstm` [0.64, 2.26] contain it; that of `classic` [1.73, 4.47] sits just above. Findings 2 and 3 describe unseen-level scores that cannot be told apart from random on one seed, and finding 5 reduces to: at 100k steps only the feedforward arm is, marginally, above a policy that never learned.

**Architectural Feasibility Taxonomy of 10 Models at `stack=1`:**

| Category | Model at `stack=4` | Mechanism at $k=4$ | Structural Behavior at $k=1$ | Status at `stack=1` |
|---|---|---|---|---|
| **Convolutional & Stateless** | `mlp` (`MlpStack`) | MLP over concatenated frames | Degenerates to standard MLP over 1 frame. No memory. | Redundant with `classic`. |
| | `cnn1d` | 1D temporal conv over 4 frames | At $T=1$, 1D conv degenerates to dense linear layer. No memory. | Requires explicit FIFO frame buffer. |
| | `tcn` | Causal dilated conv over 4 frames | Causal conv at $T=1$ degenerates to linear projection. No memory. | Requires explicit FIFO frame buffer. |
| **Pure Attention** | `transformer` | Self-attention across 4 frames | 1-token self-attention is trivial identity ($QK^T = 1$). Degenerates to feedforward. | Inapplicable without sequence length. |
| | `transformer_xl` | Self-attention with segment cache | Could maintain FIFO cache of latents, but requires 1-frame input adaptation. | Adaptable via step-by-step cache. |
| **Recurrent & SSMs** — $h_t = f(h_{t-1}, x_t)$ | `lstm` | LSTMCell over 4 frames | Requires $(c_t, h_t)$ carry across environment steps, reset on `done`. | **Implemented** (`recurrent_lstm`). |
| | `s5` | Associative scan over 4 frames | Scan reduces to recursive step $h_t = \bar{A}h_{t-1} + Bu_t$. | **Implemented** (`recurrent_s5`). |
| | `gru` | GRUCell over 4 frames | Requires carry $h_t$ across environment steps, reset on `done`. | Viable (direct extension of LSTM). |
| | `s4` | FFT convolution over 4 frames | Step-by-step operates as discrete SSM. | Viable (SSM variant). |
| | `mamba` | Selective scan over 4 frames | Operates as input-dependent recurrent step. | Viable (time-varying SSM). |

> **Engineering Conclusion:** Temporal convolutions (`cnn1d`, `tcn`) possess no latent state and require an external observation buffer (which merely reconstructs frame stacking). Only models with recurrent latent state equations $h_t = f(h_{t-1}, x_t)$ constitute valid memory architectures at $k=1$. `recurrent_lstm` and `recurrent_s5` represent the gated recurrent and state-space families, respectively.

#### 15.4.9. Single-Frame POMDP Occlusion Benchmark on Caveflyer & Memory Regularization (21/09/2026)

Following the finding in §15.4.8 that feedforward policies outperformed recurrent models in `starpilot` (where velocity is latent but all entities remain on-screen), we conducted a rigorous follow-up addressing two key methodological factors:
1. **Memory State Transition Alignment:** Auditing the rollout buffer in `jax_port/bench_temporal_stack1.py` revealed that memory carries were saved *after* stepping the environment (`b_mem[t] = next_mems`). For correct recurrent policy gradient backpropagation through time (BPTT), the pre-transition carry $h_{t-1}$ must be stored at step $t$ (`b_mem[t] = mems`), aligning the state that conditioned action $a_t$ with observation $s_t$.
2. **Hidden Carry Regularization (`RegularizedRecurrentLSTMBackbone`):** To prevent LSTM hidden state drift and memorization overfitting under low-data budgets, we implemented `RegularizedRecurrentLSTMBackbone` in `jax_port/recurrent_step.py`, introducing `LayerNorm` on the recurrent hidden carry $(h_t, c_t)$ along with AdamW weight decay ($1\times 10^{-4}$).
3. **Authentic Spatial Occlusion Benchmark (`caveflyer`):** Unlike `starpilot` where all adversaries are visible in the viewport, `caveflyer` features winding subterranean caverns and occluded target goals outside the camera frame — constituting an authentic Partial Observability (POMDP) environment where path memory is structurally required.

We benchmarked `classic` (feedforward NatureCNN), `recurrent_lstm`, `regularized_recurrent_lstm`, and `recurrent_s5` under `stack=1`, 57k steps, across a 5-seed evaluation ($n=5$, seeds 42–46) with 20 episodes on unseen levels per seed (`seed+1000`), persisted in `results/caveflyer_multiseed_bench.json`:

| Model | Architecture | Mean Return ± Std | 95% Student's $t$ CI | Cohen's $d$ vs Classic | Per-Seed Breakdown (42–46) | Source |
|---|---|:---:|:---:|:---:|:---:|---|
| **`recurrent_lstm`** | CNN + LSTM pre-transition carry ($k=1$) | **3.90 ± 1.14** | **[2.48, 5.32]** | **+0.57** (medium-to-large) | [2.5, 5.0, 4.0, 3.0, 5.0] | `caveflyer_multiseed_bench.json` |
| `recurrent_s5` | CNN + S5 SSM step-carry ($k=1$) | 3.60 ± 1.14 | [2.19, 5.01] | +0.33 (small-to-medium) | [2.5, 3.5, 5.5, 3.0, 3.5] | `caveflyer_multiseed_bench.json` |
| `classic` | NatureCNN feedforward (*stateless*, $k=1$) | 3.20 ± 1.30 | [1.58, 4.82] | — (baseline) | [1.0, 4.0, 4.0, 3.0, 4.0] | `caveflyer_multiseed_bench.json` |
| `regularized_recurrent_lstm` | CNN + LayerNorm carry + AdamW ($k=1$) | 3.20 ± 0.91 | [2.07, 4.33] | +0.00 (neutral) | [3.0, 4.5, 3.0, 2.0, 3.5] | `caveflyer_multiseed_bench.json` |

> **Scientific Conclusion (Definitive Multi-Seed Re-measurement) — withdrawn 03/12/2026, see the retraction below:**
> Across $n=5$ seeds, **`recurrent_lstm` retains the highest mean unseen return ($3.90$ vs $3.20$, $+22\%$ relative advantage) with a positive effect size ($d = +0.57$)**. However, due to high inter-level variance in procedural generation, the 95% Student's $t$ confidence intervals overlap ($[2.48, 5.32]$ vs $[1.58, 4.82]$). 
> This contextualizes the exploratory single-seed pilot: the single-seed point estimate ($4.00$ vs $2.50$, $+60\%$) substantially exaggerated the true advantage. While temporal state-carry provides a consistent, measurable directional benefit in occluded POMDP environments ($d=+0.57$), procedural variance necessitates multi-seed aggregation to prevent over-claiming statistical separation. S5 SSMs also achieve a positive effect size ($d=+0.33$), whereas hidden-state LayerNorm regularization (`regularized_recurrent_lstm`) reduces return variance ($\pm 0.91$ vs $\pm 1.14$) at the expense of peak return.

**RETRACTION (03/12/2026).** The comparison above had no floor. A uniform-random policy under this bench's protocol (16 environments, 20 episodes, seeds 42–46, the same level generators) scores **3.70** on `caveflyer` (per seed 2.5, 5.0, 2.5, 3.5, 5.0; `single_frame_floor` in `jax_port/artifacts/memory_exploration_grid.json`). `classic` (3.20) and `regularized_recurrent_lstm` (3.20) are below it and `recurrent_s5` (3.60) and `recurrent_lstm` (3.90) are at it: paired by seed, `recurrent_lstm − random` is +0.20 [−0.74, +1.14]. None of the four arms is distinguishable from a policy that never learned, so the table orders noise. The sentence that state-carry gives a "consistent, measurable directional benefit" is withdrawn, and `d = +0.57` is not evidence for it.

### 15.5. The Port Grid Under the Response Measure (01–03/11/2026, Suite `main`, 240 Cells)

§15.4.2 established parity on *returns*. §3.6 then showed that the SB3 study's returns came from policies that do not read the screen, and that only the cross-game response measure separates the front ends. That left a question about this port: does its grid — trained at **64 envs × 128 steps** (minibatch 1024), far above the per-update coverage cliff of §3.6.5 — read its observation, and does the response rank its configurations the way it ranks the SB3 arms?

**Protocol.** `jax_port/scripts/audit_port_response.sh` re-trains the whole `main` suite — `16` configurations × `bossfight`/`starpilot`/`dodgeball` × seeds `42–46`, `100k` steps, the grid's own recipe and `--eval-full` protocol — with `run_grade --response`, which attaches the port of the §3.6.2 instrument (`jax_port/response.py`: maximum pairwise TV of the policy over the initial frames of `maze`/`heist`/`bossfight`/`starpilot`/`dodgeball`, responsive at TV ≥ `0.1`) to every cell. The cells are re-trained, not re-evaluated: the archived grid saved no weights. `jax_port/summarize_port_response.py` extracts one row per cell into `jax_port/artifacts/port_response_cells.json` and folds them into `jax_port/artifacts/port_response_grid.json` (`--check` re-folds from the committed rows).

**A regression found on the way.** The first pass failed on all `15` `mlp` cells. Since the temporal-suite fix of 07/09/2026 (`5a9febe`, one day after the archived `main` cells were trained), `train.py` built every `--extractor mlp` as the temporal `MlpStack`, so the `main`/`budget`/`hard` suites no longer reproduced the 256-D vector MLP their archived cells were trained with. `train.py` now selects `MlpStack` only when a frame stack is requested (`stack > 1`, the temporal suites), and the 15 cells were re-run under the fix: **240/240 cells, 0 errors** (`8291 s` for the first pass, `529 s` for the `mlp` re-run).

**1. The port grid reads its observation.** **`208/240`** cells clear TV `0.1` (TV mean `0.162441`; `bossfight` `61/80`, `starpilot` `77/80`, `dodgeball` `70/80`), against `170/239` on the SB3 `16×256` grid of §3.6.7. Six configurations read on every cell (`spatial`, `ae`, `vae`, `recon`, `mlp`, `aug_noise`), and the floor is `resnet18` at `8/15` (TV `0.101212`), then `impoola` `9/15` and `lstm_attention` `10/15`. The two SB3 defects of §3.6.14–§3.6.15 do not appear here. `vae` trains all 15 cells without a `NaN`, and `vit` reads on `12/15`, including `bossfight` (TV `0.096–0.213`), the one game where even the SB3 token-pipeline fix stays blind. That is not a recipe effect on the same network: the port's `ViTTiny` already uses pre-LN blocks without dropout and a LayerNorm before its pooling, two of the three stages §3.6.15 changed. Recipe and implementation are confounded in this comparison and are reported as such.

**2. The re-run reproduces the archived returns as a distribution.** Mean return `1.213042` against the archived `1.219292`, per-game means `0.058`/`2.408`/`1.173` against `0.060`/`2.468`/`1.131`, with a mean absolute per-cell difference of `0.192583`. GPU training is not bitwise deterministic, so individual cells move by seed-noise amounts and the grid-level numbers of §15.4.2 stand.

**3. The response ordering does not transfer between stacks.** Across the 16 configurations shared with the SB3 grid, the Spearman rank correlation of the response means is **ρ = `0.30`** (p = `0.25`); of the responsive-cell counts, `0.29`. Once almost every arm reads, what is left to rank is the depth of reading, and that depends on the implementation and the recipe as much as on the architecture's name. Section 21.9 quantifies the consequence: on this grid the response identifies the architecture far less sharply than on the SB3 grid.

| Configuration | Responsive cells | TV mean | Configuration | Responsive cells | TV mean |
|---|---:|---:|---|---:|---:|
| `spatial` | **15/15** | 0.215331 | `cbam` | 14/15 | 0.146605 |
| `ae` | **15/15** | 0.185005 | `aug_crop` | 13/15 | 0.151243 |
| `vae` | **15/15** | 0.183952 | `impala` | 12/15 | 0.181940 |
| `recon` | **15/15** | 0.175529 | `vit` | 12/15 | 0.161541 |
| `mlp` | **15/15** | 0.164382 | `aug_color` | 12/15 | 0.139134 |
| `aug_noise` | **15/15** | 0.162804 | `lstm_attention` | 10/15 | 0.138890 |
| `contrastive` | 14/15 | 0.186324 | `impoola` | 9/15 | 0.121799 |
| `classic` | 14/15 | 0.183362 | `resnet18` | 8/15 | 0.101212 |

Reproduce (WSL, the venv of §15.1): `bash jax_port/scripts/audit_port_response.sh` (resume-safe through `$OUT/master.json`; `PY` and `OUT` override the venv and the run directory, default `/root/rg_response`; ~2.5 h on the RTX 4070), then `python jax_port/summarize_port_response.py --raw /root/rg_response/main`. `tests/test_response_identification.py` gates the fold and the numbers above.

**Floor check (added 03/12/2026, `results/random_floor_audit.json`).** Against the port's random policy, the re-trained grid is above it on all 16 configurations on `dodgeball` and on 15 on `starpilot` (all but `vit`), and on none on `bossfight`. The returns that §15.5 reproduces are learned returns on two of the three games.

### 15.6. MARL Under a Positive Control: the SMAX 0.0 Was the Adapter, Not the Algorithms (02/12/2026, `jax_port/artifacts/marl_control_grid.json`)

A null result is a finding only if the same code demonstrably learns somewhere it is known to learn. Section 15.4.5 reported a 0.0 SMAX win-rate for every algorithm and never ran that check. This section runs it, and the outcome is that the 0.0 was a defect in the evaluation adapter.

**The defect.** `MultiAgentEnv.step` in JaxMARL resets the environment when the episode ends and returns the new episode's state. `SmaxVec` called it and then read `unit_alive` from the returned state, so a won battle was never visible: **every win-rate published before 02/12/2026 is `0.0` by construction** (all 44 published SMAX cells, flat and recurrent). The fix steps with `step_env`, resets by itself and reads the win from the terminal state (`jax_port/marl/smax_vec.py`). `test_adapter_reads_terminal_state_and_counts_wins` zeroes the enemy team in one environment and requires a counted win, which the old adapter fails; the earlier adapter test only checked shapes.

**The reward bounds the win-rate, which refutes the old numbers without a re-run.** `compute_reward` pays at most 1 per episode for damage and `won_battle_bonus = 1.0` for a win, so a mean eval return `R` implies `max(0, R−1) ≤ w ≤ min(1, R/2)`. The published IPPO-recurrent cells have `R = 1.61–1.93`, i.e. `w ∈ [0.61, 0.97]` against a reported `0.0`. `summarize_marl_control.py` writes this bound next to every published cell (`smax_published`) and every re-run cell (`smax_rerun`), and its `--check` fails if a measured win-rate leaves its interval.

**The positive control.** Environments with a known answer, run through the same `ppo_marl.py` / `train_ql.py` code via `JaxMarlVec` (`jax_port/marl/jaxmarl_vec.py`, `positive_control.py`; three seeds each; evaluation always on the raw environment reward, never the shaped one):

| Environment | Algorithm | Random | Trained (seeds 42, 43, 44) | Criterion fixed before the run | Outcome |
|---|---|---:|---|---|---|
| `MPE simple_spread` (1M steps) | `ippo` | −27.34 | −19.90, −20.37, −20.22 | ≥ 30% better than random | **0/3 pass** (about 26% better) |
| `MPE simple_spread` (1M steps) | `vdn` (after the fix below) | −27.34 | −19.29, −18.25, −20.30 | same | **1/3 pass** (26–33%) |
| `MPE simple_spread` (1M steps) | `qmix` (after the fix below) | −27.34 | −83.89, −83.85, −87.65 | same | **0/3**, diverges |
| `MPE simple_spread` (1M steps) | `qmix` with the gain-bounded mixer (this section, below) | −27.34 | −19.84, −18.65, −19.77 | same | **1/3 pass** (27–32%) |
| `Overcooked cramped_room` (3M steps, shaping annealed to 0 by 1.5M) | `ippo` | 0.74 | 179.7, 214.4, 195.9 | sparse return ≥ 20 | **3/3 pass** |

What this does and does not show:

- **IPPO learns where it should.** It passes Overcooked by an order of magnitude and is far better than random in MPE, so the IPPO/MAPPO code is not broken. It **missed the criterion fixed in advance** in MPE (+26% against +30%). That criterion was a guess made before any reference existed, and it was not moved. Two scripted references, run afterwards (`jax_port/results_grade/marl_control_ref/scripted_mpe.json`, 192 episodes each), put the scale in context: a fixed optimal assignment scores −16.04 and a nearest-landmark rule that cannot tell agents apart scores −18.65. IPPO closes 80–86% of the distance from random to the second. That ratio, and the ≥ 0.5 reading used for VDN, were chosen **after** seeing the data: a post-hoc calibration, not a pass of the original test.
- **The flat Q-learning update had a real bug, found by the control.** `make_ql_update` bootstrapped `Q_target(s', a_t)` (the action taken at `s`) instead of `max_a' Q_target(s', a')`, so it was not Q-learning (`qmix.ql_target`; test `test_flat_ql_target_bootstraps_the_greedy_next_action`). Before the fix, VDN and QMIX on MPE returned −23.6 to −38.6 and −23.9 to −26.8 (`positive_control_flat_ql_before_fix` in the artifact); after it, VDN averages −19.3, close to IPPO. **Every flat VDN/QMIX cell published before 02/12/2026 used the wrong target.**
- **QMIX diverged because its mixer amplifies the bootstrapped target, and a gain-bounded mixer fixes it.** After the target fix, the original QMIX ends far below random on MPE (−85). The diagnosis (`jax_port/marl/qmix_diagnose.py`, `qmix_gain_probe.py`, `qmix_diagnose.sh`, `qmix_gain_probe.sh`; `qmix_diagnosis` in the artifact) is in two parts. *Online* (MPE, 200k steps, seed 42), 11 variants of the original mixer all diverge, VDN does not: Huber loss, double-Q targets, a 3× smaller learning rate, soft target updates, rewards scaled by 0.1, a mixer initialised 10×, 30× or 100× smaller, and the VDN sum added to the mixer all end with |Q_tot| between 6.5e3 and 1.5e11 and a training return of −41 to −72, against |Q_tot| 21 and −24.1 for VDN; the Q_tot of the original mixer is already +27 at 10k steps while the largest per-agent Q is 1.8. *Offline* (frozen random-policy data, only the update runs, 20k gradient steps), the same update diverges (mixer gain `Σ_a ∂Q_tot/∂Q_a` grows to 399, |Q_tot| 6e6), does **not** diverge when γ = 0 (a pure regression: gain 3.2, loss 0.02), and does not diverge when the gain is capped by hand (cap 1 or 3), whereas using the online mixer inside the target makes it worse (gain 2021). So the failure is the bootstrap through a mixer whose gain is unconstrained, not the loss, the learning rate, the target schedule or the reward scale. `QMixer(bounded=True, skip_weight=0.5)` constrains it by construction (first-layer weights in (0, 1), second-layer weights on the simplex, so `∂Q_tot/∂Q_a ≤ 1` per agent; the skip weight keeps it at `≥ 0.5`, because the bounded mixer alone can saturate its ELU and learn gain 0, which it does in the offline probe). With it, QMIX is stable offline (|Q_tot| 24, gain 1.5) and online (|Q_tot| 22, training return −24.0) and passes the same MPE control as VDN: **−19.84, −18.65, −19.77** (1 of 3 seeds clears the +30% criterion fixed in advance, the same as VDN; 86–100% of the distance to the nearest-landmark reference). `double_q` with the bounded mixer without the skip did not help (stable, return −67.8), and the original `QMixer` stays the default so every older cell remains reproducible. This is a design change to QMIX, not a bug fix of the published algorithm: the standard mixer is what the literature uses, and it is not claimed to diverge anywhere but here (MPE `simple_spread`, this recipe, one seed online).

**SMAX re-run with both fixes** (`jax_port/scripts/rerun_smax_flat.sh`: 7 algorithms × seeds 42–44 × 1M steps on `3m`, CPU, 64 evaluation episodes; `smax_rerun` in the artifact; every win-rate lies inside its return bound):

| Algorithm | Eval return | Eval win-rate | Return-implied bound |
|---|---:|---:|---|
| `tarmac` | 1.48 | **0.60** | [0.48, 0.74] |
| `mappo` | 1.38 | **0.51** | [0.38, 0.69] |
| `ippo` | 1.38 | **0.50** | [0.38, 0.69] |
| `cte` | 1.16 | 0.35 | [0.16, 0.58] |
| `vdn` | 0.38 | 0.01 | [0.00, 0.19] |
| `qmix` (original mixer) | 0.02 | 0.00 | [0.00, 0.01] (diverged, see above) |
| `qmix` (bounded mixer, skip 0.5) | 0.18 | 0.00 | [0.00, 0.09] |
| `mapoca` | 0.04 | 0.00 | [0.00, 0.02] |

Section 15.4.5's statement that flat feedforward policies "fail to coordinate in `3m` within 1M steps" is false for the on-policy arms: four of them win between a third and three fifths of their episodes. The premise that motivated the recurrent 10M-step runs (nothing wins without a GRU) therefore does not hold either. What stands is smaller than the retracted text: IPPO, MAPPO, TARMAC and CTE learn `3m`; VDN barely does; `mapoca` does not and does not learn on MPE either (see below); QMIX is stable with the bounded mixer but, like VDN, does not learn `3m` in 1M steps (return 0.07–0.25 on three seeds, win-rate 0.00). **No comparison with published JaxMARL SMAX numbers is made**: the recipe differences listed in §15.4.5 still apply.

**Recurrent IPPO, one seed.** `jax_port/scripts/rerun_smax_recurrent.sh` (GRU-128, 10M steps, `lr 4e-3`, `ent 0.0`, the §15.4.5 settings) was meant to cover seeds 42–44 but only seed 42 finished: three CPU processes alongside the Procgen grids took the WSL VM down once, and the run was then restarted sequentially and stopped after the first seed because it was slowing the grids. **Seed 42: eval return 1.73, win-rate 0.78** (bound [0.73, 0.87]; 10,002,432 steps), against a published 0.0 for the same cell. One seed is an existence proof that the recurrent arm wins, not a measurement of its distribution, and it is not compared with the 1M-step flat arms (different budget, different recipe).

**MA-POCA.** It scores 0.00 on `3m`, and on MPE it ends *worse than random* (training return −64 against −27.3 for random, greedy evaluation −74), which is a defect and not just a weak arm. Seed 42, 1M steps, 14 runs (`mapoca_diagnosis` in the artifact; `mapoca_diagnose.sh`): advantage normalisation, entropy 0, and detaching the critic loss from the shared encoder each leave the collapse unchanged (training return −64 to −70 on MPE, ≈0.0 on `3m`). Replacing the critic's `Q(s,u)` in the counterfactual advantage by the observed return (`--adv-mc`: the baseline marginalises the agent's own action, so `G − baseline` stays an unbiased gradient while the critic is wrong, and `Q − baseline` does not) removes the collapse: MPE training return −29.9, and −25.9 with normalisation, against −27.3 for random. It does not learn either (the greedy evaluations of a stochastic policy are −71 and −58, and on `3m` the return stays 0.19 and 0.02). The reading that survives: the published MAPOCA numbers were produced by an advantage that is biased while the critic is untrained, which drives the policy below random; with an unbiased advantage the arm is merely inert at 1M steps. **No statement about MA-POCA itself follows**: this is a COMA-style counterfactual critic, not the ML-Agents implementation, and the variants are one seed each.

**Not measured.** Only `3m` was re-run, and for recurrent IPPO only one seed. The `2s3z` cells keep their old, invalid win-rates and have no replacement, and the recurrent Q-learning cells (`qmix-recurrent`, returns 0.0–0.3 and so bound ≤ 0.17) were run with the original mixer that this section shows diverges; the bounded mixer was run flat only.

### 15.7. Procgen `memory` Mode: the Stateless and Recurrent Arms Against a Random-Policy Floor (02–03/12/2026, `jax_port/artifacts/memory_exploration_grid.json`)

The temporal results of §15.4.6–§15.4.9 had one weakness: they were run on regimes where memory was not obviously needed, so "no recurrent arm helps" could mean "memory did not matter there". Procgen's `distribution_mode="memory"` exists for exactly this question (six games, `jax_port/procgen_kwargs.py`; `maze`, `heist` and `jumper` were run on 02/12/2026, `caveflyer`, `dodgeball` and `miner` on 03/12/2026 with `run_memory_followup.sh`). Design: five arms (`classic`, `gru_stack4` = a GRU over a 4-frame stack, `recurrent_lstm`, `regularized_recurrent_lstm`, `recurrent_s5`; the last three carry state across environment steps, §15.4.8) × six games × seeds 42–46 × 200k steps, evaluated on 100 unseen levels, run in two modes: `memory` and, as the control that makes the contrast readable, `easy` with the identical protocol (`run_grade.py --suite memory` and `--suite memory_easy`; 75 + 75 cells per set of three games, 300 in total). The quantity that tests the hypothesis "memory helps where it is needed" is the **interaction**: `(arm − classic)` in `memory` minus `(arm − classic)` in `easy`, paired by seed, with a t-interval; a main effect in `memory` alone would not separate "memory helps" from "this arm is better".

**Correction (03/12/2026).** The version of this section published on 02/12/2026 compared the arms only with each other. A uniform-random policy under the same evaluation (`jax_port/memory_random_check.py`: 8 environments, unseen levels, `seed+1000`, the first 100 completed episodes) shows two things it missed. On `heist` and `jumper` no arm in `memory` mode beats random, so those contrasts compare policies that did not learn. And the drop from `easy` to `memory`, which that version read as the mode being harder for the stateless baseline and the memory arms alike, happens to the random policy too (`maze` 4.44 → 2.40, `heist` 3.32 → 1.30, `jumper` 3.30 → 1.04): it mostly reflects the levels. That reading is withdrawn.

| Game | `classic` memory / easy | random memory / easy | Arms above random in `memory` (of 5) | Best other arm in `memory` | Interaction range over the arms |
|---|---|---|---|---|---|
| `maze` | 3.26 / 5.14 | 2.40 / 4.44 | 2 (`classic`, `gru_stack4`) | `gru_stack4` 3.28 | −0.40 to +0.20 |
| `heist` | 1.12 / 2.36 | 1.30 / 3.32 | 0 | `recurrent_s5` 1.24 | −0.70 to +0.12 |
| `jumper` | 1.26 / 3.36 | 1.04 / 3.30 | 0 | `gru_stack4` 1.06 | −0.24 to −0.02 |
| `caveflyer` | 0.34 / 3.45 | 0.29 / 2.84 | 0 | `recurrent_lstm` 0.43 | −0.16 to +0.63 |
| `dodgeball` | 1.23 / 1.42 | 0.65 / 0.49 | 4 (all but `regularized_recurrent_lstm`) | `gru_stack4` 1.35 | −0.11 to +0.42 |
| `miner` | 6.96 / 1.08 | 1.22 / 1.20 | 3 (`classic`, `gru_stack4`, `recurrent_lstm`) | `recurrent_lstm` 5.95 | −5.90 to −1.02 |

(Mean return on unseen levels, 5 seeds, 200k steps; "above random" is a paired-by-seed 95% t-interval above zero. Every cell and interval is in the artifact: `memory` and `memory_more`.)

- **The question can be asked on three games only.** `classic` learns something in `memory` mode on `maze`, `dodgeball` and `miner`; on `heist`, `jumper` and `caveflyer` no arm is above random, and a contrast between arms there is not evidence about memory either way.
- **No memory arm beats the stateless `classic` in `memory` mode.** Of 24 paired contrasts none is significantly positive. Six are significantly negative: all four arms on `miner` (`gru_stack4` −2.02 [−3.16, −0.89], `recurrent_lstm` −1.01 [−1.98, −0.04], `recurrent_s5` −5.80 [−6.60, −4.99], `regularized_recurrent_lstm` −5.42 [−6.37, −4.46]), `regularized_recurrent_lstm` on `maze` (−0.72 [−1.30, −0.14]) and `recurrent_lstm` on `jumper` (−0.32 [−0.62, −0.02]). The last is on a game at the floor, and the last two are about what chance produces among 24 intervals; neither is claimed as an effect.
- **`miner` is the one clear result, and it goes against the memory arms.** The stateless network is the best arm; `recurrent_s5` and `regularized_recurrent_lstm` stay at random. The interaction is negative for all four arms (−2.09, −1.02, −5.90, −5.36), but in `easy` every `miner` arm sits at the random policy, so the interaction there restates the `memory` contrast and does not show a handicap specific to the mode. Outside `miner` none of the 20 interactions is distinguishable from zero; on the first three games 9 of 12 point estimates are negative.
- **Several recurrent arms do not read their observation under the cross-game probe**: `recurrent_s5` has a maximum pairwise TV of about 0 on `heist`, `jumper`, `caveflyer` and `dodgeball`, and of 0.008 on `miner`, where its return is the random policy's. The probe feeds one initial frame with a zero carry; a policy that has collapsed to a game-independent output and a probe that a zero-carry recurrence cannot pass are indistinguishable here, and that was not separated. `recurrent_s5` is nevertheless above random on `dodgeball`, so a TV of 0 is not by itself a failure to learn.

**Follow-up: 1M steps (03/12/2026, `memory_long`).** `classic` against `recurrent_lstm` on `maze`, `heist` and `jumper`, seeds 42–44, five times the budget, both modes (36 cells). In `memory` mode the means are 3.83 / 3.97 on `maze`, 0.60 / 0.90 on `heist` and 1.07 / 1.10 on `jumper`, against 2.40, 1.30 and 1.04 for random; with three seeds none of the six is distinguishable from random, and `heist` and `jumper` did not leave the floor. One contrast excludes zero, `recurrent_lstm − classic` on `heist`, +0.30 [+0.05, +0.55]: both arms are below the random mean there, so it is one arm falling less far, among 27 `memory`-mode contrasts, and is not claimed as memory helping. `maze` (+0.13 [−0.38, +0.65]) and `jumper` (+0.03 [−0.35, +0.41]) include zero, and so does every interaction. One change with budget: at 1M `recurrent_lstm` passes the response threshold in all 9 `memory` cells, where at 200k it passed in 0 of 5 on `heist` and 0 of 5 on `jumper`; reading the screen did not lift the return off the floor there.

**What this does not show.** 200k and 1M steps are far below the budgets the literature uses for memory tasks; at 1M only one recurrent arm was run, with three seeds; one network size per arm; no recurrent-specific hyperparameter tuning. Taking the first completed episodes favours short ones; it is the grid's protocol and is applied to random and trained policies alike, and replacing it by an equal number of episodes per environment moves the random score by at most 0.3 in these games (`result_equal_quota_40_per_env`), without changing which games have an arm above it. The random floor was applied here to the grids of this section, §15.4.6–§15.4.9 and §15.8; the remaining published return tables of the study were subsequently audited against a random policy as well (`results/random_floor_audit.json`, 03/12/2026; README §0 item 3 and §9). The honest reading: where something is learned in `memory` mode at these budgets, no memory arm beats the stateless one and on `miner` all are worse; on the other three games the study cannot say anything about memory.

#### 15.7.1. Diagnosis of the Zero-Carry Probe and the `miner` Collapse (14/12/2026, `jax_port/artifacts/memory_collapse_diagnosis.json`)

Two questions were left open above: (1) whether `recurrent_s5`'s near-zero cross-game TV was an artifact of probing a recurrent network with a zero initial carry or genuine blindness, and (2) why `recurrent_s5` (`1.16`) and `regularized_recurrent_lstm` (`1.54`) fell to the random floor (`1.22`) on `miner` while `classic` (`6.96`) and `recurrent_lstm` (`5.95`) learned. `jax_port/diagnose_memory_collapse.py` ran controlled 200k-step ablations (`distribution_mode="memory"`, seeds `42–44`, 100 unseen eval episodes; 30 cells total) without altering any published arm in `jax_port/recurrent_step.py`, and attached `cross_game_response_recurrent` (`jax_port/response.py`) at both `warm_steps=0` (zero carry) and `warm_steps=16` (16-step carry warm-up with fixed random actions or policy greedy actions):

| Game | Arm | Eval unseen (3 seeds) | `tv0` (zero carry) | `tv16` (random warm-up) | `tv16` (policy warm-up) |
|---|---|---:|---:|---:|---:|
| `miner` | `classic` | 6.37 [1.68, 11.06] | 0.3761 | — | — |
| `miner` | `recurrent_lstm` | 5.43 [3.44, 7.41] | 0.1661 | 0.4414 | 0.5501 |
| `miner` | `recurrent_lstm_adamw_only` | 5.47 [3.76, 7.18] | 0.2128 | 0.4752 | 0.4971 |
| `miner` | `recurrent_lstm_ln_only` | **1.58** [0.82, 2.35] | 0.4578 | 0.5104 | 0.5159 |
| `miner` | `regularized_recurrent_lstm` | **1.74** [1.03, 2.45] | 0.3663 | 0.5206 | 0.5354 |
| `miner` | `recurrent_s5` (published) | **1.01** [0.68, 1.35] | 0.0091 | 0.0300 | 0.0301 |
| `miner` | `recurrent_s5_scaled` (fix) | **6.51** [3.34, 9.69] | 0.1401 | 0.3330 | 0.3276 |
| `dodgeball` | `recurrent_s5` (published) | 1.13 [0.93, 1.33] | 0.0005 | 0.0010 | 0.0010 |
| `dodgeball` | `recurrent_s5_scaled` (fix) | 1.32 [0.84, 1.80] | 0.1429 | 0.3211 | 0.3512 |
| `dodgeball` | `recurrent_lstm` | 1.31 [1.02, 1.60] | 0.0890 | 0.2141 | 0.2119 |

Three mechanisms separate cleanly:

1. **`recurrent_s5`'s blindness was real — an initialization-attenuation defect.** In Flax, `nn.initializers.normal()` defaults to `stddev=0.01`. Cascading two `S5StepLayer`s with `B, C ~ normal(0.01)` and `D_skip = 0` attenuates activations at birth by four orders of magnitude (`feature_cross_frame_std_mean = 0.000000`, `feature_abs_max = 5e-6`, against `0.0363` / `0.825` for `classic`). Even after 16 warm-up steps, published `recurrent_s5` stays blind (`tv16 = 0.0000` on seeds 43–44 in both games; its `1.13` on `dodgeball` is a blind-policy marginal above random `0.65`, mirroring §3.6.2). Replacing `B, C` with `lecun_normal()` and `D_skip = 1` (`recurrent_s5_scaled`, birth `abs_max = 0.177`) rescues every seed: `miner` jumps from `1.01` to **`6.51`** (matching `classic`'s `6.37`) and `tv16` rises to `0.33`.
2. **The zero-carry probe underestimates healthy recurrent policies by `~2–3×`.** On `dodgeball`, `recurrent_lstm` sits below the `0.1` threshold at `warm_steps=0` (`tv0 = 0.0890`) yet clears it on all 3 seeds after 16 warm-up steps (`tv16 = 0.2141`); on `miner` it climbs from `0.1661` to `0.4414`–`0.5501`. Zero-carry probes are therefore conservative lower bounds on recurrent conditioning, not exact equivalents of feedforward probes.
3. **`regularized_recurrent_lstm`'s `miner` collapse is caused entirely by `LayerNorm` on the hidden carry, not `AdamW`.** Removing `LayerNorm` while keeping `AdamW(wd=1e-4)` (`recurrent_lstm_adamw_only`) scores `5.47`, identical to `recurrent_lstm` (`5.43`). Keeping `LayerNorm` with plain `Adam` (`recurrent_lstm_ln_only`) reproduces the full collapse (`1.58` vs `1.74`), even though the policy reads its screen (`tv0 = 0.4578`, `tv16 = 0.5104`): normalizing `h_new` inflates birth feature scale `40×` (`0.0041 → 0.1665`, `abs_max 0.075 → 3.16`) and destroys hidden-state magnitude information across steps.

### 15.8. Procgen `exploration` Mode: a Floor, so No Test of the Curiosity Bonuses (02/12/2026, `jax_port/artifacts/memory_exploration_grid.json`)

`distribution_mode="exploration"` pins one fixed, hard level per game (`jax_port/procgen_kwargs.py` rejects `num_levels`/`start_level` there and records the mode in each cell), which is the setting the curiosity bonuses (ICM, RND, NGU; §15.4.4) were designed for: one level, sparse reward, no generalization to confound the effect. Protocol: `ppo` and the three bonuses at `β = 0.01` × `maze`, `heist`, `jumper` × seeds 42–46 × 300k steps (60 cells, `--suite exploration_mode`). `eval` is on **the training level**: this mode has no unseen levels, so none of its numbers is a generalization measure and none is comparable with the other grids.

**Outcome: every one of the 60 cells has a return of exactly 0.0**, in evaluation and, up to 0.001, in training (`train_ret_mean20`), for `ppo` and for all three bonuses. All 9 paired contrasts against `ppo` (3 bonuses × 3 games) are `0.0 [0.0, 0.0]`. The cause is visible in the episode counts: on `heist` and `maze` every cell completes exactly 256 and 576 episodes, which is what episodes that all run to the time limit produce (the agent never finishes one); on `jumper` the episodes end (thousands per cell) without a point. In 300k steps no arm, bonus or not, reaches the reward even once.

What this is and is not:

- It is **a floor effect, not evidence about the bonuses**. A comparison in which all arms score zero cannot show that a bonus does not help, nor that it does; it shows that this budget is below where the single-level hard modes become informative. The result says nothing about the mechanism, and the published `±0.5` exploration spread of §15.4.4 is unaffected by it either way.
- The β = 0 control (§15.4.4: bonus network trained, nothing injected) was started to price the run-to-run drift and **stopped after 18 of its 45 cells** because every one returned exactly 0.0, as the main grid did, so a drift floor of 0 would have been compared with an effect of 0. Those 18 cells are in the artifact (`control`), all 0.0, and are not a completed control.
- **Follow-up (02/12/2026): a larger budget, a harness check, and a random-policy check.** (1) PPO without a bonus, **5M steps** (17× the grid), `maze`/`heist`/`jumper`, seeds 42 and 43 (`run_exploration_long.sh`): all 6 cells return exactly 0.0, in training and in evaluation (`exploration_long`). (2) The four *other* exploration games (`coinrun`, `leaper`, `ninja`, `climber`), PPO, 2M steps, seed 42 (`run_exploration_probe.sh`): 0.0 on all four (`exploration_probe`), so the zero is not specific to the three games of the grid. (3) A uniform-random policy (`exploration_random_check.py`, 32 environments × 6000 steps) collects reward in 27–45% of the `easy` episodes of the same seven games and in **0 of 8,685** `exploration` episodes (`exploration_random_check.json`; the same environment construction, so the harness does deliver reward). The levels are hard-exploration levels by design (random behaviour never reaches the goal), and PPO without a bonus does not either in 5M steps. What this changes: "unreachable at 300k" becomes "unreachable at 5M for plain PPO on three games, 2M on four more, one or two seeds". What it does not: whether the curiosity bonuses reach the goal is still untested, and a bonus comparison needs a budget in which the baseline's return is not zero, which this study did not find; the budgets the literature uses for these levels are far above anything run here. The β = 0 control stays stopped.

## 16. Process References (Beyond Section 10)

- Gate PA0 and Environment: PPA `deadsnakes` (Python 3.10 on Ubuntu 24.04); wheel `procgen-0.10.7-cp310-cp310-manylinux`; `jax[cuda12]`; pins: `numpy==1.26.4`, `gym==0.26.2`, `flax==0.10.7`, `optax==0.2.8`, `JAX==0.6.2`.
- Gym/Gymnasium API Boundaries: `core/procgen_wrapper.py:6,55,85` (original study) serving as the baseline interface specification.
- GPU Workload Discipline: Single active process on 8 GB VRAM; graceful termination with serialized state checkpoints (established in `experiments/compare_suite_retrain.py`).
- Reference Hardware Environment: `WSL2 Ubuntu 24.04`, `NVIDIA RTX 4070 Laptop 8 GB`, `cuda:0`, `Python 3.10.11` (original study) / dedicated `py3.10` venv (JAX port).
