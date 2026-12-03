# Independent Benchmarks — HRL and Algorithm Families

> Part of the study's documentation — start at the [README](../README.md). Sections 11 and 12. Section numbers are the README's original ones, so every `§x.y` reference in the code, tests and other pages still names the same section.

## 11. Independent Benchmark — HRL vs Flat RL (jumper/plunder)

> ⚠️ **Validity note (added 24/10/2026):** every arm here trains on the single-stream recipe (`DummyVecEnv` of one, `experiments/compare_hrl.py:74`), which §3.6.4–3.6.5 measured to kill observation-conditioning below ~4 distinct levels per update — the same caveat §3.13 carries. The temporal-abstraction findings stand as measurements of what each arm's *policy* does under this recipe; these arms were never audited with the cross-game response measure, so they must not be read as evidence about the visual/hierarchical front ends. The producers now print the thin-recipe warning and (since 24/10/2026) attach a `core/response_guard.py` row to every future run, so a re-run can carry the audit cheaply.

> ⚠️ **Separated from the primary study:** Not incorporated into the scorecard of sections 3.x/6.1; tracked under dedicated logs/results (`logs_hrl/`, `results/hrl_results.json`).

**Research Question:** Does hierarchical temporal abstraction provide measurable leverage under a `100k` primitive frame budget? Four arms evaluated under an **identical budget of `100k` primitive environment frames**, utilizing identical `PPO` optimization (`lr 3e-4`, `NatureCNN`, matched hyperparameters):

| Arm | Description | Trained Decision Steps |
|---|---|---:|
| `flat` | Standard PPO over all `15` primitive actions | `100k` |
| `skip4` | Fixed action-repeat `4` (control: temporal abstraction **without** hierarchy) | `25k` |
| `hrl` | PPO meta-controller selecting across `6` **fixed** sub-skills executed for `4` frames (options framework, `experiments/compare_hrl.py:34`) | `25k` |
| `hrl_learned` | Jointly trained two-level hierarchy (`experiments/compare_hrl_learned.py`): meta-policy selects among `6` **learned latent skills** every `4` frames; low-level policy `π(a\|obs, z)` executes primitive actions; emergent specialization without explicit diversity incentives | `25k` meta + `100k` low |

**Fixed Skills for the `hrl` Arm** (derived from empirical action space probing in `experiments/probe_actions.py` and official Procgen action mappings in `procgen/env.py`; `UP`=jump in `jumper`, `D`=shoot in `plunder`): `wait`, `left`, `right`, `jump|shoot`, `jump_left|shoot_left`, `jump_right|shoot_right`.

**Comparability Notes:** `hrl_learned` receives per-frame updates at the low level (gradient throughput comparable to `flat`) and utilizes truncation with bootstrapping at `HORIZON=256` frames (episodes in `jumper` exceed `500`; without this horizon ceiling the meta-policy would make too few decisions) — remaining arms operate on native episodic terminations. Models saved as `.pt` (meta+low-level weights) under `logs_hrl/hrl_zips/`, rather than SB3 `.zip`.

**Protocol:** `2 games × 4 arms × 5 seeds = 40 runs` (`30` from `experiments/compare_hrl.py` + `10` from `experiments/compare_hrl_learned.py`, executed sequentially); training on `num_levels=200` `easy`; definitive evaluation on `100 eps` stochastic + `100 eps` deterministic (unseen `seed+1000`) + `15 eps` training. Data in `results/hrl_results.json`, analysis in `results/hrl_analysis.json` (`analysis/hrl_analysis.py`).

### 11.1. Results (Completed: `40/40`, `0 errors`)

| Arm | `jumper` stoch | `jumper` det | `plunder` stoch | `plunder` det |
|---|---:|---:|---:|---:|
| `flat` | 0.90±0.49 | 0.38 | 3.53±0.45 | 0.61 |
| `skip4` | **3.76±0.48** | 0.38 | 3.36±0.28 | 1.32 |
| `hrl` (fixed) | 3.72±0.86 | 0.66 | 3.24±0.14 | 0.85 |
| `hrl_learned` | 2.96±0.45 | 0.44 | **4.16±0.33** | **2.70** |

> **4 Findings:** (1) **`jumper`: Gain stems purely from temporal abstraction, not hierarchy** — `skip4` ≈ `hrl` (`3.7`) achieve `4×` the return of `flat` (`0.90`); sustaining directional jumps over `4` consecutive frames is what solves the game mechanics, and the fixed skill library added zero benefit beyond action-repeat. (2) **`hrl_learned` ranks between `flat` and temporal-abstraction arms in `jumper`** (`2.96`) — co-training meta and low-level controllers requires a larger sample budget to match hand-engineered macro-actions. (3) **`plunder`: `hrl_learned` is the sole winning arm** (`4.16` vs `3.53` flat, with lowest standard deviation `0.33`) — fixed 4-frame firing macros disrupt aiming timing, whereas learned latent skills adapt flexibly; fixed macro arms merely match `flat`. (4) **Deterministic evaluation collapses policies in `jumper`** (`0.38–0.66`, stochastic exploration is vital), but in `plunder`, `hrl_learned` stands out (`det 2.70` vs `≤1.32`) — learned hierarchy produces a more deterministically exploitable policy. Generalization gap for `plunder hrl_learned` is `+0.97` (the only non-trivial positive gap).

**Floor check and retraction (added 03/12/2026, `results/random_floor_audit.json`).** None of these arms had been compared with a policy that never learned. A uniform-random policy under the same protocol (one env, unseen levels, `seed+1000`, 100 episodes, seeds 42–46; for `skip4` and `hrl` it picks at random among that arm's own macro-actions, `experiments/random_floor_sb3.py`) gives, paired by evaluation seed with 95% t-intervals:

| Arm | `jumper` arm / random | `jumper` arm − random | `plunder` arm / random | `plunder` arm − random |
|---|---:|---:|---:|---:|
| `flat` | 0.90 / 3.00 | −2.10 [−2.99, −1.21] | 3.53 / 4.42 | −0.89 [−1.63, −0.16] |
| `skip4` | 3.76 / 3.22 | +0.54 [−0.36, 1.44] | 3.36 / 2.47 | +0.89 [0.48, 1.29] |
| `hrl` | 3.72 / 4.18 | −0.46 [−1.76, 0.84] | 3.24 / 3.18 | +0.05 [−0.18, 0.29] |
| `hrl_learned` | 2.96 / 3.00 | −0.04 [−0.70, 0.62] | 4.16 / 4.42 | −0.26 [−0.55, 0.02] |

> **RETRACTION (03/12/2026): findings 1–3 above are withdrawn.** In `jumper` no arm beats its own random policy: `flat` is far **below** it, and the other three are indistinguishable from it, so the `4×` of `skip4` over `flat` is a trained arm at random level against a trained arm that lost to random, not a benefit of temporal abstraction. In `plunder` the arm credited as "the sole winning arm", `hrl_learned` (`4.16`), does not beat a random action on every frame (`4.42`), and `flat` is below it. The only cell of the table that beats its own random policy is `skip4` on `plunder`. Finding 4's deterministic returns (`det 2.70` at most) are not above these stochastic floors either. The measured returns stand; the conclusions drawn from their order do not.

### 11.2. Action-Repeat Duration Sweep ($k \in \{1, 2, 4, 8\}$) — Disentangling Physical Inertia from Hierarchy (`experiments/compare_action_repeat.py`, `jax_port/bench_action_repeat.py`)

A critical theoretical question emerged from the HRL benchmark (Section 11.1): **Was the observed advantage of `skip4` and `hrl` purely an artifact of physical inertia and reduced decision frequency, or does hierarchical structure provide genuine inductive value?**

To isolate these factors, we executed an action-repeat parameter sweep across $k \in \{1, 2, 4, 8\}$ without hierarchy. All arms operated under a fixed budget of **$100{,}000$ primitive frames** ($N = 100{,}000 / k$ updates), across 3 seeds (`42, 43, 44`) on both `jumper` and `plunder`, evaluated on unseen levels (`seed+1000`):

| Game | $k=1$ (Flat) | $k=2$ | $k=4$ | $k=8$ | `hrl_learned` (Section 11.1) |
|---|---:|---:|---:|---:|---:|
| `jumper` (stochastic) | **3.78±0.42** | 3.56±0.57 | 3.11±0.63 | 1.44±1.10 | 2.96±0.45 |
| `jumper` (deterministic) | 1.11±0.54 | 1.11±0.82 | 0.89±0.42 | 0.78±0.16 | 0.44 |
| `plunder` (stochastic) | 3.91±0.80 | 3.73±0.56 | 3.16±0.45 | 0.57±0.80 | **4.16±0.33** |
| `plunder` (deterministic) | 1.68±0.20 | 1.63±0.19 | 1.64±0.18 | 0.19±0.13 | **2.70** |

> **Empirical Findings** (withdrawn 03/12/2026, see below):
> 1. **Temporal Over-Commitment Collapse ($k=8$):** In both environments, repeating actions for $k=8$ consecutive frames causes policy collapse (`jumper` $1.44$, `plunder` $0.57$). In fast-paced games, an 8-frame ballistic commitment eliminates fine-grained obstacle avoidance and precise projectile interception.
> 2. **`jumper` Mechanics:** Flat PPO ($k=1$) trained with dense decision steps achieved $3.78 \pm 0.42$, matching $k=2$ ($3.56$) and $k=4$ ($3.11$). In `jumper`, temporal commitment over $2-4$ frames maintains jumping momentum, but excessive commitment ($k=8$) leads to overshooting platforms.
> 3. **Definitive Isolation of Hierarchy in `plunder`:** In `plunder`, **`hrl_learned` ($4.16 \pm 0.33$ stoch, $2.70$ det) strictly outperformed EVERY pure action-repeat duration** ($3.91$ at $k=1$, $3.73$ at $k=2$, $3.16$ at $k=4$, and $0.57$ at $k=8$). This conclusively demonstrates that the performance advantage of learned hierarchical options in `plunder` cannot be attributed to action repeat or physical inertia; rather, the low-level latent policy acquires adaptive, condition-dependent maneuvering and firing primitives that outperform static temporal repetition. Data serialized in `results/action_repeat_results.json`.

**Floor check and retraction (added 03/12/2026).** The sweep ran in the JAX port (16 envs, first 30 episodes, seeds 42–44); a random policy through the same loop, repeating its action `k` frames, scores `jumper` 3.22 / 3.67 / 2.56 / 3.22 and `plunder` 4.06 / 3.29 / 2.02 / 1.49 for `k` = 1 / 2 / 4 / 8 (`jax_port/artifacts/random_floor_port.json`). Paired by seed, no `jumper` cell is distinguishable from its random policy and on `plunder` only `k=4` is (+1.13 [0.09, 2.17]). **Findings 1–3 are withdrawn:** nothing in `jumper` shows what temporal commitment does to a learned policy, and the "definitive isolation of hierarchy" set an SB3 `hrl_learned` (`4.16`), itself not above its random policy (§11.1), against port cells that mostly are not above theirs.

**The `k=8` collapse of finding 1 was a software defect (03/12/2026).** `bench_action_repeat.py` gave the last update of each run one buffer row that had never been written, and at `k=8` there are only two updates. Four of the six published `k=8` runs return exactly the same value stochastically and deterministically, the signature of a policy that plays one action whatever it sees; the two reproduced below are shown to be that, the other two share the signature. Training the six again with the old code (`jax_port/diagnose_unwritten_row.py`, `jax_port/artifacts/unwritten_row_diagnosis.json`; the row's contents are leftover memory, so they differ from run to run), the row held `NaN` rewards in 2 of them, all `608,944` parameters became non-finite, and the returns came out as the published ones: `jumper` seed 44 (`0.67` stochastic, `0.67` deterministic) and `plunder` seed 44 (`0.00` stochastic, `0.00` deterministic). With the row removed (`results/action_repeat_results_rows_fixed.json`, same seeds and protocol):

| Return (stochastic) | $k=1$ | $k=2$ | $k=4$ | $k=8$ |
|---|---:|---:|---:|---:|
| `jumper`, re-run | 3.67 | 3.44 | 3.11 | 3.44 |
| `jumper`, random | 3.22 | 3.67 | 2.56 | 3.22 |
| `plunder`, re-run | 3.71 | 3.73 | 2.94 | 2.19 |
| `plunder`, random | 4.06 | 3.29 | 2.02 | 1.49 |

No cell of the re-run is above its random policy, including `plunder` at `k=4` (+0.92 [−0.24, 2.08]), and no `k=8` run shows the collapse. The published table above is kept as the record of what ran; its `k=8` column should not be used.

## 12. Independent Benchmark — Value-Based vs Policy-Based (starpilot/dodgeball/bossfight)

> ⚠️ **Validity note (added 24/10/2026):** every arm here trains on the single-stream recipe (`DummyVecEnv` of one, `experiments/compare_algo_families.py:76`) — the same caveat §3.13 carries, and these arms were never audited with the cross-game response measure. The policy-vs-value conclusion stands as a measurement of this recipe's arms. Since 24/10/2026 the producer attaches a `core/response_guard.py` row to every future run (for the value-based arms it is a documented softmax-over-q pseudo-distribution, since DQN/QR-DQN have no stochastic head), so a re-run answers "were these policies even reading the screen?" for free.

> ⚠️ **Separated from the primary study** (which compared *architectures* with fixed `PPO`): Here, the independent variable is the **algorithmic optimization family**. Tracked in separate directories (`logs_algo/`, `results/algo_families_results.json`).

**Research Question:** In a `100k` step visual regime, does on-policy policy gradient outperform off-policy value bootstrapping?

| Family | Algorithms | Characteristics |
|---|---|---|
| **Policy-based** | `PPO` (study hyperparameters), `A2C` (SB3 default, `lr 3e-4`) | On-policy, `100k` effective decision update steps |
| **Value-based** | `DQN`, `QR-DQN` (`sb3-contrib`, distributional with `200 quantiles`) | Off-policy, replay buffer |

**Fairness Controls:** Identical visual backbone for all configurations (`CnnPolicy`/`NatureCNN` `512D`); `3 games × 4 algorithms × 5 seeds = 60 runs`; definitive evaluation (`100 eps` stochastic + `100 eps` deterministic unseen `seed+1000` + `15 train`).

**Documented Adaptations for Small Budgets** (`experiments/compare_algo_families.py:32`): `buffer_size=100k` (standard `1M` overflows system RAM with raw image buffers), `learning_starts=5000` and `exploration_fraction=0.25` (standard Atari defaults of `50k`/`10%` would consume half of or bypass the budget entirely), `lr=1e-4` (DQN standard; `3e-4` destabilizes TD-error updates), `train_freq=4`, `gradient_steps=1`, `target_update_interval=500`, `batch=64`.

> ⚠️ **Fairness Limitation (Design Decision):** The comparison applies *best-practice defaults per algorithm family* (`lr 3e-4` policy vs `lr 1e-4` value), rather than an *identical configuration*. Imposing `3e-4` uniformly risked measuring "DQN diverges under excessive learning rates" rather than assessing the value-based paradigm itself. In the absence of an exhaustive learning rate sweep, conclusions remain conditioned on standard defaults — the **sensitivity test** `experiments/lr_sensitivity.py` (section 12.2: `dqn`/`qrdqn` trained at `3e-4` on `starpilot`, the game exhibiting the widest gap, `10 runs`) verified whether learning rate disparity explained the deficit. **Empirical outcome (section 12.2): It does not** — `dqn 0.65→0.66`, `qrdqn 1.04→1.25` (well within standard error).

**Status:** Completed (`60/60`, `0 errors`, runtime `~9h` from `01/09 20:09` to `02/09 05:12`). Data in `results/algo_families_results.json`, analysis in `results/algo_families_analysis.json` (`analysis/algo_analysis.py`).

### 12.1. Results (Stochastic Unseen `100 eps`, Mean ± Std Across `5 seeds`)

| Game | `ppo` | `a2c` | `dqn` | `qrdqn` |
|---|---:|---:|---:|---:|
| `starpilot` | 2.29±0.47 | **2.38±0.29** | 0.65±0.37 | 1.04±0.26 |
| `dodgeball` | 0.65±0.36 | **0.89±0.10** | 0.18±0.09 | 0.61±0.49 |
| `bossfight` | 0.18±0.29 | 0.05±0.06 | 0.03±0.05 | **0.28±0.50** |
| **Family (3-Game Average)** | `policy` **1.07** | | `value` 0.47 | |

> **4 Findings:** (1) **Policy-based algorithms decisively outperform value-based** (`1.07` vs `0.47`, a `2.3×` margin) — in `100k` visual steps, on-policy optimization outperforms value bootstrapping, validating the low-data hypothesis (section 1.4). (2) **QR-DQN significantly closes the gap** (`+60%` over vanilla `DQN` in `starpilot`: `1.04` vs `0.65`) and in `bossfight` (highly sparse, high variance) **it is the sole leading algorithm** (`0.28` vs `ppo 0.18`) — distributional RL provides tangible benefits precisely under high aleatoric/epistemic uncertainty. (3) **`A2C` matches or exceeds `PPO` in `starpilot`/`dodgeball`** (`2.38/0.89` vs `2.29/0.65`), but **collapses in `bossfight`** (`0.05` vs `0.18`) — without policy clipping, gradient outliers in sparse reward regimes destabilize policy weights; PPO's clipped surrogate objective proves essential where stability is critical. (4) **Generalization gap is `≈0` across all** `12` evaluation branches — neither algorithmic family overfits the training levels (consistent with sections 3.10/3.13). Context note: Absolute returns differ from section 3.12 because a uniform `NatureCNN` extractor was employed across all algorithms here (the primary study evaluated bespoke extractors) — comparisons remain fully valid *within* this benchmark.

**Floor check (added 03/12/2026, `results/random_floor_audit.json`).** A uniform-random policy under this protocol scores `starpilot` 1.55, `dodgeball` 0.60 and `bossfight` 0.04. Paired by seed (95% t-intervals): on `starpilot` `ppo` is above it (+0.74 [0.21, 1.27]) and so is `a2c` (+0.84 [0.51, 1.17]), `dqn` is below it (−0.89 [−1.60, −0.18]) and `qrdqn` is not distinguishable (−0.50 [−1.14, 0.13]); on `dodgeball` no arm is above it and `dqn` is below (−0.42 [−0.70, −0.15]); on `bossfight` no arm is distinguishable from it. Finding 1 therefore holds on `starpilot` only, and means something more specific there: the policy-gradient arms learned and the value-based arms did not (the three-game family average of the value-based pair, `0.47`, is below the random policy's `0.73`). **Findings 2 and 3 are withdrawn:** "QR-DQN is the sole leading algorithm on `bossfight`" and "A2C collapses on `bossfight`" both order policies that cannot be told apart from random.

### 12.2. Learning Rate Sensitivity Test — Is the Deficit an Artifact of `1e-4`? (`experiments/lr_sensitivity.py`, Completed: `10/10`)

`dqn`/`qrdqn` retrained at `3e-4` (matching PPO/A2C) on `starpilot` (the largest gap game), `5 seeds`, identical protocol. Data in `results/lr_sensitivity_results.json`:

| Algorithm | `lr 1e-4` (section 12.1) | `lr 3e-4` | Δ | Policy Baseline Reference |
|---|---:|---:|---:|---:|
| `dqn` | 0.65±0.37 | 0.66±0.44 | **+0.01 (identical)** | `ppo 2.29` / `a2c 2.38` |
| `qrdqn` | 1.04±0.26 | 1.25±0.37 | +0.21 (within noise) | idem |
> **Verdict:** Tripling the learning rate of value-based methods **does not alter the conclusion**. `DQN` remains virtually identical (`0.65→0.66`); `QR-DQN` gains `+0.21`, which falls within seed standard error (`SE` of the difference `≈0.20` with `n=5`) — a minor, non-significant trend. Both remain `~2×` below PPO/A2C (`2.29/2.38`). The fairness limitation raised in section 12 is thus **empirically resolved**: the policy-vs-value gap at `100k` is not an artifact of learning rate selection (at least in `starpilot`, the evaluated environment).

**Floor check (added 03/12/2026).** Against the random policy's 1.55, `dqn` at `3e-4` is still below (−0.88 [−1.47, −0.30]) and `qrdqn` at `3e-4` is still not distinguishable (−0.30 [−0.83, 0.24]): the learning rate does not change that neither value-based arm learned this game.
