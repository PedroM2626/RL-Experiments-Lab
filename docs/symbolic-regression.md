# Symbolic Regression as System Identification of the Benchmark

> Part of the study's documentation — start at the [README](../README.md). Section 21. Section numbers are the README's original ones, so every `§x.y` reference in the code, tests and other pages still names the same section.

## 21. Symbolic Regression as System Identification of the Benchmark (`analysis/symbolic_regression.py`)

Sections 3 and 15 report **what was measured**. This section asks the inverse question: is there a short closed-form law over the protocol variables that reproduces those measurements, and can it be used backwards — to recover the hidden configuration from an observed return, or to infer the budget a target return implies?

That is a system-identification problem in the standard sense: the data are outputs $R_{i,j}$ of an unknown generator $f(\text{protocol}) + \varepsilon$ observed at configurations $i$ and seeds $j$, and the object of interest is $f$ itself rather than a prediction. The engine is **gplearn 0.4.2** genetic symbolic regression; the inputs are the **825 executed cells** already committed in `jax_port/artifacts/cells_summary.json`. Nothing in this section is simulated — every row is a measurement the grid produced (§15.4).

### 21.1. Data, Support and Leakage Controls

| Control | Value |
|---|---|
| Rows | 825 cells (of 865 non-MARL; the 40 `hrl` cells are excluded because they were logged without a budget) |
| Games with budget variation | `bossfight` (235), `starpilot` (170), `dodgeball` (160), `heist` (120) |
| Games without any budget variation | `coinrun` (20), `maze` (70), `jumper` (50) — excluded from every scaling fit |
| Distinct budgets measured | 57 344 / 100 000 / 106 496 / 253 952 / 507 904 |
| Cells at the modal budget (106 496) | 625 / 825 = **75.8 %** |
| Widest within-game budget span | 5.08× |

Two controls are enforced in code rather than asserted in prose:

1. **No target leakage.** `gen_gap` is `train − unseen` and therefore contains the target; it is never a feature. `tests/test_symbolic_regression.py::test_design_matrix_never_reads_the_measured_return` asserts this directly by perturbing every `ret` value and requiring the feature matrix to be bit-identical afterwards.
2. **Grouped cross-validation.** All metrics come from `GroupKFold` **by seed**, so seed 42 never appears in both the fit and the test split of the same configuration. Unshuffled CV over rows would have leaked seed-level repetition into every score.

The support figure bounds the interpretation of everything that follows: this was a **configuration sweep, not a budget sweep**. Any slope on $\log_{10} N$ reported here is a local gradient fitted over a narrow span, not a scaling exponent tested across decades.

### 21.2. Search Configuration

Population 1000, 40 generations, tournament size 20, crossover 0.7, subtree/hoist/point mutation 0.1/0.01/0.1, mean-absolute-error fitness, parsimony coefficient 0.005, constant range $[-1, 1]$, `random_state = 0`. Function set: `add, sub, mul, div, log, sqrt, abs, neg, bpow`, with every partial function protected (`div` returns 1 unless $|x_2| > 10^{-10}$; `log` is $\log(|x| + 10^{-12})$; `sqrt` is $\sqrt{|x|}$; `bpow` clips its exponent to $[-3, 3]$) — gplearn rejects unary functions that are not closed over the negatives its own search produces.

Baselines are evaluated on the **same two feature sets** as the symbolic fit, because a symbolic model given fewer inputs than its competitors cannot lose informatively:

- `protocol` = $[\log_{10} N,\ \text{hard},\ \text{memory}]$
- `protocol+game` = `protocol` + one indicator per game (7 levels)

### 21.3. P1 — Recovering the Forward Law

Cross-validated $R^2$ and MAE over the 825 pooled cells:

| Model | Features | CV $R^2$ | CV MAE | Program |
|---|---|---:|---:|---|
| mean-only null | — | −0.0003 | 1.268 | — |
| linear in $\log_{10}N$ | protocol | 0.3035 | 1.002 | — |
| quadratic in $\log_{10}N$ | protocol | 0.3110 | 0.998 | — |
| random forest (300 trees) | protocol | 0.4434 | 0.902 | — |
| **symbolic** | protocol | **0.2773** | 0.998 | 10 nodes / depth 3 |
| mean-only null | — | −0.0003 | 1.268 | — |
| linear in $\log_{10}N$ | protocol+game | 0.8869 | 0.343 | — |
| quadratic in $\log_{10}N$ | protocol+game | 0.8957 | 0.307 | — |
| random forest | protocol+game | **0.9121** | 0.280 | — |
| **symbolic** | protocol+game | **0.7381** | 0.503 | 9 nodes / depth 4 |

Paired bootstrap over 2000 resamples of the squared error, $P(\text{symbolic} \succ \text{linear})$: **0.0215** on `protocol` and **0.0000** on `protocol+game`. Under identical features, identical folds and identical targets, symbolic regression does **not** beat the linear-in-log law that scaling analysis assumes by default — it is beaten by it.

The recovered pooled law over `protocol` is

$$\hat{R} = 2\,\text{memory} + 0.103 - \frac{\text{memory}}{\text{hard}}$$

and the result worth stating plainly is what is **absent**: the search had $\log_{10} N$ available in every tournament and discarded it. The surviving terms are the memory-backbone indicator and its interaction with difficulty — memory backbones carry about $+2$ return in `easy`, and that advantage is cancelled when `hard` is set. This is a *description of the measured grid*, not a scaling law.

Given the game indicators as well, the search returns

$$\hat{R} = \sqrt{\;\text{game\_maze}\cdot\log(\text{game\_bossfight}) + \sqrt{\log(\text{game\_bossfight})}\;}$$

which is a 9-node way of saying something weaker than it looks: with one-hot game inputs the tree mostly partitions on game, and the two games it names are the two whose returns sit furthest from the pooled mean. Neither expression is offered as a law to extrapolate with — 21.6 is where the cost of trying is measured.

![Pareto front of the search](../results/symbolic_regression_pareto.png)

The complexity–accuracy front (parsimony sweep) shows the same thing from the other side:

| Parsimony | Nodes | Depth | CV $R^2$ |
|---:|---:|---:|---:|
| 0 (none) | 862 | 67 | 0.2764 |
| 0.001 | 14 | 6 | 0.2689 |
| **0.005** | **10** | **3** | **0.2773** |
| 0.01 | 10 | 3 | 0.2457 |
| 0.02 | 8 | 3 | 0.2625 |
| 0.05 | 4 | 2 | −0.1072 |
| 0.1 | 4 | 2 | −0.2213 |

A 10-node program is as accurate as an 862-node one, and below 8 nodes the fit becomes worse than the mean-only null. There is no accuracy to be bought with complexity here, which is the signature of a search over data whose variance is not a smooth function of the supplied inputs.

### 21.4. P1 per Game — the Plateau, Measured

Fitting return against $\log_{10}$ budget within each game gives the quantitative version of section 3.13's "curves plateau" statement. The slope is **return per decade of environment steps**:

| Game | Cells | Budgets measured | Slope (return/decade) | CV $R^2$ linear | CV $R^2$ symbolic | $P(\text{sym} \succ \text{lin})$ |
|---|---:|---|---:|---:|---:|---:|
| `bossfight` | 235 | 100 k, 106 k, 508 k | **+0.079** | 0.0316 | −0.0993 | 0.017 |
| `dodgeball` | 160 | 100 k … 508 k | **+0.121** | −0.0405 | −0.0525 | 0.178 |
| `starpilot` | 170 | 100 k … 508 k | **+1.155** | 0.1043 | 0.0580 | 0.133 |
| `heist` | 120 | 106 k, 508 k | **−1.137** | 0.2548 | 0.2977 | **0.973** |
| `coinrun`, `maze`, `jumper` | 20 / 70 / 50 | single budget | not estimable | — | — | — |

Three readings follow. In `bossfight` and `dodgeball` the slope is indistinguishable from flat, and the symbolic search returned a **constant** in both ($0.008$ and $0.929/0.801$ respectively) — it found no budget dependence whatsoever, and the negative CV $R^2$ says even that constant generalises poorly across seeds. `starpilot` is the only game with a substantial positive slope ($+1.155$ per decade), recovered symbolically as $\hat{R} = 0.480 \log_{10} N$. `heist` has a **negative** slope — the higher-budget cells score lower — and is the single case where the symbolic fit beats the linear one ($P = 0.973$), returning $-0.952 + \log(\log_{10}N) - \text{hard}$; with two budgets and a descending mean this is best read as the 106 k cells being the better of two configurations rather than as a budget effect.

![Measured scaling across budgets](../results/symbolic_regression_scaling.png)

### 21.5. P2 — the Inverse Problem: Is the Architecture Identifiable from its Return?

The hidden parameter is now the **configuration family** that generated a cell. Within one stratum $(\text{game}, \text{suite}, \text{budget})$ the protocol is identical for every cell, so the only observable left is the measured return. The reference profile of each family is built by averaging $k$ seeds of every member configuration; the query is one configuration's return averaged over $j$ held-out seeds, and it is scored correct when the nearest family profile is its own. Recovery is scored against the $1/F$ chance level.

> **Correction (03/11/2026).** As first published, this subsection's numbers came from a `p2_hidden_family` that keyed each profile by family and seed, so every configuration of a family overwrote the previous one: each "family" was in fact the last configuration read (`cnn_attention` = `spatial`, `cnn_deep` = `resnet18`, `world_model` = `vae`, `augmentation` = `aug_noise`), and the task actually scored was "which of these $F$ configurations is this". The function now pools every member configuration into its family's profile and queries every configuration; the tables below are the regenerated `results/symbolic_regression.json` (every other metric of this section reproduced identically in the same run). The published pooled values were `0.133` at $k{=}1, j{=}1$ and `0.203` at $k{=}4, j{=}1$, with a monotone rise in $k$; corrected, they are `0.113` and `0.119`, and the rise disappears. The conclusion is unchanged and stronger: the return does not identify the family. §21.9 re-runs both versions side by side (`results/response_identification.json`, `P2_published_defect`).

| Stratum | Families $F$ | Configurations | Chance $1/F$ | Accuracy at $k{=}1$ | Accuracy at $k{=}4$ | Wilson 95 % CI ($k{=}4$) |
|---|---:|---:|---:|---:|---:|---|
| `bossfight` / `hard` | 6 | 11 | 0.167 | 0.145 | 0.127 | [0.063, 0.240] |
| `bossfight` / `main` | 9 | 16 | 0.111 | 0.094 | 0.138 | [0.079, 0.230] |
| `dodgeball` / `main` | 9 | 16 | 0.111 | 0.134 | 0.138 | [0.079, 0.230] |
| `starpilot` / `main` | 9 | 16 | 0.111 | 0.113 | 0.113 | [0.060, 0.200] |

Pooled across strata, as a function of how many seeds the reference averages ($k$) and how many the measurement averages ($j$):

| Reference seeds $k$ | $j{=}1$ | $j{=}2$ | $j{=}3$ |
|---:|---:|---:|---:|
| 1 | 0.113 | 0.126 | 0.144 |
| 2 | 0.122 | 0.133 | 0.137 |
| 3 | 0.126 | 0.132 | — |
| 4 | 0.119 | — | — |

![Identifiability of the hidden family](../results/symbolic_regression_identifiability.png)

**A single measured return does not identify the architecture family that produced it.** At $k{=}1, j{=}1$ — the situation of anyone reading one benchmark number — accuracy is 0.113 against a chance level of 0.111–0.167, and no cell of the grid leaves that band: every stratum's $k{=}4$ interval contains its chance level. More reference seeds buy nothing ($0.113 \to 0.122 \to 0.126 \to 0.119$ at $j{=}1$), and averaging the query helps only slightly ($0.113 \to 0.144$ at $k{=}1$). That locates the loss: **the between-family differences at this budget are smaller than the between-seed and between-configuration noise within a family.**

This is the identifiability counterpart of section 3.8's "no top-1 vs top-2 difference is statistically significant with 5 seeds", and it is the stronger statement: it is not that the ranking cannot be *tested* at $n{=}5$, but that the generating family cannot be *recovered* from a single run at all. The degenerate "always predict the family with the lowest mean" heuristic scores 0.063–0.138 — the share of the stratum's configurations that happen to belong to that family — so the nearest-centroid rule is not beating even a trivial floor by a margin.

*Caveat, stated rather than hidden:* the $(\text{reference}, \text{measurement})$ splits within a stratum reuse seeds, so the $n \le 7080$ predictions are not independent draws and the Wilson intervals are optimistic. They are reported as a spread indicator, not as a confirmatory test.

### 21.6. P3 — Inverting the Law for Budget

Solving the fitted within-game line for the budget a target return implies, and comparing against the cell that actually achieved it:

| Game | Target return | Budget implied by the law | Budget of the cell that achieved it | Ratio | Inside measured support? |
|---|---:|---:|---:|---:|---|
| `starpilot` | 3.70 | 1 816 622 | 507 904 | 3.58× | no |
| `bossfight` | 0.49 | 41 301 266 431 | 507 904 | 81 317× | no |
| `dodgeball` | 1.98 | 1 203 205 443 903 | 253 952 | 4 737 925× | no |

**No inversion lands inside the budget span that was actually measured**, so under the support criterion zero of the three estimable games is budget-identifiable. The best returns in `bossfight` and `dodgeball` are not high-budget returns, and a monotone line fitted to budget cannot reach them without extrapolating by five to six orders of magnitude. Those numbers are reported to make the extrapolation visible, not as predictions: a law fitted over a 5× span has no authority at $10^{12}$ steps.

This is the same conclusion as section 3.13's budget-scaling experiment — a 5× budget "neither created nor eliminated an advantage" — reached from the opposite direction: not by running more steps, but by asking what the fitted line implies.

### 21.7. Threats to Validity

1. **Support.** 75.8 % of cells sit at one budget and the widest within-game span is 5.08×. Every slope on $\log_{10} N$ here is a local gradient of a curve measured over less than one decade. A genuine scaling study needs decades of budget, which section 3.13 began and this section does not extend.
2. **Game identity is not a discovery.** $R^2$ rising from 0.30 to 0.89 when game indicators are added says that `maze` returns and `bossfight` returns live on different scales. That is expected, and its only use is as a control: it bounds how much the *protocol* variables can explain once scale is absorbed.
3. **Family granularity is a modelling choice.** `FAMILY_OF` maps the **40 configurations** present in the 825 rows onto **15 families** (`cbam`/`spatial` → `cnn_attention`, `impala`/`impoola`/`resnet18` → `cnn_deep`, `curl`/`cpc`/`acl`/`contrastive` → `contrastive`, …); the dictionary carries 44 entries, of which a few belong to suites not analysed here. An unmapped configuration raises rather than being dropped, so the mapping cannot silently drift as suites grow. Coarser grouping raises the identifiability ceiling in P2 — with $F = 15$ overall but $F = 9$ inside the largest stratum — and the mapping is declared in the script, not inferred.
4. **Search stochasticity.** gplearn is seeded (`random_state = 0`) and the study was executed twice from the same committed inputs: every metric of P1 (pooled and per game), P2 and the Pareto sweep reproduced **identically** — the only differences between the two artefacts were cosmetic (feature labels and one rendered equation). The numbers above are therefore from a reproducible run, not a lucky draw. Re-running with a *different* seed is expected to explore another part of the same plateau rather than find a better law, and the Pareto sweep of 21.3 is the evidence for that claim: 862 nodes buy nothing over 10.
5. **Version drift between stacks.** The 825 cells were produced by the JAX port; port-vs-SB3 parity is documented in section 15. This section describes the port's grid, and the SB3 study's tables in sections 3 and 7 are deliberately not mixed into it.

### 21.8. Artifacts and Reproduction

| Artifact | Content |
|---|---|
| `analysis/symbolic_regression.py` | producer: loads the committed cells, runs P1/P2/P3 and the Pareto sweep, draws the three figures |
| `results/symbolic_regression.json` | every number in this section, with `_provenance` (engine versions, search settings, budget support, leakage guard) |
| `results/symbolic_regression_pareto.png` | nodes vs CV $R^2$, with the linear-in-$\log_{10}N$ reference line |
| `results/symbolic_regression_scaling.png` | measured return vs budget per game, with the fitted per-decade slope |
| `results/symbolic_regression_identifiability.png` | P2 recovery accuracy vs reference seeds, with the $1/F$ chance line |
| `tests/test_symbolic_regression.py` | 11 tests: the no-leakage assertion, family-map completeness, Wilson interval behaviour, and a real gplearn fit that fails CI if the gplearn/scikit-learn interface drifts again |

```
py -3.10 -m analysis.symbolic_regression            # full study (search: 1000 x 40)
py -3.10 -m analysis.symbolic_regression --quick    # small search, for a fast local check
```

Dependencies are pinned in `requirements.txt`: `gplearn==0.4.2` with `scikit-learn==1.5.2`. The cap is not cosmetic — gplearn 0.4.2 calls an estimator helper that scikit-learn removed in 1.6, so with a current sklearn `SymbolicRegressor.fit` raises `AttributeError` instead of searching. That failure is caught by the CI test above rather than mid-study.

### 21.9. The Same Questions with the Response as the Target (`analysis/response_identification.py`, 03/11/2026)

Sections 21.3–21.6 asked their three questions of the *return*. Section 3.6 then established that return is not what separates the visual front ends and that the cross-game response measure is. This section asks P2, P1 and P3 again with the response as the observable, on the two grids that carry it:

- **SB3 `16×256`:** the §3.6.7 grid. 16 arms × `bossfight`/`starpilot`/`dodgeball` × seeds `42–46`, `100k`, with the `250k`/`500k` sweeps of §3.6.8/§3.6.13 for the budget law.
- **Port `64×128`:** the port's `main` suite re-trained with the response attached (§15.5).

Program-identical aliases count as one class: SB3 `recon` = `ae` and `c_aug_noise` = `contrastive`; port `ae` = `recon` = `classic` and `contrastive` = `aug_noise`. No observable can separate two runs of the same program. Identification uses a nearest-centroid rule with each observable z-scored by the spread of the reference centroids. It is scored at the architecture level (`13–14` classes per game, chance `0.071–0.077`) and at the family level of §21.5 (`8–9` families, chance `0.111–0.125`), where every member architecture is pooled into its family's centroid. The splits reuse seeds exactly as in §21.5, so the Wilson intervals are again optimistic spread indicators, not tests.

**P2 — identification.** Pooled accuracy for one measurement against a one-seed reference ($k{=}1, j{=}1$, Wilson 95 % CI) and against a four-seed reference ($k{=}4, j{=}1$):

| Grid | Level | Chance | Return, $k{=}1$ | Response, $k{=}1$ | Both, $k{=}1$ | Return, $k{=}4$ | Response, $k{=}4$ | Both, $k{=}4$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SB3 `16×256` | architecture | 0.073 | 0.084 [0.067, 0.105] | **0.176** [0.151, 0.203] | 0.135 | 0.083 | **0.215** | 0.107 |
| SB3 `16×256` | family | 0.111 | 0.115 [0.095, 0.138] | **0.220** [0.193, 0.249] | 0.167 | 0.112 | **0.288** | 0.151 |
| port `64×128` | architecture | 0.077 | 0.085 [0.067, 0.106] | 0.120 [0.100, 0.145] | 0.101 | 0.103 | 0.128 | 0.174 |
| port `64×128` | family | 0.125 | 0.171 [0.146, 0.199] | 0.169 [0.145, 0.197] | 0.181 | 0.154 | 0.174 | 0.221 |

1. **On the SB3 grid the response identifies the architecture and the return does not.** One response measurement names the generating architecture at `0.176`, `2.4×` chance, rising to `0.215` with a four-seed reference. One return measurement sits at chance (`0.084`, interval containing `0.073`), and more reference seeds do not move it (`0.083`). Adding the return to the response *lowers* accuracy (`0.135`), because the nearest-centroid rule weights a pure-noise dimension equally with the informative one. At the family level the gap is the same: response `0.220–0.288` against return `0.112–0.115`, at chance `0.111`.
2. **On the port grid the response loses most of that power.** At 64 × 128, `208/240` cells read (§15.5), so what is left to separate is the depth of reading. That ordering is weaker and does not transfer between stacks (ρ = `0.30`). The response still clears chance at the architecture level (`0.120`, interval `[0.100, 0.145]` against `0.077`), but only `1.6×`. At the family level return and response tie at `0.17`, modestly above `0.125`. The response is a sharp architecture measure where the recipe leaves some arms blind and others reading, and a blunt one once the recipe makes everyone read.

**P1 / P3 — the budget law.** The SB3 arms measured at three budgets (`classic`, `cbam`, `vit`, `mlp_vector`; `starpilot`/`dodgeball` at `100k`/`250k`/`500k`, `bossfight` at `100k`/`500k`) give a slope per decade of budget for each observable, with a seed-bootstrap 95 % interval:

| Arm | Game | Return slope / decade [95 % CI] | Response slope / decade [95 % CI] | Budget for mean TV `0.5` |
|---|---|---:|---:|---:|
| `classic` | `starpilot` | −0.17 [−1.94, 1.45] | **+0.52** [0.42, 0.63] | `277k` (inside support) |
| `classic` | `dodgeball` | +0.25 [−0.88, 1.65] | **+0.29** [0.21, 0.38] | `1.59M` (extrapolated) |
| `classic` | `bossfight` | +0.03 [0.00, 0.09] | **+0.27** [0.17, 0.38] | `826k` (extrapolated) |
| `cbam` | `starpilot` | +0.49 [−0.67, 1.56] | **+0.62** [0.47, 0.75] | `240k` (inside support) |
| `cbam` | `dodgeball` | −0.65 [−2.49, 0.96] | **+0.31** [0.22, 0.40] | `1.15M` (extrapolated) |
| `cbam` | `bossfight` | **+1.20** [0.31, 1.95] | **+0.33** [0.15, 0.53] | `765k` (extrapolated) |

3. **The response has a budget law; the return does not.** For the two readers, all six response slopes are positive with intervals that exclude zero (`+0.27` to `+0.62` TV per decade). Only one of the twelve return series in the sweep, `cbam`/`bossfight`, has a return slope whose interval excludes zero. The non-readers have no response law to find: `vit` stays at TV `0.000` on `bossfight` at every budget, and `mlp_vector` on `dodgeball` falls (`−0.07` per decade). Cross-validated by seed over the 80 reader cells, a linear fit with game intercepts alone explains the response at $R^2$ `0.247`. Adding a per-game slope on $\log_{10} N$ raises it to **`0.738`**. The same two fits on the return give `0.560` and `0.526`: game identity explains the return, and budget adds nothing.
4. **The symbolic search, at §21.2's settings, does not recover that law.** gplearn's fitness is MAE plus parsimony × program length. With §21.2's parsimony (`0.005`, sized for returns of order 1), a target on the TV scale pays more per node than any node can earn, and the first full run returned the constant `0.336` (cross-validated $R^2$ `−0.026`). The search therefore now runs on the z-scored target. It finds game indicators for both targets (`sub(is_starpilot, 0.289)` for the response, $R^2$ `0.234`; return $R^2$ `0.571`) but not the budget-by-game interaction the linear fit uses. The evidence for the response law is the bootstrap slopes and the cross-validated linear fit. The symbolic search is reported as the negative it is.
5. **P3 now lands inside or near the measured support.** Inverting each reader's response line for mean TV `0.5` gives `240k`–`277k` on `starpilot`, inside the measured span, and `765k`–`1.59M` elsewhere, `1.5×`–`3.2×` beyond `500k`. The return inversions of §21.6 landed `3.6×` to `4.7` million× beyond the budget of the cell that achieved the target. A law whose inversion stays within a few × of its data is one a next experiment can test.

**What changes in the study's account.** §21.5 and §21.6 concluded that the benchmark, read through its return, does not identify the architecture or the budget. Read through the response, on the grid where the recipe leaves the front ends room to differ, it identifies both: the architecture at `2.4–2.9×` chance, and the budget through a per-decade law that holds for every reader on every game. That is the identification counterpart of §3.6.7's scorecard. The port grid marks its boundary: when every front end reads, the response stops ranking them sharply.

| Artifact | Content |
|---|---|
| `analysis/response_identification.py` | producer: P2 on both grids, the §21.5 defect re-run, P1/P3 slopes, linear and symbolic fits; `--check` re-derives and compares |
| `results/response_identification.json` | every number in this subsection, with `_provenance` (grids, alias merges, search settings) |
| `jax_port/artifacts/port_response_grid.json` | the port grid's per-cell returns and responses (§15.5) |
| `tests/test_response_identification.py` | gates the artifact's freshness and the numbers quoted here |

### 21.10. Random-Policy Floor Audit of Section 21 (`analysis/audit_symbolic_regression_floor.py`, 07/12/2026)

Sections 21.1–21.6 fitted P1, P2 and P3 to the 825 port cells using raw unseen return as the target, before the study audited its return tables against a uniform-random policy (`results/random_floor_audit.json` and `jax_port/artifacts/memory_exploration_grid.json`). Pairing every one of the 825 rows with its same-protocol random floor and classifying each `(suite, game, cfg, budget)` arm-group by its paired-by-seed 95 % $t$-interval over seeds (uncorrected, matching §15.4.2 and §15.7) shows how much of §21's input sat at or below random:

- **Only `335 / 825` rows (`40.6%`; `67 / 165` arm-groups) are above random.** Another `420` rows (`84` groups) are indistinguishable from random and `70` (`14` groups) are below it. By game: `heist` has `0/120` above random (`60` at, `60` below), `jumper` `0/50` (`45` at, `5` below), `bossfight` `10/235` (only `cnn1d` and `s5` at 508 k in `temporal_hard`, a single budget), `maze` `20/70`, `coinrun` `15/20`, `dodgeball` `145/160`, and `starpilot` `145/170`.
- **The `memory` advantage in §21.3's pooled law was a random-floor artifact.** On raw return (`all_825_raw`), the linear `protocol` coefficient on `memory` is `+1.5865` (which is what gplearn's $\hat{R} = 2\,\text{memory} + 0.103 - \text{memory}/\text{hard}$ picked up) because the `temporal` suite ran on games with high random floors (`maze` 4.44, `heist` 3.32, `jumper` 3.30) while `main` ran on low-floor games (`bossfight` 0.01, `dodgeball` 0.49, `starpilot` 1.38). Subtracting the random floor ($R - R_{\text{random}}$) flips the `memory` coefficient to **`−0.6795`** across all 825 rows (and **`−0.2943`** across the 335 above-random rows). Linear `protocol` CV $R^2$ drops from `0.3035` to `0.1841` (all 825 excess) and **`0.0687`** (above-random excess), and `protocol+game` CV $R^2$ drops from `0.8869` to `0.5509` / `0.5382` — showing that much of §21.3's `0.89` fit was predicting each game's random baseline.
- **The `heist` negative slope in §21.4 was a random-floor artifact.** `heist` (`−1.137/decade`, CV $R^2$ `0.2548`, the one case where symbolic regression beat linear) has `0/120` rows above random: its 106 k cells are `easy` (random 3.32) and its 508 k cells are `hard` (random 2.14). On excess return over random its slope flips to `+0.6022/decade` with CV $R^2$ `−0.0207` (flat). Restricting P1 per-game to above-random rows removes both `heist` (`0` rows) and `bossfight` (`10` rows at one budget). On the two remaining games (`145` rows each across `106k`/`254k`/`508k`), `dodgeball` has slope `+0.3863/decade` with CV $R^2$ `−0.0193` (still flat in seed noise) and `starpilot` drops from `+1.1551` to **`+0.7228/decade`** (CV $R^2$ `0.1023` raw, `0.1505` excess — the unscreened slope was inflated by non-learning 100 k value-based cells).
- **P2's negative conclusion holds on the learned strata alone.** Two of §21.5's four strata are entirely at the random floor (`bossfight/hard`: `0/55` above random; `bossfight/main`: `0/80`) and two are entirely above it (`dodgeball/main`: `80/80`; `starpilot/main`: `80/80`). Pooled across the two learned strata only (chance `0.1111`), nearest-centroid family identification is `0.1234` at $k{=}1, j{=}1$ (`[0.1002, 0.1512]`) and `0.1250` at $k{=}4, j{=}1$ (`[0.0824, 0.1852]`) — indistinguishable from chance, just as on the floor strata (`0.1148` and `0.1333`).
- **P3 remains non-identifiable on above-random rows.** Only `starpilot` and `dodgeball` keep $\ge 3$ budgets: inverting the above-random line implies `5.38M` steps for `starpilot`'s `3.70` (`10.60×` actual `508k`) and `12.99M` for `dodgeball`'s `1.98` (`51.16×` actual `254k`), both outside the measured `4.77×` span.

| Artifact | Content |
|---|---|
| `analysis/audit_symbolic_regression_floor.py` | producer: pairs all 825 §21 rows with their random floor and re-evaluates P1/P2/P3; `--check` re-derives and compares |
| `results/symbolic_regression_floor_audit.json` | coverage, pooled/per-game P1 on raw vs excess and above-random rows, P2 learned-vs-floor split, P3 above-only |
| `tests/test_symbolic_regression_floor.py` | gates the artifact's freshness and every number quoted in this subsection |

### 21.11. Out-of-Support Validation of the Response Budget Law (`analysis/summarize_response_extrapolation.py`, 14/12/2026)

Section 21.9 inverted its 100k–500k log-linear response fits to predict where `classic` and `cbam` reach mean cross-game TV `0.5`: `826k` and `765k` on `bossfight`, and `1.59M` and `1.15M` on `dodgeball` — `1.5×–3.2×` beyond the `500k` training support. To test those extrapolations directly, `experiments/run_grid_nenv16.py` trained `20` new 5-seed cells under the identical `16×256` recipe: `classic` and `cbam` on `bossfight` at `1,000,000` steps (`results/suite_validity_nenv16_1m_bossfight.json`, `46.5 min` wall) and on `dodgeball` at `1,250,000` steps (`results/suite_validity_nenv16_1250k_dodgeball.json`, `57.1 min` wall), summarized in `results/response_extrapolation.json`:

| Arm | Game | Test budget | TV @ 500k | Predicted TV (from §21.9) | Measured TV [95 % CI] (5 seeds) | Error (meas − pred) | Inside 95 % CI? |
|---|---|---:|---:|---:|---|---:|---|
| `classic` | `bossfight` | `1.00M` | 0.4415 | 0.5223 | **0.5998** [0.4982, 0.7015] | +0.0775 | **yes** |
| `cbam` | `bossfight` | `1.00M` | 0.4398 | 0.5379 | **0.5002** [0.3999, 0.6006] | −0.0377 | **yes** |
| `classic` | `dodgeball` | `1.25M` | 0.3506 | 0.4691 | **0.5984** [0.4615, 0.7352] | +0.1293 | **yes** |
| `cbam` | `dodgeball` | `1.25M` | 0.3943 | 0.5114 | **0.5068** [0.3933, 0.6203] | **−0.0046** | **yes** |

- **All `4/4` out-of-support predictions land inside their measured 5-seed 95 % confidence intervals** (`MAE = 0.0623`), and all `4/4` arms deepen monotonically past `500k` (all `20/20` cells between TV `0.411` and `0.757`).
- **Return still stays noisy at 1M–1.25M steps:** on `bossfight` (`1M`), `classic` averages `0.46` (`[−0.27, 1.19]`) and `cbam` `0.52` (`[−0.36, 1.40]`); on `dodgeball` (`1.25M`), `classic` averages `0.52` and `cbam` `0.64`. The response law predicts out of support; return does not.

| Artifact | Content |
|---|---|
| `analysis/summarize_response_extrapolation.py` | folds the 1M `bossfight` and 1.25M `dodgeball` fusions against §21.9's log-linear predictions; `--check` re-verifies |
| `results/response_extrapolation.json` | per-arm predictions, 5-seed measurements, 95 % CIs, errors, and monotonicity counts |
| `tests/test_response_extrapolation.py` | gates the artifact's freshness, the `4/4` CI coverage, and `reporting/build_paper.py` |
