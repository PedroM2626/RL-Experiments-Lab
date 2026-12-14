# Scientific release v1.1.0

[Read the technical report](../paper/main.pdf) · [LaTeX source](../paper/main.tex) · [Citation](../CITATION.cff) · [Release assets](https://github.com/PedroM2626/RL-Experiments-Lab/releases/tag/v1.1.0)

## Rebuild all five tables

From the release root, using Python 3.10, run

```sh
python -m reporting.reproduce
```

On Windows use `py -3.10 -m reporting.reproduce`. The command checks the generated manuscript against the versioned source, then writes `main.tex` and five CSV files under `build/paper/`. It uses only the standard library. No GPU, model downloads or training are required. Add `--pdf` to compile with Tectonic, which may download TeX packages on first use. The included PDF is ready to read offline.

CSV values use manuscript rounding. A star marks a diagnostic intervention. The scorecard denominator is the observed run count. The VAE row has 14 of 15 planned observations. Intervals and fractions are display strings. For full precision use the source JSON files.

| Table | CSV | Inputs under `results/` unless otherwise indicated |
|---|---|---|
| 1 | scorecard.csv | suite_validity_nenv16_grid.json, suite_validity_nenv16_mlp_scaled.json, vit_token_pipeline.json, vae_nan_fix.json |
| 2 | extrap.csv | response_extrapolation.json |
| 3 | memory.csv | `jax_port/artifacts/memory_collapse_diagnosis.json` |
| 4 | offline.csv | offline_rl_responsive.json |
| 5 | independent.csv | independent_bc.json and the Starpilot easy seed-42 series in random_floor_sb3.json |

The floor audit text uses `symbolic_regression_floor_audit.json`. The generator reads archived aggregates for Tables 1–4. Table 5 recomputes means from 100 episode returns per collection. CSV reconstruction is distinct from rerunning the stochastic training procedures.

## Repeat the collection experiment

Use the study environment in [README section 5](../README.md#5-how-to-reproduce) with Python 3.10, Procgen and the pinned PyTorch dependencies. The release run used a single RTX 4070 Laptop GPU.

```sh
python -m experiments.independent_bc --device cuda
```

The default output is `build/independent_bc.json`. A CPU run accepts `--device cpu`. Budget several GB of host memory for the two 100,000-frame buffers. Each dataset is discarded after the BC update loop. The script retrains the teacher and recomputes the collections. The release stores fingerprints, summaries and all evaluation returns, excluding the transition buffers and model weights.

- Train one PPO Classic CNN teacher on Starpilot easy with seed 42. The requested 200,000 steps round to 200,704 in full rollouts.
- Collect 100,000 transitions per seed (142 through 146). Each step samples the teacher with probability 0.7 or a uniform action otherwise. Both sources are seeded. The same pool of 200 training levels is available across collections.
- Hash the concatenated C-order bytes of observations (uint8), actions (int64), rewards (float32), next observations (uint8) and terminal flags (float32) with SHA-256 on a little-endian host. Different digests establish distinct buffers. They do not prove statistical independence.
- Reinitialize BC and its batch sampler with seed 42 for each collection, run 3,000 updates, then evaluate stochastically with seed 1042 on 100 episodes. Compute maximum pairwise action TV across the five initial game frames.
- Compare against one fixed 100-episode random estimate. The reported SD uses four degrees of freedom across five dataset means. The design holds the teacher and evaluation protocol fixed. It cannot estimate between-teacher or evaluation-seed uncertainty. Hardware, drivers and library versions can change trajectories even with identical seeds.

## Interpretation and verification

Historical collectors omitted the action-space seed. Their vectorized evaluation code explicitly reset environments that SB3 already resets. Tables from archived summaries remain reconstructible. Exact historical training trajectories cannot be recovered. New evaluations use a single initial reset. The archived four-method comparison is exploratory and has three learner seeds on one collection. Intervals containing zero leave differences uncertain. The five fresh datasets address BC only.

A response to game identity can coexist with weak within-game control. The cross-game threshold is a diagnostic convention. Small samples, multiple unadjusted comparisons, heterogeneous budgets, failed runs and the selected task set all constrain inference. See the report's final section.

Run `python -m pytest tests` in the study environment and `python -m jax_port.tests.run_tests --strict` in the [separate port environment](../jax_port/SETUP_VENV.md). The strict profile rejects missing dependencies. The reduced CI profile permits missing Gym, Procgen and JaxMARL only.

## Create the release package

Run `python scripts/package_release.py --revision v1.1.0` in a Git checkout with the release tag. It exports the committed tree, reconstructs the five tables from that snapshot in a temporary directory and writes the source ZIP, standalone report, tables ZIP and SHA-256 manifest to `dist/`. The default revision is HEAD. Uncommitted changes are excluded. The release hashes identify the distributed files. ZIP metadata can differ across Git versions.

## Zenodo deposit

Version 1.1.0 is an MIT-licensed software release with an accompanying report. [CITATION.cff](../CITATION.cff) is the single metadata source. The release ZIP contains the tagged source, archived evidence and PDF. The companion tables ZIP contains the five CSVs. Verify the release assets with `sha256sum -c SHA256SUMS` after downloading all listed files into one directory.

Check for an existing version record before depositing. If the [GitHub integration](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/) has already archived this tag, use its version DOI. Otherwise, for a [manual deposit](https://help.zenodo.org/docs/deposit/create-new-upload/), upload the versioned archive, tables, PDF and checksum list, select Software, copy the creator, title, abstract, keywords, date, version and license from the CFF, and link the GitHub release. For an existing deposit use its new-version workflow. Reserve the DOI in Zenodo, review the record and publish only once. Record the issued version DOI in the GitHub release notes. Keep the tagged archive immutable.
