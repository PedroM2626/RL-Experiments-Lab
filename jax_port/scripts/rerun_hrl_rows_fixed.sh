#!/usr/bin/env bash
# The HRL and action-repeat cells again, after the two port fixes of 03/12/2026 (docs/jax-port.md
# 15.4.2): `flat` holds one frame per decision, and no update includes an unwritten buffer row.
# Separate output directories: nothing published is overwritten. Run in WSL from the repo root; ~1 h.
set -u
cd "$(dirname "$0")/../.."
PY="${PY:-/root/procgen-jax/bin/python}"
G="jax_port/results_grade"
F="jax_port/results_followup"
timeout 5400 "$PY" -u -m jax_port.run_grade --suite hrl --seeds 42 43 44 45 46 --timesteps 100000 --eval-full \
  --out-dir "$G/hrl_clean" --master "$G/master_hrl_clean.json" > jax_port/hrl_clean.log 2>&1
echo "hrl 100k: $? $(grep -E '^grade:' jax_port/hrl_clean.log)"
timeout 3600 "$PY" -u -m jax_port.run_grade --suite hrl --games plunder --configs hrl hrl_learned \
  --seeds 42 43 44 --timesteps 500000 --eval-full \
  --out-dir "$F/hrl500k_clean" --master "$F/hrl500k_clean.json" > jax_port/hrl500k_clean.log 2>&1
echo "hrl 500k: $? $(grep -E '^grade:' jax_port/hrl500k_clean.log)"
timeout 3600 "$PY" -u -m jax_port.bench_action_repeat \
  --out results/action_repeat_results_rows_fixed.json > jax_port/action_repeat_clean.log 2>&1
echo "action repeat: $? $(tail -1 jax_port/action_repeat_clean.log)"
