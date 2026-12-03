#!/bin/bash
# Positive control for the MARL code (section 15.6): the study's own IPPO on two
# environments where it is known to learn. Run from inside WSL; override REPO / PY.
# Seeds run in parallel (one process each); XLA must not pre-allocate the whole GPU.
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SEEDS="${SEEDS:-42 43 44}"
MPE_STEPS="${MPE_STEPS:-1000000}"
OC_STEPS="${OC_STEPS:-3000000}"
OC_SHAPING="${OC_SHAPING:-1500000}"
OUT="$BASE/jax_port/results_grade/marl_control"
LOG="$BASE/jax_port/marl_control.log"
mkdir -p "$OUT"
for seed in $SEEDS; do
  echo "=== mpe_spread seed $seed $(date) ===" >> "$LOG"
  $PY -m jax_port.marl.positive_control --env mpe_spread --seed "$seed" \
      --timesteps "$MPE_STEPS" --out "$OUT/mpe_spread__seed${seed}.json" >> "$LOG.mpe$seed" 2>&1 &
  echo "=== overcooked:cramped_room seed $seed $(date) ===" >> "$LOG"
  $PY -m jax_port.marl.positive_control --env overcooked:cramped_room --seed "$seed" \
      --timesteps "$OC_STEPS" --shaping-horizon "$OC_SHAPING" \
      --out "$OUT/overcooked_cramped_room__seed${seed}.json" >> "$LOG.oc$seed" 2>&1 &
done
wait
echo "=== ALL COMPLETED $(date) ===" >> "$LOG"
