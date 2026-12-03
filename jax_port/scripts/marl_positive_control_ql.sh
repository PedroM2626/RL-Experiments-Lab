#!/bin/bash
# Positive control for the Q-learning path (VDN, QMIX): MPE simple_spread, 3 seeds, 1M steps.
# Run from inside WSL; override REPO / PY. Processes run in parallel; XLA must not
# pre-allocate the GPU.
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SEEDS="${SEEDS:-42 43 44}"
STEPS="${STEPS:-1000000}"
OUT="$BASE/jax_port/results_grade/marl_control"
LOG="$BASE/jax_port/marl_control.log"
mkdir -p "$OUT"
for algo in vdn qmix; do
  for seed in $SEEDS; do
    echo "=== mpe_spread $algo seed $seed $(date) ===" >> "$LOG"
    $PY -m jax_port.marl.positive_control --env mpe_spread --algo "$algo" --seed "$seed" \
        --timesteps "$STEPS" --out "$OUT/mpe_spread_${algo}__seed${seed}.json" \
        >> "$LOG.mpe_${algo}${seed}" 2>&1 &
  done
done
wait
echo "=== QL CONTROL COMPLETED $(date) ===" >> "$LOG"
