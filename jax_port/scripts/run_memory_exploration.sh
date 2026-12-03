#!/bin/bash
# Procgen `memory` and `exploration` grids (README 15.7 / 15.8). Run inside WSL.
# One process per suite (they write disjoint directories and disjoint master files);
# the GPU must be otherwise idle: a CNN process next to the MARL jobs starved both.
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" XLA_PYTHON_CLIENT_PREALLOCATE=false
SEEDS="${SEEDS:-42 43 44 45 46}"
MEM_STEPS="${MEM_STEPS:-200000}"
EXP_STEPS="${EXP_STEPS:-300000}"
RG="$BASE/jax_port/results_grade"
common="--seeds $SEEDS --eval-full --response"
$PY -m jax_port.run_grade --suite memory --timesteps "$MEM_STEPS" $common \
    --master "$RG/master_memory.json" > "$BASE/jax_port/memory.log" 2>&1 &
$PY -m jax_port.run_grade --suite memory_easy --timesteps "$MEM_STEPS" $common \
    --master "$RG/master_memory_easy.json" > "$BASE/jax_port/memory_easy.log" 2>&1 &
$PY -m jax_port.run_grade --suite exploration_mode --timesteps "$EXP_STEPS" $common \
    --master "$RG/master_exploration_mode.json" > "$BASE/jax_port/exploration_mode.log" 2>&1 &
wait
echo "=== MEMORY/EXPLORATION GRIDS COMPLETED $(date) ===" >> "$BASE/jax_port/memory.log"
