#!/bin/bash
# Is the single-level `exploration` mode solvable at a larger budget? PPO, 5M steps, one process per game
# (sections 15.8). Run inside WSL. Output: jax_port/results_grade/exploration_mode_long/exploration_mode/
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" XLA_PYTHON_CLIENT_PREALLOCATE=false
RG="$BASE/jax_port/results_grade"
STEPS="${STEPS:-5000000}"
for g in maze heist jumper; do
  $PY -m jax_port.run_grade --suite exploration_mode --games $g --configs ppo --seeds ${SEEDS:-42 43} \
      --timesteps "$STEPS" --eval-full --out-dir "$RG/exploration_mode_long" \
      --master "$RG/master_exploration_long_$g.json" > "$BASE/jax_port/exploration_long_$g.log" 2>&1 &
done
wait
echo "=== EXPLORATION LONG COMPLETED $(date) ===" >> "$BASE/jax_port/exploration_long_maze.log"
