#!/bin/bash
# Sanity probe for the exploration-mode harness: the four OTHER exploration games, PPO, 2M steps, 1 seed.
# If any of them learns, a zero on maze/heist/jumper is the levels, not the harness (section 15.8).
# Run inside WSL. Output: jax_port/results_grade/exploration_mode_probe/exploration_mode/
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" XLA_PYTHON_CLIENT_PREALLOCATE=false
RG="$BASE/jax_port/results_grade"
for g in coinrun leaper ninja climber; do
  $PY -m jax_port.run_grade --suite exploration_mode --games $g --configs ppo --seeds 42 \
      --timesteps "${STEPS:-2000000}" --eval-full --out-dir "$RG/exploration_mode_probe" \
      --master "$RG/master_exploration_probe_$g.json" > "$BASE/jax_port/exploration_probe_$g.log" 2>&1 &
done
wait
echo "=== EXPLORATION PROBE COMPLETED $(date) ===" >> "$BASE/jax_port/exploration_probe_coinrun.log"
