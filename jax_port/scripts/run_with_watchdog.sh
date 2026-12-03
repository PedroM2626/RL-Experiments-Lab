#!/bin/bash
# Run `run_grade --suite memory_easy` until it completes, restarting it when it stops writing cells
# (it hung twice, silently, inside the unseen-level evaluation of a step-recurrent arm; run_grade is
# resume-safe, so a restart loses only the cell in flight). Run inside WSL.
BASE="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" XLA_PYTHON_CLIENT_PREALLOCATE=false
D="$BASE/jax_port/results_grade/memory_easy"
STALL="${STALL:-720}"
while true; do
  $PY -m jax_port.run_grade --suite memory_easy --timesteps 200000 --seeds 42 43 44 45 46 --eval-full --response \
      --master "$BASE/jax_port/results_grade/master_memory_easy.json" >> "$BASE/jax_port/memory_easy.log" 2>&1 &
  pid=$!
  last=$(date +%s)
  n=$(ls "$D" | wc -l)
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    m=$(ls "$D" | wc -l)
    if [ "$m" != "$n" ]; then n=$m; last=$(date +%s); fi
    if [ $(( $(date +%s) - last )) -gt "$STALL" ]; then echo "watchdog: no new cell for ${STALL}s, restarting" >> "$BASE/jax_port/memory_easy.log"; kill -9 $pid; break; fi
  done
  wait $pid 2>/dev/null
  if grep -q "^grade: .* ok in" "$BASE/jax_port/memory_easy.log" && [ "$(ls "$D" | wc -l)" -ge 75 ]; then break; fi
done
echo "=== MEMORY_EASY COMPLETED $(date) ===" >> "$BASE/jax_port/memory_easy.log"
