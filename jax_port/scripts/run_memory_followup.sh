#!/bin/bash
# Follow-ups to section 15.7 (run inside WSL):
#   memory_more : the three `memory` games not run first (caveflyer, dodgeball, miner), all five arms,
#                 seeds 42-46, 200k steps, `memory` and the matched `easy` control
#   memory_long : the first three games at 1M steps, `classic` vs `recurrent_lstm`, seeds 42-44,
#                 `memory` and `easy`
# Each process restarts itself if it stops writing cells for STALL seconds (the cffi deadlock of the
# README); run_grade resumes from the cells already on disk.
set -u
BASE="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" XLA_PYTHON_CLIENT_PREALLOCATE=false
RG="$BASE/jax_port/results_grade"
STALL="${STALL:-900}"

guarded() {  # name suite outdir expected_cells -- run_grade args...
  name=$1; suite=$2; outdir=$3; expect=$4; shift 5
  D="$RG/$outdir/$suite"; LOG="$BASE/jax_port/$name.log"
  while true; do
    $PY -m jax_port.run_grade --suite "$suite" --eval-full --response --out-dir "$RG/$outdir" \
        --master "$RG/master_$name.json" "$@" >> "$LOG" 2>&1 &
    pid=$!; last=$(date +%s); n=$(ls "$D" 2>/dev/null | wc -l)
    while kill -0 $pid 2>/dev/null; do
      sleep 30; m=$(ls "$D" 2>/dev/null | wc -l)
      if [ "$m" != "$n" ]; then n=$m; last=$(date +%s); fi
      if [ $(( $(date +%s) - last )) -gt "$STALL" ]; then echo "watchdog: stalled, restarting" >> "$LOG"; kill -9 $pid; break; fi
    done
    wait $pid 2>/dev/null
    [ "$(ls "$D" 2>/dev/null | wc -l)" -ge "$expect" ] && break
  done
  echo "=== $name COMPLETED $(date) ===" >> "$LOG"
}

guarded memory_more_mem memory memory_more 75 -- --games caveflyer dodgeball miner --seeds 42 43 44 45 46 --timesteps 200000 &
guarded memory_more_easy memory_easy memory_more 75 -- --games caveflyer dodgeball miner --seeds 42 43 44 45 46 --timesteps 200000 &
guarded memory_long_mem memory memory_long 18 -- --configs classic recurrent_lstm --seeds 42 43 44 --timesteps 1000000 &
guarded memory_long_easy memory_easy memory_long 18 -- --configs classic recurrent_lstm --seeds 42 43 44 --timesteps 1000000 &
wait
echo "=== MEMORY FOLLOW-UPS COMPLETED $(date) ===" >> "$BASE/jax_port/memory_more_mem.log"
