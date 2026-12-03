#!/bin/bash
# Start the two long jobs fully detached from the calling session (own session, no controlling tty).
BASE="$(cd "$(dirname "$0")/../.." && pwd)"
setsid nohup bash "$BASE/jax_port/scripts/run_memory_exploration.sh" > "$BASE/jax_port/launch_memexp.out" 2>&1 < /dev/null &
setsid nohup bash "$BASE/jax_port/scripts/rerun_smax_recurrent.sh" > "$BASE/jax_port/launch_rec.out" 2>&1 < /dev/null &
disown -a
