#!/bin/bash
# Re-run of the flat SMAX grid with the fixed adapter (smax_vec.py) and the fixed Q-learning
# target (qmix.py): 7 algorithms x seeds 42-44 x 1M steps on `3m`. CPU only: these are small
# MLPs, JAX-on-CPU is faster than a shared GPU here, and it leaves the GPU to the Procgen grids.
# Run inside WSL. Output: jax_port/results_grade/marl_fixed/marl/*.json
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" JAX_PLATFORMS=cpu
RG="$BASE/jax_port/results_grade"
run() { # name, configs...
  name=$1; shift
  $PY -m jax_port.run_grade --suite marl --maps 3m --seeds 42 43 44 --timesteps 1000000 \
      --eval-eps 64 --configs "$@" --out-dir "$RG/marl_fixed" \
      --master "$RG/master_marl_fixed_$name.json" > "$BASE/jax_port/marl_fixed_$name.log" 2>&1
}
run a ippo mappo &
run b vdn qmix mapoca &
run c cte tarmac &
wait
echo "=== SMAX FLAT RE-RUN COMPLETED $(date) ===" >> "$BASE/jax_port/marl_fixed_a.log"
