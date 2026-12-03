#!/bin/bash
# MA-POCA 0.00 on SMAX 3m (section 15.6): the advantage-normalisation and entropy switches, CPU.
# Run inside WSL. Output: jax_port/results_grade/mapoca_diag/<name>.json (seed 42, 1M steps, 64 eval episodes)
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
OUT="$BASE/jax_port/results_grade/mapoca_diag"
mkdir -p "$OUT"
run() { name=$1; shift
  $PY -m jax_port.marl.train_paradigms --algo mapoca --map 3m --timesteps "${STEPS:-1000000}" --seed "${SEED:-42}" \
      --eval-eps 64 --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 &
}
run base
run norm --adv-norm
run norm_ent0 --adv-norm --ent 0.0
run ent0 --ent 0.0
wait
echo "=== MAPOCA DIAG COMPLETED $(date) ===" >> "$OUT/done.txt"
