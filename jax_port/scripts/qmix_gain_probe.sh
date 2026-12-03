#!/bin/bash
# Offline QMIX update on frozen random-policy data (section 15.6), CPU. Run inside WSL.
# Output: jax_port/results_grade/qmix_probe/<name>.json
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
OUT="$BASE/jax_port/results_grade/qmix_probe"
mkdir -p "$OUT"
run() { name=$1; shift
  $PY -m jax_port.marl.qmix_gain_probe --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 &
}
run vdn --algo vdn
run qmix --algo qmix
run qmix_gamma0 --algo qmix --gamma 0.0
run qmix_online_target_mixer --algo qmix --online-target-mixer
run qmix_gaincap1 --algo qmix --gain-cap 1.0
run qmix_gaincap3 --algo qmix --gain-cap 3.0
run qmix_bounded --algo qmix --bounded-mixer
run qmix_bounded_online_target --algo qmix --bounded-mixer --online-target-mixer
wait
echo "=== QMIX PROBE COMPLETED $(date) ===" >> "$OUT/done.txt"
