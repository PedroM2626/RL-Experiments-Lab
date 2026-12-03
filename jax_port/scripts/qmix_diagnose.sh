#!/bin/bash
# QMIX divergence diagnosis (section 15.6): one switch per process on MPE simple_spread, CPU.
# Run inside WSL from anywhere. Output: jax_port/results_grade/qmix_diag/<name>.json
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
OUT="$BASE/jax_port/results_grade/qmix_diag"
STEPS="${STEPS:-200000}"
mkdir -p "$OUT"
run() { name=$1; shift
  $PY -m jax_port.marl.qmix_diagnose --timesteps "$STEPS" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 &
}
run vdn_base --algo vdn
run qmix_base --algo qmix
run qmix_double --algo qmix --double-q
run qmix_huber --algo qmix --huber
run qmix_lr3e5 --algo qmix --lr 3e-5
run qmix_init01 --algo qmix --mixer-init 0.1
run qmix_tau --algo qmix --tau 0.01
run qmix_rs01 --algo qmix --reward-scale 0.1
run qmix_k003 --algo qmix --kernel-scale 0.03
run qmix_k001 --algo qmix --kernel-scale 0.01
run qmix_skip --algo qmix --vdn-skip
run qmix_skip_k01 --algo qmix --vdn-skip --kernel-scale 0.1
run qmix_bounded --algo qmix --bounded
run qmix_bounded_double --algo qmix --bounded --double-q
wait
echo "=== QMIX DIAG COMPLETED $(date) ===" >> "$OUT/done.txt"
