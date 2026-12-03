#!/bin/bash
# Re-run of the recurrent IPPO 10M cells (3m, seeds 42-44) with the fixed adapter. Same
# hyperparameters as marl_10m_run.sh; CPU, one process at a time (three in parallel together with the Procgen grids took the WSL VM down). Run inside WSL.
# Output: jax_port/results_grade/marl_fixed/marl/ippo_rec__3m__seed<S>__10M.json
set -u
BASE="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY="${PY:-/root/procgen-jax/bin/python}"
export PYTHONPATH="$BASE" JAX_PLATFORMS=cpu
OUT="$BASE/jax_port/results_grade/marl_fixed/marl"
mkdir -p "$OUT"
for seed in ${SEEDS:-42 43 44}; do
  $PY -m jax_port.marl.ppo_marl --algo ippo --recurrent --lr "${LR:-4e-3}" --ent "${ENT:-0.0}" \
      --map 3m --timesteps 10000000 --seed "$seed" \
      --out "$OUT/ippo_rec__3m__seed${seed}__10M.json" > "$BASE/jax_port/marl_fixed_rec_$seed.log" 2>&1
done
echo "=== SMAX RECURRENT RE-RUN COMPLETED $(date) ===" >> "$BASE/jax_port/marl_fixed_rec_44.log"
