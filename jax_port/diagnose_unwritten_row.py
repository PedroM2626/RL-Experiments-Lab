"""What the unwritten buffer row did to the action-repeat sweep (docs/independent-benchmarks.md 11.2).

Until 03/12/2026 `bench_action_repeat.py` handed the last update of a run one row of the rollout buffer
that had never been written (`np.empty`). Its contents are whatever the allocator left there, so they
change from run to run. This loads that version of the module from git, trains the `k=8` cells again, and
records what the row held and whether the parameters were still finite afterwards. It cannot replay the
published runs bit for bit; it shows what the row can do.

Usage (WSL, repo root):  python -m jax_port.diagnose_unwritten_row
"""
import json
import os
import subprocess
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "jax_port", "artifacts", "unwritten_row_diagnosis.json")
OLD_REV = "3b6565f"                      # last commit whose sweep kept the row
RUNS = tuple((game, seed) for game in ("jumper", "plunder") for seed in (42, 43, 44))
K = 8


def load_old():
    src = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", ROOT, "show", f"{OLD_REV}:jax_port/bench_action_repeat.py"],
        text=True)
    module = types.ModuleType("old_bench_action_repeat")
    exec(compile(src, module.__name__, "exec"), module.__dict__)
    return module


def run(module, game, seed):
    seen = {}
    real_gae, real_make = module.compute_gae, module.make_update_fn

    def spy_gae(rew, val, done, last, **kwargs):
        seen["last_row_reward"], seen["last_row_value"] = np.array(rew[-1]), np.array(val[-1])
        return real_gae(rew, val, done, last, **kwargs)

    def spy_make(*args, **kwargs):
        update, rollout, forward, extra = real_make(*args, **kwargs)

        def tracked(*a):
            state, loss = update(*a)
            seen["params"] = state[0]
            return state, loss

        return tracked, rollout, forward, extra

    module.compute_gae, module.make_update_fn = spy_gae, spy_make
    try:
        r = module.train_action_repeat(game, K, seed)
    finally:
        module.compute_gae, module.make_update_fn = real_gae, real_make
    rew = seen["last_row_reward"]
    finite = rew[np.isfinite(rew)]
    leaves = jax.tree_util.tree_leaves(seen["params"])
    return {"game": game, "k": K, "seed": seed,
            "row_reward_nonfinite": int((~np.isfinite(rew)).sum()),
            "row_reward_absmax_finite": float(np.abs(finite).max()) if finite.size else None,
            "nonfinite_params": int(sum(int((~jnp.isfinite(x)).sum()) for x in leaves)),
            "params": int(sum(x.size for x in leaves)),
            "stoch_unseen": round(r["stoch_unseen"], 4), "det_unseen": round(r["det_unseen"], 4)}


def main():
    module = load_old()
    rows = []
    for game, seed in RUNS:
        rows.append(run(module, game, seed))
        print(rows[-1], flush=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"_provenance": {"produced_by": "jax_port/diagnose_unwritten_row.py", "old_rev": OLD_REV},
                       "runs": rows}, f, indent=1)


if __name__ == "__main__":
    main()
