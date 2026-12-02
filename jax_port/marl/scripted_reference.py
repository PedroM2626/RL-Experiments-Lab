"""Scripted reference returns for MPE `simple_spread`, to calibrate the positive control.

The control's pre-registered criterion (+30% over a random policy) was set without a
ceiling. This measures two hand-written policies on the same adapter (action 1/2 = -x/+x,
3/4 = -y/+y, observation[4:10] = the three landmarks' positions relative to the agent):
  assignment   agent i walks to landmark i                 (uses the agent's index)
  nearest      each agent walks to its nearest landmark    (what a shared policy WITHOUT an
                                                            agent id can compute)
Usage (WSL, repo root): python -m jax_port.marl.scripted_reference --out <json>
"""
import argparse
import json

import numpy as np

from jax_port.marl.jaxmarl_vec import JaxMarlVec


def _act(ob, i, mode):
    L = ob[:, 4:10].reshape(-1, 3, 2)
    if mode == "assignment":
        dx, dy = L[:, i, 0], L[:, i, 1]
    else:
        j = np.linalg.norm(L, axis=2).argmin(1)
        dx, dy = L[np.arange(len(ob)), j, 0], L[np.arange(len(ob)), j, 1]
    a = np.zeros(len(ob), int)
    horiz = np.abs(dx) >= np.abs(dy)
    far = np.maximum(np.abs(dx), np.abs(dy)) > 0.03
    m = horiz & far
    a[m] = np.where(dx[m] > 0, 2, 1)
    m = ~horiz & far
    a[m] = np.where(dy[m] > 0, 4, 3)
    return a


def run(mode, episodes=192, seed=3):
    v = JaxMarlVec("mpe_spread", num_envs=64, seed=seed)
    cur, rets = np.zeros(64), []
    while len(rets) < episodes:
        ob = np.asarray(v.obs_batch())
        _, _, done, _ = v.step(np.stack([_act(ob[:, i], i, mode) for i in range(3)], 1))
        cur += v.raw_reward
        for k in np.where(done)[0]:
            rets.append(float(cur[k]))
            cur[k] = 0.0
    return {"mean_return": round(float(np.mean(rets)), 3),
            "std_return": round(float(np.std(rets)), 3), "episodes": len(rets)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {m: run(m) for m in ("assignment", "nearest")}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
