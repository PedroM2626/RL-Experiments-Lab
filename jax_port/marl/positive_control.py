"""Positive control for the MARL code: does the IPPO/MAPPO that reported a 0.0 SMAX
win-rate learn where learning is known to work?

One (environment, seed) per process: a uniform-random baseline measured on the same
adapter, then `ppo_marl.train` with the study's own hyper-parameters, then a verdict
against criteria fixed BEFORE the runs (section 15.6):

  mpe_spread               improvement = (R_trained - R_random) / |R_random| >= 0.30
  overcooked:cramped_room  trained sparse return >= 20 (at least one soup delivered
                           per episode, on average); a random policy delivers none

Usage (inside WSL, repo root):
  python -m jax_port.marl.positive_control --env mpe_spread --seed 42 --timesteps 2000000
"""
import argparse
import json
import os
import time

import jax
import numpy as np

from jax_port.marl import ppo_marl, train_ql
from jax_port.marl.jaxmarl_vec import ENVS, JaxMarlVec

CRITERIA = {
    "mpe_spread": {"metric": "relative_improvement", "threshold": 0.30},
    "overcooked:cramped_room": {"metric": "trained_return", "threshold": 20.0},
}


def random_baseline(env, episodes, seed):
    v = JaxMarlVec(env, num_envs=16, seed=seed + 7)
    rng = np.random.default_rng(seed + 7)
    cur, rets = np.zeros(16), []
    while len(rets) < episodes:
        _, rew, done, _ = v.step(rng.integers(0, v.n_actions, size=(16, v.n_agents)))
        cur += v.raw_reward
        for i in np.where(done)[0]:
            rets.append(float(cur[i]))
            cur[i] = 0.0
    return {"mean_return": round(float(np.mean(rets)), 3),
            "std_return": round(float(np.std(rets)), 3), "episodes": len(rets)}


def verdict(env, rnd, trained_return):
    c = CRITERIA[env]
    rel = (trained_return - rnd["mean_return"]) / max(abs(rnd["mean_return"]), 1e-9)
    value = rel if c["metric"] == "relative_improvement" else trained_return
    return {"criterion": c, "value": round(float(value), 4),
            "relative_improvement": round(float(rel), 4), "passed": bool(value >= c["threshold"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=ENVS)
    ap.add_argument("--algo", default="ippo", choices=["ippo", "mappo", "vdn", "qmix"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--shaping-horizon", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-eps", type=int, default=64)
    ap.add_argument("--bounded-mixer", action="store_true", help="QMIX with the gain-bounded mixer")
    ap.add_argument("--skip-weight", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rnd = random_baseline(a.env, 200, a.seed)
    t0 = time.perf_counter()
    if a.algo in ("vdn", "qmix"):
        # the Q-learning code, with the recipe every published SMAX cell used
        # (lr 1e-4, hard target copy every 500 gradient steps); greedy evaluation
        args = argparse.Namespace(
            algo=a.algo, map=a.env, seed=a.seed, timesteps=a.timesteps,
            lr=a.lr if a.lr != 3e-4 else 1e-4, num_envs=32, eval_eps=a.eval_eps,
            eval_envs=8, out=a.out + ".train.json", recurrent=False, ckpt=None,
            resume=None, tau=0.0, target_update_interval=500,
            bounded_mixer=a.bounded_mixer, skip_weight=a.skip_weight)
        out = train_ql.train(args)
    else:
        args = argparse.Namespace(
            algo=a.algo, map=a.env, seed=a.seed, timesteps=a.timesteps, lr=a.lr,
            ent=0.01, num_envs=32, rollout=128, minibatch=1024, eval_eps=a.eval_eps,
            eval_envs=8, out=a.out + ".train.json", no_walls=False, recurrent=False,
            ckpt=None, resume=None, shaping_horizon=a.shaping_horizon, eval_sample=True)
        out = ppo_marl.train(args)
    cell = {"env": a.env, "algo": a.algo, "seed": a.seed, "timesteps": out["timesteps"],
            "shaping_horizon": a.shaping_horizon, "lr": a.lr,
            "mixer": {"bounded": a.bounded_mixer, "skip_weight": a.skip_weight} if a.algo == "qmix" else None,
            "wall_s": round(time.perf_counter() - t0, 1), "random": rnd,
            "train_ret_mean": out.get("train_ret_mean"), "eval": out["eval"],
            "verdict": verdict(a.env, rnd, out["eval"]["mean_return"]),
            "jax": jax.__version__, "curve": out["curve"]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(cell, f, indent=2)
    print(json.dumps({k: v for k, v in cell.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
