"""Uniform-random policy under every evaluation protocol of the port's graded grids (section 15.4).

The grid cells are scored on `ProcgenGym3Env` with unseen levels (num_levels=0), rand_seed = seed +
1000, taking the first completed episodes. This runs a policy that never learned through the same
loops, with the producers' own env classes where they have one:

  gym3          `train.evaluate` / `train_dqn.evaluate_dqn`: 8 envs, first N episodes
                (main, budget, algo, aux, gnn, spr, exploration, pilot; bossfight `hard`)
  hrl           `train_hrl.evaluate_hrl`: 8 envs of `MacroGym3`, one random macro choice per step,
                held as long as the arm holds it (`arm_dur`: one frame for `flat`). The `flat` cells
                recorded before the 03/12/2026 fix ran the `skip4` program and are paired with its floor
  action_repeat `bench_action_repeat.evaluate`: 16 envs of `VariableRepeatGym3`, first 30 episodes
  equal_quota   sensitivity of the gym3 floor to the first-completions estimator (40 episodes per env)

Usage (WSL, repo root):  python -m jax_port.random_floor_port
"""
import json
import os

import numpy as np

from jax_port.bench_action_repeat import VariableRepeatGym3
from jax_port.memory_random_check import equal_quota_random, evaluate_random
from jax_port.train_hrl import DUR, SKILLS, MacroGym3, arm_dur

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "random_floor_port.json")
SEEDS = (42, 43, 44, 45, 46)
MORE_SEEDS = (47, 48, 49, 50, 51)                   # the n=10 expansion of the top cluster (15.4.2)
SUITE_GAMES = ("bossfight", "starpilot", "dodgeball")
EASY_GAMES = SUITE_GAMES + ("maze", "heist", "coinrun", "jumper", "plunder")


def hrl_random(game, arm, seed, n_eps=100, n_envs=8):
    menv = MacroGym3(game, n_envs, 0, seed + 1000)
    rng = np.random.default_rng(seed)
    table = np.asarray(SKILLS[game], np.int32)
    cur, rets = np.zeros(n_envs), []
    while len(rets) < n_eps:
        if arm == "hrl_learned":                    # a primitive action on every frame
            tot, done = np.zeros(n_envs, np.float32), np.zeros(n_envs, bool)
            for _ in range(DUR):
                menv.env.act(rng.integers(0, 15, size=n_envs).astype(np.int32))
                rew, _, first = menv.env.observe()
                tot += np.asarray(rew, np.float32)
                done |= np.asarray(first)
        elif arm == "hrl":                          # one of the six fixed skills, held 4 frames
            _, tot, done, _ = menv.step_macro(table[rng.integers(0, len(table), size=n_envs)])
        else:                                       # `flat` (1 frame) and `skip4` (4 frames)
            _, tot, done, _ = menv.step_macro(rng.integers(0, 15, size=n_envs).astype(np.int32),
                                              arm_dur(arm))
        cur += tot
        for i in np.where(done)[0]:
            rets.append(float(cur[i]))
            cur[i] = 0.0
    menv.env.close()
    return round(float(np.mean(rets[:n_eps])), 3)


def action_repeat_random(game, k, seed, n_eps=30, n_envs=16):
    env = VariableRepeatGym3(game, num_envs=n_envs, num_levels=0, seed=seed + 1000, dur=k)
    rng = np.random.default_rng(seed)
    cur, rets = np.zeros(n_envs), []
    while len(rets) < n_eps:
        _, rew, done, _ = env.step_repeat(rng.integers(0, 15, size=n_envs).astype(np.int32))
        cur += rew
        for i in np.where(done)[0]:
            if len(rets) < n_eps:
                rets.append(float(cur[i]))
            cur[i] = 0.0
    env.env.close()
    return round(float(np.mean(rets)), 3)


def _save(out):
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)


def main():
    out = {"_provenance": {"produced_by": "jax_port/random_floor_port.py", "policy": "uniform random",
                           "levels": "num_levels=0, rand_seed=seed+1000, rng=default_rng(seed)"},
           "gym3": {}, "hrl": {}, "action_repeat": {}, "equal_quota": {}}
    conditions = [(g, "easy") for g in EASY_GAMES] + [("bossfight", "hard")]
    for game, mode in conditions:
        seeds = SEEDS + (MORE_SEEDS if game in SUITE_GAMES and mode == "easy" else ())
        # eps -> seed -> mean: 100 is the graded protocol, 30 the 50k probe, 10 the beta=0 control
        for eps in (100, 30, 10):
            out["gym3"].setdefault(f"{game}|{mode}", {})[str(eps)] = {
                str(s): evaluate_random(game, mode, s, eval_eps=eps) for s in seeds}
        out["equal_quota"][f"{game}|{mode}"] = {str(s): equal_quota_random(game, mode, s) for s in seeds}
        v = out["gym3"][f"{game}|{mode}"]["100"]
        q = out["equal_quota"][f"{game}|{mode}"]
        print(f"{game}|{mode}: gym3 {np.mean(list(v.values())):.3f}  equal quota "
              f"{np.mean(list(q.values())):.3f}", flush=True)
        _save(out)
    for game in ("jumper", "plunder"):
        for arm in ("flat", "skip4", "hrl", "hrl_learned"):
            v = {str(s): hrl_random(game, arm, s) for s in SEEDS}
            out["hrl"][f"{game}|{arm}"] = v
            print(f"hrl {game}|{arm}: {np.mean(list(v.values())):.3f}", flush=True)
            _save(out)
        for k in (1, 2, 4, 8):
            v = {str(s): action_repeat_random(game, k, s) for s in (42, 43, 44)}
            out["action_repeat"][f"{game}|k{k}"] = v
            print(f"action repeat {game}|k={k}: {np.mean(list(v.values())):.3f}", flush=True)
            _save(out)


if __name__ == "__main__":
    main()
