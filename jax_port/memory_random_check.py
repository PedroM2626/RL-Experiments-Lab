"""What does a uniform-random policy score in the `memory` games and their `easy` controls (section 15.7),
and in the temporal grids of sections 15.4.6-15.4.7 that use the same games?

A contrast between two trained arms says nothing about learning unless at least one of them is above
the policy that never learned. This runs the uniform-random policy through the evaluation protocol of
the grid cells (`train.evaluate` and `bench_temporal_stack1.run_arm`): 8 environments, unseen levels
(num_levels=0), rand_seed = seed + 1000, the first 100 completed episodes; and, for the single-frame
benches of sections 15.4.8-15.4.9, 16 environments and 20 episodes. Taking the first completions
favours episodes that end early; it is applied here unchanged so the two sides are comparable, and the
summarizer pairs them by seed.

Usage (WSL, repo root):  python -m jax_port.memory_random_check
"""
import json

import numpy as np
from procgen import ProcgenGym3Env

from jax_port.procgen_kwargs import MEMORY_GAMES, level_kwargs

SEEDS = (42, 43, 44, 45, 46)
NUM_ENVS, EVAL_EPS, N_ACTIONS = 8, 100, 15


def evaluate_random(game, mode, seed, eval_eps=EVAL_EPS, num_envs=NUM_ENVS):
    env = ProcgenGym3Env(num=num_envs, env_name=game, distribution_mode=mode, rand_seed=seed + 1000,
                         **level_kwargs(mode, 0))
    rng = np.random.default_rng(seed)
    cur, rets = np.zeros(num_envs), []
    while len(rets) < eval_eps:
        env.act(rng.integers(0, N_ACTIONS, size=num_envs).astype(np.int32))
        rew, _, first = env.observe()
        cur += np.asarray(rew)
        for i in np.where(np.asarray(first))[0]:
            rets.append(float(cur[i]))
            cur[i] = 0.0
    env.close()
    return round(float(np.mean(rets[:eval_eps])), 3)


def equal_quota_random(game, mode, seed, per_env=40, num_envs=NUM_ENVS):
    """Sensitivity to the protocol: every environment contributes its first `per_env` episodes, so the
    estimate does not depend on which episodes happen to finish first. Not comparable with the grid
    cells (they were evaluated by completion order); it bounds how far that order moves the floor."""
    env = ProcgenGym3Env(num=num_envs, env_name=game, distribution_mode=mode, rand_seed=seed + 1000,
                         **level_kwargs(mode, 0))
    rng = np.random.default_rng(seed)
    cur, rets = np.zeros(num_envs), [[] for _ in range(num_envs)]
    while min(map(len, rets)) < per_env:
        env.act(rng.integers(0, N_ACTIONS, size=num_envs).astype(np.int32))
        rew, _, first = env.observe()
        cur += np.asarray(rew)
        for i in np.where(np.asarray(first))[0]:
            rets[i].append(float(cur[i]))
            cur[i] = 0.0
    env.close()
    return round(float(np.mean([x for r in rets for x in r[:per_env]])), 3)


def main():
    out = {g: {m: {str(s): evaluate_random(g, m, s) for s in SEEDS} for m in ("memory", "easy")}
           for g in MEMORY_GAMES}
    for g in ("heist", "bossfight"):       # the `temporal_hard` grid of section 15.4.7
        out.setdefault(g, {})["hard"] = {str(s): evaluate_random(g, "hard", s) for s in SEEDS}
    for g, by_mode in out.items():
        print(g, {m: round(float(np.mean(list(v.values()))), 3) for m, v in by_mode.items()}, flush=True)
    # sections 15.4.8-15.4.9 (bench_temporal_stack1 defaults): 16 environments, first 20 episodes
    short = {g: {str(s): evaluate_random(g, "easy", s, eval_eps=20, num_envs=16) for s in SEEDS}
             for g in ("starpilot", "caveflyer")}
    print("16 envs, 20 episodes", {g: round(float(np.mean(list(v.values()))), 3) for g, v in short.items()}, short)
    quota = {g: {m: {str(s): equal_quota_random(g, m, s) for s in SEEDS} for m in by_mode}
             for g, by_mode in out.items() if g != "bossfight"}
    for g, by_mode in quota.items():
        print("equal quota", g, {m: round(float(np.mean(list(v.values()))), 3) for m, v in by_mode.items()}, flush=True)
    with open("jax_port/artifacts/memory_random_check.json", "w") as f:
        json.dump({"num_envs": NUM_ENVS, "eval_eps": EVAL_EPS, "result": out, "result_16envs_20eps": short,
                   "result_equal_quota_40_per_env": quota}, f, indent=1)


if __name__ == "__main__":
    main()
