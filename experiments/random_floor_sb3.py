"""Uniform-random policy under the evaluation protocol of the SB3 tables, per evaluation seed.

Every SB3 benchmark scores a checkpoint on ONE `gym` env with unseen levels (num_levels=0, seed+1000),
`evaluate_policy` taking its first N episodes (re_eval_100.py, compare_*.py, audit_suite_validity.py).
With a single env the first 10 or 30 episodes are a prefix of the first 100, so one run per seed
serves the 10-, 30- and 100-episode tables. `random_baselines.py` (section 18.1) measured one seed and
50 episodes for five games; its seed-42 episodes are reproduced here as the first 50.

Conditions: the eight games on `easy`, `bossfight` on `hard`, and the temporal-abstraction wrappers of
the HRL benchmark (`compare_hrl.make_game`): `skip4` (a primitive held 4 frames) and `hrl` (one of the
six fixed skills held 4 frames). `flat` and `hrl_learned` act on every frame, so their floor is `easy`.

Usage:  py -3.10 -m experiments.random_floor_sb3        -> results/random_floor_sb3.json (resume-safe)
"""
import gc
import json
import os

import numpy as np

from experiments.compare_hrl import make_game
from core.procgen_wrapper import make_procgen_env

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results", "random_floor_sb3.json")
SEEDS = (42, 43, 44, 45, 46)
EPISODES = 100
EASY_GAMES = ("bossfight", "starpilot", "dodgeball", "maze", "heist", "coinrun", "jumper", "plunder")
CONDITIONS = ([f"{g}|easy" for g in EASY_GAMES] + ["bossfight|hard"]
              + [f"{g}|{arm}" for g in ("jumper", "plunder") for arm in ("skip4", "hrl")])


def make_env(condition, seed):
    game, kind = condition.split("|")
    if kind in ("skip4", "hrl"):
        return make_game(game, 0, seed + 1000, kind)
    return make_procgen_env(game, num_levels=0, distribution_mode=kind, seed=seed + 1000)


def episodes(condition, seed, n=EPISODES):
    env = make_env(condition, seed)
    rng = np.random.default_rng(seed)
    n_actions = int(env.action_space.n)
    returns = []
    try:
        for _ in range(n):
            env.reset()
            total, done = 0.0, False
            while not done:
                step = env.step(int(rng.integers(n_actions)))
                total += float(step[1])
                done = bool(step[2]) or bool(step[3])
            returns.append(round(total, 4))
    finally:
        env.close()
        gc.collect()          # gym3 finalizers: collect at the boundary (the cffi note in the README)
    return returns


def main():
    out = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            out = json.load(f)
    out["_provenance"] = {"produced_by": "random_floor_sb3.py", "policy": "uniform random",
                          "levels": "num_levels=0, rand_seed=seed+1000, rng=default_rng(seed)",
                          "episodes_per_seed": EPISODES}
    for condition in CONDITIONS:
        got = out.setdefault(condition, {})
        for seed in SEEDS:
            if str(seed) not in got:
                got[str(seed)] = episodes(condition, seed)
                with open(OUT, "w", encoding="utf-8") as f:
                    json.dump(out, f, sort_keys=True)
        means = {n: np.mean([np.mean(got[str(s)][:n]) for s in SEEDS]) for n in (10, 30, 100)}
        print(condition, "  ".join(f"{n} eps {m:.3f}" for n, m in means.items()), flush=True)


if __name__ == "__main__":
    main()
