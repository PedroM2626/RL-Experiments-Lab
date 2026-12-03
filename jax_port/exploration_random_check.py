"""Does a uniform-random policy ever collect reward in procgen's `exploration` mode (section 15.8)?

Separates "the single level is hard" from "the harness never delivers reward": the same environment
construction as jax_port/procgen_kwargs.py, random actions, and the fraction of episodes with a
positive return, in `exploration` and in `easy` (200 levels) for the same game.
"""
import json
import sys

import numpy as np
from procgen import ProcgenGym3Env

from jax_port.procgen_kwargs import level_kwargs

GAMES = ("coinrun", "leaper", "ninja", "climber", "maze", "heist", "jumper")


def episodes(game, mode, steps, seed=0):
    env = ProcgenGym3Env(num=32, env_name=game, distribution_mode=mode, rand_seed=seed,
                         **level_kwargs(mode, 200))
    rng = np.random.default_rng(seed)
    cur, rets = np.zeros(32), []
    for _ in range(steps):
        env.act(rng.integers(0, 15, size=32).astype(np.int32))
        rew, _, first = env.observe()
        cur += rew
        for i in np.where(first)[0]:
            if cur[i] != 0 or True:
                rets.append(float(cur[i]))
            cur[i] = 0.0
    env.close()
    r = np.array(rets[32:] if len(rets) > 32 else rets)   # drop the initial "first" flags
    return {"episodes": int(len(r)), "frac_positive": round(float((r > 0).mean()), 5) if len(r) else None,
            "mean_return": round(float(r.mean()), 4) if len(r) else None}


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    out = {g: {m: episodes(g, m, steps) for m in ("exploration", "easy")} for g in GAMES}
    print(json.dumps(out, indent=1))
    with open("jax_port/artifacts/exploration_random_check.json", "w") as f:
        json.dump({"steps_per_env": steps, "envs": 32, "result": out}, f, indent=1)


if __name__ == "__main__":
    main()
