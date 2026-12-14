"""The audit's cross-game response measure, ported to the JAX stack.

README 3.6.2 attached a validity measure to every trained arm: feed the policy the
initial frame of five DIFFERENT Procgen games and take the largest pairwise total
variation between the action distributions -- a policy that emits the same
distribution for five different games does not read its observation, whatever its
return says. That measure existed only in the SB3 stack
(diagnose_policy_saturation.cross_game_response); this module is the port, so the
~10x-faster trainer can produce response-measured cells the same way
audit_suite_validity.py does, and a future port grid never has to choose between
throughput and the one measure that separated the front ends (section 0.1).

Differences from the SB3 measure, stated rather than hidden: (1) the port's
ActorCritic head is Linear->logits with no Tanh latent, so there is no
first-Tanh-saturation column; (2) per-dimension feature magnitudes are not captured
here, so the row reports the critic's value std across the probe frames instead;
(3) the port's vector mode preprocesses obs/255 before the head, so the port's mlp
arm never had the input-scale bug of README 3.6.12. The TV and argmax columns --
the ones the scorecard's threshold reads -- are computed identically.

Usage (inside the port venv; PYTHONPATH is the checkout root):
    env PYTHONPATH="$REPO" "$PY" -m jax_port.response \
        --game maze --extractor classic --timesteps 50000 --num-envs 16 \
        --out jax_port/response_maze_classic_s42.json
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from jax_port.networks import preprocess

GAMES_FOR_CROSS_CHECK = ("maze", "heist", "bossfight", "starpilot", "dodgeball")
RESPONSIVE_TV = 0.1  # the section 0.1 scorecard threshold


def tv_max_pairwise(probs):
    """Max pairwise total variation between the rows of an (N, A) array.

    Pure numpy on purpose: the helper must run in any interpreter (the CI port job
    has jax but not procgen), and TV is the one number the scorecard's threshold
    reads, so its arithmetic deserves its own test.
    """
    p = np.asarray(probs, np.float64)
    tv = 0.0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            tv = max(tv, float(0.5 * np.abs(p[i] - p[j]).sum()))
    return tv


def stack_first_frame(obs, k):
    """The observation a frame-stacked policy sees at an episode start: StackVec keeps the
    newest frame last and zeros before it, laid out channel-major (c*k + t), so a probe that
    fed one raw frame to a stack-k policy would not even have the right shape."""
    n = obs.shape[0]
    hist = np.zeros((n, k, 64, 64, 3), np.uint8)
    hist[:, -1] = obs
    return hist.transpose(0, 2, 3, 4, 1).reshape(n, 64, 64, 3 * k)


def cross_game_response(state, forward_fn, mode, games=None, probe_seed=1042,
                        device=None, stack=1):
    """The port's version of diagnose_policy_saturation.cross_game_response.

    Each probe game contributes the initial frame of a fresh 1-env gym3 Procgen env
    at unseen levels under the probe seed. The row records the policy's action
    distribution and value estimate for each frame; the measure is the max pairwise
    TV across games plus the number of distinct argmax actions. forward_fn is the
    (params, obs, key) -> (logits, value) function train.py builds for its own
    evaluation -- the same entry point, so the measure cannot drift from what the
    trainer plays with.
    """
    from procgen import ProcgenGym3Env  # lazy: numpy-only users must not need it

    from jax_port.train import get_obs
    games = tuple(games) if games else GAMES_FOR_CROSS_CHECK
    device = device or jax.devices()[0]
    probs, values = [], []
    for g in games:
        env = ProcgenGym3Env(num=1, env_name=g, num_levels=0,
                             distribution_mode="easy", rand_seed=probe_seed)
        _, obs_d, _ = env.observe()
        obs = get_obs(obs_d, mode)
        if stack > 1:
            obs = stack_first_frame(obs, stack)
        ob = preprocess(jnp.asarray(obs, device=device))
        logits, value = forward_fn(state[0], ob, jax.random.PRNGKey(0))
        jax.block_until_ready(logits)
        env.close()
        p = np.asarray(jax.nn.softmax(logits, axis=-1))[0]
        probs.append(p / p.sum())
        values.append(float(np.asarray(value)[0]))
    P = np.stack(probs)
    tv = tv_max_pairwise(P)
    out = {
        "games": list(games), "observation": mode,
        "max_pairwise_tv": round(tv, 6),
        "distinct_argmax_across_games": int(len(set(int(x) for x in P.argmax(1)))),
        "v_std_across_games": round(float(np.std(values)), 5),
        "responsive": bool(tv >= RESPONSIVE_TV),
    }
    if stack > 1:   # only stacked policies carry the key: every published cell keeps its shape
        out["stack"] = stack
    return out


def cross_game_response_recurrent(state, forward_fn, mem_shape, games=None, probe_seed=1042,
                                  device=None, warm_steps=16, warm_policy="random"):
    """Cross-game response for a step-carry recurrent policy after warming its carry.

    Section 15.7 noted that feeding one initial frame with a zero carry cannot separate a
    blind policy from a recurrence whose first step is insensitive at h_0 = 0. Stepping each
    probe game for `warm_steps` frames before reading the action distribution separates the
    two: `warm_policy="random"` feeds every model the exact same seeded trajectory per game;
    `warm_policy="policy"` warms the carry with the policy's own greedy actions.
    """
    from procgen import ProcgenGym3Env  # lazy: numpy-only users must not need it

    from jax_port.train import get_obs
    games = tuple(games) if games else GAMES_FOR_CROSS_CHECK
    device = device or jax.devices()[0]
    L, D = mem_shape
    probs, values, mem_norms = [], [], []
    for gi, g in enumerate(games):
        env = ProcgenGym3Env(num=1, env_name=g, num_levels=0,
                             distribution_mode="easy", rand_seed=probe_seed)
        _, obs_d, _ = env.observe()
        obs = get_obs(obs_d, "pixels")
        mem = np.zeros((1, L, D), np.float32)
        rng = np.random.default_rng(probe_seed + gi)
        logits, value = None, None
        for step in range(warm_steps + 1):
            ob = preprocess(jnp.asarray(obs, device=device))
            logits, value, new_mem = forward_fn(state[0], ob, jnp.asarray(mem, device=device))
            jax.block_until_ready(logits)
            mem = np.array(new_mem)
            if step < warm_steps:
                if warm_policy == "policy":
                    act = np.asarray(jnp.argmax(logits, axis=-1), dtype=np.int32)
                else:
                    act = np.array([int(rng.integers(0, 15))], dtype=np.int32)
                env.act(act)
                _, obs_d, first = env.observe()
                obs = get_obs(obs_d, "pixels")
                if bool(np.asarray(first)[0]):
                    mem[:] = 0.0
        env.close()
        p = np.asarray(jax.nn.softmax(logits, axis=-1))[0]
        probs.append(p / p.sum())
        values.append(float(np.asarray(value)[0]))
        mem_norms.append(float(np.linalg.norm(mem)))
    P = np.stack(probs)
    tv = tv_max_pairwise(P)
    return {
        "games": list(games),
        "warm_steps": int(warm_steps),
        "warm_policy": warm_policy,
        "max_pairwise_tv": round(tv, 6),
        "distinct_argmax_across_games": int(len(set(int(x) for x in P.argmax(1)))),
        "v_std_across_games": round(float(np.std(values)), 5),
        "mem_norm_mean": round(float(np.mean(mem_norms)), 5),
        "responsive": bool(tv >= RESPONSIVE_TV),
    }


def main():
    from jax_port.train import build_parser, train
    ap = build_parser()
    args = ap.parse_args()
    args.response = True  # the point of this entry point
    if args.out == "jax_port/artifacts/pa2_train.json":
        args.out = (f"jax_port/artifacts/response_{args.game}_{args.extractor}"
                    f"_s{args.seed}.json")
    out, state = train(args, return_state=True)
    print("cross_game_response:",
          json.dumps(out.get("cross_game_response", {})))


if __name__ == "__main__":
    main()
