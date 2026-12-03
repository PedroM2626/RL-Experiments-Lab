"""Where does flat QMIX diverge? One variant per process on MPE `simple_spread`.

Section 15.6 reported that QMIX ends far below a random policy on MPE after the target fix while VDN
learns, with the cause unidentified. This script reruns the same loop as `train_ql.train` with the
suspects as switches and logs what a divergence is made of (the Q_tot scale, the loss, the training
return), so each switch is a measurement rather than a guess.

Switches: --algo vdn|qmix, --double-q, --huber, --lr, --target-interval, --tau, --embed,
--mixer-init (post-hoc scale of the hypernetwork kernels), --kernel-scale, --vdn-skip, --bounded (QMixer options), --reward-scale, --seed.

Usage (WSL, repo root):  python -m jax_port.marl.qmix_diagnose --algo qmix --out /tmp/q.json
"""
import argparse
import copy
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_port.marl.jaxmarl_vec import JaxMarlVec
from jax_port.marl.ppo_marl import ActorOnly
from jax_port.marl.qmix import QMixer, make_ql_update
from jax_port.marl.train_ql import MARLBuffer


def scale_mixer(params, factor):
    """Scale the hypernetwork kernels of a freshly initialised mixer (smaller start = smaller |w|)."""
    def f(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        return x * factor if name.endswith("kernel") else x
    return jax.tree_util.tree_map_with_path(f, params)


def run(a):
    rng = np.random.default_rng(a.seed)
    key = jax.random.PRNGKey(a.seed)
    N = a.num_envs
    venv = JaxMarlVec(a.env, N, a.seed)
    A, NA = venv.n_agents, venv.n_actions
    qnet = ActorOnly(n_actions=NA)
    mixer = QMixer(n_agents=A, embed=a.embed, kernel_scale=a.kernel_scale, vdn_skip=a.vdn_skip,
                    bounded=a.bounded, skip_weight=a.skip_weight)
    key, k0, k1 = jax.random.split(key, 3)
    mix = mixer.init(k1, jnp.zeros((1, A)), jnp.zeros((1, venv.state_dim)))
    if a.mixer_init != 1.0:
        mix = scale_mixer(mix, a.mixer_init)
    params = {"q": qnet.init(k0, jnp.zeros((1, venv.obs_dim))), "mix": mix}
    tgt = copy.deepcopy(params)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(a.lr))
    opt_state = opt.init(params)
    update = make_ql_update(qnet, mixer, opt, kind=a.algo, double_q=a.double_q, huber=a.huber)

    @jax.jit
    def greedy(p, obs):
        return qnet.apply(p["q"], obs).argmax(-1)

    @jax.jit
    def qtot_stats(p, obs, act, state):
        B = act.shape[0]
        q = qnet.apply(p["q"], obs.reshape(B * A, -1)).reshape(B, A, -1)
        qa = q[jnp.arange(B)[:, None], jnp.arange(A), act]
        qt = qa.sum(-1) if a.algo == "vdn" else mixer.apply(p["mix"], qa, state)
        return qt.mean(), jnp.abs(qt).max(), jnp.abs(qa).max()

    buf = MARLBuffer(100000, A, venv.obs_dim, venv.state_dim)
    steps, grads = 0, 0
    cur, rets, log = np.zeros(N), [], []
    eps_end = max(1, a.timesteps // 4)
    losses = []
    t0 = time.perf_counter()
    while steps < a.timesteps:
        eps = max(0.05, 1.0 - 0.95 * steps / eps_end)
        ob = np.asarray(venv.obs_batch())
        sb = np.asarray(venv.state_batch())
        if steps < 5000 or rng.random() < eps:
            act = rng.integers(0, NA, size=(N, A)).astype(np.int32)
        else:
            act = np.asarray(greedy(params, jnp.asarray(ob.reshape(N * A, -1)))).reshape(N, A)
        _, rew, done, _ = venv.step(act)
        r_learn = rew * a.reward_scale
        buf.add(ob, act, r_learn, np.asarray(venv.obs_batch()), sb, np.asarray(venv.state_batch()), done)
        cur += venv.raw_reward
        for i in np.where(done)[0]:
            rets.append(float(cur[i]))
            cur[i] = 0.0
        steps += N
        if len(buf) >= 5000:
            for _ in range(max(1, N // 4)):
                bo, ba, br, bo2, bs, bs2, bd = buf.sample(rng, 64)
                params, opt_state, loss = update(
                    params, opt_state, tgt, jnp.asarray(bo), jnp.asarray(ba), jnp.asarray(br),
                    jnp.asarray(bo2), jnp.asarray(bs), jnp.asarray(bs2), jnp.asarray(bd))
                losses.append(float(loss))
                grads += 1
                if a.tau > 0.0:
                    tgt = jax.tree_util.tree_map(lambda p, t: (1.0 - a.tau) * t + a.tau * p, params, tgt)
                elif grads % a.target_interval == 0:
                    tgt = copy.deepcopy(params)
        if steps % (N * a.log_every) == 0 and len(buf) >= 5000:
            bo, ba, br, bo2, bs, bs2, bd = buf.sample(rng, 256)
            qm, qmax, qamax = qtot_stats(params, jnp.asarray(bo), jnp.asarray(ba), jnp.asarray(bs))
            row = {"steps": steps, "eps": round(eps, 3),
                   "train_return20": round(float(np.mean(rets[-64:])), 3) if rets else None,
                   "q_tot_mean": round(float(qm), 3), "q_tot_absmax": round(float(qmax), 3),
                   "q_agent_absmax": round(float(qamax), 3),
                   "loss": round(float(np.mean(losses[-200:])), 4)}
            log.append(row)
            print(json.dumps(row), flush=True)
    out = {"args": vars(a), "wall_s": round(time.perf_counter() - t0, 1), "log": log,
           "final_train_return": round(float(np.mean(rets[-200:])), 3) if rets else None,
           "diverged": bool(log and (not np.isfinite(log[-1]["q_tot_absmax"])
                                     or log[-1]["q_tot_absmax"] > 500))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="mpe_spread")
    ap.add_argument("--algo", default="qmix", choices=["vdn", "qmix"])
    ap.add_argument("--timesteps", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--target-interval", type=int, default=500)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--double-q", action="store_true")
    ap.add_argument("--huber", action="store_true")
    ap.add_argument("--embed", type=int, default=32)
    ap.add_argument("--mixer-init", type=float, default=1.0)
    ap.add_argument("--kernel-scale", type=float, default=1.0)
    ap.add_argument("--vdn-skip", action="store_true")
    ap.add_argument("--bounded", action="store_true", help="gain-bounded mixer (QMixer.bounded)")
    ap.add_argument("--skip-weight", type=float, default=0.0, help="QMixer.skip_weight")
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
