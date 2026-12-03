"""Offline probe of the QMIX bootstrap loop on a FIXED dataset (section 15.6).

The online diagnosis (`qmix_diagnose.py`) mixes the dynamics of the data with those of the update.
Here the data are frozen (a uniform-random policy on MPE `simple_spread`) and only the update runs, so
a divergence is the update's own. Every `--log-every` gradient steps it prints the scale of Q_tot and
the GAIN of the mixer, `mean_b sum_i dQ_tot/dQ_i` at the dataset's actions: VDN has gain 1 by
construction (per agent), an unconstrained monotonic mixer can learn any value >= 0, and a TD target
`r + gamma * Q_tot_target(s', max_a Q_a)` contracts only while gamma * gain-per-agent stays below 1.

Variants: --algo vdn|qmix; --gamma (0 = pure regression of the reward, no bootstrap);
--online-target-mixer (the target uses the ONLINE mixer: removes the target-network lag);
--bounded-mixer (QMixer.bounded: gain <= 1 per agent by construction);
--gain-cap C (rescales the mixer weights per state so that sum_i dQ_tot/dQ_i <= C: an explicit
Lipschitz bound on the mixer).
"""
import argparse
import copy
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_port.marl.jaxmarl_vec import JaxMarlVec
from jax_port.marl.ppo_marl import ActorOnly
from jax_port.marl.qmix import QMixer


def collect(env, steps, seed):
    v = JaxMarlVec(env, 32, seed)
    rng = np.random.default_rng(seed)
    A, NA = v.n_agents, v.n_actions
    cols = {k: [] for k in ("obs", "act", "rew", "obs2", "st", "st2", "done")}
    for _ in range(steps):
        ob, sb = np.asarray(v.obs_batch()), np.asarray(v.state_batch())
        act = rng.integers(0, NA, size=(32, A)).astype(np.int32)
        _, rew, done, _ = v.step(act)
        for k, x in zip(cols, (ob, act, rew, np.asarray(v.obs_batch()), sb,
                               np.asarray(v.state_batch()), done.astype(np.float32))):
            cols[k].append(x)
    return {k: np.concatenate(x) for k, x in cols.items()}, A, NA, v.obs_dim, v.state_dim


def run(a):
    data, A, NA, obs_dim, state_dim = collect(a.env, a.collect_steps, a.seed)
    n = len(data["rew"])
    qnet = ActorOnly(n_actions=NA)
    mixer = QMixer(n_agents=A, bounded=a.bounded_mixer, skip_weight=a.skip_weight)
    key = jax.random.PRNGKey(a.seed)
    k0, k1 = jax.random.split(key)
    params = {"q": qnet.init(k0, jnp.zeros((1, obs_dim))),
              "mix": mixer.init(k1, jnp.zeros((1, A)), jnp.zeros((1, state_dim)))}
    tgt = copy.deepcopy(params)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(a.lr))
    opt_state = opt.init(params)

    def mix_fn(mp, q, s):
        out = mixer.apply(mp, q, s)
        if a.gain_cap is None:
            return out
        # cap the per-state gain: rescale the mixed value around its zero-input value
        g = jax.vmap(jax.grad(lambda qq, ss: mixer.apply(mp, qq[None], ss[None])[0]))(q, s).sum(-1)
        base = mixer.apply(mp, jnp.zeros_like(q), s)
        scale = jnp.minimum(1.0, a.gain_cap / jnp.maximum(jax.lax.stop_gradient(g), 1e-6))
        return base + scale * (out - base)

    def total(p, obs, act, st):
        B = act.shape[0]
        q = qnet.apply(p["q"], obs.reshape(B * A, -1)).reshape(B, A, -1)
        qa = q[jnp.arange(B)[:, None], jnp.arange(A), act]
        return (qa.sum(-1) if a.algo == "vdn" else mix_fn(p["mix"], qa, st)), qa

    @jax.jit
    def update(p, os_, t, obs, act, rew, obs2, st, st2, done):
        B = act.shape[0]

        def loss_fn(pp):
            qt, _ = total(pp, obs, act, st)
            qn = qnet.apply(t["q"], obs2.reshape(B * A, -1)).reshape(B, A, -1).max(-1)
            mp = pp["mix"] if a.online_target_mixer else t["mix"]
            nxt = qn.sum(-1) if a.algo == "vdn" else mix_fn(jax.lax.stop_gradient(mp), qn, st2)
            tgt_v = rew + a.gamma * (1.0 - done) * nxt
            return ((qt - jax.lax.stop_gradient(tgt_v)) ** 2).mean()

        loss, g = jax.value_and_grad(loss_fn)(p)
        up, os_ = opt.update(g, os_, p)
        return optax.apply_updates(p, up), os_, loss

    @jax.jit
    def probe(p, obs, act, st):
        qt, qa = total(p, obs, act, st)
        if a.algo == "vdn":
            gain = jnp.float32(1.0)
        else:
            gain = jax.vmap(jax.grad(lambda qq, ss: mixer.apply(p["mix"], qq[None], ss[None])[0]))(qa, st).sum(-1).mean()
        return qt.mean(), jnp.abs(qt).max(), gain

    rng = np.random.default_rng(a.seed + 1)
    log, losses = [], []
    for g in range(1, a.grad_steps + 1):
        idx = rng.integers(0, n, size=64)
        b = {k: jnp.asarray(v[idx]) for k, v in data.items()}
        params, opt_state, loss = update(params, opt_state, tgt, b["obs"], b["act"], b["rew"], b["obs2"],
                                         b["st"], b["st2"], b["done"])
        losses.append(float(loss))
        if g % a.target_interval == 0:
            tgt = copy.deepcopy(params)
        if g % a.log_every == 0:
            idx = rng.integers(0, n, size=512)
            qm, qx, gain = probe(params, jnp.asarray(data["obs"][idx]), jnp.asarray(data["act"][idx]),
                                 jnp.asarray(data["st"][idx]))
            row = {"grad_step": g, "q_tot_mean": round(float(qm), 3), "q_tot_absmax": round(float(qx), 3),
                   "mixer_gain": round(float(gain), 4), "loss": round(float(np.mean(losses[-100:])), 4)}
            log.append(row)
            print(json.dumps(row), flush=True)
    out = {"args": vars(a), "transitions": n, "log": log,
           "diverged": bool(not np.isfinite(log[-1]["q_tot_absmax"]) or log[-1]["q_tot_absmax"] > 500)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="mpe_spread")
    ap.add_argument("--algo", default="qmix", choices=["vdn", "qmix"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--collect-steps", type=int, default=1500)
    ap.add_argument("--grad-steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--target-interval", type=int, default=500)
    ap.add_argument("--online-target-mixer", action="store_true")
    ap.add_argument("--gain-cap", type=float, default=None)
    ap.add_argument("--bounded-mixer", action="store_true", help="QMixer(bounded=True)")
    ap.add_argument("--skip-weight", type=float, default=0.0, help="QMixer.skip_weight")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
