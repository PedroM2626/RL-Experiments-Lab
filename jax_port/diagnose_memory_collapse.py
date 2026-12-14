"""Diagnose the section 15.7 recurrent response probe and the `miner` memory collapse.

Two open questions from section 15.7 (docs/jax-port.md):
  1. `recurrent_s5` scored TV ~ 0 on the zero-carry cross-game probe while beating random on
     `dodgeball`: is that a zero-carry probe artifact or actual insensitivity from the
     `S5StepLayer` initialization (`nn.initializers.normal()` has stddev=0.01 in Flax, so two
     S5 layers with `D_skip=0` attenuate activations by ~1e-4 at birth)?
  2. On `miner` (`distribution_mode="memory"`), `classic` scored 6.96 and `recurrent_lstm`
     5.95, while `recurrent_s5` (1.16) and `regularized_recurrent_lstm` (1.54) stayed at the
     random floor (1.22). Which mechanism caused each collapse?

This script runs controlled 200k-step ablations (seeds 42-44, 100 unseen eval episodes,
paired against the committed random floor) without altering any published backbone in
`jax_port/recurrent_step.py`.

Usage (inside the WSL JAX venv):
    /root/procgen-jax/bin/python -m jax_port.diagnose_memory_collapse
"""
import argparse
import json
import os
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from procgen import ProcgenGym3Env

from jax_port.backbones import ClassicCNN
from jax_port.networks import ActorCritic, ActorCriticXL, preprocess
from jax_port.ppo import compute_gae, make_optimizer, make_update_fn
from jax_port.procgen_kwargs import level_kwargs
from jax_port.recurrent_step import (
    RecurrentLSTMBackbone,
    RecurrentS5Backbone,
    RegularizedRecurrentLSTMBackbone,
)
from jax_port.response import cross_game_response_recurrent
from jax_port.summarize_memory_exploration import interval
from jax_port.temporal import make_mem_fns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "jax_port", "artifacts", "memory_collapse_diagnosis.json")
RF_PORT = os.path.join(BASE, "jax_port", "artifacts", "random_floor_port.json")


class ScaledS5StepLayer(nn.Module):
    """Diagnostic S5 step layer: lecun_normal B/C and unit residual skip D_skip=1."""
    dim: int = 128
    state: int = 64

    @nn.compact
    def __call__(self, x, h_prev):
        A = -jnp.exp(self.param("A_log", nn.initializers.uniform(), (self.state,)))
        Bm = self.param("B", nn.initializers.lecun_normal(), (self.dim, self.state))
        Cm = self.param("C", nn.initializers.lecun_normal(), (self.state, self.dim))
        Dm = self.param("D_skip", nn.initializers.ones, (self.dim,))
        dA = jnp.exp(A)[None, :]
        h_new = dA * h_prev + jnp.matmul(x, Bm)
        y = jnp.matmul(h_new, Cm) + Dm * x
        return nn.gelu(y), h_new


class RecurrentS5ScaledBackbone(nn.Module):
    dim: int = 128
    state: int = 64

    @nn.compact
    def __call__(self, x, mem):
        enc = ClassicCNN()
        f = nn.relu(nn.Dense(self.dim)(enc(x)))
        y0, h0_new = ScaledS5StepLayer(self.dim, self.state, name="s5_0")(f, mem[:, 0])
        y1, h1_new = ScaledS5StepLayer(self.dim, self.state, name="s5_1")(y0, mem[:, 1])
        new_mem = jax.lax.stop_gradient(jnp.stack([h0_new, h1_new], axis=1))
        return nn.relu(nn.Dense(512)(y1)), new_mem


# (backbone_cls_or_None, mem_shape, opt_kind)
ARMS = {
    "classic": (None, None, "adam"),
    "recurrent_lstm": (RecurrentLSTMBackbone, (2, 128), "adam"),
    "regularized_recurrent_lstm": (RegularizedRecurrentLSTMBackbone, (2, 128), "adamw"),
    "recurrent_lstm_ln_only": (RegularizedRecurrentLSTMBackbone, (2, 128), "adam"),
    "recurrent_lstm_adamw_only": (RecurrentLSTMBackbone, (2, 128), "adamw"),
    "recurrent_s5": (RecurrentS5Backbone, (2, 64), "adam"),
    "recurrent_s5_scaled": (RecurrentS5ScaledBackbone, (2, 64), "adam"),
}


def _get_obs(obs_d):
    return obs_d["rgb"] if isinstance(obs_d, dict) else obs_d


def _backbone_signal_std(backbone_cls, mem_shape, seed=0):
    """Cross-frame feature std at initialization (no training): tests birth attenuation."""
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.uniform(0.0, 1.0, size=(8, 64, 64, 3)), jnp.float32)
    if backbone_cls is None:
        m = ClassicCNN()
        params = m.init(jax.random.PRNGKey(seed), x[:1])
        feats = np.asarray(m.apply(params, x))
    else:
        L, D = mem_shape
        m = backbone_cls()
        mem = jnp.zeros((8, L, D), jnp.float32)
        params = m.init(jax.random.PRNGKey(seed), x[:1], mem[:1])
        feats, _ = m.apply(params, x, mem)
        feats = np.asarray(feats)
    return {
        "feature_cross_frame_std_mean": round(float(feats.std(axis=0).mean()), 6),
        "feature_abs_max": round(float(np.abs(feats).max()), 6),
    }


def run_cell(arm, game, seed, timesteps=200000, distribution="memory",
             num_envs=64, rollout=128, minibatch=1024, eval_envs=8, eval_eps=100):
    backbone_cls, mem_shape, opt_kind = ARMS[arm]
    mem_mode = backbone_cls is not None
    device = jax.devices()[0]
    key = jax.random.PRNGKey(seed)
    rng = np.random.default_rng(seed)

    env = ProcgenGym3Env(num=num_envs, env_name=game, distribution_mode=distribution,
                         rand_seed=seed, **level_kwargs(distribution, 200))

    if mem_mode:
        L, D = mem_shape
        model = ActorCriticXL(backbone=backbone_cls(), n_actions=15)
        key, k0 = jax.random.split(key)
        params = model.init(k0, jnp.zeros((1, 64, 64, 3), jnp.float32),
                            jnp.zeros((1, L, D), jnp.float32))
    else:
        L, D = 0, 0
        model = ActorCritic(backbone=ClassicCNN(), n_actions=15)
        key, k0 = jax.random.split(key)
        params = model.init(k0, jnp.zeros((1, 64, 64, 3), jnp.float32), None)

    if opt_kind == "adamw":
        opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(3e-4, weight_decay=1e-4))
    else:
        opt = make_optimizer(lr=3e-4, kind="adam")
    state = (params, opt.init(params))

    if mem_mode:
        update_fn, rollout_fn, forward_fn = make_mem_fns(model, opt)
    else:
        update_fn, rollout_fn, forward_fn, _ = make_update_fn(model, opt)

    _, obs_d, _ = env.observe()
    obs = _get_obs(obs_d)
    mems = np.zeros((num_envs, L, D), np.float32) if mem_mode else None
    n_iters = max(1, (timesteps + num_envs * rollout - 1) // (num_envs * rollout))
    done_steps = 0
    ep_rets, cur_ret = [], np.zeros(num_envs)
    t0 = time.perf_counter()

    for _it in range(n_iters):
        b_obs = np.empty((rollout, num_envs, 64, 64, 3), np.uint8)
        b_act = np.empty((rollout, num_envs), np.int32)
        b_logp = np.empty((rollout, num_envs), np.float32)
        b_val = np.empty((rollout, num_envs), np.float32)
        b_rew = np.empty((rollout, num_envs), np.float32)
        b_done = np.empty((rollout, num_envs), np.float32)
        b_mem = np.empty((rollout, num_envs, L, D), np.float32) if mem_mode else None

        for t in range(rollout):
            b_obs[t] = obs
            if mem_mode:
                b_mem[t] = mems
                act, logp, val, new_m, key = rollout_fn(
                    state[0], jnp.asarray(obs, device=device),
                    jnp.asarray(mems, device=device), key)
                mems = np.array(new_m)
            else:
                act, logp, val, key = rollout_fn(
                    state[0], jnp.asarray(obs, device=device), key)
            a_np = np.asarray(act)
            b_act[t] = a_np
            b_logp[t] = np.asarray(logp)
            b_val[t] = np.asarray(val)
            env.act(a_np)
            rew, obs_d, first = env.observe()
            obs = _get_obs(obs_d)
            r_np, f_np = np.asarray(rew), np.asarray(first)
            b_rew[t] = r_np
            b_done[t] = f_np.astype(np.float32)
            cur_ret += r_np
            for i in np.where(f_np)[0]:
                ep_rets.append(float(cur_ret[i]))
                cur_ret[i] = 0.0
            if mem_mode:
                mems[f_np] = 0.0

        ob_last = preprocess(jnp.asarray(obs, device=device))
        if mem_mode:
            _, last_v, _ = forward_fn(state[0], ob_last, jnp.asarray(mems, device=device))
        else:
            key, kf = jax.random.split(key)
            _, last_v = forward_fn(state[0], ob_last, kf)

        adv, ret = compute_gae(b_rew, b_val, b_done, np.asarray(last_v), gamma=0.99, lam=0.95)
        flat = lambda a: a.reshape(rollout * num_envs, *a.shape[2:])
        f_obs, f_act, f_logp, f_adv, f_ret = (
            flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret).astype(np.float32)
        )
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        idx = rng.permutation(rollout * num_envs)
        for _ep in range(3):
            for s in range(0, rollout * num_envs, minibatch):
                mb = idx[s:s + minibatch]
                mo = jnp.asarray(f_obs[mb], device=device)
                if mem_mode:
                    state, _ = update_fn(
                        state, mo,
                        jnp.asarray(b_mem.reshape(rollout * num_envs, L, D)[mb], device=device),
                        jnp.asarray(f_act[mb], device=device),
                        jnp.asarray(f_logp[mb], device=device),
                        jnp.asarray(f_adv[mb], device=device),
                        jnp.asarray(f_ret[mb], device=device),
                    )
                else:
                    key, kz = jax.random.split(key)
                    state, _ = update_fn(
                        state, mo,
                        jnp.asarray(f_act[mb], device=device),
                        jnp.asarray(f_logp[mb], device=device),
                        jnp.asarray(f_adv[mb], device=device),
                        jnp.asarray(f_ret[mb], device=device),
                        kz,
                    )
        done_steps += rollout * num_envs

    wall_s = time.perf_counter() - t0
    env.close()

    # Eval unseen (100 eps, matching section 15.7)
    ev = ProcgenGym3Env(num=eval_envs, env_name=game, distribution_mode=distribution,
                        rand_seed=seed + 1000, **level_kwargs(distribution, 0))
    _, ev_d, _ = ev.observe()
    ev_obs = _get_obs(ev_d)
    ev_mems = np.zeros((eval_envs, L, D), np.float32) if mem_mode else None
    ev_ret = np.zeros(eval_envs)
    scores = []
    while len(scores) < eval_eps:
        ob = preprocess(jnp.asarray(ev_obs, device=device))
        if mem_mode:
            logits, _, nm = forward_fn(state[0], ob, jnp.asarray(ev_mems, device=device))
            ev_mems = np.array(nm)
        else:
            key, kf = jax.random.split(key)
            logits, _ = forward_fn(state[0], ob, kf)
        key, ks = jax.random.split(key)
        ev.act(np.asarray(jax.random.categorical(ks, logits)))
        rew, ev_d, first = ev.observe()
        ev_obs = _get_obs(ev_d)
        ev_ret += np.asarray(rew)
        fin = np.asarray(first)
        for i in np.where(fin)[0]:
            scores.append(float(ev_ret[i]))
            ev_ret[i] = 0.0
        if mem_mode:
            ev_mems[fin] = 0.0
    ev.close()
    eval_mean = float(np.mean(scores[:eval_eps]))

    out = {
        "arm": arm, "game": game, "seed": seed, "distribution": distribution,
        "timesteps": done_steps, "wall_s": round(wall_s, 1),
        "train_ret20": round(float(np.mean(ep_rets[-20:])) if ep_rets else 0.0, 3),
        "eval_unseen": round(eval_mean, 4),
    }

    # Response probes: zero-carry vs warmed-up carry (16 random steps & 16 policy steps)
    if mem_mode:
        out["probe_warm0"] = cross_game_response_recurrent(
            state, forward_fn, mem_shape, device=device, warm_steps=0, warm_policy="random")
        out["probe_warm16_random"] = cross_game_response_recurrent(
            state, forward_fn, mem_shape, device=device, warm_steps=16, warm_policy="random")
        out["probe_warm16_policy"] = cross_game_response_recurrent(
            state, forward_fn, mem_shape, device=device, warm_steps=16, warm_policy="policy")
    else:
        from jax_port.response import cross_game_response
        out["probe_warm0"] = cross_game_response(state, forward_fn, "pixels", device=device)

    print(f"[{game}/{arm} s{seed}] eval={eval_mean:.2f} "
          f"tv0={out['probe_warm0']['max_pairwise_tv']:.4f} "
          + (f"tv16r={out['probe_warm16_random']['max_pairwise_tv']:.4f} "
             f"tv16p={out['probe_warm16_policy']['max_pairwise_tv']:.4f} " if mem_mode else "")
          + f"({wall_s:.1f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timesteps", type=int, default=200000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    # 1. Birth-attenuation check (no training)
    init_stats = {arm: _backbone_signal_std(cfg[0], cfg[1]) for arm, cfg in ARMS.items()}
    print("Birth feature stats:", json.dumps(init_stats, indent=2), flush=True)

    # 2. Miner ablation (all 7 arms x seeds) + Dodgeball probe disambiguation (S5 vs S5_scaled vs LSTM)
    plan = (
        [("miner", a) for a in ARMS]
        + [("dodgeball", a) for a in ("recurrent_s5", "recurrent_s5_scaled", "recurrent_lstm")]
    )
    cells = []
    for game, arm in plan:
        for seed in args.seeds:
            cells.append(run_cell(arm, game, seed, timesteps=args.timesteps))

    # Summarize per (game, arm)
    summary = {}
    for game, arm in plan:
        sub = [c for c in cells if c["game"] == game and c["arm"] == arm]
        ev = interval([c["eval_unseen"] for c in sub])
        row = {
            "n": len(sub),
            "eval_mean": ev["mean"],
            "eval_ci95": ev["ci95"],
            "tv0_mean": round(float(np.mean([c["probe_warm0"]["max_pairwise_tv"] for c in sub])), 6),
        }
        if "probe_warm16_random" in sub[0]:
            row["tv16_random_mean"] = round(
                float(np.mean([c["probe_warm16_random"]["max_pairwise_tv"] for c in sub])), 6)
            row["tv16_policy_mean"] = round(
                float(np.mean([c["probe_warm16_policy"]["max_pairwise_tv"] for c in sub])), 6)
        summary.setdefault(game, {})[arm] = row

    payload = {
        "_provenance": {
            "produced_by": "jax_port/diagnose_memory_collapse.py",
            "protocol": f"distribution_mode=memory, {args.timesteps} steps, 100 unseen eval eps, "
                        f"seeds {args.seeds}",
            "question": "disambiguate section 15.7 zero-carry recurrent probe (warm0 vs warm16) "
                        "and isolate the causes of the miner memory collapse for recurrent_s5 and "
                        "regularized_recurrent_lstm",
        },
        "birth_signal_stats": init_stats,
        "summary": summary,
        "cells": cells,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
