"""PPO training in JAX on real Procgen (port speed, PA2).

Protocol faithful to study where it matters, tuned where throughput demands:
  faithful: game/levels/seeds (train 200 easy seed S; eval 0 unseen seed
    S+1000), frame 64x64x3, PPO lr 3e-4 / gamma 0.99 / lambda 0.95 /
    clip 0.2 / epochs 3 / vf 0.5 / ent 0.01 / grad-clip 0.5 / adv-norm.
  tuned: N parallel envs (C++ gym3, 1 in original study) and minibatch >= 1024
    (64 in study) — same PPO objective, GPU-efficient batching.
    Batching-only micro-adjustments: advantage normalized 1x per epoch in
    numpy (8192 samples) instead of 1x per minibatch (64); NHWC layout
    (Flax convention) instead of CHW (torch convention) — identical network.
    Extractors: ``--extractor`` from ``backbones.py`` zoo (classic/cbam/
    spatial/impala/impoola/resnet18/vit/mlp); ``mlp`` uses 256D vector obs
    (grayscale 16x16, study's ``ProcgenVectorWrapper``, without cv2:
    luminance + 4x mean-pool = exact INTER_AREA).

Usage (inside the WSL venv; PYTHONPATH is the checkout root):
    env PYTHONPATH="$REPO" "$PY" -m jax_port.train \
      --game coinrun --timesteps 100000 --seed 42 --num-envs 64
"""

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from procgen import ProcgenGym3Env

from jax_port.augment import make_augment, requantize
from jax_port.backbones import BACKBONES
from jax_port.exploration import Exploration
from jax_port.networks import ActorCritic, ActorCriticXL, preprocess
from jax_port.ppo import compute_gae, make_optimizer, make_update_fn
from jax_port.procgen_kwargs import check_game, level_kwargs
from jax_port.stack_env import StackVec
from jax_port.temporal import MEM_DIM, MEM_LEN, TEMPORAL, make_mem_fns


def backbone_params(params):
    return params["params"]["backbone"]


def with_backbone(params, bb):
    inner = dict(params["params"])
    inner["backbone"] = bb
    outer = dict(params)
    outer["params"] = inner
    return outer


def to_vector(rgb):
    """(N,64,64,3) uint8 -> (N,256) uint8: luminance + 4x mean-pool.

    Equivalent to ``ProcgenVectorWrapper._to_vector`` (cv2 INTER_AREA with
    exact integer factor = mean of 4x4 blocks).
    """
    gray = (rgb.astype(np.float32) * np.array([0.2989, 0.5870, 0.1140],
                                              np.float32)).sum(-1)
    small = gray.reshape(rgb.shape[0], 16, 4, 16, 4).mean(axis=(2, 4))
    return np.clip(np.rint(small), 0, 255).astype(np.uint8).reshape(
        rgb.shape[0], 256)


def get_obs(obs_d, mode):
    if isinstance(obs_d, dict) and "rgb_stacked" in obs_d:
        return obs_d["rgb_stacked"]  # (N,64,64,12) uint8, via StackVec
    rgb = obs_d["rgb"] if isinstance(obs_d, dict) else obs_d
    return to_vector(rgb) if mode == "vector" else rgb


def train(args, return_state=False):
    jax.config.update("jax_compilation_cache_dir",
                      os.environ.get("JAX_PORT_CACHE", "/tmp/jax_port_cache"))
    check_game(args.game, args.distribution)
    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    device = jax.devices()[0]
    # "mlp" is the study's 256-D vector MLP at stack 1 and the temporal MlpStack only when
    # a frame stack is asked for (the temporal suites pass stack=4). Until 01/11/2026 every
    # --extractor mlp became MlpStack, so the main/budget/hard suites no longer reproduced
    # the vector arm their archived cells (05-06/09/2026) were trained with.
    temporal = args.extractor in TEMPORAL and not (args.extractor == "mlp" and args.stack == 1)
    # Temporal "mlp" (MlpStack) reads stacked frames, not the vector mode
    # of the study's mlp extractor: pixels like the other temporal models.
    mode = args.obs or ("vector" if args.extractor == "mlp" and not temporal
                        else "pixels")
    assert (args.extractor == "mlp") == (mode == "vector") or temporal, \
        "mlp<->vector, others<->pixels (temporal: mlp also uses pixels)"
    if temporal and args.stack == 1:
        args.stack = 4
        print("Automatic stack=4 for temporal backbone", flush=True)
    assert args.stack == 1 or (temporal and args.stack == 4), \
        "stack>1 only with temporal backbone (study: frame_stack=1)"
    oshape = (256,) if mode == "vector" else (64, 64, 3 * args.stack)
    print(f"jax={jax.__version__} device={device} game={args.game} "
          f"extractor={args.extractor} obs={mode} stack={args.stack}")

    if args.stack > 1:
        env = StackVec(args.game, num_envs=args.num_envs, num_levels=200,
                       seed=args.seed, k=args.stack,
                       distribution=args.distribution)
    else:
        env = ProcgenGym3Env(num=args.num_envs, env_name=args.game,
                             distribution_mode=args.distribution,
                             rand_seed=args.seed,
                             **level_kwargs(args.distribution, 200))
    n_actions = 15
    stoch = args.extractor == "vae"
    a2c = args.algo == "a2c"
    epochs = 1 if a2c else 3
    lam = 1.0 if a2c else 0.95  # SB3 defaults: A2C 1.0, PPO 0.95 (study)
    mem_mode = temporal and args.extractor == "transformer_xl"
    if temporal:
        assert not stoch and not a2c, "temporal: deterministic PPO for now"
        assert args.augment == "none" and args.explore == "none" \
            and args.aux == "none", "temporal: no augment/explore/aux (phase 1)"
        if mem_mode:
            model = ActorCriticXL(backbone=TEMPORAL[args.extractor](),
                                  n_actions=n_actions)
        else:
            model = ActorCritic(backbone=TEMPORAL[args.extractor](),
                                n_actions=n_actions)
    else:
        model = ActorCritic(backbone=BACKBONES[args.extractor](), n_actions=n_actions,
                            stochastic=stoch)
    key, k0 = jax.random.split(key)
    if mem_mode:
        params = model.init(
            k0, jnp.zeros((1,) + oshape, jnp.float32),
            jnp.zeros((1, MEM_LEN, MEM_DIM), jnp.float32))
    else:
        params = model.init(k0, jnp.zeros((1,) + oshape, jnp.float32),
                            jax.random.PRNGKey(0) if stoch else None)
    opt = make_optimizer(lr=3e-4, kind="rmsprop" if a2c else "adam")
    opt_state = opt.init(params)
    if mem_mode:
        update_fn, rollout_fn, forward_fn = make_mem_fns(model, opt)
    else:
        update_fn, rollout_fn, forward_fn, norm_fn = make_update_fn(
            model, opt, clip_range=None if a2c else 0.2,
            ent_coef=0.0 if a2c else 0.01)
    state = (params, opt_state)
    N, T = args.num_envs, args.rollout
    stacked = args.stack > 1
    mem0 = jnp.zeros((N, MEM_LEN, MEM_DIM), jnp.float32)

    # JIT warmup outside timing (uint8 update + uint8 rollout)
    key, kw, ku = jax.random.split(key, 3)
    if mem_mode:
        (state, _) = update_fn(
            state, jnp.zeros((args.minibatch,) + oshape, jnp.uint8),
            jnp.zeros((args.minibatch, MEM_LEN, MEM_DIM), jnp.float32),
            jnp.zeros((args.minibatch,), jnp.int32),
            jnp.zeros((args.minibatch,), jnp.float32),
            jnp.zeros((args.minibatch,), jnp.float32),
            jnp.zeros((args.minibatch,), jnp.float32))
        _, _, _, _, key = rollout_fn(
            state[0], jnp.zeros((N,) + oshape, jnp.uint8), mem0, kw)
    else:
        (state, _) = update_fn(
            state, jnp.zeros((args.minibatch,) + oshape, jnp.uint8),
            jnp.zeros((args.minibatch,), jnp.int32),
            jnp.zeros((args.minibatch,), jnp.float32),
            jnp.zeros((args.minibatch,), jnp.float32),
            jnp.zeros((args.minibatch,), jnp.float32), ku)
        _, _, _, key = rollout_fn(
            state[0], jnp.zeros((N,) + oshape, jnp.uint8), kw)
    jax.block_until_ready(jax.tree_util.tree_leaves(state[0])[0])

    if stacked:
        obs = env.reset()
    else:
        _, obs_d, _ = env.observe()
        obs = get_obs(obs_d, mode)  # uint8: (N,64,64,C) NHWC or (N,256)
    aug = make_augment(args.augment)
    if args.augment != "none" or args.explore != "none":
        assert mode == "pixels", "augment/exploration are pixels-only (study)"
    spr = None
    if args.aux == "spr":
        assert mode == "pixels" and args.extractor not in ("mlp", "vae"), \
            "SPR: CNN pixels backbone (extension)"
        from jax_port.spr import make_spr
        spr = make_spr(BACKBONES[args.extractor])
    elif args.aux in ("curl", "cpc", "acl"):
        assert mode == "pixels" and args.extractor not in ("mlp", "vae"), \
            "contrast: CNN pixels backbone (extension)"
        from jax_port.contrast import make_contrast
        spr = make_contrast(BACKBONES[args.extractor], args.aux)
    if spr is not None:
        key, ks0 = jax.random.split(key)
        aux_h = spr["init_head"](ks0)
        aux_os_b = spr["opt_b"].init(backbone_params(params))
        aux_os_h = spr["opt_h"].init(aux_h)
        aux_tgt = backbone_params(params)
        key, kw2 = jax.random.split(key)
        (bb0, aux_os_b, aux_h, aux_os_h, _) = spr["step"](
            backbone_params(params), aux_os_b, aux_h, aux_os_h, aux_tgt,
            jnp.zeros((256, 64, 64, 3), jnp.uint8),
            jnp.zeros((256,), jnp.int32),
            jnp.zeros((256, 64, 64, 3), jnp.uint8), kw2)
        aux_tgt = spr["ema"](aux_tgt, bb0)
        aux_loss_acc = []
    exp = (Exploration(args.explore, N, seed=args.seed,
                       beta=getattr(args, "explore_beta", 0.01))
           if args.explore != "none" else None)
    if exp is not None:
        exp.reset(obs)
    n_iters = max(1, (args.timesteps + N * T - 1) // (N * T))
    done_steps = 0
    ep_rets, ep_lens, cur_ret, cur_len = [], [], np.zeros(N), np.zeros(N)
    curve = []
    t0 = time.perf_counter()
    ph = {"rollout": 0.0, "gae": 0.0, "update": 0.0}

    for it in range(n_iters):
        b_obs = np.empty((T, N) + oshape, np.uint8)
        b_obs2 = (np.empty((T, N) + oshape, np.uint8) if spr is not None
                  else None)
        b_mem = (np.zeros((T, N, MEM_LEN, MEM_DIM), np.float32)
                 if mem_mode else None)
        mems = (np.zeros((N, MEM_LEN, MEM_DIM), np.float32)
                if mem_mode else None)
        b_act = np.empty((T, N), np.int32)
        b_rew = np.empty((T, N), np.float32)
        b_done = np.empty((T, N), bool)
        b_val = np.empty((T, N), np.float32)
        b_logp = np.empty((T, N), np.float32)
        t_roll0 = time.perf_counter()
        for t in range(T):
            pin = jnp.asarray(obs, device=device)
            if aug is not None:
                key, ka = jax.random.split(key)
                pin = requantize(aug(preprocess(pin), ka))
            if mem_mode:
                act_d, logp_d, val_d, mem_d, key = rollout_fn(
                    state[0], pin, jnp.asarray(mems, device=device), key)
                jax.block_until_ready((act_d, logp_d, val_d, mem_d))
                mems = np.array(mem_d)  # copy: JAX fallback can be read-only
                b_mem[t] = mems
            else:
                act_d, logp_d, val_d, key = rollout_fn(state[0], pin, key)
                jax.block_until_ready((act_d, logp_d, val_d))
            act, logp, value = (np.asarray(act_d), np.asarray(logp_d),
                                np.asarray(val_d))
            b_obs[t], b_act[t] = obs, act
            b_val[t], b_logp[t] = value, logp
            env.act(act)
            rew, obs_d, first = env.observe()
            obs = get_obs(obs_d, mode)
            if b_obs2 is not None:
                b_obs2[t] = obs
            b_rew[t], b_done[t] = np.asarray(rew, np.float32), np.asarray(first)
            if exp is not None:
                b_rew[t] = exp.step(b_obs[t], act, b_rew[t], obs, b_done[t])
                if exp.n_steps == 1 and exp.bonus_cells == 0:
                    raise RuntimeError(
                        f"explore={args.explore} injected no bonus on the first step; the "
                        f"run would be an unlabelled PPO run")
            cur_ret += b_rew[t]
            cur_len += 1
            for i in np.where(b_done[t])[0]:
                ep_rets.append(float(cur_ret[i]))
                ep_lens.append(int(cur_len[i]))
                cur_ret[i], cur_len[i] = 0.0, 0
            if mem_mode:
                mems[b_done[t]] = 0.0
        ph["rollout"] += time.perf_counter() - t_roll0
        t_gae0 = time.perf_counter()
        ob = preprocess(jnp.asarray(obs, device=device))
        key, kf = jax.random.split(key)
        if mem_mode:
            _, last_v, _ = forward_fn(
                state[0], ob, jnp.asarray(mems, device=device))
        else:
            _, last_v = forward_fn(state[0], ob, kf)
        adv, ret = compute_gae(b_rew, b_val, b_done, np.asarray(last_v),
                               lam=lam)
        ph["gae"] += time.perf_counter() - t_gae0
        t_upd0 = time.perf_counter()
        flat = lambda a: a.reshape(T * N, *a.shape[2:])
        F = (flat(b_obs), flat(b_act).astype(np.int32), flat(b_logp),
             flat(adv), flat(ret).astype(np.float32))
        idx = rng.permutation(T * N)
        # Slicing ON HOST + contiguous H2D per minibatch: gather with index
        # on device averaged 457ms/call (measured) vs 12ms/call contiguous (~40x).
        adv_n = F[3]  # (8192,) float32 numpy
        adv_n = (adv_n - adv_n.mean()) / (adv_n.std() + 1e-8)
        for _ep in range(epochs):
            for s in range(0, T * N, args.minibatch):
                mb = idx[s:s + args.minibatch]
                mo = jnp.asarray(F[0][mb], device=device)
                if aug is not None:
                    key, ka = jax.random.split(key)
                    mo = requantize(aug(preprocess(mo), ka))
                if mem_mode:
                    state, _ = update_fn(
                        state, mo, jnp.asarray(
                            b_mem.reshape(T * N, MEM_LEN, MEM_DIM)[mb],
                            device=device),
                        jnp.asarray(F[1][mb], device=device),
                        jnp.asarray(F[2][mb], device=device),
                        jnp.asarray(adv_n[mb], device=device),
                        jnp.asarray(F[4][mb], device=device))
                else:
                    key, kz = jax.random.split(key)
                    state, _ = update_fn(
                        state, mo,
                        jnp.asarray(F[1][mb], device=device),
                        jnp.asarray(F[2][mb], device=device),
                        jnp.asarray(adv_n[mb], device=device),
                        jnp.asarray(F[4][mb], device=device), kz)
        ph["update"] += time.perf_counter() - t_upd0
        spr_loss = None
        if spr is not None:
            # Aux phase: pairs (o_t, a_t, o_{t+1}) in chunks of 2048.
            P1 = flat(b_obs).reshape(T * N, *oshape)
            P2 = flat(b_obs2).reshape(T * N, *oshape)
            A1 = flat(b_act).astype(np.int32)
            pi = rng.permutation(T * N)
            ls = []
            for s in range(0, T * N, 2048):
                mb = pi[s:s + 2048]
                key, kz = jax.random.split(key)
                bb_cur = backbone_params(state[0])
                (bb_new, aux_os_b, aux_h, aux_os_h, l) = spr["step"](
                    bb_cur, aux_os_b, aux_h, aux_os_h, aux_tgt,
                    jnp.asarray(P1[mb], device=device),
                    jnp.asarray(A1[mb], device=device),
                    jnp.asarray(P2[mb], device=device), kz)
                jax.block_until_ready(l)
                state = (with_backbone(state[0], bb_new), state[1])
                ls.append(float(l))
            aux_tgt = spr["ema"](aux_tgt, backbone_params(state[0]))
            spr_loss = float(np.mean(ls))
            aux_loss_acc.append(spr_loss)
        done_steps += T * N
        if (it + 1) % 5 == 0 or done_steps >= args.timesteps:
            el = time.perf_counter() - t0
            mr = float(np.mean(ep_rets[-20:])) if ep_rets else 0.0
            curve.append({"steps": done_steps, "ret20": mr})
            print(f"iter={it+1} steps={done_steps} sps={done_steps/el:.0f} "
                  f"train_ret20={mr:.2f} eps={len(ep_rets)}", flush=True)
        if done_steps >= args.timesteps:
            break

    dt = time.perf_counter() - t0
    out = {"game": args.game, "seed": args.seed, "algo": args.algo,
           "distribution": args.distribution,
           "extractor": args.extractor, "stack": args.stack,
           "obs_mode": mode, "augment": args.augment, "explore": args.explore,
           "explore_stats": exp.stats() if exp is not None else None,
           "aux": args.aux,
           "timesteps": done_steps,
           "wall_s": round(dt, 1), "sps": round(done_steps / dt, 1),
           "train_episodes": len(ep_rets),
           "train_ret_mean20": float(np.mean(ep_rets[-20:])) if ep_rets else 0.0,
           "curve": curve,
           "aux_loss_mean": (float(np.mean(aux_loss_acc))
                             if spr is not None and aux_loss_acc else None),
           "hparams": {"algo": args.algo, "lr": 3e-4, "gamma": 0.99,
                       "lambda": lam, "clip": None if a2c else 0.2,
                       "epochs": epochs, "num_envs": N, "rollout": T,
                       "minibatch": args.minibatch},
           "phase_s": {k: round(v, 2) for k, v in ph.items()}}
    if args.eval_eps > 0:
        out["eval_unseen"] = evaluate(state, forward_fn, args, device, mode,
                                      0, args.seed + 1000, False, args.eval_eps)
    if args.eval_det_eps > 0:
        out["eval_unseen_det"] = evaluate(
            state, forward_fn, args, device, mode, 0, args.seed + 1000,
            True, args.eval_det_eps)
    if args.eval_train_eps > 0:
        out["eval_train"] = evaluate(state, forward_fn, args, device, mode,
                                     200, args.seed, False, args.eval_train_eps)
    if "eval_train" in out and "eval_unseen" in out:
        out["gen_gap"] = round(out["eval_train"]["mean"]
                                - out["eval_unseen"]["mean"], 3)
    if getattr(args, "response", False):
        # the audit's validity measure (README 3.6.2), ported: does THIS policy read its
        # observation at all? Opt-in because it builds one Procgen env per probe game; a
        # run_grade cell that does not ask for it keeps its exact old output.
        from jax_port.response import cross_game_response
        assert not mem_mode, "--response: the memory-carried (transformer_xl) path is not measured"
        out["cross_game_response"] = cross_game_response(
            state, forward_fn, mode,
            games=getattr(args, "response_games", None) or None,
            probe_seed=getattr(args, "probe_seed", 1042), device=device,
            stack=args.stack)
        print("cross_game_response:", json.dumps(out["cross_game_response"]))
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return (out, state) if return_state else out


def evaluate(state, forward_fn, args, device, mode, num_levels, seed,
             deterministic, n_eps):
    """Generic eval: unseen (0, seed+1000) or train (200, seed);
    deterministic=argmax, otherwise categorical (VAE extractor remains sampled,
    as in study). Stack>1 uses StackVec; XL carries its own memory."""
    from jax_port.temporal import MEM_DIM, MEM_LEN
    xl = args.extractor == "transformer_xl"
    if args.stack > 1:
        ev = StackVec(args.game, num_envs=args.eval_envs,
                      num_levels=num_levels, seed=seed, k=args.stack,
                      distribution=args.distribution)
        obs = ev.reset()
    else:
        ev = ProcgenGym3Env(num=args.eval_envs, env_name=args.game,
                            distribution_mode=args.distribution, rand_seed=seed,
                            **level_kwargs(args.distribution, num_levels))
        _, obs_d, _ = ev.observe()
        obs = get_obs(obs_d, mode)
    key = jax.random.PRNGKey(seed)
    rets = np.zeros(args.eval_envs)
    all_rets = []
    mems = np.zeros((args.eval_envs, MEM_LEN, MEM_DIM), np.float32)
    key, ks = jax.random.split(key)
    while len(all_rets) < n_eps:
        ob = preprocess(jnp.asarray(obs, device=device))
        key, kf = jax.random.split(key)
        if xl:
            (logits, _), mems = _eval_xl_step(
                forward_fn, state[0], ob,
                jnp.asarray(mems, device=device), kf)
            mems = np.array(mems)  # copy: JAX fallback can be read-only
        else:
            logits, _ = forward_fn(state[0], ob, kf)
        jax.block_until_ready(logits)
        if deterministic:
            act = np.asarray(jnp.argmax(logits, axis=1))
        else:
            key, ks = jax.random.split(key)
            act = np.asarray(jax.random.categorical(ks, logits))
        ev.act(act)
        rew, obs_d, first = ev.observe()
        obs = get_obs(obs_d, mode)
        fin = np.asarray(first)
        rets += np.asarray(rew)
        for i in np.where(fin)[0]:
            all_rets.append(float(rets[i]))
            rets[i] = 0.0
        if xl:
            mems[fin] = 0.0
    sel = all_rets[:n_eps]
    return {"mean": round(float(np.mean(sel)), 3), "eps": len(sel)}


def _eval_xl_step(forward_fn, params, ob, mems, key):
    (logits, value, new_mem) = forward_fn(params, ob, mems)
    jax.block_until_ready((logits, new_mem))
    return (logits, value), np.asarray(new_mem)


def build_parser():
    """Single source of truth for training arguments.

    Tests construct args through this parser, so a renamed or added flag can no
    longer leave a hand-built namespace silently out of date.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="coinrun")
    ap.add_argument("--algo", default="ppo", choices=["ppo", "a2c"])
    ap.add_argument("--extractor", default="classic",
                    choices=sorted(set(BACKBONES) | set(TEMPORAL)))
    ap.add_argument("--stack", type=int, default=1,
                    help="Stacked frames (1=study; temporal uses 4)")
    ap.add_argument("--obs", default=None, choices=[None, "pixels", "vector"])
    ap.add_argument("--distribution", default="easy",
                    choices=["easy", "hard", "extreme", "memory", "exploration"],
                    help="Procgen distribution_mode (easy=study; memory and exploration: "
                         "README 15.7-15.8)")
    ap.add_argument("--augment", default="none",
                    choices=["none", "crop", "color", "noise"])
    ap.add_argument("--explore", default="none",
                    choices=["none", "icm", "rnd", "ngu"])
    ap.add_argument("--explore-beta", type=float, default=0.01,
                    help="intrinsic-reward coefficient; 0.0 runs the mechanism but injects "
                         "nothing, which is the control arm for 'is this spread the bonus "
                         "or chaotic drift' (0.01 is what every published cell used)")
    ap.add_argument("--aux", default="none",
                    choices=["none", "spr", "curl", "cpc", "acl"],
                    help="spr/curl/cpc/acl = extension beyond study")
    ap.add_argument("--timesteps", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--eval-eps", type=int, default=10)
    ap.add_argument("--eval-det-eps", type=int, default=0)
    ap.add_argument("--eval-train-eps", type=int, default=0)
    ap.add_argument("--eval-envs", type=int, default=8)
    ap.add_argument("--response", action="store_true",
                    help="attach the audit's cross-game response measure (README 3.6.2) to "
                         "this run's JSON: five games' initial frames, max pairwise TV of "
                         "the action distributions -- the port of "
                         "diagnose_policy_saturation.cross_game_response (jax_port.response)")
    ap.add_argument("--response-games", nargs="*",
                    default=["maze", "heist", "bossfight", "starpilot", "dodgeball"])
    ap.add_argument("--probe-seed", type=int, default=1042)
    ap.add_argument("--out", default="jax_port/artifacts/pa2_train.json")
    return ap


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
