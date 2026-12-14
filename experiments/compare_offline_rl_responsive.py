"""Responsive, floor-audited Offline RL benchmark on Procgen Starpilot (Section 6.3).

Section 6.1's archived offline RL run on `bossfight` collected data from a state-independent
action mixture, trained one seed per method, evaluated 20 episodes, never measured
observation-conditioning, and landed at the random-policy floor. This script closes that open
item:
  1. Trains a responsive 16x256 ClassicCNN PPO teacher on `starpilot` (200k steps) and verifies
     both its 100-episode unseen return and its cross-game TV response.
  2. Collects a 100k-transition mixed-competence dataset (70% teacher, 30% uniform random).
  3. Trains BC, IQL, CQL and Decision Transformer across 3 seeds (42-44), evaluates each on
     100 unseen episodes (stochastic + deterministic, paired by seed against the committed
     random floor in `results/random_floor_sb3.json`), and measures cross-game TV on every
     offline policy.

Usage:
    py -3.10 -u -m experiments.compare_offline_rl_responsive --device cuda
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from core.benchmark_lib import make_eval_env
from core.procgen_wrapper import make_procgen_env
from core.response_guard import attach_response
from experiments.compare_offline_rl import (
    OfflineDataset,
    train_bc,
    train_cql,
    train_dt,
    train_iql,
)
from jax_port.summarize_memory_exploration import interval
from models.sb3_extractors import ClassicCNNExtractor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMES_PROBE = ("maze", "heist", "bossfight", "starpilot", "dodgeball")
OUT = os.path.join(BASE, "build", "offline_rl_responsive.json")
RF_SB3 = os.path.join(BASE, "results", "random_floor_sb3.json")


def _tv_max_pairwise(probs):
    p = np.asarray(probs, np.float64)
    tv = 0.0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            tv = max(tv, float(0.5 * np.abs(p[i] - p[j]).sum()))
    return tv


def train_teacher(game, timesteps, seed, device):
    def _make(rank):
        def _init():
            return make_procgen_env(game, num_levels=200, distribution_mode="easy",
                                    seed=seed + rank, vector=False)
        return _init

    vec = DummyVecEnv([_make(r) for r in range(16)])
    model = PPO(
        "CnnPolicy", vec,
        learning_rate=3e-4, n_steps=256, batch_size=64, n_epochs=3,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        policy_kwargs={"features_extractor_class": ClassicCNNExtractor,
                       "features_extractor_kwargs": {"features_dim": 512}},
        seed=seed, device=device, verbose=0,
    )
    t0 = time.time()
    model.learn(total_timesteps=timesteps)
    wall_s = round(time.time() - t0, 1)
    vec.close()

    resp = attach_response(model, vector=False)

    # Evaluate teacher on 100 unseen episodes (seed+1000)
    ev_stoch = _eval_sb3(model, game, seed + 1000, 100, deterministic=False)
    ev_det = _eval_sb3(model, game, seed + 1000, 100, deterministic=True)
    return model, {
        "game": game, "timesteps": timesteps, "recipe": "16x256", "seed": seed,
        "wall_s": wall_s, "eval_100_stoch": ev_stoch, "eval_100_det": ev_det,
        "response": resp,
    }


def _eval_sb3(model, game, seed, n_episodes, deterministic):
    env = make_eval_env(game=game, num_levels=0, seed=seed, vector=False)
    rets = []
    obs = env.reset()  # DummyVecEnv automatically resets after done
    for _ in range(n_episodes):
        done, ep_r = False, 0.0
        while not done:
            act, _ = model.predict(obs, deterministic=deterministic)
            obs, r, d, _ = env.step(act)
            ep_r += float(r[0])
            done = bool(d[0])
        rets.append(ep_r)
    env.close()
    return round(float(np.mean(rets)), 3)


def collect_teacher_dataset(teacher, game, n_steps=100000, seed=42, teacher_prob=0.7):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    env = make_procgen_env(game, num_levels=200, distribution_mode="easy", seed=seed, vector=False)
    env.action_space.seed(seed)
    obs_res = env.reset()
    obs = obs_res[0] if isinstance(obs_res, tuple) else obs_res
    obs_shape = obs.shape

    obs_buf = np.empty((n_steps, *obs_shape), dtype=np.uint8)
    next_obs_buf = np.empty((n_steps, *obs_shape), dtype=np.uint8)
    act_buf = np.empty(n_steps, dtype=np.int64)
    rew_buf = np.empty(n_steps, dtype=np.float32)
    done_buf = np.empty(n_steps, dtype=np.float32)

    trajectories = []
    cur = {"rew": []}
    for step in range(n_steps):
        if np.random.rand() < teacher_prob:
            act, _ = teacher.predict(obs[None], deterministic=False)
            action = int(act[0])
        else:
            action = int(env.action_space.sample())
        step_res = env.step(action)
        if len(step_res) == 5:
            next_obs, reward, term, trunc, _ = step_res
            done = bool(term or trunc)
        else:
            next_obs, reward, done, _ = step_res
            done = bool(done)
        obs_buf[step] = obs
        act_buf[step] = action
        rew_buf[step] = reward
        next_obs_buf[step] = next_obs
        done_buf[step] = float(done)
        cur["rew"].append(float(reward))
        obs = next_obs
        if done:
            trajectories.append(cur)
            cur = {"rew": []}
            obs_res = env.reset()
            obs = obs_res[0] if isinstance(obs_res, tuple) else obs_res
    if cur["rew"]:
        trajectories.append(cur)
    env.close()

    rtg_buf = np.zeros(n_steps, dtype=np.float32)
    time_buf = np.zeros(n_steps, dtype=np.int64)
    idx = 0
    for tr in trajectories:
        rews = tr["rew"]
        running = 0.0
        for t in reversed(range(len(rews))):
            running += rews[t]
            rtg_buf[idx + t] = running
            time_buf[idx + t] = t
        idx += len(rews)

    ep_returns = [sum(t["rew"]) for t in trajectories]
    ds = OfflineDataset(obs_buf, act_buf, rew_buf, next_obs_buf, done_buf, rtg_buf, time_buf)
    meta = {
        "n_steps": n_steps, "seed": seed,
        "teacher_prob": teacher_prob,
        "n_episodes": len(ep_returns),
        "mean_episode_return": round(float(np.mean(ep_returns)), 3),
        "max_episode_return": round(float(np.max(ep_returns)), 3),
        "p90_episode_return": round(float(np.percentile(ep_returns, 90)), 3),
    }
    return ds, meta


def cross_game_response_offline(model, model_type, device, probe_seed=1042, target_rtg=10.0):
    """Cross-game TV across the 5 probe games' initial frames for BC/IQL/CQL/DT."""
    model.eval()
    probs = []
    with torch.no_grad():
        for g in GAMES_PROBE:
            env = make_eval_env(game=g, num_levels=0, seed=probe_seed, vector=False)
            obs = env.reset()  # (1, 3, 64, 64) uint8
            env.close()
            t_obs = torch.as_tensor(obs, dtype=torch.uint8, device=device)
            if model_type == "bc":
                logits = model(t_obs)
            elif model_type == "iql":
                logits = model.policy_logits(t_obs)
            elif model_type == "cql":
                # Value-based: softmax over Q(s, a) pseudo-distribution, matching core/response_guard.py
                logits = model.q_values(t_obs)
            elif model_type == "dt":
                s = t_obs.unsqueeze(1)  # (1, 1, 3, 64, 64)
                a = torch.zeros((1, 1), dtype=torch.long, device=device)
                r = torch.full((1, 1, 1), float(target_rtg), dtype=torch.float32, device=device)
                t = torch.zeros((1, 1), dtype=torch.long, device=device)
                logits = model(s, a, r, t)[:, -1]
            else:
                raise ValueError(model_type)
            p = F.softmax(logits, dim=-1).cpu().numpy()[0]
            probs.append(p / p.sum())
    P = np.stack(probs)
    tv = _tv_max_pairwise(P)
    return {
        "games": list(GAMES_PROBE),
        "max_pairwise_tv": round(tv, 6),
        "distinct_argmax_across_games": int(len(set(int(x) for x in P.argmax(1)))),
        "responsive": bool(tv >= 0.1),
        "note": "softmax over Q(s,a)" if model_type == "cql" else "policy softmax",
    }


def eval_offline(model, model_type, game, seed, n_episodes, device, deterministic, target_rtg=10.0, *, return_episodes=False):
    env = make_eval_env(game=game, num_levels=0, seed=seed, vector=False)
    rets = []
    model.eval()
    with torch.no_grad():
        obs = env.reset()  # DummyVecEnv automatically resets after done
        for _ in range(n_episodes):
            done, ep_r, step_count = False, 0.0, 0
            if model_type == "dt":
                rtg = float(target_rtg)
                h_obs, h_act, h_rtg, h_t = [obs[0]], [0], [[rtg]], [0]
            while not done:
                step_count += 1
                if model_type == "dt":
                    s = torch.as_tensor(np.array(h_obs[-10:]), dtype=torch.uint8, device=device).unsqueeze(0)
                    a = torch.as_tensor(np.array(h_act[-10:]), dtype=torch.long, device=device).unsqueeze(0)
                    r = torch.as_tensor(np.array(h_rtg[-10:]), dtype=torch.float32, device=device).unsqueeze(0)
                    t = torch.as_tensor(np.array(h_t[-10:]), dtype=torch.long, device=device).unsqueeze(0)
                    logits = model(s, a, r, t)[:, -1]
                    if deterministic:
                        act = int(torch.argmax(logits, dim=-1).item())
                    else:
                        act = int(torch.distributions.Categorical(logits=logits).sample().item())
                else:
                    t_obs = torch.as_tensor(obs, dtype=torch.uint8, device=device)
                    act = int(model.act(t_obs, deterministic=deterministic).cpu().numpy()[0])
                obs, rew, done_arr, _ = env.step([act])
                done = bool(done_arr[0])
                ep_r += float(rew[0])
                if model_type == "dt":
                    h_obs.append(obs[0])
                    h_act.append(act)
                    rtg -= float(rew[0])
                    h_rtg.append([rtg])
                    h_t.append(min(step_count, 999))
            rets.append(ep_r)
    env.close()
    if return_episodes:
        return rets
    return round(float(np.mean(rets)), 3)


def checked_floor(game, seeds, episodes):
    with open(RF_SB3, encoding="utf-8") as f:
        floor = json.load(f).get(f"{game}|easy", {})
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Specify at least two distinct seeds without duplicates")
    for seed in seeds:
        available = len(floor.get(str(seed), []))
        if not 1 <= episodes <= available:
            raise ValueError(f"{game} seed {seed}: requested {episodes}, available {available}")
    return floor


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", default="starpilot")
    ap.add_argument("--teacher-steps", type=int, default=200000)
    ap.add_argument("--dataset-steps", type=int, default=100000)
    ap.add_argument("--grad-steps", type=int, default=3000)
    ap.add_argument("--eval-eps", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dataset-seed", type=int, default=42)
    args = ap.parse_args()
    if min(args.teacher_steps, args.grad_steps) < 1 or args.dataset_steps < 64:
        ap.error("Positive training budgets and at least 64 transitions required")
    try:
        rf_sb3 = checked_floor(args.game, args.seeds, args.eval_eps)
    except ValueError as exc:
        ap.error(str(exc))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== Responsive Offline RL ({args.game}, device={device}) ===", flush=True)

    teacher, teacher_meta = train_teacher(args.game, args.teacher_steps, seed=42, device=device)
    print("Teacher:", json.dumps(teacher_meta), flush=True)

    dataset, ds_meta = collect_teacher_dataset(teacher, args.game, n_steps=args.dataset_steps, seed=args.dataset_seed)
    print("Dataset:", json.dumps(ds_meta), flush=True)
    target_rtg = max(5.0, float(ds_meta["p90_episode_return"]))

    trainers = {
        "bc": lambda ds, dev: train_bc(ds, dev, steps=args.grad_steps),
        "iql": lambda ds, dev: train_iql(ds, dev, steps=args.grad_steps),
        "cql": lambda ds, dev: train_cql(ds, dev, steps=args.grad_steps),
        "dt": lambda ds, dev: train_dt(ds, dev, steps=args.grad_steps),
    }

    per_seed = {m: [] for m in trainers}
    for seed in args.seeds:
        for mname, fn in trainers.items():
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            t0 = time.time()
            model = fn(dataset, device)
            wall_s = round(time.time() - t0, 1)
            stoch = eval_offline(model, mname, args.game, seed + 1000, args.eval_eps,
                                 device, deterministic=False, target_rtg=target_rtg)
            det = eval_offline(model, mname, args.game, seed + 1000, args.eval_eps,
                               device, deterministic=True, target_rtg=target_rtg)
            resp = cross_game_response_offline(model, mname, device, target_rtg=target_rtg)
            rf_val = round(float(np.mean(rf_sb3[str(seed)][:args.eval_eps])), 3)
            row = {
                "seed": seed, "wall_s": wall_s,
                "stoch_unseen": stoch, "det_unseen": det,
                "random_floor": rf_val,
                "stoch_minus_random": round(stoch - rf_val, 3),
                "det_minus_random": round(det - rf_val, 3),
                "response": resp,
            }
            per_seed[mname].append(row)
            print(f"[{mname.upper()} s{seed}] stoch={stoch:.2f} det={det:.2f} "
                  f"(rand={rf_val:.2f}) TV={resp['max_pairwise_tv']:.4f} ({wall_s:.1f}s)",
                  flush=True)

    summary = {}
    for mname, rows in per_seed.items():
        stoch_iv = interval([r["stoch_unseen"] for r in rows])
        det_iv = interval([r["det_unseen"] for r in rows])
        vs_rf_stoch = interval([r["stoch_minus_random"] for r in rows])
        vs_rf_det = interval([r["det_minus_random"] for r in rows])
        summary[mname] = {
            "n_seeds": len(rows),
            "stoch_mean": stoch_iv["mean"],
            "stoch_ci95": stoch_iv["ci95"],
            "det_mean": det_iv["mean"],
            "det_ci95": det_iv["ci95"],
            "vs_random_stoch": vs_rf_stoch,
            "vs_random_det": vs_rf_det,
            "tv_mean": round(float(np.mean([r["response"]["max_pairwise_tv"] for r in rows])), 6),
            "responsive_seeds": sum(1 for r in rows if r["response"]["responsive"]),
        }

    payload = {
        "_provenance": {
            "produced_by": "experiments/compare_offline_rl_responsive.py",
            "protocol": f"{args.game} easy, {args.dataset_steps} mixed dataset (70% 16x256 PPO teacher + 30% random), "
                        f"{args.grad_steps} grad steps, {args.eval_eps} unseen eps (stoch+det), "
                        f"seeds {args.seeds}, paired against results/random_floor_sb3.json",
            "target_rtg_for_dt": target_rtg,
        },
        "teacher": teacher_meta,
        "dataset": ds_meta,
        "summary": summary,
        "per_seed": per_seed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
