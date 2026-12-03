"""Fold the MARL positive-control cells and the SMAX re-measure into one artifact.

Inputs : jax_port/results_grade/marl_control/*.json   (positive_control.py cells)
         jax_port/results_grade/marl_fixed/marl/*.json (SMAX re-run, fixed adapter)
         jax_port/results_grade/marl/*.json, marl_remeasure*/ (the published cells)
Output : jax_port/artifacts/marl_control_grid.json   (`--check` verifies it is current)

SMAX return bounds (README 15.6). Per episode the team reward is the enemy damage
fraction (sum of health lost / max health / enemy team size, so <= 1 over an episode)
plus `won_battle_bonus = 1.0` only when every enemy is dead and an ally lives; a win
therefore returns 2.0 and a non-win returns at most 1.0. For a mean return R:
    max(0, R - 1)  <=  win-rate  <=  min(1, R / 2).
The published win-rates (0.0 everywhere) can be checked against their own returns with
no re-run, and the re-measured win-rates must land inside the same interval.
"""
import argparse
import glob
import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
CONTROL = os.path.join(BASE, "results_grade", "marl_control")
CONTROL_BEFORE_QL_FIX = os.path.join(BASE, "results_grade", "marl_control_before_ql_fix")
FIXED = os.path.join(BASE, "results_grade", "marl_fixed", "marl")
PUBLISHED = [os.path.join(BASE, "results_grade", d) for d in
             ("marl", "marl_remeasure", "marl_remeasure_2s3z")]
CONTROL_QMIX_FIXED = os.path.join(BASE, "results_grade", "marl_control_qmix_fixed")
QMIX_FIXED_SMAX = os.path.join(BASE, "results_grade", "marl_qmix_fixed", "marl")
QMIX_DIAG = os.path.join(BASE, "results_grade", "qmix_diag")
QMIX_PROBE = os.path.join(BASE, "results_grade", "qmix_probe")
MAPOCA_DIAG = os.path.join(BASE, "results_grade", "mapoca_diag")
REF = os.path.join(BASE, "results_grade", "marl_control_ref", "scripted_mpe.json")
OUT = os.path.join(BASE, "artifacts", "marl_control_grid.json")


def win_bounds(mean_return):
    return (round(max(0.0, mean_return - 1.0), 4), round(min(1.0, mean_return / 2.0), 4))


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def scripted_reference():
    try:
        return _load(REF)
    except OSError:
        return None


def gap_closed(env, random_return, eval_return, ref):
    """Fraction of the distance from the random policy to the ID-free scripted policy
    (MPE only; the shared policy cannot see an agent index, so `nearest` is the fair ceiling)."""
    if env != "mpe_spread" or not ref:
        return None
    top = ref["nearest"]["mean_return"]
    return round((eval_return - random_return) / (top - random_return), 4)


def control_rows(directory=CONTROL):
    ref = scripted_reference()
    rows = []
    for f in sorted(glob.glob(os.path.join(directory, "*.json"))):
        if f.endswith(".train.json"):
            continue
        c = _load(f)
        rows.append({"env": c["env"], "algo": c["algo"], "seed": c["seed"],
                     "timesteps": c["timesteps"], "random_return": c["random"]["mean_return"],
                     "eval_return": c["eval"]["mean_return"], "eval_success": c["eval"]["winrate"],
                     "relative_improvement": c["verdict"]["relative_improvement"],
                     "gap_closed_vs_nearest": gap_closed(c["env"], c["random"]["mean_return"],
                                                         c["eval"]["mean_return"], ref),
                     "passed": c["verdict"]["passed"], "criterion": c["verdict"]["criterion"]})
    return rows


def k_of(g, out):
    return next(k for k, v in out.items() if v is g)


def fold_control(rows):
    out = {}
    for r in rows:
        k = f"{r['env']}|{r['algo']}"
        g = out.setdefault(k, {"cells": 0, "passed": 0, "criterion": r["criterion"],
                               "random_return": [], "eval_return": [], "seeds": []})
        g["cells"] += 1
        g["passed"] += int(r["passed"])
        g["random_return"].append(r["random_return"])
        g["eval_return"].append(r["eval_return"])
        g["seeds"].append(r["seed"])
    for g in out.values():
        g["mean_random_return"] = round(sum(g.pop("random_return")) / g["cells"], 3)
        g["mean_eval_return"] = round(sum(g["eval_return"]) / g["cells"], 3)
        gc = [r["gap_closed_vs_nearest"] for r in rows
              if f"{r['env']}|{r['algo']}" == k_of(g, out) and r["gap_closed_vs_nearest"] is not None]
        g["gap_closed_vs_nearest"] = [round(min(gc), 3), round(max(gc), 3)] if gc else None
        g["all_passed"] = g["passed"] == g["cells"]
    return out


def smax_rows(dirs, tag):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                c = _load(f)
            except (OSError, ValueError):
                continue
            ev = c.get("eval")
            if not ev or "mean_return" not in ev:
                continue
            lo, hi = win_bounds(ev["mean_return"])
            rows.append({"source": tag, "cell": os.path.basename(f)[:-5], "algo": c.get("algo"),
                         "map": c.get("map"), "seed": c.get("seed"), "timesteps": c.get("timesteps"),
                         "eval_return": ev["mean_return"], "eval_winrate": ev["winrate"],
                         "win_lo": lo, "win_hi": hi,
                         "inside_bounds": bool(lo - 0.05 <= ev["winrate"] <= hi + 0.05)})
    return rows


def fold_smax(rows):
    out = {}
    for r in rows:
        k = f"{r['algo']}|{r['map']}"
        g = out.setdefault(k, {"cells": 0, "ret": [], "wr": [], "lo": [], "hi": [],
                               "timesteps": r["timesteps"]})
        g["cells"] += 1
        g["ret"].append(r["eval_return"])
        g["wr"].append(r["eval_winrate"])
        g["lo"].append(r["win_lo"])
        g["hi"].append(r["win_hi"])
    return {k: {"cells": g["cells"], "timesteps": g["timesteps"],
                "mean_eval_return": round(sum(g["ret"]) / g["cells"], 3),
                "mean_eval_winrate": round(sum(g["wr"]) / g["cells"], 3),
                "winrate_bound_from_return": [round(sum(g["lo"]) / g["cells"], 3),
                                              round(sum(g["hi"]) / g["cells"], 3)]}
            for k, g in sorted(out.items())}


def _diag(directory, keys):
    rows = {}
    for f in sorted(glob.glob(os.path.join(directory, "*.json"))):
        c = _load(f)
        name = os.path.basename(f)[:-5]
        last = c["log"][-1] if c.get("log") else {}
        first = c["log"][0] if c.get("log") else {}
        a = c.get("args", {})
        rows[name] = {"args": {k: a[k] for k in keys if k in a},
                      "final_train_return": c.get("final_train_return"),
                      "diverged": c.get("diverged"),
                      "first": {k: first[k] for k in ("steps", "grad_step", "q_tot_mean", "q_tot_absmax", "q_agent_absmax")
                                if k in first},
                      "last": {k: last[k] for k in ("q_tot_mean", "q_tot_absmax", "mixer_gain", "loss") if k in last}}
    return rows


def qmix_diagnosis():
    keys = ("algo", "double_q", "huber", "lr", "tau", "embed", "mixer_init", "kernel_scale", "vdn_skip",
            "bounded", "skip_weight", "reward_scale", "gamma", "online_target_mixer", "gain_cap",
            "bounded_mixer", "timesteps", "grad_steps")
    return {"online_mpe_200k_steps": _diag(QMIX_DIAG, keys), "offline_frozen_data_20k_grad_steps": _diag(QMIX_PROBE, keys)}


def mapoca_diagnosis():
    rows = {}
    for f in sorted(glob.glob(os.path.join(MAPOCA_DIAG, "*.json"))):
        if f.endswith(".train.json"):
            continue
        c = _load(f)
        name = os.path.basename(f)[:-5]
        env = "mpe_spread" if name.startswith("mpe_") else "3m"
        rows[name] = {"env": env, "timesteps": c.get("timesteps"), "train_return_mean": c.get("train_ret_mean"),
                      "eval_return": c["eval"]["mean_return"], "eval_winrate": c["eval"]["winrate"]}
    return rows


def build():
    ctrl = control_rows()
    before = control_rows(CONTROL_BEFORE_QL_FIX)
    pub = smax_rows(PUBLISHED, "published (adapter read the reset state)")
    fixed = smax_rows([FIXED], "re-run (adapter reads the terminal state)")
    qfix_ctrl = control_rows(CONTROL_QMIX_FIXED)
    qfix_smax = [dict(r, algo="qmix-bounded") for r in
                 smax_rows([QMIX_FIXED_SMAX], "re-run, bounded mixer (terminal-state adapter)")]
    return {
        "_provenance": {
            "produced_by": "jax_port/summarize_marl_control.py",
            "control_cells": len(ctrl), "published_smax_cells": len(pub), "rerun_smax_cells": len(fixed),
            "win_bound": "max(0, R-1) <= win-rate <= min(1, R/2); damage reward <= 1 per episode, "
                         "won_battle_bonus = 1.0 (jaxmarl smax_env.compute_reward)",
            "adapter_defect": "SmaxVec stepped with MultiAgentEnv.step, which auto-resets, and read "
                              "unit_alive from the returned (already reset) state: every win-rate was 0.0 "
                              "by construction. Fixed 02/12/2026 (smax_vec.py, tests/test_marl.py)."},
        "positive_control_flat_ql_before_fix": {
            "note": "vdn/qmix with the flat update that bootstrapped the action taken at s "
                    "instead of the greedy next action (qmix.py, fixed 02/12/2026)",
            "cells": before, "by_env_algo": fold_control(before)},
        "positive_control": {"cells": ctrl, "by_env_algo": fold_control(ctrl),
                             "scripted_reference_mpe": scripted_reference()},
        "qmix_diagnosis": qmix_diagnosis(),
        "mapoca_diagnosis": mapoca_diagnosis(),
        "positive_control_qmix_bounded": {"cells": qfix_ctrl, "by_env_algo": fold_control(qfix_ctrl)},
        "smax_rerun_qmix_bounded": {"cells": qfix_smax, "by_algo_map": fold_smax(qfix_smax)},
        "smax_published": {"cells": pub, "by_algo_map": fold_smax(pub)},
        "smax_rerun": {"cells": fixed, "by_algo_map": fold_smax(fixed),
                       "all_inside_bounds": bool(fixed) and all(r["inside_bounds"] for r in fixed)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = build()
    if a.check:
        try:
            old = _load(OUT)
        except OSError:
            print("marl_control_grid.json missing; run without --check")
            return 1
        if old != new:
            print("STALE: rerun jax_port/summarize_marl_control.py")
            return 1
        print("marl_control_grid.json is current")
        return 0
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1, sort_keys=True)
    p = new["_provenance"]
    print(f"wrote {OUT}: {p['control_cells']} control cells, {p['published_smax_cells']} published and "
          f"{p['rerun_smax_cells']} re-run SMAX cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
