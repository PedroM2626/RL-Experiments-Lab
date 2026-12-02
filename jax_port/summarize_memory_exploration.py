"""Fold the Procgen `memory` and `exploration` grids (README 15.7 / 15.8).

Inputs : jax_port/results_grade/memory/*.json          suite `memory`        (distribution memory)
         jax_port/results_grade/memory_easy/*.json     suite `memory_easy`   (matched control, easy)
         jax_port/results_grade/exploration_mode/*.json                      (one fixed hard level)
         jax_port/results_grade/exploration_mode_control/exploration_mode/*.json              (beta=0 control, optional)
Output : jax_port/memory_exploration_grid.json   (`--check` verifies it is current)

Contrasts are PAIRED BY SEED (the same seed index trains every arm): per seed the arm's
evaluation minus the baseline's, then mean and a t-interval over seeds (t_{n-1}, n small).
The memory question is the INTERACTION: (arm - classic) in memory mode minus (arm - classic)
in easy mode, again per seed. A recurrent arm that helps only where memory is needed shows a
positive interaction; one that helps (or hurts) everywhere does not.
"""
import argparse
import glob
import json
import math
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
RG = os.path.join(BASE, "results_grade")
OUT = os.path.join(BASE, "memory_exploration_grid.json")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
BASELINE = {"memory": "classic", "exploration": "ppo"}


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cells(suite_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(RG, suite_dir, "*.json"))):
        if os.path.basename(f) == "master.json":
            continue
        try:
            c = _load(f)
        except (OSError, ValueError):
            continue
        ev = (c.get("eval_unseen") or {}).get("mean")
        if ev is None:
            continue
        cfg, game, seed = os.path.basename(f)[:-5].split("__")[:3]
        r = c.get("cross_game_response") or {}
        rows.append({"cfg": cfg, "game": game, "seed": int(seed.replace("seed", "")),
                     "eval": float(ev), "eval_det": (c.get("eval_unseen_det") or {}).get("mean"),
                     "train_ret20": c.get("train_ret_mean20", c.get("train_ret_mean20")),
                     "tv": r.get("max_pairwise_tv"), "responsive": r.get("responsive"),
                     "sps": c.get("sps")})
    return rows


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(v / n)


def interval(diffs):
    n = len(diffs)
    m, se = mean_se(diffs)
    if n < 2:
        return {"mean": round(m, 4), "n": n}
    h = T975.get(n - 1, 1.96) * se
    return {"mean": round(m, 4), "ci95": [round(m - h, 4), round(m + h, 4)], "n": n,
            "excludes_zero": bool(m - h > 0 or m + h < 0)}


def cell_table(rows):
    out = {}
    for r in rows:
        out.setdefault(f"{r['game']}|{r['cfg']}", []).append(r)
    tab = {}
    for k, rs in sorted(out.items()):
        ev = [r["eval"] for r in rs]
        m, se = mean_se(ev)
        tvs = [r["tv"] for r in rs if r["tv"] is not None]
        tab[k] = {"n": len(rs), "eval_mean": round(m, 3), "eval_se": round(se, 3) if se == se else None,
                  "responsive_cells": sum(1 for r in rs if r["responsive"]) if tvs else None,
                  "tv_mean": round(sum(tvs) / len(tvs), 4) if tvs else None}
    return tab


def paired(rows, baseline, game, cfg):
    b = {r["seed"]: r["eval"] for r in rows if r["game"] == game and r["cfg"] == baseline}
    a = {r["seed"]: r["eval"] for r in rows if r["game"] == game and r["cfg"] == cfg}
    return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}


def memory_block():
    mem, easy = cells("memory"), cells("memory_easy")
    games = sorted({r["game"] for r in mem + easy})
    cfgs = sorted({r["cfg"] for r in mem + easy} - {BASELINE["memory"]})
    contrasts = {}
    for g in games:
        for c in cfgs:
            dm, de = paired(mem, "classic", g, c), paired(easy, "classic", g, c)
            both = sorted(set(dm) & set(de))
            contrasts[f"{g}|{c}"] = {
                "vs_classic_memory": interval(list(dm.values())) if dm else None,
                "vs_classic_easy": interval(list(de.values())) if de else None,
                "interaction_memory_minus_easy": interval([dm[s] - de[s] for s in both]) if both else None}
    return {"memory": cell_table(mem), "easy": cell_table(easy), "contrasts": contrasts,
            "cells": {"memory": len(mem), "easy": len(easy)}}


def exploration_block():
    ex, ctrl = cells("exploration_mode"), cells(os.path.join("exploration_mode_control", "exploration_mode"))
    games = sorted({r["game"] for r in ex})
    contrasts = {}
    for g in games:
        for c in sorted({r["cfg"] for r in ex} - {"ppo"}):
            d = paired(ex, "ppo", g, c)
            entry = {"vs_ppo": interval(list(d.values())) if d else None}
            cm = {r["seed"]: r["eval"] for r in ctrl if r["game"] == g and r["cfg"] == c}
            pm = {r["seed"]: r["eval"] for r in ex if r["game"] == g and r["cfg"] == "ppo"}
            if cm and pm:
                drift = abs(sum(cm.values()) / len(cm) - sum(pm.values()) / len(pm))
                eff = abs(entry["vs_ppo"]["mean"]) if entry["vs_ppo"] else None
                entry["beta0_control"] = {"drift_floor": round(drift, 4), "effect": round(eff, 4),
                                          "attributable_to_mechanism": bool(eff is not None and eff > drift)}
            contrasts[f"{g}|{c}"] = entry
    return {"table": cell_table(ex), "control_table": cell_table(ctrl), "contrasts": contrasts,
            "cells": {"exploration_mode": len(ex), "control": len(ctrl)},
            "note": "exploration mode pins ONE level: 'eval' is on the training level, not on unseen levels"}


def build():
    return {"_provenance": {"produced_by": "jax_port/summarize_memory_exploration.py",
                            "paired_by": "seed", "interval": "t-interval over seeds"},
            "memory": memory_block(), "exploration": exploration_block()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = build()
    if a.check:
        try:
            old = _load(OUT)
        except OSError:
            print("memory_exploration_grid.json missing")
            return 1
        if old != new:
            print("STALE: rerun jax_port/summarize_memory_exploration.py")
            return 1
        print("memory_exploration_grid.json is current")
        return 0
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1, sort_keys=True)
    m, e = new["memory"]["cells"], new["exploration"]["cells"]
    print(f"wrote {OUT}: memory {m}, exploration {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
