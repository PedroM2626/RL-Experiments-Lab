"""Audit section 21 (symbolic regression) against the uniform-random policy floor.

Section 21 (`analysis/symbolic_regression.py`) fitted P1/P2/P3 to the 825 committed JAX-port
cells using raw unseen return as the target. The random-floor audit (`results/random_floor_audit.json`
and `jax_port/artifacts/memory_exploration_grid.json`) later established that many of those cells
sit at or below a uniform-random policy. This script pairs every one of the 825 rows with its
same-protocol random floor, classifies each (suite, game, cfg, budget) arm-group by its paired
95% t-interval over seeds, and re-evaluates P1, P2 and P3 on:
  - excess return over random (R - R_random) across all 825 rows, and
  - the subset of rows from arm-groups strictly above the random floor.

Reads   jax_port/artifacts/cells_summary.json
        jax_port/artifacts/random_floor_port.json
        jax_port/artifacts/memory_exploration_grid.json
Writes  results/symbolic_regression_floor_audit.json

Usage:
    py -3.10 -m analysis.audit_symbolic_regression_floor
    py -3.10 -m analysis.audit_symbolic_regression_floor --check
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from analysis import symbolic_regression as SR
from jax_port.summarize_memory_exploration import interval

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RF_PORT = os.path.join(BASE, "jax_port", "artifacts", "random_floor_port.json")
MEM_EXP = os.path.join(BASE, "jax_port", "artifacts", "memory_exploration_grid.json")
OUT = os.path.join(BASE, "results", "symbolic_regression_floor_audit.json")


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def attach_random_floor(rows=None, rf_port_path=RF_PORT, mem_exp_path=MEM_EXP):
    """Return a copy of the 825 §21 rows annotated with `rand`, `excess`, and arm `verdict`."""
    rows = [dict(r) for r in (SR.load_rows() if rows is None else rows)]
    rf_port = _load(rf_port_path)
    tf = _load(mem_exp_path)["temporal_floor"]

    groups = {}
    for r in rows:
        mode = "hard" if r["hard"] > 0.5 else "easy"
        cond = f"{r['game']}|{mode}"
        seed = str(r["seed"])
        if cond == "heist|hard":
            # Per-seed paired diffs for temporal_hard/heist are stored in memory_exploration_grid.json;
            # the game-level random mean (2.14) anchors the row-level excess return.
            r["rand"] = float(tf["temporal_hard"]["heist"]["random"])
        else:
            r["rand"] = float(rf_port["gym3"][cond]["100"][seed])
        r["excess"] = float(r["ret"] - r["rand"])
        key = (r["suite"], r["game"], r["cfg"], round(r["budget"]))
        groups.setdefault(key, []).append(r)

    group_verdicts = {}
    for key, grp in groups.items():
        suite, game, cfg, _budget = key
        if suite in ("temporal", "temporal_hard"):
            vr = tf[suite][game]["arms"][cfg]["vs_random"]
            lo, hi = vr["ci95"]
            v = "above" if lo > 0 else ("below" if hi < 0 else "at")
        else:
            diffs = [r["excess"] for r in grp]
            if len(diffs) < 2:
                v = "one_seed"
            else:
                lo, hi = interval(diffs)["ci95"]
                v = "above" if lo > 0 else ("below" if hi < 0 else "at")
        group_verdicts[key] = v
        for r in grp:
            r["verdict"] = v
    return rows, group_verdicts


def _p1_pooled_variant(rows, target):
    Xp, _, g = SR.design(rows)
    Xg, _, _ = SR.design(rows, game_dummies=True)
    y = np.array([r[target] for r in rows], dtype=float)
    rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    lin_fit = LinearRegression().fit(Xp, y)
    return {
        "rows": len(rows),
        "target": target,
        "linear_protocol": SR.scores(y, SR.cv_predict(LinearRegression(), Xp, y, g)),
        "rf_protocol": SR.scores(y, SR.cv_predict(rf, Xp, y, g)),
        "linear_protocol_game": SR.scores(y, SR.cv_predict(LinearRegression(), Xg, y, g)),
        "rf_protocol_game": SR.scores(y, SR.cv_predict(rf, Xg, y, g)),
        "linear_protocol_coefs": {
            "log10N": round(float(lin_fit.coef_[0]), 4),
            "hard": round(float(lin_fit.coef_[1]), 4),
            "memory": round(float(lin_fit.coef_[2]), 4),
            "intercept": round(float(lin_fit.intercept_), 4),
        },
    }


def _p1_per_game_variant(rows, target):
    out = {}
    for game in ("bossfight", "dodgeball", "starpilot", "heist"):
        sub = [r for r in rows if r["game"] == game]
        budgets = sorted({round(r["budget"]) for r in sub})
        if len(sub) < 20 or len(budgets) < 2:
            out[game] = {"skipped": f"{len(sub)} rows over {len(budgets)} budgets",
                         "rows": len(sub), "budgets": budgets}
            continue
        Xs, _, gs = SR.design(sub)
        ys = np.array([r[target] for r in sub], dtype=float)
        lin = LinearRegression().fit(Xs[:, :1], ys)
        lin_pred = SR.cv_predict(LinearRegression(), Xs, ys, gs)
        out[game] = {
            "rows": len(sub),
            "budgets": budgets,
            "slope_per_decade": round(float(lin.coef_[0]), 4),
            "intercept": round(float(lin.intercept_), 4),
            **SR.scores(ys, lin_pred),
        }
    return out


def _p2_split(rows):
    """Split §21.5's four strata into those at the random floor vs those with learned arms.

    Uses the exact nearest-centroid rule of §21.5 (pooled family profiles, held-out query seeds)
    directly in numpy so `--check` runs in under two seconds.
    """
    from itertools import combinations

    strata = {}
    for r in rows:
        strata.setdefault((r["game"], r["suite"], round(r["budget"])), []).append(r)

    floor_strata, learned_strata = [], []
    stratum_summary, per_stratum_counts = {}, {}
    for key in sorted(strata, key=lambda k: (k[0], k[1])):
        game, suite, budget = key
        cells = strata[key]
        seeds = sorted({c["seed"] for c in cells})
        grid = {}
        for c in cells:
            grid.setdefault(c["cfg"], {})[c["seed"]] = c["ret"]
        cfgs = sorted(c for c, d in grid.items() if len(d) == len(seeds))
        family = {c: SR.FAMILY_OF[c] for c in cfgs}
        fams = sorted(set(family.values()))
        if len(fams) < 4 or len(seeds) < 5:
            continue

        sname = f"{game}|{suite}|{int(budget)}"
        counts = {}
        for k in range(1, len(seeds)):
            hits, n = 0, 0
            for meas_seed in seeds:
                rest = [s for s in seeds if s != meas_seed]
                for ref in combinations(rest, k):
                    means = {f: float(np.mean([grid[c][s] for c in cfgs if family[c] == f
                                               for s in ref])) for f in fams}
                    for cfg in cfgs:
                        val = grid[cfg][meas_seed]
                        pred_f = min(fams, key=lambda f: abs(val - means[f]))
                        hits += int(pred_f == family[cfg])
                        n += 1
            counts[f"k={k}"] = {"hits": hits, "n": n, "accuracy": round(hits / n, 4),
                                "ci95": SR.wilson_ci(hits, n)}
        per_stratum_counts[sname] = counts

        n_above = sum(1 for c in cells if c["verdict"] == "above")
        is_learned = n_above > 0
        (learned_strata if is_learned else floor_strata).append(sname)
        stratum_summary[sname] = {
            "rows": len(cells),
            "rows_above_random": n_above,
            "families": len(fams),
            "configurations": len(cfgs),
            "status": "learned" if is_learned else "at_random_floor",
            "chance": round(1.0 / len(fams), 4),
            "acc_k1_j1": counts["k=1"]["accuracy"],
            "acc_k4_j1": counts["k=4"]["accuracy"],
            "ci95_k4_j1": counts["k=4"]["ci95"],
        }

    def _pool(names):
        res = {}
        for k in ("k=1", "k=2", "k=3", "k=4"):
            hits = sum(per_stratum_counts[n][k]["hits"] for n in names)
            tot = sum(per_stratum_counts[n][k]["n"] for n in names)
            res[k] = {
                "hits": hits, "n": tot,
                "accuracy": round(hits / tot, 4) if tot else None,
                "ci95": SR.wilson_ci(hits, tot),
            }
        return res

    return {
        "by_stratum": stratum_summary,
        "learned_strata": learned_strata,
        "floor_strata": floor_strata,
        "pooled_learned_j1": _pool(learned_strata),
        "pooled_floor_j1": _pool(floor_strata),
    }


def build():
    rows, group_verdicts = attach_random_floor()
    above_rows = [r for r in rows if r["verdict"] == "above"]

    by_game = {}
    for game in sorted({r["game"] for r in rows}):
        sub = [r for r in rows if r["game"] == game]
        c = Counter(r["verdict"] for r in sub)
        by_game[game] = {"rows": len(sub), "above": c["above"], "at": c["at"],
                         "below": c["below"], "one_seed": c["one_seed"]}

    by_suite = {}
    for suite in sorted({r["suite"] for r in rows}):
        sub = [r for r in rows if r["suite"] == suite]
        c = Counter(r["verdict"] for r in sub)
        by_suite[suite] = {"rows": len(sub), "above": c["above"], "at": c["at"],
                           "below": c["below"], "one_seed": c["one_seed"]}

    rc = Counter(r["verdict"] for r in rows)
    gc = Counter(group_verdicts.values())

    p3_above_out = {}
    SR.p3_inversion(above_rows, p3_above_out)

    return {
        "_provenance": {
            "produced_by": "analysis/audit_symbolic_regression_floor.py",
            "inputs": [
                "jax_port/artifacts/cells_summary.json",
                "jax_port/artifacts/random_floor_port.json",
                "jax_port/artifacts/memory_exploration_grid.json",
            ],
            "rule": "paired-by-seed 95% t-interval of (arm - random), uncorrected, matching "
                    "results/random_floor_audit.json and memory_exploration_grid.json",
        },
        "coverage": {
            "total_rows": len(rows),
            "rows_by_verdict": {"above": rc["above"], "at": rc["at"],
                                "below": rc["below"], "one_seed": rc["one_seed"]},
            "above_fraction": round(rc["above"] / len(rows), 4),
            "total_groups": len(group_verdicts),
            "groups_by_verdict": {"above": gc["above"], "at": gc["at"],
                                  "below": gc["below"], "one_seed": gc["one_seed"]},
            "by_game": by_game,
            "by_suite": by_suite,
        },
        "P1_pooled": {
            "all_825_raw": _p1_pooled_variant(rows, "ret"),
            "all_825_excess": _p1_pooled_variant(rows, "excess"),
            "above_only_raw": _p1_pooled_variant(above_rows, "ret"),
            "above_only_excess": _p1_pooled_variant(above_rows, "excess"),
        },
        "P1_per_game": {
            "all_raw": _p1_per_game_variant(rows, "ret"),
            "all_excess": _p1_per_game_variant(rows, "excess"),
            "above_raw": _p1_per_game_variant(above_rows, "ret"),
            "above_excess": _p1_per_game_variant(above_rows, "excess"),
        },
        "P2_strata_split": _p2_split(rows),
        "P3_above_only": p3_above_out["P3_budget_inversion"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="re-derive and exit non-zero if the committed artifact differs")
    args = ap.parse_args()

    payload = build()
    if args.check:
        with open(args.out, encoding="utf-8") as f:
            committed = json.load(f)
        if committed != payload:
            print(f"ERROR: {args.out} is out of date; re-run without --check")
            sys.exit(1)
        print(f"OK: {args.out} matches committed inputs")
        return

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    cov = payload["coverage"]
    print(f"Wrote {args.out}: {cov['rows_by_verdict']['above']}/{cov['total_rows']} rows above random "
          f"({cov['groups_by_verdict']['above']}/{cov['total_groups']} groups)")


if __name__ == "__main__":
    main()
