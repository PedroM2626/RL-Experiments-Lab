"""Summarize the out-of-support validation of section 21.9's response scaling law.

Section 21.9 fitted a log-linear budget law TV(N) = a + b * log10(N) to `classic` and `cbam`
over 100k-500k steps (results/response_identification.json) and inverted it to predict where
each arm reaches mean cross-game TV = 0.5:
  - bossfight: classic at 826k, cbam at 765k  -> tested at N = 1,000,000 (5 seeds, 16x256)
  - dodgeball: classic at 1.59M, cbam at 1.15M -> tested at N = 1,250,000 (5 seeds, 16x256)

Reads   results/response_identification.json
        results/suite_validity_nenv16_1m_bossfight.json
        results/suite_validity_nenv16_1250k_dodgeball.json
Writes  results/response_extrapolation.json

Usage:
    py -3.10 -m analysis.summarize_response_extrapolation
    py -3.10 -m analysis.summarize_response_extrapolation --check
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from jax_port.summarize_memory_exploration import interval

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESP_ID = os.path.join(BASE, "results", "response_identification.json")
BF_1M = os.path.join(BASE, "results", "suite_validity_nenv16_1m_bossfight.json")
DB_1250K = os.path.join(BASE, "results", "suite_validity_nenv16_1250k_dodgeball.json")
OUT = os.path.join(BASE, "results", "response_extrapolation.json")
SEEDS = (42, 43, 44, 45, 46)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build():
    rid = _load(RESP_ID)["P1_P3_budget_law"]
    files = {
        "bossfight": (1000000, _load(BF_1M)),
        "dodgeball": (1250000, _load(DB_1250K)),
    }
    arms_out = {}
    all_errors = []
    for game, (budget, data) in files.items():
        arms_out[game] = {}
        for arm in ("classic", "cbam"):
            law = rid[arm]["response"][game]
            slope = float(law["slope_per_decade"])
            # Exact OLS line from the 100k-500k means (matches budget_for_tv_0p5)
            xs = np.array([math.log10(b) for b in law["budgets"]], dtype=float)
            ys = np.array([float(law["means"][str(b)]) for b in law["budgets"]], dtype=float)
            intercept = float(ys.mean() - slope * xs.mean())
            pred_tv = round(intercept + slope * math.log10(budget), 4)

            tvs = [float(data["arms"][f"{arm}@{s}"]["max_pairwise_tv"]) for s in SEEDS]
            rets = [float(data["arms"][f"{arm}@{s}"]["return_10eps"]) for s in SEEDS]
            tv_iv = interval(tvs)
            ret_iv = interval(rets)
            err = round(tv_iv["mean"] - pred_tv, 4)
            all_errors.append(abs(err))
            lo, hi = tv_iv["ci95"]

            arms_out[game][arm] = {
                "budget": budget,
                "n_seeds": len(SEEDS),
                "prior_500k_tv_mean": float(law["means"]["500000"]),
                "slope_per_decade_in_support": slope,
                "predicted_budget_for_tv_0p5": int(law["budget_for_tv_0p5"]),
                "predicted_tv": pred_tv,
                "measured_tv_mean": tv_iv["mean"],
                "measured_tv_ci95": tv_iv["ci95"],
                "measured_tv_per_seed": {str(s): round(v, 6) for s, v in zip(SEEDS, tvs)},
                "error_measured_minus_predicted": err,
                "prediction_inside_ci95": bool(lo <= pred_tv <= hi),
                "monotone_above_500k": bool(tv_iv["mean"] > float(law["means"]["500000"])),
                "measured_return_10eps_mean": ret_iv["mean"],
                "measured_return_10eps_ci95": ret_iv["ci95"],
            }

    return {
        "_provenance": {
            "produced_by": "analysis/summarize_response_extrapolation.py",
            "inputs": [
                "results/response_identification.json",
                "results/suite_validity_nenv16_1m_bossfight.json",
                "results/suite_validity_nenv16_1250k_dodgeball.json",
            ],
            "recipe": "n_envs=16 x n_steps=256, seeds 42-46",
            "question": "does section 21.9's log-linear response law predict mean cross-game TV "
                        "at 2.0x-2.5x beyond its 500k training support",
        },
        "arms": arms_out,
        "summary": {
            "cells_tested": 20,
            "mae_vs_prediction": round(float(np.mean(all_errors)), 4),
            "within_ci95_count": sum(
                int(arms_out[g][a]["prediction_inside_ci95"])
                for g in arms_out for a in arms_out[g]
            ),
            "monotone_above_500k_count": sum(
                int(arms_out[g][a]["monotone_above_500k"])
                for g in arms_out for a in arms_out[g]
            ),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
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
        json.dump(payload, f, indent=2)
    s = payload["summary"]
    print(f"Wrote {args.out}: MAE={s['mae_vs_prediction']:.4f}, "
          f"within_ci95={s['within_ci95_count']}/4, "
          f"monotone={s['monotone_above_500k_count']}/4")


if __name__ == "__main__":
    main()
