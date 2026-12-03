"""Put every published return table of the study against a uniform-random policy.

A contrast between two trained arms says nothing about learning unless at least one of them is above the
policy that never learned. For each grid this pairs every trained cell with the random policy run under
the SAME evaluation protocol and the SAME evaluation seed (hence the same level generator), and takes a
t-interval over seeds of (arm - random). An arm is `above` / `below` when that 95% interval excludes zero,
`at` otherwise; a single-seed row gets no interval (`one_seed`). Intervals are not corrected for
multiplicity, which favours the arms: where nothing is `above`, a correction cannot change that.

Floors  : jax_port/artifacts/random_floor_port.json   (jax_port/random_floor_port.py, port protocols)
          results/random_floor_sb3.json     (random_floor_sb3.py, SB3 protocol)
Cells   : committed records only, except the follow-up cells of sections 15.4.1-15.4.3 (including the
          HRL re-runs after the 03/12/2026 fixes), whose raw directories are ignored by git and are
          therefore extracted once into jax_port/artifacts/followup_cells.json (`--extract-followup`).
Output  : results/random_floor_audit.json   (`--check` verifies it is current)
The temporal and `memory` grids are audited in jax_port/artifacts/memory_exploration_grid.json (sections 15.4.6-15.7).
"""
import argparse
import glob
import json
import os
import re
import sys

from jax_port.summarize_memory_exploration import interval

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "results", "random_floor_audit.json")
FOLLOWUP = os.path.join(BASE, "jax_port", "artifacts", "followup_cells.json")
SEEDS = ("42", "43", "44", "45", "46")
SUITE_GAMES = ("bossfight", "starpilot", "dodgeball")


def _load(*parts):
    with open(os.path.join(BASE, *parts), encoding="utf-8") as f:
        return json.load(f)


def _mean(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- floors
class Floor:
    """`value(key, seed)`: the random policy's mean return under one protocol, for one evaluation seed.

    keys: ('sb3', condition, episodes) | ('gym3', 'game|mode', episodes) | ('hrl', 'game|arm') |
          ('ar', 'game|kK')"""

    def __init__(self, quota=False):
        self.port = _load("jax_port", "artifacts", "random_floor_port.json")
        self.sb3 = _load("results", "random_floor_sb3.json")
        self.quota = quota                 # sensitivity: replace the gym3 100-episode floor

    def value(self, key, seed):
        kind, cond = key[0], key[1]
        if kind == "sb3":
            return _mean(self.sb3[cond][seed][:key[2]])
        if kind == "gym3":
            if self.quota and key[2] == 100:
                return self.port["equal_quota"][cond][seed]
            return self.port["gym3"][cond][str(key[2])][seed]
        return self.port["hrl" if kind == "hrl" else "action_repeat"][cond][seed]


def row(source, game, arm, seed, value, floor_key):
    return {"source": source, "game": game, "arm": arm, "seed": str(seed), "value": float(value),
            "floor": floor_key}


# ---------------------------------------------------------------- port grids
def port_rows():
    out = []
    cells = _load("jax_port", "artifacts", "cells_summary.json")
    for suite in ("main", "budget", "hard", "algo", "aux", "gnn", "spr", "exploration", "pilot", "hrl"):
        for c in cells[suite]:
            game, arm = c["game"], c["cfg"]
            if suite == "budget":
                arm = f"{arm}@{round(c['timesteps'] / 1000)}k"
            if suite == "hrl":
                # recorded before the 03/12/2026 fix, `flat` ran the `skip4` program (section 15.4.2)
                flat = c["cfg"] == "flat"
                arm = "flat_published" if flat else arm
                key = ("hrl", f"{game}|{'skip4' if flat else c['cfg']}")
            else:
                key = ("gym3", f"{game}|{'hard' if suite == 'hard' else 'easy'}", 100)
            out.append(row(f"port_{suite}", game, arm, c["seed"], c["eval_unseen"], key))
    for c in _load("jax_port", "artifacts", "port_response_cells.json")["cells"]:
        out.append(row("port_main_response", c["game"], c["cfg"], c["seed"], c["eval_unseen"],
                       ("gym3", f"{c['game']}|easy", c["eval_eps"])))
    for fname, source in (("action_repeat_results", "port_action_repeat"),
                          ("action_repeat_results_rows_fixed", "port_action_repeat_clean")):
        for v in _load("results", f"{fname}.json").values():
            for r in v["runs"]:
                out.append(row(source, r["game"], f"k{r['k']}", r["seed"], r["stoch_unseen"],
                               ("ar", f"{r['game']}|k{r['k']}")))
    follow = _load("jax_port", "artifacts", "followup_cells.json")["cells"]
    for c in follow:
        if c["source"].startswith("port_hrl"):
            key = ("hrl", f"{c['game']}|{c['cfg']}")
        else:
            key = ("gym3", f"{c['game']}|easy", c["eps"])
        out.append(row(c["source"], c["game"], c["arm"], c["seed"], c["eval_unseen"], key))
    # the n=10 expansion of section 15.4.2: seeds 47-51 beside the same configurations' 42-46
    top = {c["cfg"] for c in follow if c["source"] == "port_top10_new"}
    for c in cells["main"]:
        if c["cfg"] in top:
            out.append(row("port_top10", c["game"], c["cfg"], c["seed"], c["eval_unseen"],
                           ("gym3", f"{c['game']}|easy", 100)))
    out += [dict(r, source="port_top10") for r in out if r["source"] == "port_top10_new"]
    out = [r for r in out if r["source"] != "port_top10_new"]
    for s, v in _load("jax_port", "dreams", "sweep_seeds.json").items():
        out.append(row("port_dreamer_symlog", "coinrun", "dreamer_symlog", s[1:], v["eval"]["mean"],
                       ("gym3", "coinrun|easy", v["eval"]["eps"])))
    for game in ("coinrun", "starpilot"):
        c = _load("jax_port", "artifacts", f"pa2_{game}_100k.json")
        out.append(row("port_pa2", game, "classic", c["seed"], c["eval_unseen"]["mean"],
                       ("gym3", f"{game}|easy", c["eval_unseen"]["eps"])))
    return out


def _hrl_cells(source=None):
    """(game, arm, seed) -> return: the published 100k grid, or one follow-up source."""
    if source is None:
        cells = _load("jax_port", "artifacts", "cells_summary.json")["hrl"]
    else:
        cells = [c for c in _load("jax_port", "artifacts", "followup_cells.json")["cells"] if c["source"] == source]
    return {(c["game"], c["cfg"], str(c["seed"])): c["eval_unseen"] for c in cells}


def hrl_clean_contrasts():
    """The port's HRL arms against `flat`, paired by seed, in the run with both 03/12/2026 fixes."""
    new = _hrl_cells("port_hrl_clean")
    return {f"{game}|{arm}_minus_flat": interval([new[(game, arm, s)] - new[(game, "flat", s)] for s in SEEDS])
            for game in ("jumper", "plunder") for arm in ("skip4", "hrl", "hrl_learned")}


def unwritten_row_effect():
    """Re-run minus published, paired by seed, for the cells whose only change is that the last update
    no longer includes the unwritten buffer row (GPU nondeterminism is in these differences too).
    The published `flat` cells changed program as well, so they are not listed."""
    out = {}
    for label, old_source, new_source in (("hrl_100k", None, "port_hrl_clean"),
                                          ("hrl_500k", "port_hrl_500k", "port_hrl_500k_clean")):
        old, new = _hrl_cells(old_source), _hrl_cells(new_source)
        for game, arm in sorted({(g, a) for g, a, _ in old if a != "flat"}):
            seeds = sorted(s for g, a, s in old if (g, a) == (game, arm))
            out[f"{label}|{game}|{arm}"] = interval([new[(game, arm, s)] - old[(game, arm, s)] for s in seeds])
    old, new = _load("results", "action_repeat_results.json"), _load("results", "action_repeat_results_rows_fixed.json")
    for key in sorted(old):
        before = {r["seed"]: r["stoch_unseen"] for r in old[key]["runs"]}
        after = {r["seed"]: r["stoch_unseen"] for r in new[key]["runs"]}
        out[f"action_repeat|{old[key]['game']}|k{old[key]['k']}"] = interval(
            [after[s] - before[s] for s in sorted(before)])
    return out


def beta0_rows():
    """The beta=0 control cells (10 episodes); only their group means are committed, so they are
    compared as means over seeds 42-46 against the 10-episode floor (no interval)."""
    out = {}
    floor = _load("jax_port", "artifacts", "random_floor_port.json")["gym3"]
    for k, g in _load("jax_port", "artifacts", "exploration_control_summary.json")["groups"].items():
        rnd = floor[f"{g['game']}|easy"]["10"]
        out[k] = {"beta0_mean": g["arm_beta_0"]["mean"], "random_mean": round(_mean([rnd[s] for s in SEEDS]), 3)}
    return out


# ---------------------------------------------------------------- SB3 tables
def _sb3(source, game, arm, seed, value, episodes, condition=None):
    return row(source, game, arm, seed, value, ("sb3", condition or f"{game}|easy", episodes))


def _split(name):
    head, seed = name.rsplit("_seed", 1)
    game, arm = head.split("_", 1)
    return game, arm, seed


def sb3_rows():
    out = []
    for name, v in _load("results", "eval100_results.json").items():
        game, arm, seed = _split(name)
        if game in SUITE_GAMES and "error" not in v:      # maze/heist: superseded by the re-measurement
            out.append(_sb3("sb3_suite_100eps", game, arm, seed, v["stoch_unseen"], 100))
    for fname, source in (("exploration_remeasure", "sb3_exploration_published"),
                          ("exploration_normalized", "sb3_exploration_scaled"),
                          ("exploration_nenv16", "sb3_exploration_nenv16")):
        d = _load("results", f"{fname}.json")
        for name, v in d["statistics_100eps"].items():
            game, arm = name.split("_", 1)
            if fname == "exploration_normalized" and arm == "ppo":
                continue                                  # the reused published control
            per = v.get("per_seed") or {str(c["seed"]): c["mean_reward_100eps"] for c in d["per_seed"][name]["cells"]}
            for seed, value in per.items():
                out.append(_sb3(source, game, arm, seed, value, 100))
    for name, v in _load("results", "hrl_results.json").items():
        game, arm, seed = _split(name)
        cond = f"{game}|{arm}" if arm in ("skip4", "hrl") else f"{game}|easy"
        out.append(_sb3("sb3_hrl", game, arm, seed, v["stoch_unseen"], v["n_unseen"], cond))
    for fname, source in (("algo_families_results", "sb3_algo"), ("lr_sensitivity_results", "sb3_algo_lr"),
                          ("budget_results", "sb3_budget")):
        for name, v in _load("results", f"{fname}.json").items():
            game, arm, seed = _split(name)
            out.append(_sb3(source, game, arm, seed, v["stoch_unseen"], v["n_unseen"]))
    # the responsive-recipe grids of sections 3.6.7, 3.6.8, 3.6.12-3.6.15 (10 episodes per cell)
    for pattern, source in (("suite_validity_nenv16_{g}.json", "sb3_nenv16_grid"),
                            ("suite_validity_nenv16_{g}_250k.json", "sb3_nenv16_250k"),
                            ("suite_validity_nenv16_{g}_500k.json", "sb3_nenv16_500k"),
                            ("suite_validity_nenv16_mlp_scaled_{g}.json", "sb3_nenv16_mlp_scaled"),
                            ("suite_validity_nenv16_vit_tokens_{g}.json", "sb3_nenv16_vit_tokens"),
                            ("suite_validity_nenv16_vae_clamped_{g}.json", "sb3_nenv16_vae_clamped")):
        for game in SUITE_GAMES:
            path = os.path.join(BASE, "results", pattern.format(g=game))
            if not os.path.exists(path):
                continue
            for name, v in _load("results", pattern.format(g=game))["arms"].items():
                if "return_10eps" in v:
                    arm, seed = name.split("@")
                    out.append(_sb3(source, game, arm, seed, v["return_10eps"], 10))
    # single-seed audits (sections 3.6.2 and 3.6.6)
    for fname, source in (("suite_validity_starpilot", "sb3_audit_1x256"),
                          ("suite_validity_bossfight", "sb3_audit_1x256"),
                          ("suite_validity_dodgeball", "sb3_audit_1x256"),
                          ("suite_validity_coinrun_control", "sb3_audit_1x256"),
                          ("suite_validity_starpilot_nenv16", "sb3_pilot_16x256")):
        d = _load("results", f"{fname}.json")
        game = d["_provenance"]["game"]
        for arm, v in d["arms"].items():
            if "return_10eps" in v:
                out.append(_sb3(source, game, arm, d["_provenance"]["seed"], v["return_10eps"], 10))
    # legacy 10-episode runs whose raw logs are gone (sections 3.1, 3.2)
    for name, values in _load("results", "legacy_records.json")["per_seed"].items():
        game, arm = name.split("_", 1)
        for seed, value in zip(SEEDS, values):
            out.append(_sb3(f"sb3_legacy_{game}", game, arm, seed, value, 10))
    out += hard_rows()
    offline = _load("results", "offline_rl_results.json")
    for arm, v in offline["models"].items():
        out.append(_sb3("sb3_offline", offline["game"], arm, "42", v["mean"], len(v["episodes"])))
    return out


def hard_rows():
    """Section 3.4: the per-seed table of section 7 is the only record of the `bossfight` hard run."""
    with open(os.path.join(BASE, "docs", "results-archive.md"), encoding="utf-8") as f:
        text = f.read()
    block = text[text.index("**Bossfight HARD 100k 5 Seeds**"):text.index("**Suite 100k 3 Games (11 configs")]
    out = []
    for m in re.finditer(r"^\| `(\w+)` \|((?: [\d.]+ \|){5})", block, re.M):
        for seed, value in zip(SEEDS, re.findall(r"[\d.]+", m.group(2))):
            out.append(_sb3("sb3_bossfight_hard", "bossfight", m.group(1), seed, float(value), 10,
                            "bossfight|hard"))
    return out


# ---------------------------------------------------------------- the comparison
def compare(rows, floor):
    groups = {}
    for r in rows:
        groups.setdefault(r["source"], {}).setdefault(r["game"], {}).setdefault(r["arm"], []).append(r)
    out = {}
    for source, games in sorted(groups.items()):
        for game, arms in sorted(games.items()):
            entry = {"arms": {}, "counts": {"above": 0, "at": 0, "below": 0, "one_seed": 0}}
            rnd_all = []
            for arm, rs in sorted(arms.items()):
                rnd = [floor.value(r["floor"], r["seed"]) for r in rs]
                rnd_all.append(_mean(rnd))
                diff = interval([r["value"] - x for r, x in zip(rs, rnd)])
                if diff["n"] < 2:
                    verdict = "one_seed"
                elif diff["excludes_zero"]:
                    verdict = "above" if diff["mean"] > 0 else "below"
                else:
                    verdict = "at"
                entry["counts"][verdict] += 1
                entry["arms"][arm] = {"mean": round(_mean([r["value"] for r in rs]), 4),
                                      "random": round(_mean(rnd), 4), "vs_random": diff, "verdict": verdict}
            entry["random"] = round(_mean(rnd_all), 4)
            out.setdefault(source, {})[game] = entry
    return out


def reproduces_section_181():
    """The seed-42 episodes of the new SB3 floor against results/random_baselines.json (50 episodes)."""
    old, new = _load("results", "random_baselines.json"), _load("results", "random_floor_sb3.json")
    return {g: new[f"{g}|easy"]["42"][:v["n_episodes"]] == v["episodes"]
            for g, v in old.items() if not g.startswith("_")}


def floor_table():
    port, sb3 = _load("jax_port", "artifacts", "random_floor_port.json"), _load("results", "random_floor_sb3.json")
    out = {"sb3_100eps": {k: round(_mean([_mean(v[s]) for s in SEEDS]), 3)
                          for k, v in sb3.items() if not k.startswith("_")},
           "sb3_10eps": {k: round(_mean([_mean(v[s][:10]) for s in SEEDS]), 3)
                         for k, v in sb3.items() if not k.startswith("_")},
           "sb3_30eps": {k: round(_mean([_mean(v[s][:30]) for s in SEEDS]), 3)
                         for k, v in sb3.items() if not k.startswith("_")},
           "gym3_100eps": {k: round(_mean([v["100"][s] for s in SEEDS]), 3) for k, v in port["gym3"].items()},
           "gym3_equal_quota": {k: round(_mean([v[s] for s in SEEDS]), 3) for k, v in port["equal_quota"].items()},
           "port_hrl": {k: round(_mean([v[s] for s in SEEDS]), 3) for k, v in port["hrl"].items()},
           "port_action_repeat": {k: round(_mean(list(v.values())), 3) for k, v in port["action_repeat"].items()}}
    return out


def build():
    rows = port_rows() + sb3_rows()
    groups = compare(rows, Floor())
    quota = compare([r for r in rows if r["floor"][0] == "gym3" and r["floor"][2] == 100], Floor(quota=True))
    changed = {f"{s}|{g}": {"first_completions": groups[s][g]["counts"], "equal_quota": e["counts"]}
               for s, games in quota.items() for g, e in games.items() if e["counts"] != groups[s][g]["counts"]}
    return {"_provenance": {"produced_by": "summarize_random_floor.py", "paired_by": "evaluation seed",
                            "interval": "95% t-interval over seeds of (arm - random), uncorrected",
                            "cells": len(rows)},
            "floor": floor_table(), "reproduces_section_18_1": reproduces_section_181(),
            "groups": groups, "equal_quota_sensitivity": changed, "beta0_control": beta0_rows(),
            "hrl_clean_contrasts": hrl_clean_contrasts(), "unwritten_row_effect": unwritten_row_effect()}


def extract_followup():
    """One-off: copy the evaluated follow-up cells of sections 15.4.1-15.4.3 out of the ignored
    run directories."""
    cells = []
    specs = (("port_probe_50k", os.path.join("results_grade", "probe_50k")),
             ("port_top10_new", os.path.join("results_followup", "top10", "main")),
             ("port_hrl_500k", os.path.join("results_followup", "hrl500k", "hrl")),
             ("port_hrl_clean", os.path.join("results_grade", "hrl_clean", "hrl")),
             ("port_hrl_500k_clean", os.path.join("results_followup", "hrl500k_clean", "hrl")))
    for source, rel in specs:
        for path in sorted(glob.glob(os.path.join(BASE, "jax_port", rel, "*__*.json"))):
            cfg, game, seed, budget = os.path.basename(path)[:-5].split("__")[:4]
            with open(path, encoding="utf-8") as f:
                cell = json.load(f)
            ev = cell["eval_unseen"]
            arm = f"{cfg}@{budget}" if source == "port_probe_50k" else cfg
            rec = {"source": source, "cfg": cfg, "arm": arm, "game": game,
                   "seed": int(seed.replace("seed", "")), "eps": ev["eps"], "eval_unseen": ev["mean"]}
            if source.endswith("_clean"):           # frames of the first rollout show the macro length
                rec.update(first_rollout_frames=cell["curve"][0]["frames"], frames=cell["frames"],
                           eval_unseen_det=cell["eval_unseen_det"]["mean"])
            cells.append(rec)
    if not cells:
        raise SystemExit("no follow-up run directories found; the committed file is left untouched")
    with open(FOLLOWUP, "w", encoding="utf-8") as f:
        json.dump({"_provenance": {"produced_by": "summarize_random_floor.py --extract-followup",
                                   "raw": "jax_port/results_grade/{probe_50k,hrl_clean}, jax_port/results_followup/"},
                   "cells": cells}, f, indent=1)
    print(f"extracted {len(cells)} cells -> {FOLLOWUP}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--extract-followup", action="store_true")
    a = ap.parse_args()
    if a.extract_followup:
        extract_followup()
        return 0
    new = json.loads(json.dumps(build()))       # tuples and keys as they come back from disk
    if a.check:
        try:
            old = _load("results", "random_floor_audit.json")
        except OSError:
            print("random_floor_audit.json missing")
            return 1
        if old != new:
            print("STALE: rerun summarize_random_floor.py")
            return 1
        print("random_floor_audit.json is current")
        return 0
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1, sort_keys=True)
    for source, games in new["groups"].items():
        for game, e in games.items():
            c = e["counts"]
            best = max(e["arms"].items(), key=lambda kv: kv[1]["mean"])
            print(f"{source:28s} {game:10s} random {e['random']:6.3f} | above {c['above']:2d} at {c['at']:2d} "
                  f"below {c['below']:2d} one-seed {c['one_seed']:2d} | best {best[0]} {best[1]['mean']:.3f}")
    print("reproduces 18.1:", new["reproduces_section_18_1"])
    print("equal-quota changes:", json.dumps(new["equal_quota_sensitivity"]))
    print("beta0:", new["beta0_control"])
    print("hrl, clean run:", json.dumps(new["hrl_clean_contrasts"]))
    for k, v in new["unwritten_row_effect"].items():
        print("row effect", k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
