"""The random-policy floor audit (results/random_floor_audit.json) and the corrections it carries.

Every comparison number the dated "floor" notes print is read back from the artifact, and the
retractions are asserted against the verdicts they rest on, so neither can drift from the other.
All inputs are committed, so the artifact is rebuilt and compared here, CI included.
"""
import json
import os
import subprocess
import sys

import pytest

from core.docs_text import read_docs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def _text(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def audit():
    return _load("results", "random_floor_audit.json")


def n2(x):
    """Two decimals as the prose prints them, with a typographic minus."""
    return f"{x:.2f}".replace("-", "−")


def signed(x):
    return ("+" if x >= 0 else "−") + f"{abs(x):.2f}"


def diff(audit, source, game, arm):
    d = audit["groups"][source][game]["arms"][arm]["vs_random"]
    return f"{signed(d['mean'])} [{n2(d['ci95'][0])}, {n2(d['ci95'][1])}]"


def verdict(audit, source, game, arm):
    return audit["groups"][source][game]["arms"][arm]["verdict"]


def arms_with(audit, source, game, what):
    return {a for a, v in audit["groups"][source][game]["arms"].items() if v["verdict"] == what}


def test_artifact_is_current():
    out = subprocess.run([sys.executable, "-m", "analysis.summarize_random_floor", "--check"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr


def test_new_sb3_floor_reproduces_the_published_anchors(audit):
    assert audit["reproduces_section_18_1"] and all(audit["reproduces_section_18_1"].values())
    floor = _load("results", "random_floor_sb3.json")
    conditions = [k for k in floor if not k.startswith("_")]
    assert len(conditions) == 13
    for c in conditions:
        assert sorted(floor[c]) == ["42", "43", "44", "45", "46"], c
        assert all(len(v) == 100 for v in floor[c].values()), c
    docs = read_docs()
    f = audit["floor"]["sb3_100eps"]
    for game in ("bossfight", "starpilot", "dodgeball", "maze", "heist"):
        assert f"`{game}` {f[f'{game}|easy']:.2f}" in docs, game


def test_hrl_retraction_table_matches_the_artifact(audit):
    sec = _text("docs", "independent-benchmarks.md")
    for arm in ("flat", "skip4", "hrl", "hrl_learned"):
        j = audit["groups"]["sb3_hrl"]["jumper"]["arms"][arm]
        p = audit["groups"]["sb3_hrl"]["plunder"]["arms"][arm]
        line = (f"| `{arm}` | {n2(j['mean'])} / {n2(j['random'])} | {diff(audit, 'sb3_hrl', 'jumper', arm)} "
                f"| {n2(p['mean'])} / {n2(p['random'])} | {diff(audit, 'sb3_hrl', 'plunder', arm)} |")
        assert line in sec, line
    # what the retraction claims
    assert not arms_with(audit, "sb3_hrl", "jumper", "above")
    assert verdict(audit, "sb3_hrl", "jumper", "flat") == "below"
    assert arms_with(audit, "sb3_hrl", "plunder", "above") == {"skip4"}
    assert verdict(audit, "sb3_hrl", "plunder", "hrl_learned") == "at"
    assert "findings 1–3 above are withdrawn" in sec
    assert "The published conclusion is retracted" in _text("README.md")


def test_value_versus_policy_note(audit):
    sec = _text("docs", "independent-benchmarks.md")
    for source, game, arm in (("sb3_algo", "starpilot", "ppo"), ("sb3_algo", "starpilot", "a2c"),
                              ("sb3_algo", "starpilot", "dqn"), ("sb3_algo", "starpilot", "qrdqn"),
                              ("sb3_algo", "dodgeball", "dqn"),
                              ("sb3_algo_lr", "starpilot", "dqn_lr3e-4"),
                              ("sb3_algo_lr", "starpilot", "qrdqn_lr3e-4")):
        assert diff(audit, source, game, arm) in sec, (source, game, arm)
    assert arms_with(audit, "sb3_algo", "starpilot", "above") == {"ppo", "a2c"}
    assert not arms_with(audit, "sb3_algo", "dodgeball", "above")
    assert not arms_with(audit, "sb3_algo", "bossfight", "above")
    assert not arms_with(audit, "sb3_algo", "bossfight", "below")
    f = audit["floor"]["sb3_100eps"]
    family = sum(f[f"{g}|easy"] for g in ("starpilot", "dodgeball", "bossfight")) / 3
    assert f"random policy's `{family:.2f}`" in sec


def test_action_repeat_retraction(audit):
    sec = _text("docs", "independent-benchmarks.md")
    f = audit["floor"]["port_action_repeat"]
    for game in ("jumper", "plunder"):
        assert " / ".join(f"{f[f'{game}|k{k}']:.2f}" for k in (1, 2, 4, 8)) in sec, game
    assert not arms_with(audit, "port_action_repeat", "jumper", "above")
    assert arms_with(audit, "port_action_repeat", "plunder", "above") == {"k4"}
    assert diff(audit, "port_action_repeat", "plunder", "k4") in sec


def test_return_table_summary_matches_the_artifact(audit):
    sec = _text("docs", "results-archive.md")
    f100, f10 = audit["floor"]["sb3_100eps"], audit["floor"]["sb3_10eps"]
    rows = []
    for game in ("starpilot", "dodgeball", "bossfight"):
        rows.append(("§3.12, 100 eps", f"`{game}`", f100[f"{game}|easy"], "sb3_suite_100eps", game))
    for game in ("maze", "heist"):
        rows.append(("§3.12, 100 eps", f"`{game}`", f100[f"{game}|easy"], "sb3_exploration_published", game))
    rows += [("§3.1, 10 eps", "`coinrun`", f10["coinrun|easy"], "sb3_legacy_coinrun", "coinrun"),
             ("§3.2, 10 eps", "`bossfight`", f10["bossfight|easy"], "sb3_legacy_bossfight", "bossfight"),
             ("§3.4, 10 eps", "`bossfight` hard", f10["bossfight|hard"], "sb3_bossfight_hard", "bossfight")]
    for table, label, rnd, source, game in rows:
        c = audit["groups"][source][game]["counts"]
        line = f"| {table} | {label} ({rnd:.2f}) | {c['above']} | {c['at']} | {c['below']} |"
        assert line in sec, line
    f30 = audit["floor"]["sb3_30eps"]
    assert f"`maze` {f30['maze|easy']:.2f} and `heist` {f30['heist|easy']:.2f}" in sec
    assert verdict(audit, "sb3_suite_100eps", "dodgeball", "cnn_classic") == "above"
    budget = audit["groups"]["sb3_budget"]
    for game in ("starpilot", "dodgeball"):
        assert budget[game]["counts"]["above"] == 3
        assert verdict(audit, "sb3_budget", game, "resnet18_b500k") == "at"


def test_exploration_and_grid_notes_in_the_diagnostic_arc(audit):
    sec = _text("docs", "diagnostic-arc.md")
    for game in ("maze", "heist"):
        assert audit["groups"]["sb3_exploration_published"][game]["counts"]["below"] == 4
    assert arms_with(audit, "sb3_exploration_scaled", "maze", "above") == {"rnd"}
    assert audit["groups"]["sb3_exploration_scaled"]["heist"]["counts"]["at"] == 3
    assert arms_with(audit, "sb3_exploration_nenv16", "heist", "below") == {"ppo", "rnd"}
    assert arms_with(audit, "sb3_exploration_nenv16", "maze", "above") == {"ngu"}
    for source, game, arm in (("sb3_exploration_scaled", "maze", "rnd"),
                              ("sb3_exploration_nenv16", "heist", "ppo"),
                              ("sb3_exploration_nenv16", "heist", "rnd"),
                              ("sb3_exploration_nenv16", "maze", "ngu"),
                              ("sb3_nenv16_500k", "bossfight", "cbam")):
        assert diff(audit, source, game, arm) in sec, (source, game, arm)
    grid = audit["groups"]["sb3_nenv16_grid"]
    assert [grid[g]["counts"]["above"] for g in ("starpilot", "dodgeball", "bossfight")] == [10, 4, 0]
    assert arms_with(audit, "sb3_nenv16_grid", "dodgeball", "above") == {"vit", "impoola", "c_aug_crop", "spatial"}
    f = audit["floor"]["sb3_10eps"]
    assert (f"`starpilot` {f['starpilot|easy']:.2f}, `dodgeball` {f['dodgeball|easy']:.2f} and "
            f"`bossfight` {f['bossfight|easy']:.2f}") in sec
    assert arms_with(audit, "sb3_nenv16_250k", "dodgeball", "above") == {"cbam"}
    assert audit["groups"]["sb3_nenv16_250k"]["starpilot"]["counts"]["above"] == 4
    assert audit["groups"]["sb3_nenv16_500k"]["starpilot"]["counts"]["above"] == 4
    assert audit["groups"]["sb3_nenv16_500k"]["dodgeball"]["counts"]["above"] == 0
    assert arms_with(audit, "sb3_nenv16_500k", "bossfight", "above") == {"cbam"}


def test_offline_note(audit):
    assert audit["groups"]["sb3_offline"]["bossfight"]["random"] == 0.0
    dt = _load("results", "offline_rl_results.json")["models"]["dt"]
    assert sorted(x for x in dt["episodes"] if x) == [1.0, 11.0] and dt["ci95"][0] < 0 < dt["ci95"][1]
    assert "2 of its 20 episodes" in _text("docs", "offline-rl-and-roadmap.md")


def test_port_suite_table_matches_the_artifact(audit):
    sec = _text("docs", "jax-port.md")
    sources = (("`main`", "port_main"), ("`algo`", "port_algo"), ("`aux`", "port_aux"), ("`gnn`", "port_gnn"),
               ("`spr`", "port_spr"), ("`budget`", "port_budget"), ("n=10 top cluster", "port_top10"))
    for label, source in sources:
        cells = []
        for game in ("starpilot", "dodgeball", "bossfight"):
            g = audit["groups"][source].get(game)
            cells.append(f"{g['counts']['above']} / {len(g['arms'])}" if g else "not run")
        line = f"| {label} | " + " | ".join(cells) + " |"
        assert line in sec, line
    hard = audit["groups"]["port_hard"]["bossfight"]
    assert hard["counts"]["above"] == 0 and f"0 of {len(hard['arms'])}" in sec
    assert arms_with(audit, "port_top10", "bossfight", "above") == {"impoola", "spatial"}
    f = audit["floor"]["gym3_100eps"]
    for key, label in (("bossfight|easy", "`bossfight`"), ("starpilot|easy", "`starpilot`"),
                       ("dodgeball|easy", "`dodgeball`"), ("maze|easy", "`maze`"), ("heist|easy", "`heist`"),
                       ("coinrun|easy", "`coinrun`")):
        assert f"{label} {f[key]:.2f}" in sec, key


def test_port_corrections(audit):
    sec = _text("docs", "jax-port.md")
    for game in ("starpilot", "dodgeball"):
        assert arms_with(audit, "port_algo", game, "above") == {"ppo", "a2c"}
    assert not arms_with(audit, "port_algo", "bossfight", "above")
    assert arms_with(audit, "port_exploration", "heist", "below") == {"icm", "rnd", "ngu"}
    assert arms_with(audit, "port_exploration", "maze", "above") == {"ppo"}
    assert diff(audit, "port_exploration", "maze", "ppo") in sec
    assert arms_with(audit, "port_pilot", "coinrun", "above") == {"classic", "cbam", "spatial"}
    assert not arms_with(audit, "port_hrl", "jumper", "above")
    assert arms_with(audit, "port_hrl", "plunder", "above") == {"flat_published", "skip4"}
    assert verdict(audit, "port_hrl_500k", "plunder", "hrl_learned") == "at"
    assert diff(audit, "port_hrl_500k", "plunder", "hrl_learned") in sec
    assert verdict(audit, "port_dreamer_symlog", "coinrun", "dreamer_symlog") == "at"
    assert not arms_with(audit, "port_probe_50k", "coinrun", "above")
    assert arms_with(audit, "port_probe_50k", "starpilot", "above") == {"classic@50k"}
    resp = audit["groups"]["port_main_response"]
    assert [resp[g]["counts"]["above"] for g in ("dodgeball", "starpilot", "bossfight")] == [16, 15, 0]
    assert arms_with(audit, "port_main_response", "starpilot", "at") == {"vit"}


def test_equal_quota_sensitivity_moves_nothing_into_above(audit):
    changed = audit["equal_quota_sensitivity"]
    for key, c in changed.items():
        assert c["equal_quota"]["above"] <= c["first_completions"]["above"], key
    lost = {k for k, c in changed.items() if c["equal_quota"]["above"] < c["first_completions"]["above"]}
    assert lost == {"port_aux|dodgeball", "port_main_response|dodgeball", "port_top10|bossfight"}


def test_published_port_flat_ran_as_skip4_and_the_rerun_does_not(audit):
    """The first defect and its fix: the first rollout of a re-run `flat` cell is 64 x 128 frames."""
    src = _text("jax_port", "train_hrl.py")
    assert "FIXED 03/12/2026" in src and 'return 1 if arm == "flat" else DUR' in src
    cells = [c for c in _load("jax_port", "artifacts", "followup_cells.json")["cells"] if c["source"].endswith("_clean")]
    assert len(cells) == 46
    for c in cells:
        assert c["first_rollout_frames"] == 64 * 128 * (1 if c["cfg"] == "flat" else 4), c
    f = audit["floor"]
    for game in ("jumper", "plunder"):
        assert f["port_hrl"][f"{game}|flat"] == f["gym3_100eps"][f"{game}|easy"] != f["port_hrl"][f"{game}|skip4"]
    assert "**every published `flat` cell ran the `skip4` program**" in _text("docs", "jax-port.md")


def _fmt(d):
    return f"{signed(d['mean'])} [{n2(d['ci95'][0])}, {n2(d['ci95'][1])}]"


def test_hrl_rerun_tables_match_the_artifact(audit):
    sec = _text("docs", "jax-port.md")
    for game in ("jumper", "plunder"):
        for arm in ("flat", "skip4", "hrl", "hrl_learned"):
            v = audit["groups"]["port_hrl_clean"][game]["arms"][arm]
            line = (f"| `{game}` | `{arm}` | {n2(v['mean'])} | {n2(v['random'])} | "
                    f"{diff(audit, 'port_hrl_clean', game, arm)} |")
            assert line in sec, line
    con = audit["hrl_clean_contrasts"]
    for arm in ("skip4", "hrl", "hrl_learned"):
        line = (f"| `{arm}` − `flat` | {_fmt(con[f'jumper|{arm}_minus_flat'])} | "
                f"{_fmt(con[f'plunder|{arm}_minus_flat'])} |")
        assert line in sec, line
    assert not arms_with(audit, "port_hrl_clean", "jumper", "above")
    assert arms_with(audit, "port_hrl_clean", "plunder", "above") == {"skip4"}
    assert con["jumper|hrl_minus_flat"]["mean"] > 0 and con["jumper|hrl_minus_flat"]["excludes_zero"]
    for arm in ("skip4", "hrl"):
        d = con[f"plunder|{arm}_minus_flat"]
        assert d["mean"] < 0 and d["excludes_zero"], arm
    plunder = audit["groups"]["port_hrl_clean"]["plunder"]["arms"]
    assert plunder["flat"]["mean"] > plunder["hrl_learned"]["mean"]
    assert verdict(audit, "port_hrl_500k_clean", "plunder", "hrl_learned") == "below"
    assert verdict(audit, "port_hrl_500k_clean", "plunder", "hrl") == "at"
    assert diff(audit, "port_hrl_500k_clean", "plunder", "hrl_learned") in sec
    hrl_effects = {k: v for k, v in audit["unwritten_row_effect"].items() if k.startswith("hrl_")}
    assert len(hrl_effects) == 8 and not any(v["excludes_zero"] for v in hrl_effects.values())


def test_k8_collapse_was_the_unwritten_row(audit):
    sec = _text("docs", "independent-benchmarks.md")
    published = _load("results", "action_repeat_results.json")
    rerun = _load("results", "action_repeat_results_rows_fixed.json")

    def same_both_ways(results):
        return {(v["game"], r["seed"]) for v in results.values() if v["k"] == 8
                for r in v["runs"] if r["stoch_unseen"] == r["det_unseen"]}

    assert len(same_both_ways(published)) == 4 and not same_both_ways(rerun)
    diag = _load("jax_port", "artifacts", "unwritten_row_diagnosis.json")["runs"]
    assert len(diag) == 6
    bad = [r for r in diag if r["nonfinite_params"]]
    assert len(bad) == 2 and f"in {len(bad)} of them" in sec
    for r in diag:
        # parameters are lost exactly when the row carried a non-finite reward, and then all of them
        assert bool(r["nonfinite_params"]) == bool(r["row_reward_nonfinite"]), r
    for r in bad:
        assert r["nonfinite_params"] == r["params"]
        old = next(x for x in published[f"{r['game']}_k8"]["runs"] if x["seed"] == r["seed"])
        assert abs(old["stoch_unseen"] - r["stoch_unseen"]) < 1e-3, r
        assert abs(old["det_unseen"] - r["det_unseen"]) < 1e-3, r
    for game in ("jumper", "plunder"):
        arms = audit["groups"]["port_action_repeat_clean"][game]["arms"]
        for label, key in (("re-run", "mean"), ("random", "random")):
            line = f"| `{game}`, {label} | " + " | ".join(n2(arms[f"k{k}"][key]) for k in (1, 2, 4, 8)) + " |"
            assert line in sec, line
        assert not arms_with(audit, "port_action_repeat_clean", game, "above")
    assert diff(audit, "port_action_repeat_clean", "plunder", "k4") in sec
