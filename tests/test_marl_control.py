"""The MARL positive control (docs/jax-port.md section 15.6) and the artifact behind it.

Section 15.4.5 reported a 0.0 SMAX win-rate for every algorithm; the cause was the evaluation
adapter. These tests keep the correction honest in three ways: the return-derived bound that
refutes the old numbers is computed by one function and checked against the data, the re-run
cells never leave their bound, and every number section 15.6 prints is read back from
jax_port/artifacts/marl_control_grid.json instead of being trusted.
"""

import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jax_port.summarize_marl_control import win_bounds  # noqa: E402

GRID = os.path.join(ROOT, "jax_port", "artifacts", "marl_control_grid.json")
DOC = os.path.join(ROOT, "docs", "jax-port.md")


@pytest.fixture(scope="module")
def grid():
    with open(GRID, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def section():
    with open(DOC, encoding="utf-8") as f:
        text = f.read()
    start = text.index("### 15.6. MARL Under a Positive Control")
    return text[start:text.index("## 16. Process References")]


def test_win_bounds_follow_the_reward_structure():
    # damage <= 1 per episode, win bonus 1: R=0 -> no win possible; R=2 -> every episode a win.
    assert win_bounds(0.0) == (0.0, 0.0)
    assert win_bounds(2.0) == (1.0, 1.0)
    lo, hi = win_bounds(1.5)
    assert (lo, hi) == (0.5, 0.75)
    assert win_bounds(0.4) == (0.0, 0.2)


def test_published_ippo_recurrent_cells_could_not_have_a_zero_winrate(grid):
    """The refutation that needs no re-run: a return above 1 forces a win."""
    cells = [c for c in grid["smax_published"]["cells"] if c["algo"] == "ippo-recurrent"]
    assert len(cells) == 3
    for c in cells:
        assert c["eval_winrate"] == 0.0           # what the adapter printed
        assert c["eval_return"] > 1.0
        assert c["win_lo"] > 0.5                  # what the reward says


def test_every_published_smax_winrate_is_zero_by_the_adapter_defect(grid):
    cells = grid["smax_published"]["cells"]
    assert cells and all(c["eval_winrate"] == 0.0 for c in cells)


def test_rerun_winrates_stay_inside_their_return_bounds(grid):
    rer = grid["smax_rerun"]
    assert rer["cells"] and rer["all_inside_bounds"]
    for c in rer["cells"]:
        assert c["win_lo"] - 1e-9 <= c["eval_winrate"] <= c["win_hi"] + 1e-9, c["cell"]


def test_rerun_shows_the_on_policy_arms_winning(grid):
    by = grid["smax_rerun"]["by_algo_map"]
    for algo in ("ippo", "mappo", "tarmac", "cte"):
        assert by[f"{algo}|3m"]["mean_eval_winrate"] > 0.3, algo
    assert by["mapoca|3m"]["mean_eval_winrate"] < 0.05
    assert by["qmix|3m"]["mean_eval_winrate"] < 0.05


def test_control_outcomes_are_reported_as_measured(grid):
    pc = grid["positive_control"]["by_env_algo"]
    assert pc["overcooked:cramped_room|ippo"]["all_passed"] is True
    # the pre-registered MPE criterion was missed by IPPO and QMIX; VDN passed on one seed only
    assert pc["mpe_spread|ippo"]["passed"] == 0
    assert pc["mpe_spread|vdn"]["passed"] == 1
    assert pc["mpe_spread|qmix"]["passed"] == 0
    # QMIX diverged: far below random, not merely short of the bar
    assert pc["mpe_spread|qmix"]["mean_eval_return"] < 2 * pc["mpe_spread|qmix"]["mean_random_return"]


@pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "jax_port", "results_grade", "marl_control")),
                    reason="raw cells are not versioned (jax_port/results_grade/ is ignored); the artifact is checked wherever they exist")
def test_artifact_is_current():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "jax_port", "summarize_marl_control.py"),
                          "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def _fmt(x, nd=2):
    import math
    return f"{math.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd:.{nd}f}" if x >= 0 else "-" + f"{math.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd:.{nd}f}"


def test_section_156_prints_the_rerun_table_from_the_artifact(grid, section):
    by = grid["smax_rerun"]["by_algo_map"]
    for algo in ("tarmac", "mappo", "ippo", "cte", "vdn", "qmix", "mapoca"):
        row = by[f"{algo}|3m"]
        label = f"`{algo}` (original mixer)" if algo == "qmix" else f"`{algo}`"
        m = re.search(rf"\| {re.escape(label)} \| ([\d.]+) \| (?:\*\*)?([\d.]+)(?:\*\*)? \|", section)
        assert m, algo
        assert m.group(1) == _fmt(row["mean_eval_return"]), algo
        assert m.group(2) == _fmt(row["mean_eval_winrate"]), algo


def test_section_156_prints_the_control_returns_from_the_artifact(grid, section):
    pc = grid["positive_control"]["by_env_algo"]
    for key in ("mpe_spread|ippo", "mpe_spread|vdn", "mpe_spread|qmix",
                "overcooked:cramped_room|ippo"):
        vals = ", ".join(_fmt(v, 2 if key.startswith("mpe") else 1).replace("-", "−")
                         for v in pc[key]["eval_return"])
        assert vals in section, (key, vals)
    ref = grid["positive_control"]["scripted_reference_mpe"]
    assert _fmt(abs(ref["assignment"]["mean_return"])) in section
    assert _fmt(abs(ref["nearest"]["mean_return"])) in section


def test_retraction_and_open_defects_are_stated(section):
    assert "0.0` by construction" in section
    assert "missed the criterion fixed in advance" in section
    assert "post-hoc" in section
    assert "QMIX diverged because its mixer amplifies the bootstrapped target" in section
    assert "No statement about MA-POCA itself follows" in section


def test_section_1545_carries_its_retraction():
    with open(DOC, encoding="utf-8") as f:
        text = f.read()
    a = text.index("#### 15.4.5.")
    b = text.index("#### 15.4.6.")
    sec = text[a:b]
    assert "RETRACTION (02/12/2026)" in sec
    assert "withdrawn 02/12/2026" in sec
    # the sentence that called the question settled must not survive unqualified
    assert "This settles the methodological integrity" not in sec


def test_qmix_diagnosis_supports_the_gain_story(grid):
    d = grid["qmix_diagnosis"]
    on, off = d["online_mpe_200k_steps"], d["offline_frozen_data_20k_grad_steps"]
    original = [k for k in on if k.startswith("qmix_") and "bounded" not in k]
    assert len(original) == 11 and all(on[k]["diverged"] for k in original)
    assert not on["vdn_base"]["diverged"] and not on["qmix_bounded_skip05"]["diverged"]
    assert max(on[k]["last"]["q_tot_absmax"] for k in original) < 2e11
    assert min(on[k]["last"]["q_tot_absmax"] for k in original) > 6e3
    # the scale of Q_tot at the first log row, against the largest per-agent Q, is the gain at initialisation
    first = on["qmix_base"]["first"]
    assert first["q_tot_mean"] > 10 and first["q_agent_absmax"] < 3
    # offline: the update alone diverges, a pure regression (gamma 0) and a gain cap do not
    assert off["qmix"]["diverged"] and off["qmix"]["last"]["mixer_gain"] > 100
    assert not off["qmix_gamma0"]["diverged"]
    assert not off["qmix_gaincap1"]["diverged"] and not off["qmix_gaincap3"]["diverged"]
    assert off["qmix_online_target_mixer"]["diverged"]
    # the bounded mixer alone can go dead; the skip weight keeps a gain of at least skip * agents
    assert off["qmix_bounded"]["last"]["mixer_gain"] < 0.01
    assert off["qmix_bounded_skip05"]["last"]["mixer_gain"] >= 1.5 - 1e-6


def test_bounded_qmix_control_and_smax_rerun_are_reported_as_measured(grid):
    c = grid["positive_control_qmix_bounded"]["by_env_algo"]["mpe_spread|qmix"]
    assert c["passed"] == 1 and c["cells"] == 3 and c["mean_eval_return"] > -21
    s = grid["smax_rerun_qmix_bounded"]
    assert s["by_algo_map"]["qmix-bounded|3m"]["mean_eval_winrate"] < 0.05
    assert all(r["inside_bounds"] for r in s["cells"])


def test_mapoca_variants_in_the_prose_match_the_artifact(grid, section):
    m = grid["mapoca_diagnosis"]
    assert len(m) == 14
    biased = [m[k] for k in ("mpe_base", "mpe_norm", "mpe_detach", "mpe_detach_norm")]
    assert all(r["train_return_mean"] < -60 for r in biased)           # worse than random (-27.3)
    unbiased = [m[k] for k in ("mpe_mc", "mpe_mc_norm")]
    assert all(-32 < r["train_return_mean"] < -24 for r in unbiased)   # no collapse, no learning
    assert all(m[k]["eval_return"] < 0.5 for k in m if m[k]["env"] == "3m")
    assert "−64 against −27.3" in section and "MPE training return −29.9, and −25.9" in section
