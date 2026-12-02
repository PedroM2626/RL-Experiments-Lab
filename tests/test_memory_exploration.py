"""The Procgen `memory` and `exploration` experiments (docs/jax-port.md sections 15.7, 15.8).

Three things can go wrong silently here, and each has a test: the level kwargs (procgen aborts the
whole process if `exploration` mode is given `num_levels`), the paired-by-seed arithmetic the
interaction contrast rests on, and prose that quotes numbers the artifact does not contain.
"""

import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jax_port.procgen_kwargs import check_game, level_kwargs  # noqa: E402
from jax_port.summarize_memory_exploration import interval, paired  # noqa: E402

GRID = os.path.join(ROOT, "jax_port", "memory_exploration_grid.json")
DOC = os.path.join(ROOT, "docs", "jax-port.md")


@pytest.fixture(scope="module")
def grid():
    with open(GRID, encoding="utf-8") as f:
        return json.load(f)


def _section(title, nxt):
    with open(DOC, encoding="utf-8") as f:
        text = f.read()
    a = text.index(title)
    return text[a:text.index(nxt, a)]


def test_exploration_mode_gets_no_level_kwargs():
    assert level_kwargs("exploration", 200) == {}
    assert level_kwargs("easy", 200) == {"num_levels": 200}
    assert level_kwargs("memory", 0) == {"num_levels": 0}


def test_games_without_the_mode_fail_with_a_message_not_an_abort():
    check_game("maze", "memory")
    check_game("maze", "exploration")
    with pytest.raises(ValueError):
        check_game("starpilot", "memory")
    with pytest.raises(ValueError):
        check_game("starpilot", "exploration")


def test_paired_contrast_pairs_by_seed_and_ignores_unmatched_seeds():
    rows = [{"game": "g", "cfg": "classic", "seed": s, "eval": v} for s, v in [(1, 1.0), (2, 2.0), (3, 9.0)]]
    rows += [{"game": "g", "cfg": "a", "seed": s, "eval": v} for s, v in [(1, 2.0), (2, 2.5)]]
    assert paired(rows, "classic", "g", "a") == {1: 1.0, 2: 0.5}


def test_interval_uses_the_t_quantile_and_flags_zero():
    iv = interval([1.0, 1.0, 1.0, 1.0, 1.0])
    assert iv["mean"] == 1.0 and iv["excludes_zero"] is True
    iv = interval([1.0, -1.0, 0.5, -0.5, 0.0])
    assert iv["excludes_zero"] is False
    # t_{4}(0.975) = 2.776, se = sqrt(0.625/4)/sqrt(5) ... checked against the closed form
    sd = (sum(x * x for x in [1.0, -1.0, 0.5, -0.5, 0.0]) / 4) ** 0.5
    assert iv["ci95"][1] == pytest.approx(2.776 * sd / 5 ** 0.5, abs=1e-3)
    assert interval([0.3])["n"] == 1 and "ci95" not in interval([0.3])


@pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "jax_port", "results_grade", "memory")),
                    reason="raw cells are not versioned (jax_port/results_grade/ is ignored); the artifact is checked wherever they exist")
def test_artifact_is_current():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "jax_port", "summarize_memory_exploration.py"),
                          "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_memory_grids_are_complete_and_matched(grid):
    c = grid["memory"]["cells"]
    assert c["memory"] == 75 and c["easy"] == 75          # 5 arms x 3 games x 5 seeds
    assert all(v["n"] == 5 for v in grid["memory"]["memory"].values())
    assert all(v["n"] == 5 for v in grid["memory"]["easy"].values())


def test_memory_mode_is_harder_for_the_stateless_baseline(grid):
    for g in ("maze", "heist", "jumper"):
        assert grid["memory"]["memory"][f"{g}|classic"]["eval_mean"] < grid["memory"]["easy"][f"{g}|classic"]["eval_mean"]


def test_the_memory_claims_in_the_prose_hold_in_the_artifact(grid):
    ct = grid["memory"]["contrasts"]
    assert len(ct) == 12
    mem = [v["vs_classic_memory"] for v in ct.values()]
    assert not any(m["excludes_zero"] and m["mean"] > 0 for m in mem)   # none significantly positive
    assert sum(1 for m in mem if m["excludes_zero"] and m["mean"] < 0) == 2
    inter = [v["interaction_memory_minus_easy"] for v in ct.values()]
    assert not any(i["excludes_zero"] for i in inter)
    assert sum(1 for i in inter if i["mean"] < 0) == 9


def test_exploration_mode_is_a_floor_and_says_so(grid):
    ex = grid["exploration"]
    assert ex["cells"]["exploration_mode"] == 60
    assert all(v["eval_mean"] == 0.0 for v in ex["table"].values())
    assert all(c["vs_ppo"]["mean"] == 0.0 and c["vs_ppo"]["ci95"] == [0.0, 0.0]
               for c in ex["contrasts"].values())
    assert len(ex["contrasts"]) == 9
    assert "ONE level" in ex["note"]
    sec = _section("### 15.8.", "## 16.")
    assert "floor effect" in sec and "stopped after 18 of its 45 cells" in sec.replace("**", "")
    assert ex["cells"]["control"] == 18


def test_section_157_numbers_match_the_artifact(grid):
    sec = _section("### 15.7.", "### 15.8.")
    for g in ("maze", "heist", "jumper"):
        m = grid["memory"]["memory"][f"{g}|classic"]["eval_mean"]
        e = grid["memory"]["easy"][f"{g}|classic"]["eval_mean"]
        assert re.search(rf"\| `{g}` \| {m:.2f} / {e:.2f} \|", sec), g
    ct = grid["memory"]["contrasts"]
    j = ct["jumper|recurrent_lstm"]["vs_classic_memory"]
    assert f"{j['mean']:.2f}".replace("-", "−") in sec
    assert f"{j['ci95'][0]:.2f}".replace("-", "−") in sec
