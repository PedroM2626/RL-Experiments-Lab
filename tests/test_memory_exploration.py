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

GRID = os.path.join(ROOT, "jax_port", "artifacts", "memory_exploration_grid.json")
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


@pytest.mark.skipif(not all(os.path.isdir(os.path.join(ROOT, "jax_port", "results_grade", d))
                            for d in ("memory", "temporal", "temporal_hard")),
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


def test_the_drop_from_easy_to_memory_happens_to_the_random_policy_too(grid):
    """Why the 02/12 reading "memory mode is harder for everyone" was withdrawn."""
    for g in ("maze", "heist", "jumper"):
        m = grid["memory"]
        assert m["memory"][f"{g}|classic"]["eval_mean"] < m["easy"][f"{g}|classic"]["eval_mean"]
        assert m["random"][g]["memory"] < m["random"][g]["easy"]
    assert "That reading is withdrawn" in _section("### 15.7.", "### 15.8.")


def _above(block, mode):
    out = {}
    for k, v in block["vs_random"][mode].items():
        g, c = k.split("|")
        out.setdefault(g, set())
        if v["excludes_zero"] and v["mean"] > 0:
            out[g].add(c)
    return out


def test_the_random_floor_decides_which_games_can_answer(grid):
    arms = _above(grid["memory"], "memory") | _above(grid["memory_more"], "memory")
    assert arms["heist"] == arms["jumper"] == arms["caveflyer"] == set()
    assert arms["maze"] == {"classic", "gru_stack4"}
    assert arms["dodgeball"] == {"classic", "gru_stack4", "recurrent_lstm", "recurrent_s5"}
    assert arms["miner"] == {"classic", "gru_stack4", "recurrent_lstm"}
    easy = _above(grid["memory_more"], "easy")
    assert easy["miner"] == set()       # the control of the miner interaction is at the floor
    with open(os.path.join(ROOT, "jax_port", "artifacts", "memory_random_check.json"), encoding="utf-8") as f:
        rc = json.load(f)
    assert (rc["num_envs"], rc["eval_eps"]) == (8, 100)       # the protocol of the grid cells


def test_the_floor_does_not_hinge_on_which_episodes_finish_first(grid):
    with open(os.path.join(ROOT, "jax_port", "artifacts", "memory_random_check.json"), encoding="utf-8") as f:
        rc = json.load(f)
    quota = rc["result_equal_quota_40_per_env"]
    mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
    gaps = [abs(mean(quota[g][m]) - mean(rc["result"][g][m])) for g in quota for m in quota[g]]
    assert len(gaps) == 13 and max(gaps) <= 0.3
    for blk in ("memory", "memory_more"):
        for g, arms in _above(grid[blk], "memory").items():
            best = max(v["eval_mean"] for k, v in grid[blk]["memory"].items() if k.startswith(g + "|"))
            floor = mean(quota[g]["memory"])
            if arms:
                assert best > floor + 0.3, g      # the games that can answer still clear the other floor
            else:
                assert best < floor + 0.3, g
    assert f"{mean(quota['heist']['hard']):.2f}" in _section("#### 15.4.7.", "#### 15.4.8.")


def test_section_157_table_covers_six_games(grid):
    sec = _section("### 15.7.", "### 15.8.")
    for blk in ("memory", "memory_more"):
        b = grid[blk]
        assert b["cells"] == {"memory": 75, "easy": 75}
        for g, rnd in b["random"].items():
            row = (rf"\| `{g}` \| {b['memory'][f'{g}|classic']['eval_mean']:.2f} / "
                   rf"{b['easy'][f'{g}|classic']['eval_mean']:.2f} \| {rnd['memory']:.2f} / {rnd['easy']:.2f} \| "
                   rf"{len(_above(b, 'memory')[g])}\b")
            assert re.search(row, sec), g


def test_no_memory_arm_beats_classic_on_any_of_the_six_games(grid):
    ct = grid["memory"]["contrasts"] | grid["memory_more"]["contrasts"]
    assert len(ct) == 24
    mem = {k: v["vs_classic_memory"] for k, v in ct.items()}
    assert not any(m["excludes_zero"] and m["mean"] > 0 for m in mem.values())
    neg = {k for k, m in mem.items() if m["excludes_zero"] and m["mean"] < 0}
    assert len(neg) == 6 and sum(k.startswith("miner|") for k in neg) == 4
    inter = {k for k, v in ct.items() if v["interaction_memory_minus_easy"]["excludes_zero"]}
    assert inter == {k for k in ct if k.startswith("miner|")}
    sec = _section("### 15.7.", "### 15.8.")
    for k in neg:
        m = mem[k]
        text = f"{m['mean']:.2f} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]".replace("-", "\u2212")
        assert text in sec, (k, text)


def test_the_1m_follow_up_is_reported_as_measured(grid):
    b = grid["memory_long"]
    assert b["cells"] == {"memory": 18, "easy": 18}
    assert not any(v["excludes_zero"] for v in b["vs_random"]["memory"].values())
    sig = [k for k, v in b["contrasts"].items() if v["vs_classic_memory"]["excludes_zero"]]
    assert sig == ["heist|recurrent_lstm"]
    heist = b["random"]["heist"]["memory"]
    assert all(b["memory"][f"heist|{c}"]["eval_mean"] < heist for c in ("classic", "recurrent_lstm"))
    assert not any(v["interaction_memory_minus_easy"]["excludes_zero"] for v in b["contrasts"].values())
    assert all(b["memory"][f"{g}|recurrent_lstm"]["responsive_cells"] == 3 for g in ("maze", "heist", "jumper"))
    sec = _section("### 15.7.", "### 15.8.")
    for g in ("maze", "heist", "jumper"):
        pair = " / ".join(f"{b['memory'][f'{g}|{c}']['eval_mean']:.2f}" for c in ("classic", "recurrent_lstm"))
        assert f"{pair} on `{g}`" in sec, g


def test_temporal_grids_against_the_random_floor(grid):
    t, hard = grid["temporal_floor"]["temporal"], grid["temporal_floor"]["temporal_hard"]

    def split(game):
        sig = [(c, v["vs_random"]["mean"]) for c, v in game["arms"].items() if v["vs_random"]["excludes_zero"]]
        return {c for c, m in sig if m > 0}, {c for c, m in sig if m < 0}

    assert split(t["heist"]) == (set(), {"gru", "lstm", "transformer_xl"})
    assert split(t["jumper"]) == (set(), {"transformer"})
    assert split(t["maze"]) == ({"cnn1d", "lstm", "tcn"}, {"transformer"})
    assert all(v["eval_mean"] < hard["heist"]["random"] for v in hard["heist"]["arms"].values())
    assert split(hard["heist"]) == (set(), {"cnn1d", "gru", "lstm", "mlp", "transformer", "transformer_xl"})
    assert split(hard["bossfight"]) == ({"cnn1d", "s5"}, set())
    s46 = _section("#### 15.4.6.", "#### 15.4.7.")
    for g, v in t.items():
        assert f"{v['random']:.2f}" in s46, g
    assert f"{hard['heist']['random']:.2f}" in _section("#### 15.4.7.", "#### 15.4.8.")


def test_single_frame_benches_do_not_clear_the_random_policy(grid):
    f = grid["single_frame_floor"]
    cave = f["caveflyer"]
    assert not any(v["vs_random"]["excludes_zero"] for v in cave["arms"].values())
    assert cave["arms"]["classic"]["eval_mean"] < cave["random"]
    star = f["starpilot"]["arms"]
    assert [m for m, v in star.items() if not v["random_inside_ci95"]] == ["classic"]
    sec = _section("#### 15.4.9.", "### 15.5.")
    d = cave["arms"]["recurrent_lstm"]["vs_random"]
    assert "RETRACTION (03/12/2026)" in sec and f"**{cave['random']:.2f}**" in sec
    assert f"+{d['mean']:.2f} [\u2212{-d['ci95'][0]:.2f}, +{d['ci95'][1]:.2f}]" in sec
    assert f"{f['starpilot']['random']:.2f}" in _section("#### 15.4.8.", "#### 15.4.9.")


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


def test_exploration_followups_are_zero_and_the_random_check_explains_why(grid):
    long_, probe = grid["exploration_long"], grid["exploration_probe"]
    assert long_["cells"]["exploration_mode"] == 6 and probe["cells"]["exploration_mode"] == 4
    assert all(v["eval_mean"] == 0.0 for v in list(long_["table"].values()) + list(probe["table"].values()))
    assert {k.split("|")[0] for k in probe["table"]} == {"coinrun", "leaper", "ninja", "climber"}
    with open(os.path.join(ROOT, "jax_port", "artifacts", "exploration_random_check.json"), encoding="utf-8") as f:
        rc = json.load(f)["result"]
    assert sum(v["exploration"]["episodes"] for v in rc.values()) == 8685
    assert all(v["exploration"]["frac_positive"] == 0.0 for v in rc.values())
    assert all(0.26 < v["easy"]["frac_positive"] < 0.46 for v in rc.values())
    sec = _section("### 15.8.", "## 16.")
    assert "0 of 8,685" in sec and "5M steps" in sec and "27–45%" in sec
