"""The README's section 0 states what currently stands; every claim with a number is read back from the
committed artifacts here, so the summary cannot drift from the sections it points at."""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def section():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        text = f.read()
    return text[text.index("## 0. Main Conclusions"):text.index("### 0.1. The Response Scorecard")]


@pytest.fixture(scope="module")
def floor():
    return _load("results", "random_floor_audit.json")["groups"]


def _above(floor, source, game):
    return {a for a, v in floor[source][game]["arms"].items() if v["verdict"] == "above"}


def test_responsive_grid_claims(section, floor):
    counts = [len(_above(floor, "sb3_nenv16_grid", g)) for g in ("starpilot", "dodgeball", "bossfight")]
    assert counts == [10, 4, 0]
    assert "only `10` of `16` arms are above it on `starpilot`, `4` on `dodgeball` and none on `bossfight`" in section
    resp = _load("results", "suite_validity_nenv16_grid.json")["responsiveness"]
    for arm in ("cbam", "classic", "spatial", "c_aug_color"):
        assert resp[arm]["cells_tv_over_0p1"] == resp[arm]["cells"] == 15, arm
    assert (resp["vit"]["cells_tv_over_0p1"], resp["vit"]["cells"]) == (1, 15)
    assert resp["impoola"]["cells_tv_over_0p1"] == 3


def test_retraction_table_rests_on_the_verdicts(section, floor):
    for source in ("sb3_hrl", "port_hrl_clean"):
        assert not _above(floor, source, "jumper"), source
        assert _above(floor, source, "plunder") == {"skip4"}, source
    assert "The published conclusion is retracted" in section
    for game in ("maze", "heist"):
        assert floor["sb3_exploration_published"][game]["counts"]["below"] == 4
    for source in ("sb3_suite_100eps", "sb3_algo"):
        assert not _above(floor, source, "bossfight"), source
        assert floor[source]["bossfight"]["counts"]["below"] == 0, source
    assert _above(floor, "sb3_algo", "starpilot") == {"ppo", "a2c"}
    for game in ("starpilot", "dodgeball"):
        assert len(_above(floor, "port_main", game)) == 16, game
    temporal = _load("jax_port", "artifacts", "memory_exploration_grid.json")["temporal_floor"]["temporal"]
    for game in ("heist", "jumper"):
        assert not [a for a, v in temporal[game]["arms"].items()
                    if v["vs_random"]["excludes_zero"] and v["vs_random"]["mean"] > 0], game
    rerun = _load("results", "action_repeat_results_rows_fixed.json")
    assert not [r for v in rerun.values() if v["k"] == 8 for r in v["runs"] if r["stoch_unseen"] == r["det_unseen"]]


def test_the_earlier_wording_is_kept(section):
    with open(os.path.join(ROOT, "docs", "conclusions-history.md"), encoding="utf-8") as f:
        record = f.read()
    assert "## The 5 Main Conclusions of the Study, as they stood" in record
    assert "5. **HRL: the published conclusion is retracted (03/12/2026).**" in record
    assert "[docs/conclusions-history.md](docs/conclusions-history.md)" in section
