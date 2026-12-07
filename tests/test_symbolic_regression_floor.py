"""Gates the section 21.10 random-floor audit of symbolic regression."""
import json
import os

import pytest

from analysis import audit_symbolic_regression_floor as AUDIT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def artifact():
    with open(os.path.join(ROOT, "results", "symbolic_regression_floor_audit.json"),
              encoding="utf-8") as f:
        return json.load(f)


def test_committed_artifact_matches_rebuild(artifact):
    assert AUDIT.build() == artifact


def test_coverage_counts_match_section_21_10(artifact):
    cov = artifact["coverage"]
    assert cov["total_rows"] == 825
    assert cov["rows_by_verdict"] == {"above": 335, "at": 420, "below": 70, "one_seed": 0}
    assert cov["total_groups"] == 165
    assert cov["groups_by_verdict"] == {"above": 67, "at": 84, "below": 14, "one_seed": 0}
    assert cov["by_game"]["heist"]["above"] == 0
    assert cov["by_game"]["jumper"]["above"] == 0
    assert cov["by_game"]["bossfight"]["above"] == 10
    assert cov["by_game"]["dodgeball"]["above"] == 145
    assert cov["by_game"]["starpilot"]["above"] == 145


def test_memory_term_and_heist_slope_flip_sign_on_excess_return(artifact):
    p1p = artifact["P1_pooled"]
    assert p1p["all_825_raw"]["linear_protocol_coefs"]["memory"] > 1.5
    assert p1p["all_825_excess"]["linear_protocol_coefs"]["memory"] < -0.5
    assert p1p["above_only_excess"]["linear_protocol_coefs"]["memory"] < 0.0
    assert p1p["above_only_excess"]["linear_protocol"]["r2"] == pytest.approx(0.0687)

    p1g = artifact["P1_per_game"]
    assert p1g["all_raw"]["heist"]["slope_per_decade"] < -1.0
    assert p1g["all_excess"]["heist"]["slope_per_decade"] > 0.5
    assert "skipped" in p1g["above_raw"]["heist"]
    assert "skipped" in p1g["above_raw"]["bossfight"]
    assert p1g["above_raw"]["starpilot"]["slope_per_decade"] == pytest.approx(0.7228)
    assert p1g["above_raw"]["dodgeball"]["slope_per_decade"] == pytest.approx(0.3863)


def test_p2_stays_at_chance_on_learned_strata_and_p3_stays_non_identifiable(artifact):
    p2 = artifact["P2_strata_split"]
    assert p2["learned_strata"] == ["dodgeball|main|106496", "starpilot|main|106496"]
    assert p2["floor_strata"] == ["bossfight|hard|106496", "bossfight|main|106496"]
    # Chance on both learned strata is 1/9 = 0.1111; Wilson CIs at k=1 and k=4 both include it
    for k in ("k=1", "k=4"):
        lo, hi = p2["pooled_learned_j1"][k]["ci95"]
        assert lo <= 1 / 9 <= hi

    p3 = artifact["P3_above_only"]
    assert p3["starpilot"]["identifiable"] is False
    assert p3["dodgeball"]["identifiable"] is False
    assert "skipped" in p3["bossfight"]
