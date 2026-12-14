"""Gates the section 21.11 out-of-support response scaling validation and LaTeX preprint."""
import json
import os

import pytest

from analysis import summarize_response_extrapolation as EXTRAP
from reporting import build_paper as PAPER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def extrap():
    with open(os.path.join(ROOT, "results", "response_extrapolation.json"), encoding="utf-8") as f:
        return json.load(f)


def test_extrapolation_artifact_matches_rebuild(extrap):
    assert EXTRAP.build() == extrap


def test_all_four_out_of_support_predictions_land_inside_ci95(extrap):
    s = extrap["summary"]
    assert s["cells_tested"] == 20
    assert s["within_ci95_count"] == 4
    assert s["monotone_above_500k_count"] == 4
    assert s["mae_vs_prediction"] < 0.08
    assert abs(extrap["arms"]["dodgeball"]["cbam"]["error_measured_minus_predicted"]) < 0.01


def test_latex_preprint_is_in_sync_with_committed_artifacts():
    with open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8") as f:
        committed = f.read()
    assert PAPER.build_tex() == committed
    assert r"\begin{document}" in committed and r"\end{document}" in committed
