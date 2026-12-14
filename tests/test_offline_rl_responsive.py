"""Gates the section 6.3 responsive, floor-audited Offline RL benchmark on starpilot."""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "results", "offline_rl_responsive.json")


@pytest.fixture(scope="module")
def data():
    with open(ARTIFACT, encoding="utf-8") as f:
        return json.load(f)


def test_teacher_and_dataset_are_valid_and_responsive(data):
    t = data["teacher"]
    assert t["recipe"] == "16x256"
    assert t["eval_100_stoch"] > 2.5
    assert t["response"]["responsive"] is True
    assert t["response"]["max_pairwise_tv"] > 0.3
    assert data["dataset"]["n_steps"] == 100000
    assert data["dataset"]["mean_episode_return"] > 2.0


def test_offline_methods_beat_random_stochastic_and_read_screen(data):
    s = data["summary"]
    for m in ("bc", "iql", "cql"):
        assert s[m]["vs_random_stoch"]["excludes_zero"] is True, m
        assert s[m]["vs_random_stoch"]["mean"] > 0.0, m
    for m in ("bc", "iql", "dt"):
        assert s[m]["responsive_seeds"] == 3, m
    assert s["dt"]["tv_mean"] > s["cql"]["tv_mean"]
    # Deterministic eval does not beat random for any of the four methods
    for m in ("bc", "iql", "cql", "dt"):
        assert s[m]["vs_random_det"]["excludes_zero"] is False, m
