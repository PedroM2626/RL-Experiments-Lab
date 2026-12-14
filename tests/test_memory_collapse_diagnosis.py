"""Gates the section 15.7.1 recurrent response probe and miner collapse diagnosis."""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "jax_port", "artifacts", "memory_collapse_diagnosis.json")


@pytest.fixture(scope="module")
def diag():
    with open(ARTIFACT, encoding="utf-8") as f:
        return json.load(f)


def test_birth_attenuation_of_published_s5_and_rescue(diag):
    b = diag["birth_signal_stats"]
    assert b["recurrent_s5"]["feature_abs_max"] < 1e-4
    assert b["recurrent_s5_scaled"]["feature_abs_max"] > 0.1
    assert b["recurrent_lstm_ln_only"]["feature_abs_max"] > 20 * b["recurrent_lstm"]["feature_abs_max"]


def test_s5_scaled_rescues_miner_and_response(diag):
    m = diag["summary"]["miner"]
    assert m["recurrent_s5"]["eval_mean"] < 1.5
    assert m["recurrent_s5"]["tv16_random_mean"] < 0.05
    assert m["recurrent_s5_scaled"]["eval_mean"] > 5.0
    assert m["recurrent_s5_scaled"]["tv16_random_mean"] > 0.25

    d = diag["summary"]["dodgeball"]
    assert d["recurrent_s5"]["tv16_random_mean"] < 0.01
    assert d["recurrent_s5_scaled"]["tv16_random_mean"] > 0.25


def test_warm_carry_probe_exceeds_zero_carry_for_healthy_recurrent_arms(diag):
    for game, arm in [("miner", "recurrent_lstm"), ("miner", "recurrent_s5_scaled"),
                      ("dodgeball", "recurrent_lstm"), ("dodgeball", "recurrent_s5_scaled")]:
        row = diag["summary"][game][arm]
        assert row["tv16_random_mean"] > 1.8 * row["tv0_mean"], (game, arm)


def test_miner_collapse_is_layernorm_not_adamw(diag):
    m = diag["summary"]["miner"]
    assert m["recurrent_lstm"]["eval_mean"] > 4.5
    assert m["recurrent_lstm_adamw_only"]["eval_mean"] > 4.5
    assert m["recurrent_lstm_ln_only"]["eval_mean"] < 2.0
    assert m["regularized_recurrent_lstm"]["eval_mean"] < 2.0
    assert len(diag["cells"]) == 30
