"""Regression checks for runner outcomes, including reduced CI environments."""
from types import SimpleNamespace

import numpy as np
import pytest

from jax_port.tests import run_tests as runner


def simulate(monkeypatch, value, allowed=runner.OPTIONAL):
    def case():
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(runner.importlib, "import_module", lambda _: SimpleNamespace(case=case))
    results = {}
    runner.run_one("probe", "example", "case", True, results, allowed)
    return results


@pytest.mark.parametrize("value", [
    False, np.bool_(False), {}, ImportError("ABI error"),
    ModuleNotFoundError(name="jax_port.typo"), ModuleNotFoundError(name="jax.internal"),
])
def test_runner_rejects_failures(monkeypatch, value):
    assert simulate(monkeypatch, value)["fail"]


def test_runner_separates_metrics_from_verdicts(monkeypatch):
    assert simulate(monkeypatch, {"mismatch": 0, "ok": None, "bad": False}) == {
        "pass": ["probe:mismatch", "probe:ok"], "fail": ["probe:bad"]}


def test_strict_disallows_optional_skips(monkeypatch):
    missing = ModuleNotFoundError(name="procgen")
    assert simulate(monkeypatch, missing)["skip"]
    assert simulate(monkeypatch, missing, set())["fail"]
