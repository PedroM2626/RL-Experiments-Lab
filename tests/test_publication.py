"""Checks for the released evidence and its dependency-free table reconstruction."""
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_tables_in_clean_directory(tmp_path):
    subprocess.run([sys.executable, "-S", "-m", "reporting.reproduce", "--out", str(tmp_path)],
                   cwd=ROOT, check=True)
    tables = {}
    for file in tmp_path.glob("*.csv"):
        with file.open(encoding="utf-8", newline="") as f:
            tables[file.stem] = list(csv.reader(f))[1:]
    assert {k: len(v) for k, v in tables.items()} == {
        "scorecard": 19, "memory": 10, "extrap": 4, "offline": 4, "independent": 5}
    historical = read_json("offline_rl_responsive.json")["summary"]
    for row in tables["offline"]:
        interval = historical[row[0].lower()]["vs_random_det"]["ci95"]
        assert row[4].endswith(f"[{interval[0]:+.2f}, {interval[1]:+.2f}]")
    assert tables["scorecard"][-1][0] == "vae_clamped*"
    assert sum(int(row[1].split("/")[1]) for row in tables["scorecard"][:16]) == 239
    data = read_json("independent_bc.json")
    floor = mean(read_json("random_floor_sb3.json")["starpilot|easy"]["42"])
    assert data["eval_seed"] == 1042 and data["learner_seed"] == 42
    assert data["grad_steps"] == 3000 and data["teacher"]["seed"] == 42
    assert data["teacher"]["actual_steps"] == 200704
    for row, observed in zip(tables["independent"], data["rows"]):
        dataset = observed["dataset"]
        assert len(bytes.fromhex(dataset["sha256"])) == 32
        assert dataset["teacher_prob"] == 0.7
        assert row[:2] == [str(dataset["seed"]), "100,000"]
        score = mean(observed["returns"])
        assert float(row[2]) == pytest.approx(score, abs=0.00051)
        assert float(row[3]) == pytest.approx(score - floor, abs=0.00051)
        assert float(row[4]) == pytest.approx(observed["response"]["max_pairwise_tv"], abs=0.000051)


def test_preprint_distribution():
    assert (ROOT / "paper/main.pdf").read_bytes().startswith(b"%PDF-")
    manuscript = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    assert "All four deterministic difference intervals include zero" in manuscript
    assert "Limitations and threats to validity" in manuscript
    assert "collapses every method back to random" not in manuscript
