"""Two committed analysis files had fallen behind their own scripts and inputs. Each script is run on a
copy of `results/` and must reproduce the committed file, under two hash seeds for the key order."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = {
    "eval100_analysis": ("eval100_results.json", "re_eval_results.json", "retrain_results.json"),
    "budget_analysis": ("budget_results.json", "eval100_results.json"),
}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("hash_seed", ["1", "2"])
def test_committed_file_is_what_the_script_writes(tmp_path, name, hash_seed):
    results = tmp_path / "results"
    results.mkdir()
    for source in CASES[name]:
        shutil.copy(os.path.join(ROOT, "results", source), results / source)
    subprocess.run([sys.executable, os.path.join(ROOT, "analysis", f"{name}.py")], cwd=tmp_path, check=True,
                   capture_output=True,
                   env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONIOENCODING": "utf-8"})
    assert _read(results / f"{name}.json") == _read(os.path.join(ROOT, "results", f"{name}.json"))


def test_the_cited_mean_delta_and_suite_ranking_come_from_the_file():
    analysis = json.loads(_read(os.path.join(ROOT, "results", "eval100_analysis.json")))
    deltas = [abs(v["v100"] - v["v30"]) for v in analysis["deltas"].values()]
    text = _read(os.path.join(ROOT, "docs", "results-archive.md"))
    assert f"**Mean absolute delta |Δ| is `{sum(deltas) / len(deltas):.3f}`**" in text
    top = sorted(analysis["global100"].items(), key=lambda kv: -kv[1])[:5]
    names = [name.removeprefix("cnn_") for name, _ in top]
    cited = " > ".join(f"`{n} {v:.2f}`" for n, (_, v) in zip(names, top))
    assert f"**Global Suite Ranking @ 100 eps:** {cited}." in text


@pytest.mark.parametrize("page", ["results-archive.md", "offline-rl-and-roadmap.md"])
def test_the_cited_30_episode_ranking_comes_from_the_file(page):
    analysis = json.loads(_read(os.path.join(ROOT, "results", "eval100_analysis.json")))
    top = sorted(analysis["global30"].items(), key=lambda kv: -kv[1])[:5]
    cited = [f"`{name.removeprefix('cnn_')} {value:.2f}`" for name, value in top]
    # the fourth and fifth arms print the same two decimals
    assert f"{' > '.join(cited[:4])} ≈ {cited[4]}" in _read(os.path.join(ROOT, "docs", page))
