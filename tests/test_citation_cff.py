"""Guards CITATION.cff validity so GitHub's citation widget never breaks on YAML syntax."""
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFF = os.path.join(ROOT, "CITATION.cff")


def test_citation_cff_required_fields_present():
    with open(CFF, encoding="utf-8") as f:
        text = f.read()
    for key in ("cff-version:", "title:", "authors:", "repository-code:", "license:"):
        assert key in text, f"missing {key} in CITATION.cff"


def test_citation_cff_parses_as_valid_yaml():
    yaml = pytest.importorskip("yaml")
    with open(CFF, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    assert data["cff-version"] == "1.2.0"
    assert data["type"] == "software"
    assert isinstance(data["authors"], list) and len(data["authors"]) >= 1
    assert isinstance(data["references"], list) and len(data["references"]) >= 2
    for ref in data["references"]:
        assert "title" in ref and "authors" in ref and "year" in ref
