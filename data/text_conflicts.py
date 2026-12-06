import json
from pathlib import Path

import pytest

from conflicts import CONFLICT_TYPES, normalize_type, parse_output


def test_parse_output_reads_fenced_json_and_normalises_type():
    raw = '```json\n{"conflicting_claim": "c", "conflict_type": "Effect size disagreement", "explanation": "e"}\n```'
    out = parse_output(raw)
    assert out["conflict_type"] == "effect_size_disagreement"
    assert out["valid_type"] is True


@pytest.mark.parametrize(
    "written,expected",
    [
        ("Definition / scope mismatch", "definition_scope_mismatch"),
        ("Effect-size disagreement", "effect_size_disagreement"),
    ],
)
def test_parse_output_maps_table_spelling_to_category(written, expected):
    out = parse_output(f'{{"conflicting_claim": "c", "conflict_type": "{written}", "explanation": "e"}}')
    assert out["conflict_type"] == expected
    assert out["valid_type"] is True


def test_parse_output_rejects_missing_keys():
    with pytest.raises(ValueError):
        parse_output('{"conflict_type": "replication_failure"}')


def test_unknown_type_is_flagged_not_hidden():
    out = parse_output('{"conflicting_claim": "c", "conflict_type": "other", "explanation": "e"}')
    assert out["valid_type"] is False


def test_gold_files_follow_the_assignment_schema():
    gold_dir = Path(__file__).parent / "gold"
    files = sorted(gold_dir.glob("*.json"))
    assert files, "No gold JSON files found"
    expected_keys = {
        "pair_id",
        "domain",
        "paper_a",
        "paper_b",
        "conflicting_claim",
        "conflict_type",
        "evidence_a",
        "evidence_b",
        "explanation",
    }
    for f in files:
        g = json.loads(f.read_text(encoding="utf-8"))
        assert set(g) == expected_keys, f.name
        assert normalize_type(g["conflict_type"]) in CONFLICT_TYPES, f.name
        for p in ("paper_a", "paper_b"):
            assert set(g[p]) == {"title", "authors", "year", "doi_or_url"}, f.name
