"""Unit tests for the evaluation pipeline: data integrity, rubric schema,
and calibration metrics."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.calibration import compute_metrics, gate_passes, load_logs
from src.rubric_schema import FailureType, RubricScore

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden_dataset.jsonl"
LOGS = ROOT / "data" / "sample_eval_logs.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_golden_dataset_parses_and_has_24_records():
    records = _read_jsonl(GOLDEN)
    assert len(records) == 24
    required = {"id", "category", "language", "prompt", "ground_truth", "common_hallucination_trap", "difficulty"}
    for record in records:
        assert required.issubset(record), record["id"]
        assert record["prompt"].strip()
        assert record["ground_truth"].strip()


def test_golden_dataset_covers_three_categories():
    categories = {r["category"] for r in _read_jsonl(GOLDEN)}
    assert categories == {"Mathematics", "Physics", "EN-BN Bilingual"}


def test_sample_logs_parse_and_match_golden_ids():
    golden_ids = [r["id"] for r in _read_jsonl(GOLDEN)]
    logs = _read_jsonl(LOGS)
    assert [r["id"] for r in logs] == golden_ids
    required = {"id", "category", "model_response", "reference_score", "reference_hallucination", "judge_score", "judge_hallucination", "label_source", "scenario_note"}
    for record in logs:
        assert required.issubset(record), record["id"]
        assert 1 <= record["reference_score"] <= 5
        assert 1 <= record["judge_score"] <= 5
        assert isinstance(record["reference_hallucination"], bool)
        assert isinstance(record["judge_hallucination"], bool)
        assert record["label_source"] == "synthetic_simulation"
        assert "latency_ms" not in record and "model_name" not in record
        assert record["scenario_note"].strip()


def test_sample_fixture_confusion_is_preserved():
    logs = _read_jsonl(LOGS)
    counts = {(a, b): sum(r["reference_hallucination"] == a and r["judge_hallucination"] == b for r in logs) for a in (True, False) for b in (True, False)}
    assert counts == {(True, True): 5, (True, False): 1, (False, True): 1, (False, False): 17}
    metrics = compute_metrics(logs)
    assert metrics["hallucination_rate_by_category"]["EN-BN Bilingual"]["caught"] == 1
    assert metrics["latency_count"] == 0


def test_rubric_schema_accepts_valid_score():
    score = RubricScore(
        factual_accuracy=5,
        reasoning_validity=4,
        bilingual_clarity=5,
        hallucination_detected=False,
        failure_type=FailureType.NONE,
        concise_justification="Correct and clearly reasoned.",
    )
    assert 1 <= score.overall_score <= 5


@pytest.mark.parametrize("field", ["factual_accuracy", "reasoning_validity", "bilingual_clarity"])
@pytest.mark.parametrize("bad_value", [0, 6])
def test_rubric_schema_rejects_out_of_range_scores(field, bad_value):
    payload = {
        "factual_accuracy": 3,
        "reasoning_validity": 3,
        "bilingual_clarity": 3,
        "hallucination_detected": False,
        "concise_justification": "Baseline.",
    }
    payload[field] = bad_value
    with pytest.raises(ValidationError):
        RubricScore(**payload)


def test_rubric_schema_rejects_unknown_failure_type():
    with pytest.raises(ValidationError):
        RubricScore(
            factual_accuracy=3,
            reasoning_validity=3,
            bilingual_clarity=3,
            hallucination_detected=True,
            failure_type="made_up_category",
            concise_justification="Baseline.",
        )


def test_calibration_metrics_are_bounded():
    metrics = compute_metrics(load_logs(LOGS))
    assert metrics["n"] == 24
    assert -1.0 <= metrics["cohen_kappa_quadratic"] <= 1.0
    for key in ("hallucination_precision", "hallucination_recall", "hallucination_f1", "hallucination_rate"):
        assert 0.0 <= metrics[key] <= 1.0, key
    assert set(metrics["hallucination_rate_by_category"]) == {"Mathematics", "Physics", "EN-BN Bilingual"}


def test_quality_gate_passes_on_sample_logs():
    metrics = compute_metrics(load_logs(LOGS))
    assert metrics["cohen_kappa_quadratic"] >= 0.70
    assert metrics["hallucination_rate"] <= 0.25
    assert gate_passes(metrics)


def test_synthetic_ids_unique_and_categories_balanced():
    rows = _read_jsonl(GOLDEN)
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(r["id"].startswith("SYN-") for r in rows)
    from collections import Counter
    assert Counter(r["category"] for r in rows) == {"Mathematics": 8, "Physics": 8, "EN-BN Bilingual": 8}
    assert [r["category"] for r in rows] == [r["category"] for r in _read_jsonl(LOGS)]
