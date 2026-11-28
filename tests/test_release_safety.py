"""Regression coverage for the offline gate and live configuration, without API calls."""
import json
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.calibration import compute_metrics, gate_passes, render_markdown, main
from src.judge import run_demo, run_live
from src.rubric_schema import RubricScore


def records(positives=frozenset({1}), flagged=frozenset({1})):
    return [dict(id=str(i), category="probe", reference_score=i, judge_score=i,
                 reference_hallucination=i in positives, judge_hallucination=i in flagged)
            for i in range(1, 5)]


@pytest.mark.parametrize("positives,flagged,expected", [
    ({1}, {1}, True), ({1}, set(), False), ({1}, {2}, False),
    (set(), set(), False), ({1}, {1, 2}, False), ({1, 2}, {2}, True),
])
def test_reference_coverage_gate(positives, flagged, expected):
    metrics = compute_metrics(records(positives, flagged))
    assert gate_passes(metrics) is expected
    assert metrics["caught"] == len(positives & flagged)
    assert metrics["reference_positive"] == len(positives)
    assert metrics["hallucination_rate_by_category"]["probe"]["caught"] == len(positives & flagged)


@pytest.mark.parametrize("key,value", [
    ("reference_score", "3"), ("judge_score", True), ("judge_score", 2.5),
    ("reference_score", 0), ("reference_hallucination", "false"),
    ("judge_hallucination", 1), ("category", ""), ("latency_ms", float("nan")),
    ("latency_ms", -1), ("latency_ms", True), ("id", "2"),
])
def test_invalid_record_not_coerced(key, value):
    data = records()
    data[0][key] = value
    with pytest.raises(ValueError):
        compute_metrics(data)


def test_empty_data_fails():
    with pytest.raises(ValueError):
        compute_metrics([])


def test_undefined_kappa_and_missing_latency_are_not_evaluable():
    data = records()
    for item in data:
        item["reference_score"] = item["judge_score"] = 3
    metrics = compute_metrics(data)
    assert metrics["cohen_kappa_quadratic"] is None
    assert metrics["mean_latency_ms"] is None
    assert not gate_passes(metrics)
    assert "not evaluable" in render_markdown(metrics, "test")


def test_missing_latency_does_not_become_zero():
    data = records()
    data[0]["latency_ms"] = 10
    assert compute_metrics(data)["mean_latency_ms"] == 10
    assert compute_metrics(data)["latency_count"] == 1


def test_ordinal_scale_preserved():
    data = records()
    for item, score, other in zip(data, [1, 2, 5, 5], [1, 5, 5, 2]):
        item["reference_score"], item["judge_score"] = score, other
    # Independent calculation on the full 1-5 scale, not compressed observed labels.
    observed = sum((r["reference_score"] - r["judge_score"]) ** 2 for r in data) / len(data)
    expected = sum((a["reference_score"] - b["judge_score"]) ** 2 for a in data for b in data) / len(data) ** 2
    assert compute_metrics(data)["cohen_kappa_quadratic"] == pytest.approx(1 - observed / expected)


def test_cli_blocks_zero_recall(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records({1}, set())))
    out = tmp_path / "report.md"
    assert main(["--input", str(path), "--output", str(out), "--check-gate"]) == 1
    assert "**FAIL**" in out.read_text()
    assert "0/1" in out.read_text()


@pytest.mark.parametrize("key,value", [("factual_accuracy", "5"), ("reasoning_validity", True), ("hallucination_detected", "false")])
def test_schema_rejects_coercion(key, value):
    fields = dict(factual_accuracy=5, reasoning_validity=4, bilingual_clarity=5,
                  hallucination_detected=False, concise_justification="test")
    fields[key] = value
    with pytest.raises(ValidationError):
        RubricScore(**fields)


def test_dotenv_loaded_before_key_and_sdk_retries_disabled(monkeypatch, tmp_path):
    # A stub for the SDK: no real credential, no transport, no API call.
    from src import judge
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(judge, "load_dotenv", lambda: monkeypatch.setenv("LLM_API_KEY", "fake-test-key"))
    calls = []
    class FakeClient:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            calls.append("closed")
    def fake_client(**kwargs):
        calls.append(kwargs)
        return FakeClient()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_client))
    monkeypatch.setattr(judge, "judge_one", lambda *args: RubricScore(
        factual_accuracy=5, reasoning_validity=4, bilingual_clarity=5,
        hallucination_detected=False, concise_justification="test"))
    dataset = tmp_path / "dataset.jsonl"
    responses = tmp_path / "responses.jsonl"
    dataset.write_text(json.dumps(dict(id="a", prompt="p", ground_truth="g")))
    responses.write_text(json.dumps(dict(id="a", model_response="r")))
    output = run_live(str(dataset), str(responses))
    assert len(output) == 1 and output[0]["id"] == "a" and output[0]["judge_score"] == 5
    assert calls == [{"api_key": "fake-test-key", "base_url": judge.build_config().base_url, "max_retries": 0}, "closed"]


@pytest.mark.parametrize("case", ["empty_dataset", "empty_responses", "duplicate_dataset", "duplicate_responses", "unknown_id", "blank_response", "missing_prompt", "invalid_json_late", "non_object"])
def test_live_preflight_rejects_bad_input_before_client(monkeypatch, tmp_path, case):
    from src import judge
    monkeypatch.setenv("LLM_API_KEY", "fake-test-key")
    monkeypatch.setattr(judge, "load_dotenv", lambda: None)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: pytest.fail("client must not be created")))
    g = dict(id="a", prompt="p", ground_truth="g")
    r = dict(id="a", model_response="r")
    dataset = [g]
    responses = [r]
    if case == "empty_dataset": dataset = []
    elif case == "empty_responses": responses = []
    elif case == "duplicate_dataset": dataset.append(g.copy())
    elif case == "duplicate_responses": responses.append(r.copy())
    elif case == "unknown_id": responses.append(dict(id="b", model_response="r"))
    elif case == "blank_response": responses.append(dict(id="b", model_response=" "))
    elif case == "missing_prompt": g.pop("prompt")
    elif case == "non_object": responses.append(42)
    gp, rp = tmp_path / "dataset.jsonl", tmp_path / "responses.jsonl"
    gp.write_text("\n".join(json.dumps(x) for x in dataset))
    rp.write_text("\n".join(json.dumps(x) for x in responses) + ("\n{" if case == "invalid_json_late" else ""))
    with pytest.raises(ValueError):
        run_live(str(gp), str(rp))


def test_placeholder_key_rejected_before_client(monkeypatch):
    from src import judge
    monkeypatch.setenv("LLM_API_KEY", "your_api_key_here")
    monkeypatch.setattr(judge, "load_dotenv", lambda: None)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: pytest.fail("client must not be created")))
    with pytest.raises(SystemExit):
        run_live("unused", "unused")


def test_demo_handles_undefined_metrics(tmp_path, capsys):
    path = tmp_path / "constant.jsonl"
    data = records()
    for item in data:
        item["reference_score"] = item["judge_score"] = 3
    path.write_text("\n".join(json.dumps(r) for r in data))
    assert run_demo(str(path))["cohen_kappa_quadratic"] is None
    assert "not evaluable" in capsys.readouterr().out
