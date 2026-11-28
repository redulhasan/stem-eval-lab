"""Real installed SDK over an in-memory transport; no provider requests."""
import json
import traceback

import httpx2 as httpx
import openai
import pytest

from src.judge import judge_one
from src.rubric_schema import EvalConfig

VERDICT = dict(factual_accuracy=5, reasoning_validity=4, bilingual_clarity=5,
               hallucination_detected=False, failure_type="none", concise_justification="Correct.")


def completion(content=None, finish="stop", refusal=None):
    return dict(id="offline", object="chat.completion", created=0, model="offline",
                choices=[dict(index=0, finish_reason=finish, message=dict(
                    role="assistant", content=json.dumps(VERDICT) if content is None else content,
                    refusal=refusal))])


def invoke(monkeypatch, replies):
    calls, sleeps = [], []
    def handler(request):
        calls.append(json.loads(request.content))
        status, body = replies[min(len(calls)-1, len(replies)-1)]
        return httpx.Response(status, json=body)
    monkeypatch.setattr("src.judge.time.sleep", sleeps.append)
    client = openai.OpenAI(api_key="offline-not-a-key", base_url="https://offline.invalid/v1",
        max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, calls, sleeps


def test_sdk_payload_and_success(monkeypatch):
    client, calls, sleeps = invoke(monkeypatch, [(200, completion())])
    with client:
        result = judge_one(client, EvalConfig(), "question", "reference", "candidate")
    assert result.overall_score == 5
    assert len(calls) == 1 and sleeps == []
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["messages"][0]["role"] == "system"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_permanent_errors_stop_and_redact(monkeypatch, status):
    client, calls, sleeps = invoke(monkeypatch, [(status, {"error": {"message": "PRIVATE_RESPONSE_SENTINEL", "type": "invalid_request_error"}})])
    with client, pytest.raises(RuntimeError) as error:
        judge_one(client, EvalConfig(), "q", "g", "r")
    assert len(calls) == 1 and sleeps == []
    assert "PRIVATE_RESPONSE_SENTINEL" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
def test_transient_errors_have_bounded_retries(monkeypatch, status):
    client, calls, sleeps = invoke(monkeypatch, [(status, {"error": {"message": "PRIVATE_RESPONSE_SENTINEL"}})])
    with client, pytest.raises(RuntimeError) as error:
        judge_one(client, EvalConfig(), "q", "g", "r")
    assert len(calls) == 3 and sleeps == [1, 2]
    assert "PRIVATE_RESPONSE_SENTINEL" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("bad", [completion(finish="length"), completion(refusal="refused"),
    completion(content="not JSON PRIVATE_RESPONSE_SENTINEL"), dict(choices=[])])
def test_invalid_completion_not_accepted(monkeypatch, bad):
    client, calls, sleeps = invoke(monkeypatch, [(200, bad)])
    with client, pytest.raises(RuntimeError) as error:
        judge_one(client, EvalConfig(), "q", "g", "r")
    assert 1 <= len(calls) <= 3
    assert "PRIVATE_RESPONSE_SENTINEL" not in "".join(traceback.format_exception(error.value))


def test_schema_retry_recovers(monkeypatch):
    client, calls, sleeps = invoke(monkeypatch, [(200, completion(content='{}')), (200, completion())])
    with client:
        assert judge_one(client, EvalConfig(), "q", "g", "r").overall_score == 5
    assert len(calls) == 2 and sleeps == [1]
