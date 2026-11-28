"""LLM-as-a-Judge runner.

Scores candidate responses against the golden dataset using an
OpenAI-compatible API, validating every verdict against the Pydantic
rubric schema. No API key is ever hardcoded: configuration comes from
environment variables (see .env.example).

Usage:
    python -m src.judge --demo
    python -m src.judge --dataset data/golden_dataset.jsonl --responses responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from src.calibration import compute_metrics, format_metric, load_logs
from src.rubric_schema import EvalConfig, RubricScore

SYSTEM_PROMPT = (
    "You are a strict evaluator for STEM and English-Bengali "
    "bilingual reasoning. Score the candidate response against the ground "
    "truth using the rubric. Respond with JSON only, matching this schema: "
    '{"factual_accuracy": 1-5, "reasoning_validity": 1-5, '
    '"bilingual_clarity": 1-5, "hallucination_detected": bool, '
    '"failure_type": "none|factual_error|reasoning_error|unit_error|'
    'translation_error|logic_reversal|other", '
    '"concise_justification": "one or two sentences"}'
)


def build_config() -> EvalConfig:
    load_dotenv()
    return EvalConfig(
        judge_model=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"),
        base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
    )


def judge_one(client, config: EvalConfig, prompt: str, ground_truth: str, response: str) -> RubricScore:
    """Call the judge model with retry logic and validate the structured output."""
    from openai import APIConnectionError, APIStatusError
    from pydantic import ValidationError

    user_prompt = (
        f"Question:\n{prompt}\n\nGround truth:\n{ground_truth}\n\n"
        f"Candidate response:\n{response}"
    )
    failure = "invalid completion"
    for attempt in range(config.max_retries):
        try:
            completion = client.chat.completions.create(
                model=config.judge_model,
                temperature=config.temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=config.timeout_seconds,
            )
            if not completion.choices:
                raise ValueError("Missing choice")
            choice = completion.choices[0]
            if choice.finish_reason != "stop" or choice.message.refusal:
                raise ValueError("Incomplete or refused completion")
            if not isinstance(choice.message.content, str):
                raise ValueError("Missing content")
            return RubricScore.model_validate_json(choice.message.content)
        except APIStatusError as exc:
            failure = f"HTTP {exc.status_code}"
            if exc.status_code not in (408, 409, 429) and exc.status_code < 500:
                raise RuntimeError(f"Judge request rejected ({failure}); not retried") from None
        except APIConnectionError:
            failure = "connection or timeout error"
        except (ValidationError, ValueError):
            failure = "invalid, incomplete or refused completion"
        except Exception:
            # Provider bodies and validation errors can contain private input.
            raise RuntimeError("Unexpected judge client failure; not retried") from None
        if attempt < config.max_retries - 1:
            time.sleep(2**attempt)
    raise RuntimeError(f"Judge failed after {config.max_retries} attempts ({failure})") from None


def _load_live_records(path: str, fields: tuple[str, ...]) -> list[dict]:
    """Validate every row before allowing the first potentially paid request."""
    records = load_logs(path)
    seen = set()
    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {i}: expected a JSON object")
        for key in ("id", *fields):
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Record {i}: {key} must be a nonempty string")
        if record["id"] in seen:
            raise ValueError(f"Record {i}: duplicate id")
        seen.add(record["id"])
    return records


def run_live(dataset_path: str, responses_path: str) -> list[dict]:
    config = build_config()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")

    golden = {r["id"]: r for r in _load_live_records(dataset_path, ("prompt", "ground_truth"))}
    responses = _load_live_records(responses_path, ("model_response",))
    if any(r["id"] not in golden for r in responses):
        raise ValueError("Response file contains IDs absent from the golden dataset")

    from openai import OpenAI  # imported lazily so --demo needs no API setup

    results = []
    with OpenAI(api_key=api_key, base_url=config.base_url, max_retries=0) as client:
        for record in responses:
            item = golden[record["id"]]
            start = time.perf_counter()
            verdict = judge_one(client, config, item["prompt"], item["ground_truth"], record["model_response"])
            latency_ms = int((time.perf_counter() - start) * 1000)
            results.append(
                {
                    "id": record["id"],
                    "judge_score": verdict.overall_score,
                    "judge_hallucination": verdict.hallucination_detected,
                    "failure_type": verdict.failure_type.value,
                    "justification": verdict.concise_justification,
                    "latency_ms": latency_ms,
                }
            )
    return results


def run_demo(logs_path: str = "data/sample_eval_logs.jsonl") -> dict:
    """End-to-end validation with synthetic demo fixture — no API credits needed."""
    records = load_logs(logs_path)
    # Validate that every stored judge verdict fits the rubric's score bounds.
    for r in records:
        RubricScore(
            factual_accuracy=r["judge_score"],
            reasoning_validity=r["judge_score"],
            bilingual_clarity=r["judge_score"],
            hallucination_detected=r["judge_hallucination"],
            concise_justification="Demo mode: simulated sample verdict.",
        )
    metrics = compute_metrics(records)
    print(f"Demo run over {metrics['n']} synthetic demo records from {logs_path}")
    print(f"  Quadratic Weighted Cohen's Kappa : {format_metric(metrics['cohen_kappa_quadratic'], '.3f')}")
    print(f"  Exact score agreement            : {metrics['exact_score_agreement']:.1%}")
    print(f"  Hallucination F1                 : {metrics['hallucination_f1']:.3f}")
    print(f"  Judge hallucination rate         : {metrics['hallucination_rate']:.1%}")
    print(f"  Mean latency (ms, if supplied)   : {format_metric(metrics['mean_latency_ms'], '.0f')}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the structured LLM-as-a-Judge.")
    parser.add_argument("--demo", action="store_true", help="Validate the pipeline on sample logs (no API key).")
    parser.add_argument("--dataset", default="data/golden_dataset.jsonl")
    parser.add_argument("--responses", help="JSONL of candidate responses with id and model_response.")
    parser.add_argument("--logs", default="data/sample_eval_logs.jsonl")
    args = parser.parse_args(argv)

    if args.demo:
        run_demo(args.logs)
        return 0
    if not args.responses:
        parser.error("Provide --demo or --responses <file>.")
    results = run_live(args.dataset, args.responses)
    out = Path("reports/live_judge_results.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} judge verdicts to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
