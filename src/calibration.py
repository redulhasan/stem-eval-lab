"""Calibration metrics: recorded reference labels vs. judge labels.

Computes Quadratic Weighted Cohen's Kappa, hallucination detection
precision / recall / F1, and hallucination rate by category from paired
evaluation logs, then enforces a CI quality gate.

Usage:
    python -m src.calibration --input data/sample_eval_logs.jsonl
    python -m src.calibration --input data/sample_eval_logs.jsonl --check-gate
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from tabulate import tabulate

KAPPA_THRESHOLD = 0.70
HALLUCINATION_RATE_THRESHOLD = 0.25


def load_logs(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No evaluation records found in {path}")
    return records


def validate_records(records: list[dict]) -> None:
    """Reject malformed records rather than coercing labels into valid metrics."""
    if not records:
        raise ValueError("No evaluation records")
    seen = set()
    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {i}: expected an object")
        for key in ("reference_score", "judge_score"):
            value = record.get(key)
            if type(value) is not int or not 1 <= value <= 5:
                raise ValueError(f"Record {i}: {key} must be an integer from 1 to 5")
        for key in ("reference_hallucination", "judge_hallucination"):
            if type(record.get(key)) is not bool:
                raise ValueError(f"Record {i}: {key} must be a boolean")
        if not isinstance(record.get("category"), str) or not record["category"].strip():
            raise ValueError(f"Record {i}: missing category")
        if "id" in record:
            ident = record["id"]
            if not isinstance(ident, str) or not ident.strip() or ident in seen:
                raise ValueError(f"Record {i}: invalid or duplicate id")
            seen.add(ident)
        if "latency_ms" in record:
            latency = record["latency_ms"]
            if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f"Record {i}: invalid latency_ms")


def compute_metrics(records: list[dict]) -> dict:
    validate_records(records)
    reference_scores = [r["reference_score"] for r in records]
    judge_scores = [r["judge_score"] for r in records]
    reference_hall = [r["reference_hallucination"] for r in records]
    judge_hall = [r["judge_hallucination"] for r in records]

    kappa = None
    if len(set(reference_scores + judge_scores)) > 1:
        value = float(cohen_kappa_score(reference_scores, judge_scores, weights="quadratic", labels=[1, 2, 3, 4, 5]))
        if math.isfinite(value):
            kappa = value
    precision, recall, f1, _ = precision_recall_fscore_support(
        reference_hall, judge_hall, average="binary", zero_division=0
    )

    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "judge_hallucinations": 0, "reference_hallucinations": 0, "caught": 0}
    )
    for r, hh, jh in zip(records, reference_hall, judge_hall):
        bucket = by_category[r["category"]]
        bucket["n"] += 1
        bucket["reference_hallucinations"] += int(hh)
        bucket["judge_hallucinations"] += int(jh)
        bucket["caught"] += int(hh and jh)

    hallucination_rate_by_category = {
        cat: {
            "n": b["n"],
            "caught": b["caught"],
            "reference_positive": b["reference_hallucinations"],
            "reference_rate": b["reference_hallucinations"] / b["n"],
            "judge_rate": b["judge_hallucinations"] / b["n"],
        }
        for cat, b in sorted(by_category.items())
    }

    exact_agreement = sum(
        1 for h, j in zip(reference_scores, judge_scores) if h == j
    ) / len(records)
    latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
    mean_latency = sum(latencies) / len(latencies) if latencies else None

    return {
        "n": len(records),
        "caught": sum(b["caught"] for b in by_category.values()),
        "reference_positive": sum(reference_hall),
        "latency_count": len(latencies),
        "cohen_kappa_quadratic": kappa,
        "exact_score_agreement": exact_agreement,
        "hallucination_precision": float(precision),
        "hallucination_recall": float(recall),
        "hallucination_f1": float(f1),
        "hallucination_rate": sum(judge_hall) / len(records),
        "reference_hallucination_rate": sum(reference_hall) / len(records),
        "hallucination_rate_by_category": hallucination_rate_by_category,
        "mean_latency_ms": mean_latency,
    }


def gate_passes(metrics: dict) -> bool:
    return (
        metrics["cohen_kappa_quadratic"] is not None
        and metrics["cohen_kappa_quadratic"] >= KAPPA_THRESHOLD
        and metrics["hallucination_rate"] <= HALLUCINATION_RATE_THRESHOLD
        and metrics["reference_positive"] > 0
        and metrics["caught"] > 0
    )


def format_metric(value, spec: str) -> str:
    return format(value, spec) if value is not None else "not evaluable"


def render_markdown(metrics: dict, source: str) -> str:
    rows = [
        ["Records evaluated", metrics["n"]],
        ["Quadratic Weighted Cohen's Kappa", format_metric(metrics["cohen_kappa_quadratic"], ".3f")],
        ["Exact score agreement", f"{metrics['exact_score_agreement']:.1%}"],
        ["Hallucination precision", f"{metrics['hallucination_precision']:.3f}"],
        ["Hallucination recall", format_metric(metrics["hallucination_recall"] if metrics["reference_positive"] else None, ".3f")],
        ["Hallucination F1", f"{metrics['hallucination_f1']:.3f}"],
        ["Judge hallucination rate", f"{metrics['hallucination_rate']:.1%}"],
        ["Reference-positive rate", f"{metrics['reference_hallucination_rate']:.1%}"],
        ["Reference positives caught", f"{metrics['caught']}/{metrics['reference_positive']}"],
        ["Recorded mean latency (ms)", format_metric(metrics["mean_latency_ms"], ".0f")],
        ["Latency records", metrics["latency_count"]],
    ]
    cat_rows = [
        [cat, v["n"], f"{v['reference_rate']:.1%}", f"{v['judge_rate']:.1%}", f"{v['caught']}/{v['reference_positive']}" if v["reference_positive"] else "not evaluable"]
        for cat, v in metrics["hallucination_rate_by_category"].items()
    ]
    status = "PASS" if gate_passes(metrics) else "FAIL"
    return (
        "# Fixture calibration report\n\n"
        f"Source: `{source}` (recorded labels, n={metrics['n']})\n\n"
        "These statistics describe the supplied labels. The bundled fixture is AI-authored synthetic test data with simulated verdicts, not observed model performance or a human annotation study.\n\n"
        "## Overall Metrics\n\n"
        + tabulate(rows, headers=["Metric", "Value"], tablefmt="github")
        + "\n\n## Hallucination Rate by Category\n\n"
        + tabulate(
            cat_rows,
            headers=["Category", "n", "Reference rate", "Judge rate", "Caught/positive"],
            tablefmt="github",
        )
        + f"\n\n## Offline Fixture Regression Gate\n\n**{status}** — requires "
        f"Cohen's Kappa >= {KAPPA_THRESHOLD} and judge hallucination rate "
        f"<= {HALLUCINATION_RATE_THRESHOLD:.0%}, evaluable reference positives, and at least one true positive. "
        "Passing is not model or subgroup readiness certification.\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute judge calibration metrics.")
    parser.add_argument("--input", default="data/sample_eval_logs.jsonl")
    parser.add_argument("--output", default="reports/latest_benchmark.md")
    parser.add_argument(
        "--check-gate",
        action="store_true",
        help="Exit non-zero if the CI quality gate fails.",
    )
    args = parser.parse_args(argv)

    metrics = compute_metrics(load_logs(args.input))
    report = render_markdown(metrics, args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report written to {output}")

    if args.check_gate and not gate_passes(metrics):
        print(
            "QUALITY GATE FAILED: "
            f"kappa={format_metric(metrics['cohen_kappa_quadratic'], '.3f')} "
            f"(threshold {KAPPA_THRESHOLD}), "
            f"hallucination_rate={metrics['hallucination_rate']:.3f} "
            f"(threshold {HALLUCINATION_RATE_THRESHOLD}), "
            f"caught/reference-positive={metrics['caught']}/{metrics['reference_positive']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
