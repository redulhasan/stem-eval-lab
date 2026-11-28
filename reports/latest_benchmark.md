# Fixture calibration report

Source: `data/sample_eval_logs.jsonl` (recorded labels, n=24)

These statistics describe the supplied labels. The bundled fixture is AI-authored synthetic test data with simulated verdicts, not observed model performance or a human annotation study.

## Overall Metrics

| Metric                           | Value         |
|----------------------------------|---------------|
| Records evaluated                | 24            |
| Quadratic Weighted Cohen's Kappa | 0.926         |
| Exact score agreement            | 75.0%         |
| Hallucination precision          | 0.833         |
| Hallucination recall             | 0.833         |
| Hallucination F1                 | 0.833         |
| Judge hallucination rate         | 25.0%         |
| Reference-positive rate          | 25.0%         |
| Reference positives caught       | 5/6           |
| Recorded mean latency (ms)       | not evaluable |
| Latency records                  | 0             |

## Hallucination Rate by Category

| Category        |   n | Reference rate   | Judge rate   | Caught/positive   |
|-----------------|-----|------------------|--------------|-------------------|
| EN-BN Bilingual |   8 | 25.0%            | 25.0%        | 1/2               |
| Mathematics     |   8 | 25.0%            | 25.0%        | 2/2               |
| Physics         |   8 | 25.0%            | 25.0%        | 2/2               |

## Offline Fixture Regression Gate

**PASS** — requires Cohen's Kappa >= 0.7 and judge hallucination rate <= 25%, evaluable reference positives, and at least one true positive. Passing is not model or subgroup readiness certification.
