# STEM Eval Lab

An offline-first evaluation-engineering prototype for structured LLM-as-a-judge verdicts, with English-Bengali scientific reasoning evaluated alongside mathematics and physics.

Engineering demonstration using a synthetic 24-case fixture; not a validated benchmark. Metrics below are by construction, not measured model performance.

## Why it matters

Judging free-text science answers with a language model only produces a usable signal if the verdict is structured, the agreement with a reference is measured, and the reporting fails closed when the agreement is undefined or a detection is missed. Bilingual scientific reasoning is the part usually left out: an English prompt, a Bengali answer, a translated explanation, and an error that only a bilingual reader would catch. This prototype exercises that path with eight cases per domain and reports English-Bengali error detection separately from the aggregate.

## How it works

```mermaid
flowchart LR
  A[Reference prompts] --> B[Candidate answers]
  B --> C[Structured judge verdict]
  C --> D[Paired reference and judge labels]
  D --> E[Agreement and detection metrics]
  E --> F[Fixture regression checks]
```

- Strict structured verdict validation with Pydantic.
- Paired reference/judge score agreement (quadratic weighted Cohen's kappa), precision, recall, F1, and subgroup detection coverage, including the English-Bengali subgroup.
- Fail-closed handling of undefined agreement, zero reference positives, and missed detection in the overall regression gate.
- Optional OpenAI-compatible judge runner with complete input validation, bounded retries and sanitized errors.
- Offline CLI, regression tests, hash-checked dependency lock, and non-root Docker configuration.
## Results

The fixture holds eight examples in each of three domains (mathematics, physics, English-Bengali), with six deliberately erroneous responses and simulated judge labels that include one missed detection and one false positive. It exercises the reporting pipeline, not a judge model (source: data/PROVENANCE.md, reports/latest_benchmark.md).

| Fixture calculation (synthetic) | Result |
| --- | --- |
| Records | 24 |
| Weighted kappa | 0.926 |
| Exact score agreement | 75.0% |
| True positives / false positives / false negatives / true negatives | 5 / 1 / 1 / 17 |
| Precision / recall / F1 | 0.833 / 0.833 / 0.833 |
| English-Bengali error detection | 1/2 |
| Recorded latency | Not evaluable |

The sample deliberately exposes a bilingual missed detection even when its aggregate regression gate passes. The gate is a legacy engineering smoke check (kappa >= 0.70, flag rate <= 25%, nonzero reference positives and at least one true positive), not a statistical or production acceptance threshold; its flag-rate ceiling depends on fixture composition.

See the generated fixture report and provenance record.

## Quickstart

Python 3.11 is the target runtime. Use a fresh virtual environment.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.lock
python -m pytest -q
python -m src.judge --demo
python -m src.calibration --check-gate
```

No API credentials are needed for these commands; package installation needs access to the package index.

```bash
docker build -t stem-eval-lab .
docker run --rm --network none stem-eval-lab
```

Optional live evaluation sends the supplied prompts, reference answers and candidate responses to the configured provider and may incur costs. No live calls are part of the bundled demo.

```bash
cp .env.example .env
# Configure your own LLM_API_KEY, LLM_BASE_URL and JUDGE_MODEL locally.
python -m src.judge --dataset data/golden_dataset.jsonl --responses your_responses.jsonl
```

Response JSONL requires id and model_response; invalid, duplicate, unknown and empty inputs are rejected, and a nonempty subset of dataset IDs is allowed. Live verdicts are written to the git-ignored reports/live_judge_results.jsonl. To compute paired metrics, join reference scores and flags to the live outputs, including category. reference_score and reference_hallucination are named without implying a human annotator. The SDK's automatic retries are disabled; the explicit retry loop limits attempts. Provider bodies and validation inputs are excluded from terminal errors.

Layout:

- data/: authored prompts, answers, synthetic paired labels and provenance.
- src/: rubric schema, optional judge runner and metric CLI.
- tests/: data checks, regression tests and real-SDK mock-transport tests.
- reports/: deterministic fixture calculation.
- .github/workflows/: offline CI configuration for the Python 3.11 target.
## Limitations
- The fixture is 24 AI-authored cases with scores and flags specified in advance to exercise code paths; it is not representative sampling, and there is no inter-rater study, human audit or live comparison behind it.
- The bilingual subgroup has two reference positives, so English-Bengali detection is reported as 1/2 and cannot separate a judge's translation errors from its reasoning errors.
- No model call or latency is recorded (latency is "not evaluable", 0 records), so nothing here measures throughput, cost or provider behaviour; prompt injection and actual provider behaviour remain unvalidated.
## License

MIT (see LICENSE). The implementation adapts an earlier MIT-licensed prototype, with its notice retained. The fixture is original AI-authored test material contributed under the same MIT terms; no third-party benchmark, textbook passage or historical dataset was imported. See the provenance record for authorship and review limitations.
