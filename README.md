# STEM Eval Lab

A reproducible, offline-first evaluation-engineering prototype for structured LLM-as-a-judge verdicts in mathematics, physics and English-Bengali scientific reasoning.

**Scope:** engineering demonstration, not a validated benchmark, leaderboard, or production deployment gate. The included 24 cases and simulated verdicts were newly AI-authored for this release candidate. No model calls, human ratings, or latency measurements are implied by the fixture.

## What it demonstrates

- Strict structured verdict validation with Pydantic.
- Paired reference/judge score agreement (quadratic weighted Cohen's kappa), precision, recall, F1, and subgroup detection coverage.
- Fail-closed handling of undefined agreement, zero reference positives, and missed detection in the overall regression gate.
- Optional OpenAI-compatible judge runner with complete input validation, bounded retries and sanitized errors.
- Offline CLI, regression tests, hash-checked dependency lock, and non-root Docker configuration.

```mermaid
flowchart LR
  A[Reference prompts] --> B[Candidate answers]
  B --> C[Structured judge verdict]
  C --> D[Paired reference and judge labels]
  D --> E[Agreement and detection metrics]
  E --> F[Fixture regression checks]
```

## Quickstart

Python 3.11 is the target runtime. Clone or extract this repository and enter its root directory. Use a fresh virtual environment (activate it for your OS before installation).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements.lock
python -m pytest -q
python -m src.judge --demo
python -m src.calibration --check-gate
```

No API credentials are needed for these commands. Package installation requires access to the package index. The exact locked environment and Docker build must be validated on the release tree before publishing.

```bash
docker build -t stem-eval-lab .
docker run --rm --network none stem-eval-lab
```

## Synthetic demonstration

The fixture contains eight examples in each of three domains, with six deliberately erroneous responses and simulated judge labels that include a missed detection and a false positive. It exercises the reporting pipeline, not an actual judge model.

| Fixture calculation | Result |
|---|---:|
| Records | 24 |
| Weighted kappa | 0.926 |
| Exact score agreement | 75.0% |
| True positives / false positives / false negatives / true negatives | 5 / 1 / 1 / 17 |
| Precision / recall / F1 | 0.833 / 0.833 / 0.833 |
| English-Bengali error detection | 1/2 |
| Recorded latency | Not evaluable |

See the [generated fixture report](reports/latest_benchmark.md) and [provenance record](data/PROVENANCE.md). These values are by construction; they must never be quoted as measured model performance. The sample intentionally exposes a bilingual missed detection even when its aggregate regression gate passes. The gate is a legacy engineering smoke check (kappa >= 0.70, flag rate <= 25%, nonzero reference positives and at least one true positive), not a statistical or production acceptance threshold. The flag-rate ceiling depends on fixture composition and is inappropriate as a universal model-quality criterion.

## Optional live evaluation

This command sends the supplied prompts, reference answers and candidate responses to the configured provider and may incur costs. Obtain permission to share inputs, review provider privacy and pricing, and never use sensitive data. No live calls are part of the bundled demo.

```bash
cp .env.example .env
# Configure your own LLM_API_KEY, LLM_BASE_URL and JUDGE_MODEL locally.
python -m src.judge --dataset data/golden_dataset.jsonl --responses your_responses.jsonl
```

Response JSONL requires `id` and `model_response`. Every row is checked before a provider client is created; invalid, duplicate, unknown and empty inputs are rejected. A nonempty subset of dataset IDs is allowed. Live verdicts are written to the git-ignored `reports/live_judge_results.jsonl`. To compute paired metrics, join independently obtained reference scores and flags to the live outputs, including `category`. `reference_score` and `reference_hallucination` are deliberately named without implying a human annotator. The SDK's automatic retries are disabled; the explicit retry loop limits attempts. Provider bodies and validation inputs are excluded from terminal errors. Prompt injection and actual provider behavior remain unvalidated.

## Limitations and next research milestone

This is a small authored test fixture, not representative sampling. The synthetic scores and flags were specified in advance to exercise code paths; no inter-rater study, human audit, live comparison, or measured latency is provided. The next research milestone is a separately licensed, independently annotated frozen evaluation set with adequate bilingual positive cases, evaluated across models under an explicit cost budget. A passing fixture gate does not certify a judge, a subgroup, or any deployment.

## Layout

- `data/`: newly authored prompts, answers, synthetic paired labels and provenance.
- `src/`: rubric schema, optional judge runner and metric CLI.
- `tests/`: data checks, regression tests and real-SDK mock-transport tests.
- `reports/`: deterministic fixture calculation.
- `.github/workflows/`: offline CI configuration for the Python 3.11 target.

## License and lineage

MIT (see [LICENSE](LICENSE)). The implementation adapts the owner's prior MIT-licensed prototype; this separate release includes no historical Git objects, historical dataset or derived historical report. The new fixture is original AI-assisted test material contributed for this project under the same MIT terms. No third-party dataset was imported. See the provenance record for the authorship and review limitations.
