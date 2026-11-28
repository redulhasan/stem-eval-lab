FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app

COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY --chown=10001:10001 . .
RUN chown -R 10001:10001 /app
USER 10001:10001

# Default command: prove the pipeline works end-to-end with no API credits.
CMD ["sh", "-c", "pytest -v && python -m src.judge --demo && python -m src.calibration --input data/sample_eval_logs.jsonl --check-gate"]
