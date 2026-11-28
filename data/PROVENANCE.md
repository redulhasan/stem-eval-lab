# Synthetic fixture provenance

Prepared on 2026-11-28 for STEM Eval Lab.

## Sources and scope

All 24 prompts, reference answers, misconception descriptions, candidate answers and simulated labels in the two JSONL files were newly composed by ChatGPT for this engineering demonstration. No third-party benchmark, textbook passage, historical dataset, provider trace or personal data was imported. Standard mathematical and scientific facts are used as subject matter. The new material is contributed under the repository's MIT terms, subject to the owner's publication approval; this is not a legal certification or proof of copyrightability. Code is adapted from the owner's existing MIT-licensed prototype, with its notice retained. Prior fixture files and derived results are intentionally excluded.

## Files and label design

| File | Content |
|---|---|
| `golden_dataset.jsonl` | 24 introductory prompts and reference answers; 8 each mathematics, physics, English-Bengali |
| `sample_eval_logs.jsonl` | 24 authored responses, synthetic reference and judge scores/flags, explicit label source and scenario rationale |

`label_source` is `synthetic_simulation` for every row. Scores on the 1-5 scale are authored examples for agreement calculations, not independent rubric ratings. A reference flag indicates a deliberately included material factual, reasoning or translation error, not mere brevity. A simulated judge flag may intentionally disagree with the reference. The scenarios contain five true positives, one false positive, one false negative and seventeen true negatives. The bilingual false negative and false positive exercise subgroup diagnostics. The reference scores and simulated scores are not intended to establish a real calibration target. No model name or measured latency is stored.

## Verification boundaries

The reference answers and literal candidate responses were reviewed for arithmetic, physics assumptions and Bengali meaning during preparation, by the same AI author. This is not independent human review. The deterministic tests validate identity, category balance, field integrity, confusion counts and metric behavior. They do not establish representativeness, annotation reliability, freedom from all errors or externally verified rights. Do not use these fixture scores as observed model metrics. Actual research requires separately documented sources/permissions, an annotation protocol, independent review and provider execution traces.
