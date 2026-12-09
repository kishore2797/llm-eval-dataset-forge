# llm-eval-dataset-forge

[![CI](https://github.com/kishore2797/llm-eval-dataset-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/kishore2797/llm-eval-dataset-forge/actions/workflows/ci.yml)

Zero-dependency Python 3 golden LLM evaluation dataset builder, exact/n-gram leakage detector, multi-criteria grader (`pass@k`), and paired bootstrap regression scorecard.

## Architecture

```mermaid
flowchart LR
  Catalog["EvalExample Catalog"] --> Split["split_dataset (Seeded Stratified Split)"]
  Split -->|"train + eval"| Leak["detect_leakage (SHA-256 Exact + N-Gram Jaccard)"]
  Split -->|"eval"| Grader["grade_example (Exact / Numeric / JSON Schema / Rubric / pass@k)"]
  Grader -->|"baseline + candidate"| Boot["compare_runs (Paired Bootstrap 95% CI)"]
  Boot --> CLI["src.cli (Markdown / JSON Scorecard)"]
```

## Features

- **Deterministic Stratified Splits (`src/dataset.py`)**: Seeded `train` / `val` / `eval` partitioning stratified by category or metadata key.
- **Leakage Auditing (`detect_leakage`)**: Detects exact normalized prompt duplicates and word n-gram Jaccard overlaps between `train` and `eval`.
- **Multi-Criteria Graders (`src/grader.py`)**:
  - `score_exact_match` (normalized or strict)
  - `score_numeric_tolerance` (extracts numeric values with relative/absolute tolerances)
  - `score_json_schema` (nested objects, required keys, enums, types, length/range bounds, `additionalProperties`)
  - `score_rubric` (weighted required/forbidden keywords, word bounds, regex)
  - `pass_at_k` (unbiased $1 - \binom{n - c}{k} / \binom{n}{k}$ estimator)
- **Bootstrap Regression Diff (`compare_runs`)**: Paired seeded bootstrap resampling computing 95% confidence intervals, `p_regression`, and per-category deltas.

## Quick Start & Sample Output

```bash
python3 -m src.cli
```

```markdown
# Eval Forge Scorecard (seed=42)

- **Split sizes**: train=6, val=3, eval=3
- **Leakage audit**: clean=True (exact=0, ngram=0, rate=0.0)

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Mean Score | 0.5889 | 1.0000 | +0.4111 |
| pass@2 | 1.0000 | 1.0000 | +0.0000 |

- **95% Bootstrap CI (500 resamples)**: [+0.2333, +0.5000]
- **Significant Regression**: False | **Significant Improvement**: True
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```
