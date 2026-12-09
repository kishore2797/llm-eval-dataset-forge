"""Reproducible golden LLM eval dataset builder, leakage detector, and grader."""

from .dataset import (
    DatasetSplit,
    EvalExample,
    LeakageMatch,
    LeakageReport,
    detect_leakage,
    split_dataset,
)
from .grader import (
    BootstrapComparison,
    ExampleGrade,
    compare_runs,
    grade_example,
    pass_at_k,
    score_exact_match,
    score_json_schema,
    score_numeric_tolerance,
    score_rubric,
)

__all__ = [
    "BootstrapComparison",
    "DatasetSplit",
    "EvalExample",
    "ExampleGrade",
    "LeakageMatch",
    "LeakageReport",
    "compare_runs",
    "detect_leakage",
    "grade_example",
    "pass_at_k",
    "score_exact_match",
    "score_json_schema",
    "score_numeric_tolerance",
    "score_rubric",
    "split_dataset",
]
