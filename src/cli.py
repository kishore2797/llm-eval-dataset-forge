"""CLI demo generating a golden split, leakage audit, and baseline-vs-candidate scorecard."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from typing import Dict, List

from .dataset import EvalExample, detect_leakage, split_dataset
from .grader import BootstrapComparison, ExampleGrade, compare_runs, grade_example


def build_golden_catalog() -> List[EvalExample]:
    """Construct a deterministic multi-category golden evaluation catalog."""
    invoice_schema = {
        "type": "object",
        "required": ["vendor", "total_usd", "currency"],
        "properties": {
            "vendor": {"type": "string", "minLength": 1},
            "total_usd": {"type": "number", "minimum": 0},
            "currency": {"type": "string", "enum": ["USD", "EUR"]},
        },
        "additionalProperties": False,
    }

    return [
        EvalExample(
            id="math-01",
            prompt="Compute compound value of 1000 at 5 percent for 2 years.",
            expected=1102.5,
            category="math",
            grading={"mode": "numeric", "abs_tol": 0.05},
        ),
        EvalExample(
            id="math-02",
            prompt="What is 18 percent of 450?",
            expected=81.0,
            category="math",
            grading={"mode": "numeric", "abs_tol": 0.01},
        ),
        EvalExample(
            id="math-03",
            prompt="Convert 3600 seconds per hour to minutes per day.",
            expected=1440.0,
            category="math",
            grading={"mode": "numeric", "abs_tol": 0.01},
        ),
        EvalExample(
            id="math-04",
            prompt="Calculate harmonic mean of 4 and 12.",
            expected=6.0,
            category="math",
            grading={"mode": "numeric", "abs_tol": 0.01},
        ),
        EvalExample(
            id="json-01",
            prompt="Extract vendor Acme Cloud total 245.50 USD into JSON.",
            expected={"vendor": "Acme Cloud", "total_usd": 245.5, "currency": "USD"},
            category="extraction",
            grading={"mode": "json_schema", "schema": invoice_schema},
        ),
        EvalExample(
            id="json-02",
            prompt="Extract vendor Northwind Storage total 980 EUR into JSON.",
            expected={"vendor": "Northwind Storage", "total_usd": 980, "currency": "EUR"},
            category="extraction",
            grading={"mode": "json_schema", "schema": invoice_schema},
        ),
        EvalExample(
            id="json-03",
            prompt="Extract vendor Atlas Compute total 150 USD into JSON.",
            expected={"vendor": "Atlas Compute", "total_usd": 150, "currency": "USD"},
            category="extraction",
            grading={"mode": "json_schema", "schema": invoice_schema},
        ),
        EvalExample(
            id="json-04",
            prompt="Extract vendor Orbit Telemetry total 420.25 USD into JSON.",
            expected={"vendor": "Orbit Telemetry", "total_usd": 420.25, "currency": "USD"},
            category="extraction",
            grading={"mode": "json_schema", "schema": invoice_schema},
        ),
        EvalExample(
            id="rubric-01",
            prompt="Explain why exponential backoff with jitter prevents thundering herds.",
            expected="",
            category="reasoning",
            grading={
                "mode": "rubric",
                "rubric": {
                    "required_keywords": ["backoff", "jitter", "retry"],
                    "forbidden_keywords": ["ignore errors"],
                    "min_words": 8,
                },
            },
        ),
        EvalExample(
            id="rubric-02",
            prompt="Summarize why idempotency keys are required for payment retries.",
            expected="",
            category="reasoning",
            grading={
                "mode": "rubric",
                "rubric": {
                    "required_keywords": ["idempotency", "duplicate", "retry"],
                    "forbidden_keywords": ["skip validation"],
                    "min_words": 8,
                },
            },
        ),
        EvalExample(
            id="rubric-03",
            prompt="Describe how TLS certificate pinning mitigates rogue CA risks.",
            expected="",
            category="reasoning",
            grading={
                "mode": "rubric",
                "rubric": {
                    "required_keywords": ["certificate", "pinning", "trust"],
                    "forbidden_keywords": ["disable tls"],
                    "min_words": 8,
                },
            },
        ),
        EvalExample(
            id="rubric-04",
            prompt="Explain how consistent hashing minimizes cache key remapping.",
            expected="",
            category="reasoning",
            grading={
                "mode": "rubric",
                "rubric": {
                    "required_keywords": ["consistent", "hash", "remap"],
                    "forbidden_keywords": ["flush all"],
                    "min_words": 8,
                },
            },
        ),
    ]


def _simulate_outputs(examples: List[EvalExample]) -> tuple[Dict[str, List[object]], Dict[str, List[object]]]:
    baseline: Dict[str, List[object]] = {}
    candidate: Dict[str, List[object]] = {}

    for ex in examples:
        if ex.category == "math":
            baseline[ex.id] = [ex.expected, float(ex.expected) + 25.0]
            candidate[ex.id] = [ex.expected, ex.expected]
        elif ex.category == "extraction":
            baseline[ex.id] = [json.dumps(ex.expected), '{"vendor": "bad"}']
            candidate[ex.id] = [json.dumps(ex.expected), json.dumps(ex.expected)]
        else:
            kws = ex.grading["rubric"]["required_keywords"]
            good = f"Using {' and '.join(kws)} ensures safe distributed system behavior under load."
            weak = f"Just {kws[0]} without additional safeguards."
            baseline[ex.id] = [good, weak]
            candidate[ex.id] = [good, good]
    return baseline, candidate


def run_scorecard(seed: int = 42, n_bootstrap: int = 500) -> Dict[str, object]:
    catalog = build_golden_catalog()
    split = split_dataset(catalog, ratios=(0.5, 0.25, 0.25), seed=seed, stratify_by="category")
    leakage = detect_leakage(split.train, split.eval)

    eval_items = split.eval
    base_outputs, cand_outputs = _simulate_outputs(eval_items)
    base_grades: List[ExampleGrade] = [grade_example(ex, base_outputs[ex.id], k=2) for ex in eval_items]
    cand_grades: List[ExampleGrade] = [grade_example(ex, cand_outputs[ex.id], k=2) for ex in eval_items]
    comparison: BootstrapComparison = compare_runs(base_grades, cand_grades, seed=seed, n_bootstrap=n_bootstrap)

    return {
        "seed": seed,
        "split_sizes": {"train": len(split.train), "val": len(split.val), "eval": len(split.eval)},
        "leakage": asdict(leakage),
        "comparison": asdict(comparison),
        "baseline_pass_at_2": round(sum(g.pass_at_k for g in base_grades) / len(base_grades), 4),
        "candidate_pass_at_2": round(sum(g.pass_at_k for g in cand_grades) / len(cand_grades), 4),
    }


def format_markdown_scorecard(report: Dict[str, object]) -> str:
    sizes = report["split_sizes"]
    leak = report["leakage"]
    comp = report["comparison"]

    lines = [
        f"# Eval Forge Scorecard (seed={report['seed']})",
        "",
        f"- **Split sizes**: train={sizes['train']}, val={sizes['val']}, eval={sizes['eval']}",
        f"- **Leakage audit**: clean={leak['clean']} (exact={len(leak['exact_matches'])}, ngram={len(leak['ngram_overlaps'])}, rate={leak['leakage_rate']})",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Score | {comp['baseline_mean']:.4f} | {comp['candidate_mean']:.4f} | {comp['mean_delta']:+.4f} |",
        f"| pass@2 | {report['baseline_pass_at_2']:.4f} | {report['candidate_pass_at_2']:.4f} | {report['candidate_pass_at_2'] - report['baseline_pass_at_2']:+.4f} |",
        "",
        f"- **95% Bootstrap CI ({comp['n_bootstrap']} resamples)**: [{comp['ci_low']:+.4f}, {comp['ci_high']:+.4f}]",
        f"- **Significant Regression**: {comp['significant_regression']} | **Significant Improvement**: {comp['significant_improvement']}",
    ]
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run golden eval dataset split, leakage check, and scorecard.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    report = run_scorecard(seed=args.seed, n_bootstrap=args.bootstrap)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown_scorecard(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
