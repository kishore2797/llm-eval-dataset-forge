"""Unit tests for golden eval dataset splitting, leakage checks, grading, and bootstrap diff."""

import unittest

from src.cli import build_golden_catalog, format_markdown_scorecard, run_scorecard
from src.dataset import EvalExample, detect_leakage, split_dataset
from src.grader import (
    compare_runs,
    grade_example,
    pass_at_k,
    score_exact_match,
    score_json_schema,
    score_numeric_tolerance,
    score_rubric,
)


class TestDatasetSplitAndLeakage(unittest.TestCase):
    def test_seeded_stratified_split_is_reproducible_and_disjoint(self) -> None:
        catalog = build_golden_catalog()
        s1 = split_dataset(catalog, ratios=(0.5, 0.25, 0.25), seed=99, stratify_by="category")
        s2 = split_dataset(catalog, ratios=(0.5, 0.25, 0.25), seed=99, stratify_by="category")

        self.assertEqual([x.id for x in s1.train], [x.id for x in s2.train])
        self.assertEqual([x.id for x in s1.val], [x.id for x in s2.val])
        self.assertEqual([x.id for x in s1.eval], [x.id for x in s2.eval])

        all_ids = {x.id for x in s1.train} | {x.id for x in s1.val} | {x.id for x in s1.eval}
        self.assertEqual(len(all_ids), len(catalog))
        self.assertEqual(len({x.category for x in s1.eval}), 3)

        with self.assertRaises(ValueError):
            split_dataset(catalog, ratios=(0.5, 0.5, 0.5))

    def test_exact_and_ngram_leakage_detection(self) -> None:
        train = [
            EvalExample(id="tr-1", prompt="Explain how exponential backoff with jitter prevents thundering herds.", expected=""),
            EvalExample(id="tr-2", prompt="Convert 3600 seconds per hour to minutes per day.", expected="1440"),
        ]
        eval_set = [
            EvalExample(id="ev-exact", prompt="  Explain how exponential backoff with jitter prevents thundering herds! ", expected=""),
            EvalExample(id="ev-ngram", prompt="Explain how exponential backoff with jitter prevents thundering herd storms.", expected=""),
            EvalExample(id="ev-clean", prompt="Summarize why idempotency keys matter for payment retries.", expected=""),
        ]

        report = detect_leakage(train, eval_set, ngram_size=4, jaccard_threshold=0.5)
        self.assertFalse(report.clean)
        self.assertEqual(len(report.exact_matches), 1)
        self.assertEqual(report.exact_matches[0].eval_id, "ev-exact")
        self.assertEqual(len(report.ngram_overlaps), 1)
        self.assertEqual(report.ngram_overlaps[0].eval_id, "ev-ngram")
        self.assertEqual(report.leaked_eval_count, 2)
        self.assertAlmostEqual(report.leakage_rate, round(2 / 3, 4))


class TestGradersAndBootstrap(unittest.TestCase):
    def test_exact_numeric_json_schema_and_rubric_graders(self) -> None:
        self.assertEqual(score_exact_match("  Hello, World! ", "hello world"), 1.0)
        self.assertEqual(score_exact_match("Hello", "World"), 0.0)

        self.assertEqual(score_numeric_tolerance("The answer is 1,102.50 USD", 1102.5), 1.0)
        self.assertEqual(score_numeric_tolerance("not a number", 10.0), 0.0)
        self.assertEqual(score_numeric_tolerance(True, 1), 0.0)

        schema = {
            "type": "object",
            "required": ["count", "status"],
            "properties": {
                "count": {"type": "integer", "minimum": 1},
                "status": {"type": "string", "enum": ["ok", "fail"]},
            },
            "additionalProperties": False,
        }
        ok_score, ok_errs = score_json_schema('```json\n{"count": 3, "status": "ok"}\n```', schema)
        self.assertEqual(ok_score, 1.0)
        self.assertEqual(ok_errs, [])

        bad_score, bad_errs = score_json_schema('{"count": true, "status": "unknown", "extra": 1}', schema)
        self.assertEqual(bad_score, 0.0)
        self.assertGreaterEqual(len(bad_errs), 3)

        r_score, breakdown = score_rubric(
            "Use exponential backoff and jitter on retry.",
            {
                "criteria": [
                    {"name": "req", "type": "required_keywords", "target": ["backoff", "jitter"], "weight": 2.0},
                    {"name": "forbid", "type": "forbidden_keywords", "target": ["ignore"], "weight": 1.0},
                ]
            },
        )
        self.assertEqual(r_score, 1.0)
        self.assertEqual(breakdown["req"], 1.0)

    def test_pass_at_k_unbiased_estimator_and_composite_grading(self) -> None:
        self.assertAlmostEqual(pass_at_k(5, 2, 1), 0.4)
        self.assertAlmostEqual(pass_at_k(5, 2, 4), 1.0)
        self.assertAlmostEqual(pass_at_k(5, 0, 3), 0.0)

        ex = EvalExample(
            id="comp-1",
            prompt="Return JSON with rate=42 and mention backoff.",
            expected=42,
            grading={
                "mode": "composite",
                "schema": {
                    "type": "object",
                    "required": ["rate", "note"],
                    "properties": {"rate": {"type": "integer"}, "note": {"type": "string"}},
                },
                "rubric": {"required_keywords": ["backoff"]},
                "weights": {"json_schema": 0.6, "rubric": 0.4},
            },
        )
        grade = grade_example(ex, ['{"rate": 42, "note": "use backoff"}', "bad json"], k=2, pass_threshold=0.9)
        self.assertEqual(grade.best_score, 1.0)
        self.assertEqual(grade.pass_rate, 0.5)
        self.assertEqual(grade.pass_at_k, 1.0)

    def test_bootstrap_comparison_detects_regression_and_improvement(self) -> None:
        base = [
            grade_example(EvalExample(id=f"q{i}", prompt=f"p{i}", expected="ok", category="qa"), ["ok"])
            for i in range(10)
        ]
        worse = [
            grade_example(EvalExample(id=f"q{i}", prompt=f"p{i}", expected="ok", category="qa"), ["bad"])
            for i in range(10)
        ]
        reg = compare_runs(base, worse, seed=7, n_bootstrap=300)
        self.assertTrue(reg.significant_regression)
        self.assertFalse(reg.significant_improvement)
        self.assertLess(reg.ci_high, 0.0)

        imp = compare_runs(worse, base, seed=7, n_bootstrap=300)
        self.assertTrue(imp.significant_improvement)
        self.assertGreater(imp.ci_low, 0.0)


class TestCliScorecard(unittest.TestCase):
    def test_cli_scorecard_deterministic_output(self) -> None:
        report = run_scorecard(seed=42, n_bootstrap=300)
        self.assertTrue(report["leakage"]["clean"])
        self.assertTrue(report["comparison"]["significant_improvement"])
        md = format_markdown_scorecard(report)
        self.assertIn("Eval Forge Scorecard", md)
        self.assertIn("95% Bootstrap CI", md)


if __name__ == "__main__":
    unittest.main()
