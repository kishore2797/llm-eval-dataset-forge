"""Multi-criteria LLM output graders, pass@k estimator, and bootstrap regression diff."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dataset import EvalExample, normalize_text


_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


def score_exact_match(output: Any, expected: Any, normalize: bool = True) -> float:
    """Return 1.0 if output matches expected (optionally whitespace/case normalized)."""
    if normalize:
        return 1.0 if normalize_text(str(output)) == normalize_text(str(expected)) else 0.0
    return 1.0 if str(output) == str(expected) else 0.0


def _extract_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value).strip().replace(",", "")
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    try:
        parsed = float(matches[-1])
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


def score_numeric_tolerance(
    output: Any,
    expected: float | int | str,
    abs_tol: float = 1e-3,
    rel_tol: float = 1e-2,
) -> float:
    """Return 1.0 if extracted numeric value is within tolerance of expected."""
    got = _extract_number(output)
    want = _extract_number(expected)
    if got is None or want is None:
        return 0.0
    return 1.0 if math.isclose(got, want, rel_tol=rel_tol, abs_tol=abs_tol) else 0.0


def _parse_json_candidate(output: Any) -> Tuple[Optional[Any], Optional[str]]:
    if not isinstance(output, str):
        return output, None
    raw = output.strip()
    fence = _CODE_FENCE_RE.match(raw)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc.msg}"


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return False


def _validate_schema_node(value: Any, schema: Dict[str, Any], path: str, errors: List[str]) -> None:
    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_json_type(value, expected_type):
        errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
        return

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: length {len(value)} > maxLength {schema['maxLength']}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}.{req}: missing required field")
        props = schema.get("properties", {})
        for key, prop_schema in props.items():
            if key in value and isinstance(prop_schema, dict):
                _validate_schema_node(value[key], prop_schema, f"{path}.{key}", errors)
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            for key in sorted(extra):
                errors.append(f"{path}.{key}: unexpected additional property")

    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_schema_node(item, item_schema, f"{path}[{idx}]", errors)


def score_json_schema(output: Any, schema: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Validate output against a JSON Schema subset; returns (1.0|0.0, errors)."""
    parsed, parse_err = _parse_json_candidate(output)
    if parse_err:
        return 0.0, [parse_err]
    errors: List[str] = []
    _validate_schema_node(parsed, schema, "$", errors)
    return (1.0 if not errors else 0.0), errors


def score_rubric(output: Any, rubric: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """Score output against weighted rubric criteria (keywords, forbidden, length, regex)."""
    text = str(output)
    text_lower = text.lower()
    criteria = rubric.get("criteria")

    if not criteria:
        criteria = []
        if rubric.get("required_keywords"):
            criteria.append({
                "name": "required_keywords",
                "type": "required_keywords",
                "target": rubric["required_keywords"],
                "weight": 1.0,
            })
        if rubric.get("forbidden_keywords"):
            criteria.append({
                "name": "forbidden_keywords",
                "type": "forbidden_keywords",
                "target": rubric["forbidden_keywords"],
                "weight": 1.0,
            })
        if "min_words" in rubric:
            criteria.append({
                "name": "min_words",
                "type": "min_words",
                "target": rubric["min_words"],
                "weight": 0.5,
            })

    if not criteria:
        return 1.0, {}

    total_weight = 0.0
    weighted_sum = 0.0
    breakdown: Dict[str, float] = {}

    for item in criteria:
        name = str(item["name"])
        ctype = item["type"]
        target = item["target"]
        weight = float(item.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"Rubric weight must be > 0 for {name!r}")

        if ctype == "required_keywords":
            kws = [str(k).lower() for k in target]
            subscore = sum(1 for k in kws if k in text_lower) / len(kws) if kws else 1.0
        elif ctype == "forbidden_keywords":
            kws = [str(k).lower() for k in target]
            subscore = 0.0 if any(k in text_lower for k in kws) else 1.0
        elif ctype == "min_words":
            subscore = 1.0 if len(text.split()) >= int(target) else 0.0
        elif ctype == "max_words":
            subscore = 1.0 if len(text.split()) <= int(target) else 0.0
        elif ctype == "regex":
            subscore = 1.0 if re.search(str(target), text) else 0.0
        else:
            raise ValueError(f"Unsupported rubric criterion type: {ctype!r}")

        breakdown[name] = round(subscore, 4)
        weighted_sum += weight * subscore
        total_weight += weight

    return round(weighted_sum / total_weight, 4) if total_weight > 0 else 1.0, breakdown


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not (0 <= c <= n):
        raise ValueError("c must satisfy 0 <= c <= n")
    if not (1 <= k <= n):
        raise ValueError("k must satisfy 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


@dataclass(frozen=True)
class ExampleGrade:
    """Aggregated multi-sample grade for a single evaluation example."""

    example_id: str
    category: str
    mean_score: float
    best_score: float
    pass_rate: float
    pass_at_k: float
    k: int
    n_samples: int
    errors: List[str]


def _score_single_output(example: EvalExample, output: Any) -> Tuple[float, List[str]]:
    cfg = example.grading or {"mode": "exact_match"}
    mode = cfg.get("mode", "exact_match")
    errors: List[str] = []

    if mode == "exact_match":
        return score_exact_match(output, example.expected, normalize=cfg.get("normalize", True)), errors
    if mode == "numeric":
        return (
            score_numeric_tolerance(
                output,
                example.expected,
                abs_tol=float(cfg.get("abs_tol", 1e-3)),
                rel_tol=float(cfg.get("rel_tol", 1e-2)),
            ),
            errors,
        )
    if mode == "json_schema":
        return score_json_schema(output, cfg["schema"])
    if mode == "rubric":
        score, _ = score_rubric(output, cfg["rubric"])
        return score, errors
    if mode == "composite":
        weights = cfg.get("weights", {})
        total_w = 0.0
        acc = 0.0
        if "schema" in cfg and weights.get("json_schema", 0.0) > 0:
            s_val, s_err = score_json_schema(output, cfg["schema"])
            w = float(weights["json_schema"])
            acc += w * s_val
            total_w += w
            errors.extend(s_err)
        if "rubric" in cfg and weights.get("rubric", 0.0) > 0:
            r_val, _ = score_rubric(output, cfg["rubric"])
            w = float(weights["rubric"])
            acc += w * r_val
            total_w += w
        if weights.get("numeric", 0.0) > 0:
            n_val = score_numeric_tolerance(output, example.expected)
            w = float(weights["numeric"])
            acc += w * n_val
            total_w += w
        if weights.get("exact_match", 0.0) > 0:
            e_val = score_exact_match(output, example.expected)
            w = float(weights["exact_match"])
            acc += w * e_val
            total_w += w
        return (round(acc / total_w, 4) if total_w > 0 else 0.0), errors

    raise ValueError(f"Unsupported grading mode: {mode!r}")


def grade_example(
    example: EvalExample,
    outputs: Sequence[Any],
    k: int = 1,
    pass_threshold: float = 0.8,
) -> ExampleGrade:
    """Grade 1..N sampled candidate outputs for an example and compute pass@k."""
    if not outputs:
        raise ValueError("outputs must contain at least one candidate")
    effective_k = min(k, len(outputs))
    scores: List[float] = []
    all_errors: List[str] = []

    for out in outputs:
        score, errs = _score_single_output(example, out)
        scores.append(score)
        all_errors.extend(errs)

    n = len(scores)
    c = sum(1 for s in scores if s >= pass_threshold)
    return ExampleGrade(
        example_id=example.id,
        category=example.category,
        mean_score=round(sum(scores) / n, 4),
        best_score=round(max(scores), 4),
        pass_rate=round(c / n, 4),
        pass_at_k=round(pass_at_k(n, c, effective_k), 4),
        k=effective_k,
        n_samples=n,
        errors=all_errors,
    )


@dataclass(frozen=True)
class BootstrapComparison:
    """Paired bootstrap regression comparison between baseline and candidate runs."""

    baseline_mean: float
    candidate_mean: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_regression: float
    significant_regression: bool
    significant_improvement: bool
    n_examples: int
    n_bootstrap: int
    per_category_delta: Dict[str, float]


def compare_runs(
    baseline_grades: Sequence[ExampleGrade],
    candidate_grades: Sequence[ExampleGrade],
    seed: int = 42,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
) -> BootstrapComparison:
    """Run paired seeded bootstrap resampling on per-example mean scores."""
    if not baseline_grades or len(baseline_grades) != len(candidate_grades):
        raise ValueError("baseline_grades and candidate_grades must be non-empty and equal length")
    if n_bootstrap < 50:
        raise ValueError("n_bootstrap must be >= 50")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    cand_by_id = {g.example_id: g for g in candidate_grades}
    deltas: List[float] = []
    base_scores: List[float] = []
    cand_scores: List[float] = []
    cat_deltas: Dict[str, List[float]] = {}

    for b in baseline_grades:
        if b.example_id not in cand_by_id:
            raise ValueError(f"Missing candidate grade for example_id={b.example_id!r}")
        c = cand_by_id[b.example_id]
        diff = c.mean_score - b.mean_score
        deltas.append(diff)
        base_scores.append(b.mean_score)
        cand_scores.append(c.mean_score)
        cat_deltas.setdefault(b.category, []).append(diff)

    n = len(deltas)
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()

    low_idx = max(0, int(math.floor((alpha / 2.0) * (n_bootstrap - 1))))
    high_idx = min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_bootstrap - 1))))
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]
    p_reg = sum(1 for m in boot_means if m < 0.0) / n_bootstrap

    b_mean = sum(base_scores) / n
    c_mean = sum(cand_scores) / n
    mean_delta = c_mean - b_mean

    per_cat = {cat: round(sum(vals) / len(vals), 4) for cat, vals in sorted(cat_deltas.items())}

    return BootstrapComparison(
        baseline_mean=round(b_mean, 4),
        candidate_mean=round(c_mean, 4),
        mean_delta=round(mean_delta, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        p_regression=round(p_reg, 4),
        significant_regression=(ci_high < 0.0),
        significant_improvement=(ci_low > 0.0),
        n_examples=n,
        n_bootstrap=n_bootstrap,
        per_category_delta=per_cat,
    )
