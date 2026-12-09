"""Dataset splitting and exact/n-gram leakage detection utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class EvalExample:
    """Single golden evaluation example with grading specification."""

    id: str
    prompt: str
    expected: Any
    category: str = "general"
    difficulty: str = "medium"
    grading: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetSplit:
    """Deterministic train / val / eval split result."""

    train: List[EvalExample]
    val: List[EvalExample]
    eval: List[EvalExample]
    seed: int
    stratify_by: Optional[str]


@dataclass(frozen=True)
class LeakageMatch:
    """Detected overlap between a training item and an evaluation item."""

    train_id: str
    eval_id: str
    match_type: str  # "exact" or "ngram"
    similarity: float


@dataclass(frozen=True)
class LeakageReport:
    """Summary of exact and n-gram leakage checks across splits."""

    exact_matches: List[LeakageMatch]
    ngram_overlaps: List[LeakageMatch]
    eval_size: int
    leaked_eval_count: int
    leakage_rate: float
    clean: bool


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _word_ngrams(tokens: Sequence[str], n: int) -> Set[Tuple[str, ...]]:
    if not tokens:
        return set()
    eff_n = min(n, len(tokens))
    return {tuple(tokens[i : i + eff_n]) for i in range(len(tokens) - eff_n + 1)}


def _prompt_digest(example: EvalExample) -> str:
    norm = normalize_text(example.prompt)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def split_dataset(
    examples: Sequence[EvalExample],
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    stratify_by: Optional[str] = "category",
) -> DatasetSplit:
    """Deterministically split examples into train/val/eval subsets."""
    if len(ratios) != 3:
        raise ValueError("ratios must be a 3-tuple (train, val, eval)")
    if any(r < 0.0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be non-negative and sum to 1.0, got {ratios}")

    seen_ids: Set[str] = set()
    for ex in examples:
        if ex.id in seen_ids:
            raise ValueError(f"Duplicate example id: {ex.id!r}")
        seen_ids.add(ex.id)

    rng = random.Random(seed)

    def allocate_group(items: List[EvalExample]) -> Tuple[List[EvalExample], List[EvalExample], List[EvalExample]]:
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        # Ensure non-empty eval/val when group is large enough and ratio > 0
        if ratios[2] > 0.0 and n >= 3 and n_train + n_val == n:
            if n_val > 1:
                n_val -= 1
            elif n_train > 1:
                n_train -= 1
        train_part = shuffled[:n_train]
        val_part = shuffled[n_train : n_train + n_val]
        eval_part = shuffled[n_train + n_val :]
        return train_part, val_part, eval_part

    train: List[EvalExample] = []
    val: List[EvalExample] = []
    eval_set: List[EvalExample] = []

    if stratify_by:
        buckets: Dict[str, List[EvalExample]] = defaultdict(list)
        for ex in examples:
            key = str(getattr(ex, stratify_by, ex.metadata.get(stratify_by, "default")))
            buckets[key].append(ex)
        for key in sorted(buckets.keys()):
            tr, va, ev = allocate_group(buckets[key])
            train.extend(tr)
            val.extend(va)
            eval_set.extend(ev)
    else:
        tr, va, ev = allocate_group(list(examples))
        train.extend(tr)
        val.extend(va)
        eval_set.extend(ev)

    return DatasetSplit(train=train, val=val, eval=eval_set, seed=seed, stratify_by=stratify_by)


def detect_leakage(
    train: Sequence[EvalExample],
    eval_set: Sequence[EvalExample],
    ngram_size: int = 4,
    jaccard_threshold: float = 0.5,
) -> LeakageReport:
    """Detect exact prompt duplicates and n-gram Jaccard overlap between train and eval."""
    if ngram_size < 1:
        raise ValueError("ngram_size must be >= 1")
    if not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError("jaccard_threshold must be in (0, 1]")

    exact_matches: List[LeakageMatch] = []
    ngram_overlaps: List[LeakageMatch] = []
    leaked_eval_ids: Set[str] = set()

    train_index: List[Tuple[EvalExample, str, Set[Tuple[str, ...]]]] = []
    for ex in train:
        tokens = normalize_text(ex.prompt).split()
        train_index.append((ex, _prompt_digest(ex), _word_ngrams(tokens, ngram_size)))

    for ev in eval_set:
        ev_digest = _prompt_digest(ev)
        ev_tokens = normalize_text(ev.prompt).split()
        ev_grams = _word_ngrams(ev_tokens, ngram_size)

        found_exact = False
        for tr, tr_digest, tr_grams in train_index:
            if ev_digest == tr_digest:
                exact_matches.append(
                    LeakageMatch(train_id=tr.id, eval_id=ev.id, match_type="exact", similarity=1.0)
                )
                leaked_eval_ids.add(ev.id)
                found_exact = True
                continue

            if not ev_grams or not tr_grams:
                continue
            union_size = len(ev_grams | tr_grams)
            if union_size == 0:
                continue
            sim = len(ev_grams & tr_grams) / union_size
            if sim >= jaccard_threshold:
                ngram_overlaps.append(
                    LeakageMatch(
                        train_id=tr.id,
                        eval_id=ev.id,
                        match_type="ngram",
                        similarity=round(sim, 4),
                    )
                )
                leaked_eval_ids.add(ev.id)

        if found_exact:
            continue

    eval_size = len(eval_set)
    leaked_count = len(leaked_eval_ids)
    rate = round(leaked_count / eval_size, 4) if eval_size > 0 else 0.0
    return LeakageReport(
        exact_matches=exact_matches,
        ngram_overlaps=ngram_overlaps,
        eval_size=eval_size,
        leaked_eval_count=leaked_count,
        leakage_rate=rate,
        clean=(leaked_count == 0),
    )
