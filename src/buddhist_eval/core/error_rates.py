"""CER and WER scoring for single pairs and batches.

CER follows BDRC's reference scorer (``runs/compute_cer.py`` in the Hugging
Face dataset BDRC/tibetan-ocr-benchmark): Tibetan stays in Unicode, a per-item
rate is capped at 1.0, and a missing Prediction scores 1.0. WER scores Tibetan
on Wylie syllables with jiwer.
"""

import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jiwer
from rapidfuzz.distance import Levenshtein

from buddhist_eval.errors import EmptyInputError
from buddhist_eval.utils.text import prepare_cer_text, prepare_text

CATASTROPHIC_THRESHOLD = 0.5
"""An item whose CER is above this counts as catastrophic, as in BDRC's board."""


@dataclass(frozen=True)
class ErrorRateScore:
    """Unrounded error-rate result with edit counts and Reference length."""

    rate: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_length: int


@dataclass(frozen=True)
class CerBatchScore:
    """Unrounded batch CER, with BDRC's aggregates and id bookkeeping.

    Attributes:
        mean: Average of the per-item rates; the Headline Metric.
        median: Median of the per-item rates.
        catastrophic_rate: Share of items whose rate is above 0.5.
        corpus: Total edits over total Reference length (per-item cap not applied).
        items: ErrorRateScore per Reference id.
        missing_ids: Reference ids with no Prediction, each scored 1.0.
        extra_ids: Prediction ids with no Reference, ignored.
    """

    mean: float
    median: float
    catastrophic_rate: float
    corpus: float
    items: Mapping[str, ErrorRateScore]
    missing_ids: tuple[str, ...]
    extra_ids: tuple[str, ...]


@dataclass(frozen=True)
class ErrorRateBatchScore:
    """Unrounded batch error-rate result with per-item scores and bookkeeping."""

    mean: float
    corpus: float
    items: Mapping[str, ErrorRateScore]
    skipped_ids: tuple[str, ...]
    extra_ids: tuple[str, ...]


def score_cer(reference: str, prediction: str, language: str) -> ErrorRateScore:
    """Score Character Error Rate for one Reference/Prediction pair.

    Uses BDRC's method: for ``"bo"`` both texts lose whitespace and placeholder
    letters, and the Prediction is normalized with botok. The rate is the
    Levenshtein distance over the Reference length, capped at 1.0. An empty
    Reference scores 0.0 against an empty Prediction and 1.0 otherwise.

    Args:
        reference: Ground-truth text for one item.
        prediction: Model text for the same item.
        language: ISO 639-1 language code; ``"bo"`` selects BDRC's Tibetan
            preparation.

    Returns:
        An ``ErrorRateScore`` with character-level edits and Reference length.
    """
    return _score_prepared_cer(
        prepare_cer_text(reference, language, is_prediction=False),
        prepare_cer_text(prediction, language, is_prediction=True),
    )


def score_wer(reference: str, prediction: str, language: str) -> ErrorRateScore:
    """Score Word Error Rate for one Reference/Prediction pair.

    Args:
        reference: Ground-truth text for one item.
        prediction: Model text for the same item.
        language: ISO 639-1 language code; ``"bo"`` triggers Wylie conversion.

    Returns:
        An ``ErrorRateScore`` with word-level edits and Reference length.

    Raises:
        EmptyInputError: If the Reference is empty after stripping.
    """
    return _score_single_pair(
        reference, prediction, language, jiwer.process_words, "wer"
    )


def score_cer_batch(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
    language: str,
) -> CerBatchScore:
    """Score Character Error Rate over a batch, as BDRC's reference scorer does.

    Every Reference id is scored, including empty References. A Reference id
    with no Prediction scores 1.0.

    Args:
        references: Mapping from item id to Reference text.
        predictions: Mapping from item id to Prediction text.
        language: ISO 639-1 language code; ``"bo"`` selects BDRC's Tibetan
            preparation.

    Returns:
        A ``CerBatchScore`` with mean, median, catastrophic rate, corpus,
        per-item scores, and missing/extra id lists.

    Raises:
        EmptyInputError: If the batch is empty or every Reference is empty
            after preparation.
    """
    if not references:
        raise EmptyInputError("Batch has no References")

    items: dict[str, ErrorRateScore] = {}
    missing_ids: list[str] = []
    for item_id, reference in references.items():
        prepared_reference = prepare_cer_text(reference, language, is_prediction=False)
        if item_id in predictions:
            prediction = prepare_cer_text(
                predictions[item_id], language, is_prediction=True
            )
            items[item_id] = _score_prepared_cer(prepared_reference, prediction)
        else:
            missing_ids.append(item_id)
            items[item_id] = _missing_prediction_cer(prepared_reference)

    rates = [score.rate for score in items.values()]
    _, corpus = _aggregate_batch_rates(items)
    return CerBatchScore(
        mean=statistics.mean(rates),
        median=statistics.median(rates),
        catastrophic_rate=sum(rate > CATASTROPHIC_THRESHOLD for rate in rates)
        / len(rates),
        corpus=corpus,
        items=items,
        missing_ids=tuple(missing_ids),
        extra_ids=tuple(
            item_id for item_id in predictions if item_id not in references
        ),
    )


def score_wer_batch(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
    language: str,
) -> ErrorRateBatchScore:
    """Score Word Error Rate over a batch of Reference/Prediction pairs.

    Args:
        references: Mapping from item id to Reference text.
        predictions: Mapping from item id to Prediction text.
        language: ISO 639-1 language code; ``"bo"`` triggers Wylie conversion.

    Returns:
        An ``ErrorRateBatchScore`` with mean, corpus, per-item scores, and
        skipped/extra id lists.

    Raises:
        EmptyInputError: If the batch is empty or every item is skipped.
    """
    return _score_batch(references, predictions, language, score_wer)


def _score_prepared_cer(reference: str, prediction: str) -> ErrorRateScore:
    """Count Levenshtein edits between prepared texts and cap the rate at 1.0."""
    substitutions = deletions = insertions = 0
    for op in Levenshtein.editops(reference, prediction):
        if op.tag == "replace":
            substitutions += 1
        elif op.tag == "delete":
            deletions += 1
        else:
            insertions += 1
    edits = substitutions + deletions + insertions
    if reference:
        rate = min(edits / len(reference), 1.0)
    else:
        rate = 0.0 if not prediction else 1.0
    return ErrorRateScore(
        rate=rate,
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=len(reference) - substitutions - deletions,
        reference_length=len(reference),
    )


def _missing_prediction_cer(reference: str) -> ErrorRateScore:
    """Score a Reference with no Prediction: rate 1.0, every character deleted."""
    return ErrorRateScore(
        rate=1.0,
        substitutions=0,
        deletions=len(reference),
        insertions=0,
        hits=0,
        reference_length=len(reference),
    )


def _is_empty_reference(text: str, language: str) -> bool:
    """Return True when a Reference is empty after strip or after preparation.

    Tibetan can strip to non-empty text yet become whitespace-only after Wylie
    (for example a lone tsek), which jiwer treats as zero Reference length.
    """
    if not text.strip():
        return True
    return not prepare_text(text, language).strip()


def _prepare_pair(reference: str, prediction: str, language: str) -> tuple[str, str]:
    """Strip and optionally Wylie-convert both texts; reject empty References.

    Emptiness is decided after stripping and again after preparation, so a
    Tibetan Reference that becomes whitespace-only under Wylie is rejected.
    """
    if _is_empty_reference(reference, language):
        raise EmptyInputError("Reference is empty after preparation")
    return prepare_text(reference, language), prepare_text(prediction, language)


def _build_error_rate_score(rate: float, output: Any) -> ErrorRateScore:
    """Build an ErrorRateScore from a jiwer process_* output."""
    return ErrorRateScore(
        rate=rate,
        substitutions=output.substitutions,
        deletions=output.deletions,
        insertions=output.insertions,
        hits=output.hits,
        reference_length=output.hits + output.substitutions + output.deletions,
    )


def _score_single_pair(
    reference: str,
    prediction: str,
    language: str,
    process: Callable[[str, str], Any],
    rate_attr: str,
) -> ErrorRateScore:
    """Prepare texts, run a jiwer process_* call, and build the score."""
    prepared_reference, prepared_prediction = _prepare_pair(
        reference, prediction, language
    )
    output = process(prepared_reference, prepared_prediction)
    return _build_error_rate_score(getattr(output, rate_attr), output)


def _batch_id_lists(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
    language: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return skipped empty-Reference ids and extra Prediction ids.

    Skips References that are empty after stripping or after preparation
    (including Tibetan that becomes whitespace-only under Wylie).
    """
    skipped_ids = tuple(
        item_id
        for item_id, text in references.items()
        if _is_empty_reference(text, language)
    )
    extra_ids = tuple(item_id for item_id in predictions if item_id not in references)
    return skipped_ids, extra_ids


def _score_batch_items(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
    language: str,
    skipped_ids: tuple[str, ...],
    score_one: Callable[[str, str, str], ErrorRateScore],
) -> dict[str, ErrorRateScore]:
    """Score every non-skipped Reference against its Prediction."""
    skipped_set = set(skipped_ids)
    items: dict[str, ErrorRateScore] = {}
    for item_id, reference in references.items():
        if item_id in skipped_set:
            continue
        prediction = predictions.get(item_id, "")
        items[item_id] = score_one(reference, prediction, language)
    return items


def _aggregate_batch_rates(
    items: Mapping[str, ErrorRateScore],
) -> tuple[float, float]:
    """Compute unrounded mean and corpus rates from per-item scores.

    Raises:
        EmptyInputError: If total Reference length across items is zero.
    """
    rates = [score.rate for score in items.values()]
    mean = sum(rates) / len(rates)
    total_edits = sum(
        score.substitutions + score.deletions + score.insertions
        for score in items.values()
    )
    total_reference_length = sum(score.reference_length for score in items.values())
    if total_reference_length == 0:
        raise EmptyInputError("Batch has zero total Reference length")
    corpus = total_edits / total_reference_length
    return mean, corpus


def _score_batch(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
    language: str,
    score_one: Callable[[str, str, str], ErrorRateScore],
) -> ErrorRateBatchScore:
    """Aggregate per-item scores into mean and corpus rates with id bookkeeping."""
    if not references:
        raise EmptyInputError("Batch has no References")

    skipped_ids, extra_ids = _batch_id_lists(references, predictions, language)
    items = _score_batch_items(
        references, predictions, language, skipped_ids, score_one
    )
    if not items:
        raise EmptyInputError("Batch has no scorable items after skipping")

    mean, corpus = _aggregate_batch_rates(items)
    return ErrorRateBatchScore(
        mean=mean,
        corpus=corpus,
        items=items,
        skipped_ids=skipped_ids,
        extra_ids=extra_ids,
    )
