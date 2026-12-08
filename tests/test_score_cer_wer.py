"""Behaviour and parity tests for single-pair CER and WER."""

import pytest

from buddhist_eval import EmptyInputError, ErrorRateScore, score_cer, score_wer

# Fixed Tibetan pairs. Expected CER values come from BDRC's reference scorer
# (runs/compute_cer.py in the Hugging Face dataset BDRC/tibetan-ocr-benchmark);
# expected WER values from pyewts Wylie + jiwer (Hugging Face evaluate wer).
_IDENTICAL_BO_REF = "བོད་ཡིག"
_IDENTICAL_BO_PRED = "བོད་ཡིག"
_NEAR_BO_REF = "བོད་སྐད་"
_NEAR_BO_PRED = "བོད་སྐད།"
_DELETE_BO_REF = "སངས་རྒྱས་ཆོས་"
_DELETE_BO_PRED = "སངས་རྒྱས་"
_SUB_BO_REF = "ཁྱེད་རང་བདེ་པོ་ཡིན་པས།"
_SUB_BO_PRED = "ཁྱོད་རང་བདེ་པོ་ཡིན།"


def test_score_cer_empty_reference_scores_zero_against_empty_prediction() -> None:
    """An empty Reference scores 0.0 when the Prediction is also empty."""
    assert score_cer("   \n\t  ", "", language="en").rate == 0.0


def test_score_cer_empty_reference_scores_one_against_any_text() -> None:
    """An empty Reference scores 1.0 when the Prediction has any text."""
    result = score_cer("", "anything", language="en")
    assert result.rate == 1.0
    assert result.reference_length == 0
    assert result.insertions == 8


def test_score_cer_tibetan_tsek_only_reference_is_scored_not_skipped() -> None:
    """A lone tsek is a one-character Tibetan Reference, as in BDRC's scorer."""
    result = score_cer("་", "བོད", language="bo")
    assert result.reference_length == 1
    assert result.rate == 1.0


def test_score_wer_tibetan_reference_empty_after_wylie_raises() -> None:
    """A tsek-only Tibetan Reference becomes whitespace after Wylie and raises for WER."""
    with pytest.raises(EmptyInputError):
        score_wer("་", "བོད", language="bo")


def test_score_cer_empty_prediction_is_all_deletions() -> None:
    """An empty Prediction scores CER 1.0 with every Reference character deleted."""
    result = score_cer("abcd", "", language="en")
    assert result == ErrorRateScore(
        rate=1.0,
        substitutions=0,
        deletions=4,
        insertions=0,
        hits=0,
        reference_length=4,
    )


def test_score_wer_empty_reference_raises_empty_input_error() -> None:
    """An empty Reference after stripping raises EmptyInputError for WER."""
    with pytest.raises(EmptyInputError):
        score_wer("", "anything", language="en")


def test_score_wer_empty_prediction_is_all_deletions() -> None:
    """An empty Prediction scores WER 1.0 with every Reference word deleted."""
    result = score_wer("one two three", "", language="en")
    assert result == ErrorRateScore(
        rate=1.0,
        substitutions=0,
        deletions=3,
        insertions=0,
        hits=0,
        reference_length=3,
    )


def test_non_tibetan_language_passes_through_unchanged() -> None:
    """A non-Tibetan language scores the stripped text with no Tibetan preparation."""
    result = score_cer("café", "café", language="fr")
    assert result.rate == 0.0
    assert result.hits == 4
    assert result.reference_length == 4


def test_non_tibetan_language_keeps_inner_spaces_and_placeholder_letters() -> None:
    """Whitespace and K O B I S removal apply to Tibetan only."""
    result = score_cer("OK BOSS", "OKBOSS", language="en")
    assert result.deletions == 1
    assert result.reference_length == 7


def test_score_cer_is_capped_at_one() -> None:
    """A Prediction far longer than the Reference scores 1.0, not above."""
    result = score_cer("ཀ", "ཀཁགངཅ", language="bo")
    assert result.rate == 1.0
    assert result.insertions == 4


def test_score_cer_tibetan_ignores_whitespace_and_repeated_tsheg() -> None:
    """All whitespace is removed and a run of tsheg counts as one tsheg."""
    assert score_cer("བོད་ཡིག", "བོད་ ་་ཡིག", language="bo").rate == 0.0


def test_score_cer_tibetan_removes_placeholder_letters() -> None:
    """The placeholder letters K O B I S are dropped from both texts."""
    result = score_cer("བོདKཡིག", "བོད་ཡིག", language="bo")
    assert result == ErrorRateScore(
        rate=1 / 6,
        substitutions=0,
        deletions=0,
        insertions=1,
        hits=6,
        reference_length=6,
    )


def test_score_cer_tibetan_normalizes_only_the_prediction() -> None:
    """botok decomposes U+0F73 in a Prediction; the Reference is used as given."""
    decomposed, composed = "\u0f40\u0f71\u0f72", "\u0f40\u0f73"
    assert score_cer(decomposed, composed, language="bo").rate == 0.0
    assert score_cer(composed, decomposed, language="bo").rate == 1.0


def test_score_cer_tibetan_prediction_non_breaking_spaces_are_removed() -> None:
    """Non-breaking spaces in a Prediction are whitespace and are dropped."""
    assert score_cer("བོད་ཡིག", "\u00a0བོད་ཡིག\u00a0", language="bo").rate == 0.0


def test_single_wrong_syllable_gives_expected_wer_edit_counts() -> None:
    """One substituted syllable yields one substitution and the expected WER."""
    # Wylie of བོད་ཡིག is "bod yig"; wrong second syllable -> one substitution.
    result = score_wer("བོད་ཡིག", "བོད་སྐད", language="bo")
    assert result == ErrorRateScore(
        rate=0.5,
        substitutions=1,
        deletions=0,
        insertions=0,
        hits=1,
        reference_length=2,
    )


def test_score_cer_strips_leading_and_trailing_whitespace() -> None:
    """Leading and trailing whitespace are stripped before scoring."""
    result = score_cer("  abcd  ", "  abcd  ", language="en")
    assert result.rate == 0.0
    assert result.reference_length == 4


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        (
            _IDENTICAL_BO_REF,
            _IDENTICAL_BO_PRED,
            ErrorRateScore(
                rate=0.0,
                substitutions=0,
                deletions=0,
                insertions=0,
                hits=7,
                reference_length=7,
            ),
        ),
        (
            _NEAR_BO_REF,
            _NEAR_BO_PRED,
            ErrorRateScore(
                rate=0.125,
                substitutions=1,
                deletions=0,
                insertions=0,
                hits=7,
                reference_length=8,
            ),
        ),
        (
            _DELETE_BO_REF,
            _DELETE_BO_PRED,
            ErrorRateScore(
                rate=0.3076923076923077,
                substitutions=0,
                deletions=4,
                insertions=0,
                hits=9,
                reference_length=13,
            ),
        ),
        (
            _SUB_BO_REF,
            _SUB_BO_PRED,
            ErrorRateScore(
                rate=0.18181818181818182,
                substitutions=1,
                deletions=3,
                insertions=0,
                hits=18,
                reference_length=22,
            ),
        ),
    ],
)
def test_score_cer_parity_with_bdrc_reference_scorer(
    reference: str, prediction: str, expected: ErrorRateScore
) -> None:
    """Tibetan CER matches BDRC's compute_cer.py on Unicode text (fixture values)."""
    assert score_cer(reference, prediction, language="bo") == expected


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        (
            _IDENTICAL_BO_REF,
            _IDENTICAL_BO_PRED,
            ErrorRateScore(
                rate=0.0,
                substitutions=0,
                deletions=0,
                insertions=0,
                hits=2,
                reference_length=2,
            ),
        ),
        (
            _NEAR_BO_REF,
            _NEAR_BO_PRED,
            ErrorRateScore(
                rate=0.5,
                substitutions=1,
                deletions=0,
                insertions=0,
                hits=1,
                reference_length=2,
            ),
        ),
        (
            _DELETE_BO_REF,
            _DELETE_BO_PRED,
            ErrorRateScore(
                rate=1.0 / 3.0,
                substitutions=0,
                deletions=1,
                insertions=0,
                hits=2,
                reference_length=3,
            ),
        ),
        (
            _SUB_BO_REF,
            _SUB_BO_PRED,
            ErrorRateScore(
                rate=0.5,
                substitutions=2,
                deletions=1,
                insertions=0,
                hits=3,
                reference_length=6,
            ),
        ),
    ],
)
def test_score_wer_parity_with_evaluate_on_wylie(
    reference: str, prediction: str, expected: ErrorRateScore
) -> None:
    """Tibetan WER matches evaluate wer on pyewts Wylie (fixture values)."""
    assert score_wer(reference, prediction, language="bo") == expected
