"""Text preparation helpers for CER and WER scoring."""

import re

import pyewts
from botok.utils.corpus_normalization import normalize_spaces
from botok.utils.lenient_normalization import normalize_graphical
from botok.utils.unicode_normalization import normalize_unicode

_EWTS = pyewts.pyewts()

# BDRC's reference scorer (runs/compute_cer.py in the Hugging Face dataset
# BDRC/tibetan-ocr-benchmark) drops these placeholder letters from both texts
# and folds runs of tsheg (U+0F0B) into one.
_PLACEHOLDERS = frozenset("KOBIS")
_MULTI_TSHEG_RE = re.compile("་{2,}")


def prepare_text(text: str, language: str) -> str:
    """Prepare text for WER: strip whitespace and, for Tibetan, convert to Wylie.

    Args:
        text: Raw Reference or Prediction text.
        language: ISO 639-1 language code; ``"bo"`` selects Wylie conversion.

    Returns:
        Prepared text ready for edit-distance scoring.
    """
    stripped = text.strip()
    if language == "bo":
        return _EWTS.toWylie(stripped)
    return stripped


def prepare_cer_text(text: str, language: str, *, is_prediction: bool) -> str:
    """Prepare text for CER the way BDRC's reference scorer does.

    For ``"bo"``, a Prediction is first normalized with botok (non-breaking
    spaces, Unicode and graphical variants); the Reference is assumed to be
    normalized already. Both then lose all whitespace and the placeholder
    letters K O B I S, and every run of tsheg becomes one tsheg. Other
    languages are only stripped of leading and trailing whitespace.

    Args:
        text: Raw Reference or Prediction text.
        language: ISO 639-1 language code; ``"bo"`` selects BDRC preparation.
        is_prediction: True for a Prediction, which botok normalizes first.

    Returns:
        Prepared text ready for character edit distance.
    """
    if language != "bo":
        return text.strip()
    if is_prediction:
        text = _normalize_tibetan_prediction(text)
    text = "".join(text.split())
    text = _MULTI_TSHEG_RE.sub("་", text)
    return "".join(char for char in text if char not in _PLACEHOLDERS)


def _normalize_tibetan_prediction(text: str) -> str:
    """Apply BDRC's botok normalization to a Tibetan Prediction."""
    text = text.replace(" ", " ")
    text = normalize_spaces(text, tibetan_specific=False)
    text = normalize_unicode(text)
    text = normalize_graphical(text)
    return text.strip(" \n\r")
