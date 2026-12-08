"""Smoke tests for the public package foundation."""

import re
from pathlib import Path

import buddhist_eval
from buddhist_eval import (
    BuddhistEvalError,
    EmptyInputError,
    InvalidHeadingError,
    InvalidSpanError,
    MalformedEvalAIFileError,
    MisalignedTextsError,
)


def test_package_version_matches_pyproject() -> None:
    """buddhist_eval.__version__ is the version declared in pyproject.toml."""
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.M)
    assert declared is not None
    assert buddhist_eval.__version__ == declared.group(1)


def test_error_classes_are_exported_and_share_base() -> None:
    """Package errors share BuddhistEvalError."""
    assert issubclass(EmptyInputError, BuddhistEvalError)
    assert issubclass(MisalignedTextsError, BuddhistEvalError)
    assert issubclass(InvalidSpanError, BuddhistEvalError)
    assert issubclass(InvalidHeadingError, BuddhistEvalError)
    assert issubclass(MalformedEvalAIFileError, BuddhistEvalError)
    assert issubclass(BuddhistEvalError, Exception)
