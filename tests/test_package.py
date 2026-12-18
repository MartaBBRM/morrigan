from importlib.metadata import version

import pytest

import morrigan
from morrigan import InvalidFileError, InvalidNumberError, MorriganError, NotTernaryError

_ERRORS = [NotTernaryError, InvalidNumberError, InvalidFileError]


def test_installed_version_matches_source() -> None:
    assert version("morrigan") == morrigan.__version__


@pytest.mark.parametrize("error", _ERRORS)
def test_errors_can_be_caught_as_morrigan_errors_or_as_value_errors(error: type) -> None:
    assert issubclass(error, MorriganError)
    assert issubclass(error, ValueError)


@pytest.mark.parametrize("error", [MorriganError, *_ERRORS])
def test_errors_are_reported_under_the_package_name(error: type) -> None:
    assert error.__module__ == "morrigan"
