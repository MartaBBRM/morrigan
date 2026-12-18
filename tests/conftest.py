import sys
from collections.abc import Iterator

import pytest


@pytest.fixture
def int_digits_limit() -> Iterator[None]:
    """Let a test change how many digits Python writes out, and restore it afterwards."""
    before = sys.get_int_max_str_digits()
    yield
    sys.set_int_max_str_digits(before)
