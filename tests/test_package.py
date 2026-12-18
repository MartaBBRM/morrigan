from importlib.metadata import version

import morrigan


def test_installed_version_matches_source() -> None:
    assert version("morrigan") == morrigan.__version__
