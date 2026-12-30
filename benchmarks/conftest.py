"""Config file for the benchmarks."""
from pathlib import Path

import pytest


def _isitgr_unusable_reason():
    """Return why isitgr cannot be used (None if it can). An installed
    but unloadable isitgr (e.g. an invalid shared library) raises OSError,
    not ImportError."""
    try:
        import isitgr  # noqa: F401
    except (ImportError, OSError) as exc:
        return f"isitgr is not usable: {exc!r}"
    return None


_ISITGR_REASON = _isitgr_unusable_reason()
_THIS_DIR = Path(__file__).parent
_USES_ISITGR = {}


def _module_uses_isitgr(path):
    # The isitgr transfer function is requested inside the tests, not through
    # a pytest parameter, so look at the source of the test module.
    if path not in _USES_ISITGR:
        _USES_ISITGR[path] = "boltzmann_isitgr" in path.read_text(
            encoding="utf-8")
    return _USES_ISITGR[path]


def pytest_collection_modifyitems(config, items):
    # Skip the benchmarks that need a working isitgr when it is unavailable.
    if _ISITGR_REASON is None:
        return
    skip = pytest.mark.skip(reason=_ISITGR_REASON)
    for item in items:
        # `items` also holds the unit tests when both are run together.
        if _THIS_DIR not in item.path.parents:
            continue
        if _module_uses_isitgr(item.path):
            item.add_marker(skip)
