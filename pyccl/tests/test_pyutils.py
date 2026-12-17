import re
import pyccl as ccl


def test_version():
    # Check that package versioning produces a strict X.Y.Z release string
    assert re.fullmatch(
        r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)",
        ccl.__version__,
    )
    assert ccl.__version__ != '0.0.0'


def test_debug_mode_toggle():
    ccl.debug_mode(True)
    ccl.debug_mode(False)
