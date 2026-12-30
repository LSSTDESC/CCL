"""Pytest options shared by the unit tests and the benchmarks. Allow caching
for faster test completion.
`$ pytest pyccl/tests benchmarks --use-cache`
"""


def pytest_addoption(parser):
    parser.addoption("--use-cache", action="store_true", help="Enable cache.")


def pytest_generate_tests(metafunc):
    if metafunc.config.getoption("use_cache"):
        import pyccl
        pyccl.Caching.enable()
