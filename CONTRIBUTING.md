# CCL Development Environment Setup Guide

This guide explains how to set up a local shell environment for CCL development.

## Project Overview

CCL (Core Cosmology Library) is a Python package with C extensions built using:
- **Python 3.11+** with setuptools
- **CMake** build system for C components
- **SWIG** for Python-C bindings
- **GSL** (GNU Scientific Library) and **FFTW** dependencies
- **pytest** for testing
- **flake8** for linting

## Development Setup and Workflow

For detailed instructions on setting up your development environment, testing, and benchmarking, please refer to the project documentation in `readthedocs/source`:

- **Installation**: [`readthedocs/source/developer_installation.rst`](readthedocs/source/developer_installation.rst)
- **Workflow**: [`readthedocs/source/development_workflow.rst`](readthedocs/source/development_workflow.rst)
- **Testing**: [`readthedocs/source/writing_and_running_unit_tests.rst`](readthedocs/source/writing_and_running_unit_tests.rst)
- **Benchmarking**: [`readthedocs/source/writing_and_running_benchmarks.rst`](readthedocs/source/writing_and_running_benchmarks.rst)

### Quick Start (Conda)

```bash
# Create conda environment from the project specification
conda env create -n ccl-dev -f environment.yml
conda activate ccl-dev

# Install CCL in development mode
pip install --no-build-isolation -v -e .
```

### Quick Development Cycle

```bash
# Development cycle
conda activate ccl-dev
# ... edit files ...
pip install --no-build-isolation -v -e .  # Rebuild if C, header, or SWIG files changed
flake8 --config .flake8
OMP_NUM_THREADS=2 pytest -vv pyccl
```

To also run the benchmark suite or C unit tests (matching CI):

```bash
OMP_NUM_THREADS=2 pytest -vv benchmarks

# C-level tests
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Makefile shortcuts

Run `make` (or `make help`) to list the targets. They wrap the commands above and should be run inside the activated conda environment:

- `make install`, `make lint`, `make test`, `make benchmarks`: install, flake8, `pytest pyccl`, `pytest benchmarks`.
- `make test-c`: CMake build and `check_ccl` in `build/` (override with `BUILD_DIR=...`). Note that `pip install` also builds in `build/` and `setup.py` deletes an existing CMake build there, so re-run `make test-c` after reinstalling.
- `make check`: everything CI runs.
- `make test-build`: build the sdist/wheel and test installing it in a throwaway venv.
- `make clean` removes packaging artifacts only; `make distclean` also removes `build/` and the generated `pyccl/_ccllib.so` and `pyccl/ccllib.py` (re-run `make install` afterwards).

## Updating dependencies

To update or repair the project dependencies defined in [`environment.yml`](environment.yml):

```bash
# Update/repair the conda environment from the YAML (runs pip install -U for pip entries too)
conda env update -n ccl-dev -f environment.yml --prune

# Activate the environment and reinstall CCL in editable mode
conda activate ccl-dev
pip install --no-build-isolation -v -e .
```

- Notes:
  - `--prune` removes packages that are not listed in `environment.yml`, including the editable `pyccl` install, so re-run `pip install --no-build-isolation -v -e .` afterward.
  - `conda env update` automatically invokes `pip install -U` for every entry in the `pip:` block of `environment.yml`.
  - Reminder: `pip`-installed packages come from PyPI or the specified VCS URLs and are unaffected by Conda channels; the YAML's `channels:` controls only Conda package resolution.

If you prefer to recreate the environment from scratch:

```bash
conda env remove -n ccl-dev
conda env create -n ccl-dev -f environment.yml
conda activate ccl-dev
pip install --no-build-isolation -v -e .
```
