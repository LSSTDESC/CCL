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

# C-level tests (reusing the editable build in build/release)
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

### Side-by-Side Release, Profiling, and Debug Builds

Developer builds can coexist in three separate CMake build directories (`build/release/`, `build/relwithdebinfo/`, and `build/debug/`), each containing `libccl`, `check_ccl`, and the `pyccl` extension.
An editable install (`make install`) builds `build/release/` and symlinks `pyccl/_ccllib.so` and `pyccl/ccllib.py` into it; you can switch `pyccl` between configurations without rebuilding the others:

```bash
make build-all       # Build release, profile (RelWithDebInfo), and debug side by side
make use-profile     # Incrementally build and switch pyccl to build/relwithdebinfo
make use-debug       # Incrementally build and switch pyccl to build/debug
make use-release     # Incrementally build and switch pyccl back to build/release
make status          # Show active pyccl symlink target and present build directories
```

Equivalent `CMakePresets.json` presets (`release`, `profile`, and `debug`) are also provided for direct CMake CLI and IDE usage (for example, `cmake --preset profile`, `cmake --build --preset profile`, and `ctest --preset profile`).

### Makefile shortcuts

Run `make` (or `make help`) to list the targets. They wrap the commands above and should be run inside the activated conda environment:

- `make install`, `make lint`, `make test`, `make benchmarks`: editable install, flake8, `pytest pyccl`, `pytest benchmarks`.
- `make build-release`, `make build-profile`, `make build-debug`, `make build-all`: configure (if needed) and incrementally build `build/release/`, `build/relwithdebinfo/`, and `build/debug/`.
- `make use-release`, `make use-profile`, `make use-debug`, `make status`: incrementally build and repoint `pyccl/` symlinks to the selected configuration, or inspect the active build.
- `make test-c`: build (if needed) and run `ctest` in the active build directory (defaults to `build/release`; override with `BUILD_DIR=...`).
- `make check`: everything CI runs.
- `make test-build`: build an isolated `Release` sdist/wheel without disturbing `build/{release,relwithdebinfo,debug}` or active `pyccl/` symlinks, run `twine check`, and test installing the wheel in a throwaway venv.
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
