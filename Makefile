PYTHON ?= python
BUILD_DIR ?= build
OMP_NUM_THREADS ?= 2
export OMP_NUM_THREADS

# On macOS the conda libraries (GSL, FFTW) must be findable at run time.
ifneq ($(CONDA_PREFIX),)
export DYLD_FALLBACK_LIBRARY_PATH := $(CONDA_PREFIX)/lib$(if $(DYLD_FALLBACK_LIBRARY_PATH),:$(DYLD_FALLBACK_LIBRARY_PATH))
endif

.DEFAULT_GOAL := help
.PHONY: help install lint test-c test benchmarks check test-build clean distclean

help: ## Show this help message
	@echo "CCL development targets (run inside the activated conda environment"
	@echo "created from environment.yml):"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "} {printf "  %-12s %s\n", $$1, $$2}'
	@echo
	@echo "Variables: PYTHON=$(PYTHON) BUILD_DIR=$(BUILD_DIR) OMP_NUM_THREADS=$(OMP_NUM_THREADS)"
	@echo
	@echo "Note: pip builds (make install, make test-build) also use ./build, and"
	@echo "setup.py deletes an existing CMake build there. Re-run 'make test-c'"
	@echo "afterwards if you need the C test executable."

install: ## Editable install using the environment's tools (pip --no-build-isolation -e)
	$(PYTHON) -m pip install --no-build-isolation -v -e .

lint: ## Run flake8 with the project configuration
	$(PYTHON) -m flake8 --config .flake8 --extend-exclude .conda-env,.test-venv,dist

test-c: ## Build all C targets with CMake in BUILD_DIR and run CTest
	cmake -S . -B $(BUILD_DIR)
	cmake --build $(BUILD_DIR) --parallel
	ctest --test-dir $(BUILD_DIR) --output-on-failure

test: ## Run the Python unit tests (pytest pyccl); requires 'make install'
	$(PYTHON) -m pytest -vv pyccl

benchmarks: ## Run the benchmark suite (pytest benchmarks); requires 'make install'
	$(PYTHON) -m pytest -vv benchmarks

check: lint test-c test benchmarks ## Run everything CI runs: lint, C tests, unit tests, benchmarks

test-build: clean ## Build sdist+wheel, run twine check, install the wheel into a throwaway venv
	@echo "Testing package build..."
	@$(PYTHON) -c "import build, twine" 2>/dev/null || $(PYTHON) -m pip install build twine
	$(PYTHON) -m build
	$(PYTHON) -m twine check dist/*
	@ls -lh dist/
	$(PYTHON) -m venv .test-venv
	.test-venv/bin/pip install --quiet dist/*.whl
	.test-venv/bin/python -c "import pyccl; print(f'pyccl version: {pyccl.__version__}'); print('Import successful!')"
	@echo "Installation verification passed!"
	@$(MAKE) --no-print-directory clean

clean: ## Remove packaging artifacts (dist/, .test-venv, *.egg-info); keeps build directories
	-@rm -rf dist/ .test-venv *.egg-info
	@echo "Cleaned packaging artifacts."

distclean: clean ## Also remove BUILD_DIR and generated pyccl/_ccllib.so, pyccl/ccllib.py (needs re-install)
	-@rm -rf $(BUILD_DIR) pyccl/_ccllib.so pyccl/ccllib.py
	@echo "Removed $(BUILD_DIR) and generated SWIG files; run 'make install' to rebuild."
