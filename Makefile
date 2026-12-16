PYTHON ?= python
PYTHON_EXE = $(shell $(PYTHON) -c "import sys; print(sys.executable)")
OMP_NUM_THREADS ?= 2
export OMP_NUM_THREADS

define configure_and_build
	@if [ ! -f $(1)/CMakeCache.txt ]; then \
		cmake -S . -B $(1) \
			-DCMAKE_BUILD_TYPE=$(2) \
			-DCCL_BUILD_PYTHON=ON \
			-DBUILD_TESTING=ON \
			-DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
			-DPython3_EXECUTABLE="$(PYTHON_EXE)"; \
	elif [ ! -f $(1)/compile_commands.json ]; then \
		cmake -S . -B $(1) -DCMAKE_EXPORT_COMPILE_COMMANDS=ON; \
	fi
	cmake --build $(1) --parallel
endef

define switch_pyccl
	ln -sfn ../$(1)/pyccl/_ccllib.so pyccl/_ccllib.so
	ln -sfn ../$(1)/pyccl/ccllib.py pyccl/ccllib.py
	@echo "Active pyccl build: $(2) ($(1))"
endef

.DEFAULT_GOAL := help
.PHONY: help install build-release build-profile build-debug build-all \
	use-release use-profile use-debug status lint list-c test-c test \
	benchmarks check profile-c profile-py test-build clean distclean

help: ## Show this help message
	@echo "CCL development targets (run inside the activated conda environment"
	@echo "created from environment.yml):"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "} {printf "  %-15s %s\n", $$1, $$2}'
	@echo
	@echo "Variables: PYTHON=$(PYTHON) OMP_NUM_THREADS=$(OMP_NUM_THREADS)"

install: ## Editable install using the environment's tools (pip --no-build-isolation -e)
	$(PYTHON) -m pip install --no-build-isolation -v -e .

build-release: ## Configure (if needed) and build Release in build/release
	$(call configure_and_build,build/release,Release)

build-profile: ## Configure (if needed) and build RelWithDebInfo (profiling) in build/relwithdebinfo
	$(call configure_and_build,build/relwithdebinfo,RelWithDebInfo)

build-debug: ## Configure (if needed) and build Debug in build/debug
	$(call configure_and_build,build/debug,Debug)

build-all: build-release build-profile build-debug ## Build release, profile, and debug configurations side by side

use-release: build-release ## Incrementally build Release and switch pyccl symlinks to build/release
	$(call switch_pyccl,build/release,release)

use-profile: build-profile ## Incrementally build RelWithDebInfo and switch pyccl symlinks to build/relwithdebinfo
	$(call switch_pyccl,build/relwithdebinfo,profile)

use-debug: build-debug ## Incrementally build Debug and switch pyccl symlinks to build/debug
	$(call switch_pyccl,build/debug,debug)

status: ## Show active pyccl symlink target and existing build directories
	@if [ -L pyccl/_ccllib.so ]; then \
		target=$$(readlink pyccl/_ccllib.so); \
		case "$$target" in \
			*build/release/*) mode="release" ;; \
			*build/relwithdebinfo/*) mode="profile (RelWithDebInfo)" ;; \
			*build/debug/*) mode="debug" ;; \
			*) mode="custom" ;; \
		esac; \
		echo "Active pyccl build: $$mode (pyccl/_ccllib.so -> $$target)"; \
	elif [ -e pyccl/_ccllib.so ]; then \
		echo "Active pyccl build: regular file (pyccl/_ccllib.so is not a symlink)"; \
	else \
		echo "Active pyccl build: none (run 'make install' or 'make use-release')"; \
	fi
	@echo "Build directories:"
	@for d in build/release build/relwithdebinfo build/debug; do \
		if [ -f "$$d/CMakeCache.txt" ]; then \
			echo "  [present] $$d"; \
		else \
			echo "  [absent]  $$d"; \
		fi; \
	done

lint: ## Run flake8 with the project configuration
	$(PYTHON) -m flake8 --config .flake8

define prepare_c_test_build
	dir="$(BUILD_DIR)"; \
	if [ -z "$$dir" ]; then \
		if [ -L pyccl/_ccllib.so ]; then \
			case "$$(readlink pyccl/_ccllib.so)" in \
				*build/relwithdebinfo/*) dir="build/relwithdebinfo" ;; \
				*build/debug/*) dir="build/debug" ;; \
				*) dir="build/release" ;; \
			esac; \
		else \
			dir="build/release"; \
		fi; \
	fi; \
	case "$$dir" in \
		build/release) $(MAKE) --no-print-directory build-release ;; \
		build/relwithdebinfo) $(MAKE) --no-print-directory build-profile ;; \
		build/debug) $(MAKE) --no-print-directory build-debug ;; \
		*) \
			if [ ! -f "$$dir/CMakeCache.txt" ]; then \
				cmake -S . -B "$$dir" -DBUILD_TESTING=ON \
					-DCMAKE_EXPORT_COMPILE_COMMANDS=ON || exit $$?; \
			elif [ ! -f "$$dir/compile_commands.json" ]; then \
				cmake -S . -B "$$dir" \
					-DCMAKE_EXPORT_COMPILE_COMMANDS=ON || exit $$?; \
			fi; \
			cmake --build "$$dir" --parallel ;; \
	esac || exit $$?;
endef

list-c: ## Build (if needed) and list all C suite:test IDs
	+@$(prepare_c_test_build) \
	"$$dir/check_ccl" --list

test-c: ## Build and run C tests in the active build directory (override with BUILD_DIR=... or CHECK_ARGS=...)
	+@$(prepare_c_test_build) \
	echo "Running C tests in $$dir"; \
	if [ -n "$(CHECK_ARGS)" ]; then \
		"$$dir/check_ccl" $(CHECK_ARGS); \
	else \
		ctest --test-dir "$$dir" --output-on-failure; \
	fi

test: ## Run the Python unit tests (pytest pyccl); requires 'make install'
	$(PYTHON) -m pytest -vv pyccl

benchmarks: ## Run the benchmark suite (pytest benchmarks); requires 'make install'
	$(PYTHON) -m pytest -vv benchmarks

check: lint test-c test benchmarks ## Run everything CI runs: lint, C tests, unit tests, benchmarks

profile-c: ## Profile one C test into .profiles/ (TEST=suite:test [PROFILE_ARGS=...])
	@if [ -z "$(TEST)" ]; then \
		echo "Usage: make profile-c TEST=suite:test [PROFILE_ARGS=\"--repeat 10 --threads 2\"]" >&2; \
		exit 2; \
	fi
	$(PYTHON) scripts/profile_ccl.py c-test --test "$(TEST)" $(PROFILE_ARGS)

profile-py: ## Profile a Python script into .profiles/ (SCRIPT="path/to/script.py [args]" [PROFILE_ARGS=...])
	@if [ -z "$(SCRIPT)" ]; then \
		echo "Usage: make profile-py SCRIPT=\"benchmarks/test_timing.py\" [PROFILE_ARGS=\"--threads 2\"]" >&2; \
		exit 2; \
	fi
	$(PYTHON) scripts/profile_ccl.py python $(PROFILE_ARGS) -- $(SCRIPT)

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

distclean: clean ## Also remove build/ and generated pyccl/_ccllib.so, pyccl/ccllib.py (needs re-install)
	-@rm -rf build pyccl/_ccllib.so pyccl/ccllib.py
	@echo "Removed build/ and generated SWIG files; run 'make install' to rebuild."
