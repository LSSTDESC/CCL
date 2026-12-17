# Forward `CMAKE_ARGS` in Non-Editable Package Builds for `conda-forge` Compatibility

Historically, `conda-forge/pyccl-feedstock` could not build `pyccl` through `pip install .` because `setup.py` invoked `cmake` without forwarding `conda-forge`'s `CMAKE_ARGS` cross-compilation flags, forcing the feedstock to run `cmake` and `make _ccllib` manually in `build.sh` and carry `remove_setuptools_build.patch` to comment out `setup.py`'s CMake call.
We will forward `ENV{CMAKE_ARGS}` (appended after `setup.py`'s default `-D` arguments) during non-editable package builds (`editable_mode == False` in `setup.py`), resolve the target host `ENV{PREFIX}` rather than `ENV{CONDA_PREFIX}` when `ENV{CONDA_BUILD}` is `"1"` in `CMakeLists.txt`, and require `OpenMP` when `FORCE_OPENMP=ON`.
This allows `conda-forge/pyccl-feedstock` (and other downstream packagers) to drop `remove_setuptools_build.patch` and build directly from the PyPI sdist via `pip install . --no-build-isolation --no-deps` while passing `-DCCL_DOWNLOAD_DEPS=OFF -DFORCE_OPENMP=ON` through `CMAKE_ARGS`.

## Considered Options

- **Forward `CMAKE_ARGS` only in non-editable builds and honor `CONDA_BUILD` / `PREFIX` in CMake (adopted):**
  Follows the `scikit-build-core` convention expected by `conda-forge` toolchains and cross-compilers (`osx-arm64`, `linux-aarch64`) while leaving editable developer builds untouched.
- **Forward `CMAKE_ARGS` in editable builds as well (rejected):**
  Conda's `compilers` activation script in `environment.yml` always exports `CMAKE_ARGS` (ending in `-DCMAKE_BUILD_TYPE=Release` plus toolchain paths) in developer shells, whereas `Makefile` (`make build-release`) and `CMakePresets.json` configure `build/release` without `CMAKE_ARGS`.
  Keeping `CMAKE_ARGS` scoped to isolated non-editable builds (`self.build_temp`) avoids cache divergence in `build/{release,relwithdebinfo,debug}` (see `0001-cmake-3.22-and-side-by-side-developer-builds.md`).
- **Keep the manual two-step `cmake` + patched `setup.py` workflow in `pyccl-feedstock` (rejected):**
  Couples the feedstock to internal lines of `setup.py` and CMake target names (`_ccllib` vs. `ccllib`), causing feedstock patch breakage whenever CCL's build scripts evolve.

## Consequences

- **Cross-compilation safety under `conda-build` / `rattler-build`:**
  During `conda-forge` cross-compilation, `$BUILD_PREFIX` is stacked on top of `$PREFIX`, causing `ENV{CONDA_PREFIX}` to point to native build-machine tools rather than target host libraries.
  Using `ENV{PREFIX}` when `ENV{CONDA_BUILD}` is `"1"` prevents target builds from searching `$BUILD_PREFIX/lib`.
- **Coordinated feedstock update on the next release:**
  Because `conda-forge/pyccl-feedstock` builds against the published PyPI sdist (see `0002-single-version-file.md`), the feedstock recipe update—requiring `cmake >=3.22`, removing `setuptools_scm` and `remove_setuptools_build.patch`, adding `packaging` to `run` requirements, and simplifying `build.sh`—must land alongside the next PyPI release after this change merges.
