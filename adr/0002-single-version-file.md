# Use a Single `VERSION` File and Gate Release Publishing on Matching `vX.Y.Z` Tags

Previously, `CMakeLists.txt` (`3.1.2`), `readthedocs/conf.py` (`3.0`), and Python packaging (`setuptools_scm` reading git tags including two-part and pre-release tags such as `v3.2` and `v3.3.4-alpha`) tracked versions independently and drifted out of sync.
We will store a single strict `X.Y.Z` release version (no leading zeros, not `0.0.0`) in a top-level `VERSION` file read directly by `CMakeLists.txt`, `pyproject.toml`, and `readthedocs/conf.py`, remove `setuptools_scm`, and fail PyPI release builds in `.github/workflows/publish.yml` unless the checked-out commit is on `master` or `releases/*`, carries the exact tag `v<VERSION>`, is not a GitHub pre-release, and produces wheel and sdist artifacts whose embedded metadata and bundled `VERSION` match.
This guarantees identical version resolution across standalone C builds, shallow checkouts, PyPI wheels, PyPI source distributions, Read the Docs, and `conda-forge` (which builds directly from the PyPI sdist; see `0003-conda-forge-build-interface.md`).

## Considered Options

- **Single `VERSION` file with tag-gated publishing (adopted):**
  Works identically with or without `.git` history or Python, satisfies CMake's numeric-only `project(VERSION ...)` requirement directly, and ensures `libccl` (`VERSION`/`SOVERSION`), `ccl.pc`, `pyccl.__version__`, Sphinx docs, PyPI artifacts, and `conda-forge` packages cannot disagree.
- **Keep `setuptools_scm` and derive CMake's version from `git describe` / `PKG-INFO` (rejected for now):**
  Eliminates the one-line `VERSION` bump per release and preserves `.devN+g...` versions on untagged commits, but requires custom CMake fallback logic for shallow clones and sdist tarballs (where `.git` is absent and `PKG-INFO` only exists in Python sdists, not GitHub archive tarballs), plus prefix stripping to map PEP 440 pre-release/dev strings onto CMake's numeric `MAJOR.MINOR.PATCH` grammar.

## Consequences

- **Release workflow:**
  Cutting a release requires merging a commit to `master` or `releases/*` that updates `VERSION` to `X.Y.Z` before publishing a non-prerelease GitHub Release with tag `vX.Y.Z`.
  Note that converting an existing GitHub pre-release to a full release emits the `released` webhook rather than `published`; pre-releases should use pre-release tags (such as `v3.4.0-rc1`, which `publish.yml` blocks from PyPI), and final `vX.Y.Z` releases should be published directly or from a draft with "Set as a pre-release" unchecked.
- **Development and TestPyPI builds:**
  Untagged commits report the static `VERSION` value rather than `.devN` strings.
  Manual `workflow_dispatch` runs to TestPyPI remain allowed on untagged commits for pre-tag wheel testing, though re-running `workflow_dispatch` without changing `VERSION` will be rejected by TestPyPI if that exact version filename was already uploaded there.
- **Downstream `conda-forge` parity:**
  Because `conda-forge/pyccl-feedstock` consumes the PyPI sdist (`pyccl-<VERSION>.tar.gz`) and `MANIFEST.in` includes `VERSION` (verified prior to upload in `publish.yml`), `conda-forge` can only ingest versions that have already passed `publish.yml` and published to PyPI.
