.. _devinstall:

**********************
Developer Installation
**********************

To develop new code for CCL, you need to install it using ``pip``'s development
install. This installation method creates a symbolic link between your ``Python``
``site-packages`` directory and the copy of CCL you are working on locally. Thus
when you change CCL ``Python`` code, you do not need to reinstall CCL in order
for the changes to be visible system-wide. Note, if you change the CCL ``C``
code, you will need to recompile the C library and extension (for example with
``make use-release`` or by rerunning the editable install command below).

To install CCL using a ``pip`` developer installation, it is recommended to use
a Conda environment to manage dependencies (matching the CI environment). Make
sure that your ``PYTHONPATH`` environment variable is not set, then run:

.. code-block:: bash

   $ git clone https://github.com/LSSTDESC/CCL.git
   $ cd CCL

   # Create conda environment from the project specification
   $ conda env create -n ccl-dev -f environment.yml
   $ conda activate ccl-dev

   # Install CCL in development mode
   $ pip install --no-build-isolation -v -e .

If you prefer a manual setup or virtualenv (using ``Python`` 3.11 or newer):

.. code-block:: bash

   # Install system dependencies (e.g. via brew or apt)
   $ brew install cmake swig gsl fftw
   # or: sudo apt-get install cmake swig libgsl-dev libfftw3-dev

   # Create virtual environment (requires Python >= 3.11)
   $ python3 -m venv venv
   $ source venv/bin/activate

   # Install Python dependencies
   $ pip install --upgrade pip setuptools wheel
   $ pip install numpy pytest pytest-cov

   # Install CCL in development mode
   $ pip install -v -e .

To run the tests, you will need the Boltzmann codes installed (CAMB, CLASS, etc.),
which are handled automatically if you use the Conda environment method.

Side-by-Side Release, Profiling, and Debug Builds
=================================================

Developer editable installs build into ``build/release`` and point
``pyccl/_ccllib.so`` and ``pyccl/ccllib.py`` at it via relative symlinks.
You can keep ``Release`` (``build/release``), profiling ``RelWithDebInfo``
(``build/relwithdebinfo``, compiled with ``-O3 -DNDEBUG -g`` and frame
pointers plus macOS ``.dSYM`` bundles), and ``Debug`` (``build/debug``,
compiled with ``-O0 -g`` and assertions enabled) built side by side and switch
``pyccl`` between them with ``make``:

.. code-block:: bash

   # Build all three configurations side by side
   $ make build-all

   # Switch pyccl to the profiling (RelWithDebInfo) build
   $ make use-profile

   # Switch pyccl to the unoptimized Debug build
   $ make use-debug

   # Switch pyccl back to the optimized Release build
   $ make use-release

   # Show the active symlink target and which build directories exist
   $ make status

Equivalent presets (``release``, ``profile``, and ``debug``) are defined in
``CMakePresets.json`` for direct CMake CLI or IDE use:

.. code-block:: bash

   $ cmake --preset profile
   $ cmake --build --preset profile
   $ ctest --preset profile

To remove all local build directories and generated SWIG artifacts before a
clean rebuild, run:

.. code-block:: bash

   $ make distclean


C-layer Dependencies and Requirements
=====================================

CCL has several C build dependencies. Developer editable installs and direct
CMake builds default to ``CCL_DOWNLOAD_DEPS=OFF`` so missing local or Conda
libraries fail fast instead of downloading sources unexpectedly; non-editable
package and wheel builds enable ``-DCCL_DOWNLOAD_DEPS=ON`` automatically to
build GSL and FFTW from source when they are not present on the system.

These dependencies are

* `CMake <https://cmake.org/>`_, version 3.22 or above
* GNU Scientific Library `GSL <https://www.gnu.org/software/gsl/>`_, version 2.1 or above
* `FFTW3 <http://www.fftw.org/>`_ version 3.1 or above
* `SWIG <http://www.swig.org/>`_, version 4.0 or above


Uninstalling ``CCL`` in Developer Mode
======================================

To uninstall ``CCL`` in developer mode, simply type

.. code-block:: bash

   $ pip uninstall pyccl
