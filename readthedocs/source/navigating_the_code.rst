*******************
Navigating the Code
*******************

This page tells you where things are in the repository. For how the pieces fit
together (layers, the :class:`~pyccl.cosmology.Cosmology` object, the order of
computations) see :ref:`code_architecture`; for the ``Python``/``C`` bindings see
:ref:`pycint`.


Repository layout
=================

=========================== ==================================================================
Path                        Content
=========================== ==================================================================
``pyccl/``                  The ``Python`` package: the public API, see below
``pyccl/*.i``               ``SWIG`` interface files; ``pyccl/ccl.i`` is the master file
``pyccl/tests/``            Unit tests (``pytest``), see :ref:`unittests`
``src/``, ``include/``      The ``C`` library (``libccl``) sources and headers
``benchmarks/``             Accuracy tests against external codes and their reference data
                            (``benchmarks/data/``), plus the ``C`` unit tests
                            (``ccl_test*.c``), see :ref:`benchmarks`
``readthedocs/``            This documentation (``Sphinx``); ``api/`` holds the generated API
                            stubs
``examples/``               Benchmark-comparison notebooks; user-oriented example notebooks
                            are in the separate `CCLX <https://github.com/LSSTDESC/CCLX>`_
                            repository
``doc/``                    LaTeX sources of the CCL note and of the CCL v1 paper
``cmake/``                  ``CMake`` modules used to build ``libccl`` and the ``SWIG``
                            extension
``CMakeLists.txt``          ``CMake`` configuration of the ``C`` library, the extension and
                            the ``C`` tests
``setup.py``                ``Python`` build: runs ``CMake`` and copies ``_ccllib.so`` and
                            ``ccllib.py`` into ``pyccl/``
``pyproject.toml``          Package metadata, dependencies, wheel-building settings
``Makefile``                ``make test-build``: build, check and test-install the package
``.github/workflows/``      Continuous integration (``ci.yml``) and PyPI release
                            (``publish.yml``)
``CHANGELOG.md``            Log of changes, see :doc:`changelog`
=========================== ==================================================================


The ``pyccl`` package
=====================

Top-level modules. Every public function in them whose first argument is
``cosmo`` is also available as a :class:`~pyccl.cosmology.Cosmology` method.

=========================== ==================================================================
Module                      Content
=========================== ==================================================================
``cosmology.py``            :class:`~pyccl.cosmology.Cosmology`,
                            :class:`~pyccl.cosmology.CosmologyCalculator`,
                            ``CosmologyVanillaLCDM``; lazy computation of distances, growth
                            and power spectra
``background.py``           Distances, expansion rate, growth, densities of each species
``power.py``                Linear and non-linear matter power, :math:`\sigma(R)`,
                            :math:`\sigma(M)`, :math:`\sigma_8`, :math:`k_{\rm NL}`
``boltzmann.py``            Drivers for CAMB, CLASS and ISiTGR
``neutrinos.py``            Neutrino mass splittings
``pk2d.py``                 :class:`~pyccl.pk2d.Pk2D` container
``tk3d.py``                 :class:`~pyccl.tk3d.Tk3D` container
``tracers.py``              :class:`~pyccl.tracers.Tracer` and the specific tracer factories
                            (number counts, weak lensing, CMB lensing, tSZ, CIB, ISW)
``cells.py``                :func:`~pyccl.cells.angular_cl`
``correlations.py``         Angular and 3D correlation functions
``covariances.py``          Non-Gaussian (cNG, SSC) :math:`C_\ell` covariances,
                            :math:`\sigma^2_B`
``pyutils.py``              Status checking, vectorisation of ``SWIG`` calls, spline and
                            FFTLog helpers, resampling
``errors.py``               :class:`~pyccl.errors.CCLError`, :class:`~pyccl.errors.CCLWarning`
=========================== ==================================================================

Subpackages:

=========================== ==================================================================
Subpackage                  Content
=========================== ==================================================================
``halos/``                  Halo model: ``massdef``, ``hmfunc/`` (mass functions),
                            ``hbias/``, ``concentration/``, ``profiles/``, ``profiles_2pt``,
                            ``halo_model`` (``HMCalculator``), ``pk_1pt``, ``pk_2pt``,
                            ``pk_4pt``
``nl_pt/``                  Perturbation-theory tracers and calculators (EPT, LPT, BACCO)
``baryons/``                Baryonic effects on the matter power spectrum
``emulators/``              Emulator interfaces (``EmulatorPk``) and their data files
``modified_gravity/``       μ–Σ modified gravity
``nonlimber/``              FKEM non-Limber :math:`C_\ell` integrator
``_core/``                  Base classes and locking (``schema``), caching, ``repr``, global
                            parameters (``parameters/``), deprecation helpers
=========================== ==================================================================

``pyccl/__init__.py`` imports all of the above, so every public object is
reachable as ``pyccl.<name>`` (as ``pyccl.halos.<name>`` and
``pyccl.nl_pt.<name>`` for those two subpackages).


Where is…?
==========

=============================================== ==============================================
I am looking for…                               Look in
=============================================== ==============================================
A cosmological parameter or its default         ``Cosmology.__init__`` in
                                                ``pyccl/cosmology.py``
Numerical accuracy settings (spline sizes,      Defaults in ``src/ccl_core.c``, exposed as
integration tolerances)                         ``pyccl.spline_params`` and
                                                ``pyccl.gsl_params``
Physical constants                              ``src/ccl_core.c``, exposed as
                                                ``pyccl.physical_constants``
The integral behind :math:`C_\ell`              ``src/ccl_cls.c`` (Limber),
                                                ``pyccl/nonlimber/`` (non-Limber)
A tracer's radial kernel                        ``pyccl/tracers.py`` and ``src/ccl_tracers.c``
Halofit                                         ``src/ccl_halofit.c``
Growth ODE, distance integrals                  ``src/ccl_background.c``
A mass function, bias or concentration model    ``pyccl/halos/hmfunc/``, ``hbias/``,
                                                ``concentration/``: one file per model
The tests of a feature                          ``pyccl/tests/test_<feature>.py``; accuracy
                                                against other codes in
                                                ``benchmarks/test_<feature>.py``
=============================================== ==============================================
