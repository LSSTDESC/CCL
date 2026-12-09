.. _code_architecture:

*****************
Code Architecture
*****************

This page describes how CCL is organised internally: the layers of the code,
the role of the :class:`~pyccl.cosmology.Cosmology` object, the order in which
quantities are computed, and where each piece of physics lives. It is meant for
developers and for advanced users who want to understand what happens behind a
call such as ``ccl.angular_cl(cosmo, t1, t2, ell)``. For the directory layout see
:doc:`navigating_the_code`; for the mechanics of the ``SWIG`` bindings see
:ref:`pycint`.


Overview: three layers
======================

.. figure:: _static/architecture/layers.svg
   :width: 100%
   :alt: CCL layered architecture

   Layers of CCL. Solid arrows: data or calls; dashed: optional components
   selected through :class:`~pyccl.cosmology.Cosmology` arguments; dotted:
   optional third-party packages imported only when the feature is used.

CCL is a Python package (``pyccl``) built on top of a C library (``libccl``).

1. **The public Python API.** Everything a user calls is Python: the
   :class:`~pyccl.cosmology.Cosmology` object, free functions taking a cosmology
   as first argument (:mod:`~pyccl.background`, :mod:`~pyccl.power`,
   :mod:`~pyccl.cells`, :mod:`~pyccl.correlations`, :mod:`~pyccl.covariances`, …),
   container classes (:class:`~pyccl.pk2d.Pk2D`, :class:`~pyccl.tk3d.Tk3D`,
   :class:`~pyccl.tracers.Tracer`), and several subpackages (:mod:`~pyccl.halos`,
   :mod:`~pyccl.nl_pt`, :mod:`~pyccl.baryons`, :mod:`~pyccl.emulators`,
   :mod:`~pyccl.modified_gravity`, :mod:`~pyccl.nonlimber`).

2. **The SWIG extension** ``pyccl.ccllib``, imported internally as ``pyccl.lib``.
   It is a single compiled module generated from ``pyccl/ccl.i`` and the
   ``pyccl/*.i`` files it includes. Function names lose their ``ccl_`` prefix
   (``ccl_growth_factor`` → ``lib.growth_factor``). It is an implementation
   detail: user code should never need it.

3. **The C library** (``src/*.c``, ``include/*.h``). It implements the numerically
   intensive core: background and growth integration, fitting-function transfer
   functions (Eisenstein & Hu, BBKS), halofit, :math:`\sigma(R)` and
   :math:`\sigma(M)`, tracer radial kernels, Limber integration of
   :math:`C_\ell` and of covariances, correlation-function transforms, FFTLog,
   and the generic 1D/2D/3D spline containers. It depends on GSL, FFTW3 and
   (optionally) OpenMP.

Most functionality added since CCL v2 is written in Python with NumPy/SciPy and
uses the C layer only through the containers and a few helpers: the whole halo
model, perturbation theory, baryonic models, emulators and the non-Limber
integrator. Boltzmann codes (CAMB, CLASS, ISiTGR) are driven from Python
(:mod:`pyccl.boltzmann`) and their output is handed to C as a
:class:`~pyccl.pk2d.Pk2D`; CLASS is not linked into ``libccl``.


The ``Cosmology`` object
========================

:class:`~pyccl.cosmology.Cosmology` is the central object. It owns three things.

* **Parameters and configuration.** Cosmological parameters (accessible as
  ``cosmo['Omega_c']``), the choice of transfer function and non-linear model,
  and optional :class:`~pyccl.baryons.baryons_base.Baryons`,
  :class:`~pyccl.modified_gravity.modified_gravity_base.ModifiedGravity` and
  :class:`~pyccl.emulators.emu_base.EmulatorPk` objects.

* **A C-level** ``ccl_cosmology`` **structure** (``cosmo.cosmo``). It is created
  by ``lib.cosmology_create`` at construction and holds the parameters, a copy of
  the numerical settings, and the background splines (:math:`\chi(a)`,
  :math:`E(a)`, :math:`a(\chi)`, :math:`D(a)`, :math:`f(a)`,
  :math:`\log\sigma(M,a)`).

* **Python-side caches of power spectra**: dictionaries ``_pk_lin`` and
  ``_pk_nl`` mapping a name to a :class:`~pyccl.pk2d.Pk2D`. The matter power
  spectrum is stored under ``pyccl.DEFAULT_POWER_SPECTRUM``
  (``"delta_matter:delta_matter"``).

**Functions as methods.** Every public function of the ``pyccl``,
``pyccl.halos`` and ``pyccl.nl_pt`` namespaces whose first argument is named
``cosmo`` is attached to :class:`~pyccl.cosmology.Cosmology` as a method when
the class is defined (decorator ``_make_methods`` in ``pyccl/cosmology.py``).
Hence ``ccl.comoving_radial_distance(cosmo, a)`` and
``cosmo.comoving_radial_distance(a)`` are the same call. Internally, modules
mostly call each other *through this mechanism* (e.g. tracers call
``cosmo.comoving_radial_distance`` rather than importing
:mod:`pyccl.background`), so module dependencies are not visible from the
``import`` statements alone.

**Immutability.** ``Cosmology``, like all objects deriving from
``pyccl._core.CCLObject``, is locked after construction. Internal methods that
need to fill caches are decorated with ``unlock_instance``. Equality and hashing
are based on the object's representation (``pyccl._core.repr_``), which also
underpins the caching utilities in ``pyccl._core.caching``.

**Global numerical settings.** ``pyccl.spline_params``, ``pyccl.gsl_params`` and
``pyccl.physical_constants`` are proxies to global C structures. Their *current*
values are copied into each ``ccl_cosmology`` when a
:class:`~pyccl.cosmology.Cosmology` is created, so changing them affects only
cosmologies created afterwards.

:class:`~pyccl.cosmology.CosmologyCalculator` is a subclass that takes
precomputed background, growth and power spectra as arrays instead of computing
them.


Computation pipeline
====================

.. figure:: _static/architecture/pipeline.svg
   :width: 100%
   :alt: Order of computations in CCL

   Lazy computation stages of a :class:`~pyccl.cosmology.Cosmology` (left) and
   the main consumers of the stored power spectra (right). ``[C]`` marks steps
   implemented in ``libccl``.

Quantities are computed **lazily**, on first use, and cached in the cosmology.
Each stage triggers the stages it depends on:

1. ``compute_distances()``: :math:`E(a)`, :math:`\chi(a)` and its inverse
   (C, GSL integration and splines). Includes massive neutrinos and radiation.
2. ``compute_growth()``: :math:`D(a)` and :math:`f(a)` by ODE integration (C).
   With μ–Σ modified gravity the C code switches to the modified growth
   equation.
3. ``compute_linear_power()``: depending on ``transfer_function``, either a
   fitting function evaluated in C (``eisenstein_hu``, ``eisenstein_hu_nowiggles``,
   ``bbks``), a Boltzmann code called from Python (``boltzmann_camb``,
   ``boltzmann_class``, ``boltzmann_isitgr``), or an emulator. The result is
   then rescaled in C to the requested :math:`\sigma_8` and/or for μ–Σ
   (``lib.rescale_linpower``) where applicable.
4. ``compute_nonlin_power()``: ``halofit`` (C, applied to the linear
   :class:`~pyccl.pk2d.Pk2D`), ``linear``, ``camb`` or an emulator; then, if a
   :class:`~pyccl.baryons.baryons_base.Baryons` object was given, its
   ``include_baryonic_effects`` is applied (Python).
5. ``compute_sigma()``: spline of :math:`\sigma(M,a)` from the linear power
   spectrum (C). Used by the halo model.

Functions that need a power spectrum accept a ``p_of_k_a`` argument: ``None`` or
``"linear"``, ``"nonlinear"``, or any :class:`~pyccl.pk2d.Pk2D`, for instance one
built by the halo model or a perturbation-theory calculator.
:func:`~pyccl.pk2d.parse_pk` resolves it, calling the relevant
``compute_*`` stage if needed.


Containers
==========

Three container types move tabulated functions between Python and C.

* :class:`~pyccl.pk2d.Pk2D`: a 2D function :math:`P(k,a)` stored as a C
  ``ccl_f2d_t`` (bicubic spline in :math:`(\ln k, a)`, optionally of
  :math:`\ln P`), referenced from Python as ``Pk2D.psp``. It defines the
  extrapolation rules: power laws of order ``extrap_order_lok`` /
  ``extrap_order_hik`` in :math:`\ln k`, and growth-factor scaling at small
  :math:`a`, which is why the C container depends on the background. Pk2D
  objects support arithmetic (``+``, ``*``, ``**``) and are what most of the
  library consumes and produces.
* :class:`~pyccl.tk3d.Tk3D`: a trispectrum :math:`T(k_1,k_2,a)` (C
  ``ccl_f3d_t``), stored either in full or as a factorised product. It is produced
  by ``pyccl.halos.pk_4pt`` and consumed by the covariance functions.
* :class:`~pyccl.tracers.Tracer`: a list of C ``ccl_cl_tracer_t`` objects, each
  combining a radial kernel :math:`W(\chi)`, an optional transfer function
  :math:`T(k,a)` (1D or 2D), an :math:`\ell`-dependent prefactor and a derivative
  order for the Bessel function. Specific tracers (``NumberCountsTracer``,
  ``WeakLensingTracer``, ``CMBLensingTracer``, ``tSZTracer``, ``CIBTracer``,
  ``ISWTracer``) are factory functions that assemble these pieces.
  :func:`~pyccl.cells.angular_cl` packs two tracers into C tracer collections and
  runs the Limber integral in C, or calls the FKEM non-Limber integrator
  (:mod:`pyccl.nonlimber`) when requested.


Subpackages
===========

``pyccl.halos``
   A modular halo model written in Python. Building blocks: mass definitions and
   translators (``massdef``), mass functions (``hmfunc``), halo bias
   (``hbias``), concentration–mass relations (``concentration``), halo profiles
   (``profiles``, with Fourier transforms by FFTLog) and two-point profile
   covariances (``profiles_2pt``). They are combined by
   :class:`~pyccl.halos.halo_model.HMCalculator`, which performs the mass
   integrals. ``pk_1pt``, ``pk_2pt`` and ``pk_4pt`` turn these into number
   densities, :class:`~pyccl.pk2d.Pk2D` power spectra and
   :class:`~pyccl.tk3d.Tk3D` trispectra (1h…4h, SSC, cNG). The only calls into C
   are :math:`\sigma(M)`, :math:`{\rm d}\ln\sigma/{\rm d}\ln M` and
   concentration conversion. All model classes derive from base classes in
   ``halo_model_base`` and are registered by name, so new models are added by
   subclassing.

``pyccl.nl_pt``
   Perturbation-theory tracers (``PTMatterTracer``, ``PTNumberCountsTracer``,
   ``PTIntrinsicAlignmentTracer``) and calculators
   (:class:`~pyccl.nl_pt.ept.EulerianPTCalculator` using FAST-PT,
   :class:`~pyccl.nl_pt.lpt.LagrangianPTCalculator` using velocileptors,
   :class:`~pyccl.nl_pt.bacco_lbias.BaccoLbiasCalculator` using baccoemu).
   Calculators return :class:`~pyccl.pk2d.Pk2D` objects for pairs of PT
   tracers.

``pyccl.baryons``
   Models modifying a non-linear :class:`~pyccl.pk2d.Pk2D` (Schneider &
   Teyssier 2015, van Daalen et al. 2019, SP(k), BACCO). Passed to
   :class:`~pyccl.cosmology.Cosmology` via ``baryonic_effects``, or applied
   explicitly.

``pyccl.emulators``
   Wrappers exposing emulators (CosmicEmu, BACCO linear and non-linear) through
   the :class:`~pyccl.emulators.emu_base.EmulatorPk` interface; usable as
   ``transfer_function`` or ``matter_power_spectrum`` of a cosmology.

``pyccl.modified_gravity``
   Parametrisations of modified gravity, currently
   :class:`~pyccl.modified_gravity.mu_Sigma.MuSigmaMG`. The parameters are stored
   in the C cosmology structure, where they modify the growth equation and the
   linear power-spectrum rescaling; :math:`\Sigma(k,a)` is applied to the lensing
   kernels when tracers are built.

``pyccl.nonlimber``
   The FKEM non-Limber integrator for :math:`C_\ell` at low :math:`\ell`
   (Python, using FFTLog and the C Limber integrator for the high-:math:`\ell`
   part).

``pyccl._core``, ``pyccl.pyutils``, ``pyccl.errors``
   Infrastructure: base classes and locking (``_core.schema``), caching
   (``_core.caching``), representations used for equality and hashing
   (``_core.repr_``), global parameter proxies (``_core.parameters``),
   deprecation helpers, conversion of C status codes into
   :class:`~pyccl.errors.CCLError` (``pyutils.check``), vectorisation wrappers
   around SWIG functions, spline and FFTLog helpers.


C library structure
===================

.. figure:: _static/architecture/c_layers.svg
   :width: 90%
   :alt: Dependencies between C source files

   Calls between C source files (``ccl_error`` omitted: every file uses it).

============================= =============================================================================================================
File                          Content
============================= =============================================================================================================
``ccl_core``                  ``ccl_cosmology`` structure, parameters, physical constants, default spline and GSL settings
``ccl_error``, ``ccl_utils``  Status handling, spacing and integration helpers
``ccl_f1d/f2d/f3d``           Spline containers behind splines, ``Pk2D`` and ``Tk3D``
``ccl_neutrinos``             Massive-neutrino energy density
``ccl_background``            Expansion rate, distances, growth ODE
``ccl_musigma``               μ–Σ modified gravity functions :math:`\mu(k,a)`, :math:`\Sigma(k,a)`
``ccl_eh``, ``ccl_bbks``      Fitting-function transfer functions
``ccl_halofit``               Halofit (Takahashi et al. 2012), with effective-:math:`w_0` matching for :math:`w_0`–:math:`w_a` cosmologies
``ccl_power``                 Linear power construction and rescaling, :math:`\sigma(R)`, :math:`\sigma_V`, :math:`k_{\rm NL}`
``ccl_massfunc``              :math:`\sigma(M)` spline
``ccl_mass_conversion``       Concentration conversion between spherical-overdensity definitions (NFW)
``ccl_tracers``               Tracer objects and radial kernels
``ccl_cls``                   Limber :math:`C_\ell` and covariance integrals
``ccl_correlation``           Angular and 3D correlation functions (FFTLog, Bessel, Legendre)
``ccl_fftlog``                FFTLog transforms (FFTW)
============================= =============================================================================================================

C functions follow two conventions: the first argument is the
``ccl_cosmology *`` (where relevant) and the last is ``int *status``. A non-zero
status, with a message stored in the cosmology structure, is turned into a Python
exception by ``pyccl.pyutils.check``. The C code never allocates or modifies the
cosmology's cached splines on its own initiative: the Python layer calls the
relevant ``compute_*`` stage before calling C functions that need them, which
keeps the C code thread-safe under OpenMP.


Where to add new functionality
==============================

* **A new model of an existing kind** (mass function, bias, concentration,
  profile, baryonic model, emulator): subclass the relevant base class in
  ``pyccl.halos``, ``pyccl.baryons`` or ``pyccl.emulators``. No C is needed.
* **A new observable built from existing pieces**: write a Python function taking
  ``cosmo`` as first argument in the appropriate module. It will automatically be
  available as a ``Cosmology`` method if it lives in the ``pyccl``,
  ``pyccl.halos`` or ``pyccl.nl_pt`` namespace.
* **A new tracer**: build a :class:`~pyccl.tracers.Tracer` from kernels and
  transfer functions with ``add_tracer``; see the existing factory functions in
  ``pyccl/tracers.py``.
* **A new power spectrum**: return a :class:`~pyccl.pk2d.Pk2D`; it can then be
  passed as ``p_of_k_a`` anywhere.
* **C code** should only be added for performance-critical inner loops; follow
  :ref:`pycint` for headers, ``.i`` files and status handling, and add
  benchmarks (:ref:`benchmarks`).


Regenerating the figures
========================

The figures on this page are Graphviz sources in
``readthedocs/source/_static/architecture/*.dot``, committed together with
their rendered SVGs so that the documentation build does not need Graphviz.
After editing a ``.dot`` file, regenerate the SVG with::

    dot -Tsvg layers.dot -o layers.svg
