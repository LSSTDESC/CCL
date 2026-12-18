import numpy as np
import pytest
from scipy.integrate import simpson
import pyccl as ccl
from pyccl.modified_gravity import MuSigmaMG
from pyccl import CCLWarning


ccl.gsl_params.LENSING_KERNEL_SPLINE_INTEGRATION = False
COSMO = ccl.Cosmology(
    Omega_c=0.27,
    Omega_b=0.045,
    h=0.67,
    sigma8=0.8,
    n_s=0.96,
    transfer_function="bbks",
    matter_power_spectrum="linear",
)
PKA = ccl.Pk2D.from_function(pkfunc=lambda k, a: np.log(a / k))
ZZ = np.linspace(0.0, 1.0, 200)
NN = np.exp(-(((ZZ - 0.5) / 0.1) ** 2))
LENS = ccl.WeakLensingTracer(COSMO, dndz=(ZZ, NN))


@pytest.mark.parametrize("method,custom_power,expected", [
    ("qagp", False, [
        [1.1064600295478878e-5, 1.631770169104822e-5,
         7.331194734899791e-6, 1.0290266671591127e-7],
        [1.551909783616579e-6, 4.303624918495929e-6,
         2.419910745725241e-6, 3.7886801183193374e-8],
        [-5.138546561465139e-10, 5.226387809872999e-8,
         2.1272034971816502e-8, 2.6544075065525086e-10],
    ]),
    ("qagp", True, [
        [4.7591235665809256e-7, 6.057300922740791e-8,
         6.039053602990159e-9, 6.182143360779191e-10],
        [1.0192395776869207e-7, 1.895084280708201e-8,
         2.0014350573905136e-9, 2.0452621645825201e-10],
        [2.875246102552024e-10, 1.5938877255679344e-10,
         1.7760873530529503e-11, 1.82423640253089e-12],
    ]),
    ("qag_quad", False, [
        [1.1064649624719934e-5, 1.6317614366986893e-5,
         7.3311457519567005e-6, 1.0290309023055301e-7],
        [1.5519020582854111e-6, 4.303632067043426e-6,
         2.419913129306416e-6, 3.7886815274227106e-8],
        [-5.137583296092778e-10, 5.226466102549572e-8,
         2.1272227126827447e-8, 2.654427312230042e-10],
    ]),
    ("qag_quad", True, [
        [4.7590921734466866e-7, 6.057338098494149e-8,
         6.03901320819177e-9, 6.182101956337312e-10],
        [1.0192372083331535e-7, 1.895085482225521e-8,
         2.001436928941567e-9, 2.045263984121226e-10],
        [2.8752581438061285e-10, 1.5939047561992594e-10,
         1.7761043057938945e-11, 1.8242536283022784e-12],
    ]),
    ("spline", False, [
        [1.1064592226693036e-5, 1.6317699163764407e-5,
         7.331189433215962e-6, 1.029026100620912e-7],
        [1.5518787663212342e-6, 4.303568363938521e-6,
         2.4198762635582268e-6, 3.7886125477435325e-8],
        [-5.138516485125577e-10, 5.2264109370693794e-8,
         2.127209253218767e-8, 2.654411799909382e-10],
    ]),
    ("spline", True, [
        [4.759120852181046e-7, 6.057302632134725e-8,
         6.0390490470209134e-9, 6.182138264037401e-10],
        [1.019214192847968e-7, 1.8950488067777546e-8,
         2.0014053615694876e-9, 2.0452322223006994e-10],
        [2.8752156510797235e-10, 1.593891118653298e-10,
         1.776092665105831e-11, 1.8242417090778808e-12],
    ]),
])
def test_cells_rsd_reference(method, custom_power, expected):
    # Regression snapshots captured with the pre-reuse src/ccl_cls.c for the
    # cosmology, tracer definitions, power inputs, and multipoles below.
    # Rows are (first, first), (first, second), and (first, LENS); columns are
    # ell = [2, 10, 100, 1000]. Reusing identical per-node evaluations must
    # preserve the previous spectra across qagp, qag_quad, and spline modes.
    first = ccl.NumberCountsTracer(
        COSMO, has_rsd=True, dndz=(ZZ, NN), bias=(ZZ, np.sqrt(1 + ZZ))
    )
    second = ccl.NumberCountsTracer(
        COSMO,
        has_rsd=True,
        dndz=(ZZ, np.exp(-((ZZ - 0.65) / 0.12) ** 2)),
        bias=(ZZ, 1 + 0.4 * ZZ),
    )
    power = None
    if custom_power:
        power = ccl.Pk2D.from_function(
            pkfunc=lambda k, a: np.log(a / k * (1 + 0.1 * a * k / (1 + k)))
        )
    ell = np.array([2.0, 10.0, 100.0, 1000.0])
    pairs = [(first, first), (first, second), (first, LENS)]
    spectra = [
        ccl.angular_cl(
            COSMO, t1, t2, ell, p_of_k_a=power,
            limber_integration_method=method,
        )
        for t1, t2 in pairs
    ]
    np.testing.assert_allclose(spectra, expected, rtol=1e-8, atol=1e-18)

    equivalent = ccl.NumberCountsTracer(
        COSMO, has_rsd=True, dndz=(ZZ, NN), bias=(ZZ, np.sqrt(1 + ZZ))
    )
    cross = ccl.angular_cl(
        COSMO, first, equivalent, ell, p_of_k_a=power,
        limber_integration_method=method,
    )
    np.testing.assert_allclose(spectra[0], cross, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("p_of_k_a", [ccl.DEFAULT_POWER_SPECTRUM, PKA, None])
def test_cells_smoke(p_of_k_a):
    # make a set of tracers to test with
    z = np.linspace(0.0, 1.0, 200)
    n = np.exp(-(((z - 0.5) / 0.1) ** 2))
    b = np.sqrt(1.0 + z)
    lens1 = ccl.WeakLensingTracer(COSMO, dndz=(z, n))
    lens2 = ccl.WeakLensingTracer(COSMO, dndz=(z, n), ia_bias=(z, n))
    nc1 = ccl.NumberCountsTracer(
        COSMO, has_rsd=False, dndz=(z, n), bias=(z, b)
    )
    nc2 = ccl.NumberCountsTracer(COSMO, has_rsd=True, dndz=(z, n), bias=(z, b))
    nc3 = ccl.NumberCountsTracer(
        COSMO, has_rsd=True, dndz=(z, n), bias=(z, b), mag_bias=(z, b)
    )
    cmbl = ccl.CMBLensingTracer(COSMO, z_source=1100.0)
    tracers = [lens1, lens2, nc1, nc2, nc3, cmbl]

    ell_scl = 4.0
    ell_int = 4
    ell_lst = [2, 3, 4, 5]
    ell_arr = np.arange(2, 5)
    ells = [ell_int, ell_scl, ell_lst, ell_arr]

    for i in range(len(tracers)):
        for j in range(i, len(tracers)):
            for ell in ells:
                corr = ccl.angular_cl(
                    COSMO, tracers[i], tracers[j], ell, p_of_k_a=p_of_k_a
                )
                assert np.all(np.isfinite(corr))
                assert np.shape(corr) == np.shape(ell)

                # reversing should be fine
                corr_rev = ccl.angular_cl(
                    COSMO, tracers[j], tracers[i], ell, p_of_k_a=p_of_k_a
                )
                assert np.allclose(corr, corr_rev)

    # Check invalid dndz
    with pytest.raises(ValueError):
        ccl.NumberCountsTracer(COSMO, has_rsd=False, dndz=z, bias=(z, b))
    with pytest.raises(ValueError):
        ccl.NumberCountsTracer(
            COSMO, has_rsd=False, dndz=(z, n, n), bias=(z, b)
        )
    with pytest.raises(ValueError):
        ccl.NumberCountsTracer(COSMO, has_rsd=False, dndz=(z,), bias=(z, b))
    with pytest.raises(ValueError):
        ccl.NumberCountsTracer(COSMO, has_rsd=False, dndz=(1, 2), bias=(z, b))
    with pytest.raises(ValueError):
        ccl.WeakLensingTracer(COSMO, dndz=z)
    with pytest.raises(ValueError):
        ccl.WeakLensingTracer(COSMO, dndz=(z, n, n))
    with pytest.raises(ValueError):
        ccl.WeakLensingTracer(COSMO, dndz=(z,))
    with pytest.raises(ValueError):
        ccl.WeakLensingTracer(COSMO, dndz=(1, 2))


@pytest.mark.parametrize("ells", [[3, 2, 1], [1, 3, 2], [2, 3, 1]])
def test_cells_raise_ell_reversed(ells):
    with pytest.raises(ValueError):
        ccl.angular_cl(COSMO, LENS, LENS, ells)


def tophat_tracers(supports, plateau=0.0):
    # Tracers whose kernels, tabulated every 1 Mpc, are 1 on each support
    # (chi_min, chi_max) in Mpc and plateau outside it
    chi = np.linspace(1., 4500., 4500)
    tracers = []
    for chimin, chimax in supports:
        w = np.where((chi >= chimin) & (chi <= chimax), 1., plateau)
        t = ccl.Tracer()
        t.add_tracer(COSMO, kernel=(chi, w))
        tracers.append(t)
    return tracers


@pytest.mark.parametrize("method", ["qag_quad", "qagp", "spline"])
@pytest.mark.parametrize("plateau", [0.0, 4e-4])
@pytest.mark.parametrize("support1,support2,ell", [
    # Disjoint supports with chi_min > 2 chi_max: reversed k limits
    ((1000., 1200.), (3000., 3500.), 100.),
    # Support mapped entirely above K_MAX
    ((1., 9.), (1., 9.), 10000.)])
def test_cells_empty_k_interval(method, plateau, support1, support2, ell):
    # C_ell is zero when the k interval of the Limber integral is empty. A
    # plateau below the 5e-4 support cut leaves the kernels non-zero outside
    # their supports.
    tracers = tophat_tracers((support1, support2), plateau)
    cl = ccl.angular_cl(COSMO, tracers[0], tracers[1], [ell],
                        limber_integration_method=method)
    assert np.all(cl == 0)


def test_cells_default_limber_method():
    # The default Limber integration method is 'qagp'
    ells = np.arange(2, 200)
    cl = ccl.angular_cl(COSMO, LENS, LENS, ells)
    cl_qagp = ccl.angular_cl(COSMO, LENS, LENS, ells,
                             limber_integration_method="qagp")
    cl_qag = ccl.angular_cl(COSMO, LENS, LENS, ells,
                            limber_integration_method="qag_quad")
    assert np.array_equal(cl, cl_qagp)
    assert not np.array_equal(cl, cl_qag)


def test_cells_raise_integ_method():
    ells = [10, 11]
    with pytest.raises(ValueError):
        ccl.angular_cl(
            COSMO, LENS, LENS, ells, limber_integration_method="guad"
        )

    with pytest.raises(ValueError):
        LENS_2 = ccl.WeakLensingTracer(COSMO, dndz=(ZZ, np.zeros(len(ZZ))))
        ccl.angular_cl(
            COSMO, LENS, LENS_2, ells, limber_integration_method="quad"
        )


def limber_cl_simpson(cosmo, tracer1, tracer2, ells, nchi=513, chi_lo=1e-3):
    # Limber C_ell by Simpson's rule on nchi nodes uniform in ln(chi), without
    # the integrators of ccl_cls.c:
    #   C_ell = int dln(chi) P(k, a(chi)) Delta_1 Delta_2 / chi,
    # where k = (ell + 1/2) / chi and Delta is the sum over the components of
    # a tracer of f_ell W(chi) T(k, a), divided by (ell + 1/2)^2 when the
    # Bessel derivative is -1. Derivatives other than 0 and -1 are not
    # supported. The integral starts at chi_lo (in Mpc) when the support of
    # the tracers starts below it.
    lnchi = np.linspace(
        np.log(max(tracer1.chi_min, tracer2.chi_min, chi_lo)),
        np.log(min(tracer1.chi_max, tracer2.chi_max)), nchi)
    chi = np.exp(lnchi)
    a = ccl.scale_factor_of_chi(cosmo, chi)
    pk2d = cosmo.get_nonlin_power()

    def delta(tracer):
        # Shape (nchi, n_ell)
        out = np.zeros((nchi, len(ells)))
        components = zip(tracer.get_kernel(chi), tracer.get_f_ell(ells),
                         tracer.get_bessel_derivative())
        for i, (kernel, f_ell, der_bessel) in enumerate(components):
            assert der_bessel in (0, -1)
            transfer = np.array([
                tracer.get_transfer(np.log((ells + 0.5) / chi_j), a_j)[i]
                for chi_j, a_j in zip(chi, a)])
            out += (kernel[:, None] * f_ell * transfer
                    * (ells + 0.5)**(2 * der_bessel))
        return out

    pk = np.array([pk2d((ells + 0.5) / chi_j, a_j, cosmo)
                   for chi_j, a_j in zip(chi, a)])
    integrand = pk * delta(tracer1) * delta(tracer2) / chi[:, None]
    return simpson(integrand, x=lnchi, axis=0)


@pytest.mark.parametrize("tracer_type", ["weak_lensing", "number_counts"])
def test_cells_qagp_accuracy(tracer_type):
    # Cases where qag_quad deviates from the reference by more than 1e-4 at
    # isolated multipoles
    cosmo = ccl.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96,
                          sigma8=0.8, transfer_function="eisenstein_hu",
                          matter_power_spectrum="halofit")
    z = np.linspace(0.0, 3.0, 512)
    nz = np.exp(-0.5 * ((z - 1.0) / 0.3) ** 2)
    ells = np.arange(2, 2001).astype(float)
    if tracer_type == "weak_lensing":
        tracer = ccl.WeakLensingTracer(cosmo, dndz=(z, nz))
    else:
        tracer = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, nz),
                                        bias=(z, np.ones_like(z)))

    # The reference does not change with twice the nodes
    cl_ref = limber_cl_simpson(cosmo, tracer, tracer, ells)
    cl_ref2 = limber_cl_simpson(cosmo, tracer, tracer, ells, nchi=1025)
    assert np.all(np.fabs(cl_ref / cl_ref2 - 1) < 1e-5)

    cl = ccl.angular_cl(cosmo, tracer, tracer, ells,
                        limber_integration_method="qagp")
    assert np.all(np.fabs(cl / cl_ref - 1) < 1e-4)


@pytest.mark.parametrize("method", ["qag_quad", "qagp"])
def test_cells_narrow_overlap(method):
    # Top-hat kernels on [1000, 1200] and [1200, 1500] Mpc. Tabulated every
    # 1 Mpc, their supports are [999, 1201] and [1199, 1501] Mpc, and the
    # Limber integrand is non-zero on the 2 Mpc they share. The method
    # 'spline' returns zero for this case and is not tested.
    tracers = tophat_tracers(((1000., 1200.), (1200., 1500.)))
    assert tracers[1].chi_min < tracers[0].chi_max
    ells = np.array([2., 10., 100., 1000., 3000.])
    cl = ccl.angular_cl(COSMO, tracers[0], tracers[1], ells,
                        limber_integration_method=method)
    cl_ref = limber_cl_simpson(COSMO, tracers[0], tracers[1], ells)
    assert np.all(np.fabs(cl / cl_ref - 1) < 1e-4)


def cosmo_qagp_npanels(npanels):
    # Cosmology that reads INTEGRATION_LIMBER_QAGP_NPANELS = npanels
    saved = ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS
    try:
        ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS = npanels
        return ccl.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96,
                             sigma8=0.8, transfer_function="eisenstein_hu",
                             matter_power_spectrum="halofit")
    finally:
        ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS = saved


def test_cells_qagp_npanels():
    # qagp starts from INTEGRATION_LIMBER_QAGP_NPANELS equal intervals
    assert ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS == 8
    z = np.linspace(0.0, 3.0, 512)
    nz = np.exp(-0.5 * ((z - 1.0) / 0.3) ** 2)
    ells = np.array([10., 100., 1000.])

    cls = []
    for npanels in (8, 16):
        cosmo = cosmo_qagp_npanels(npanels)
        assert (cosmo.cosmo.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS
                == npanels)
        lens = ccl.WeakLensingTracer(cosmo, dndz=(z, nz))
        cls.append(ccl.angular_cl(cosmo, lens, lens, ells,
                                  limber_integration_method="qagp"))
    # The two results are different integrations that agree within epsrel
    assert np.any(cls[0] != cls[1])
    assert np.all(np.fabs(cls[1] / cls[0] - 1) < 1e-4)

    # The valid numbers of intervals are 1 to N_ITERATION - 1
    for npanels in (0, ccl.gsl_params.N_ITERATION):
        cosmo = cosmo_qagp_npanels(npanels)
        lens = ccl.WeakLensingTracer(cosmo, dndz=(z, nz))
        with pytest.raises(ccl.CCLError):
            ccl.angular_cl(cosmo, lens, lens, ells,
                           limber_integration_method="qagp")


def test_cells_raise_nonlimber_methods():
    ells = [10, 11]
    with pytest.raises(ValueError):
        ccl.angular_cl(
            COSMO, LENS, LENS, ells, non_limber_integration_method="FEKM"
        )
    with pytest.raises(ValueError):
        ccl.angular_cl(
            COSMO, LENS, LENS, ells, l_limber='auoto',
            non_limber_integration_method="FKEM"
        )
    cl, meta = ccl.angular_cl(COSMO, LENS, LENS,
                              ells, l_limber=100,
                              non_limber_integration_method="FKEM",
                              return_meta=True
                              )
    assert (meta['l_limber'] == 100)


def test_cells_raise_weird_pk():
    ells = [10, 11]
    with pytest.raises(ValueError):
        ccl.angular_cl(COSMO, LENS, LENS, ells, p_of_k_a=lambda k, a: 10)


def test_fkem_chi_params():
    # Redshift distribution
    z = np.linspace(0, 4.72, 60)
    nz = z**2*np.exp(-0.5*((z-1.5)/0.7)**2)

    # Bias
    bz = np.ones_like(z)

    # Power spectra
    ls = np.unique(np.geomspace(2, 2000, 128).astype(int)).astype(float)
    cosmo = ccl.CosmologyVanillaLCDM()
    tracer_gal = ccl.NumberCountsTracer(cosmo, has_rsd=False,
                                        dndz=(z, nz), bias=(z, bz))
    cl_gg = ccl.angular_cl(cosmo, tracer_gal, tracer_gal, ls,
                           l_limber=-1)
    cl_ggn = ccl.angular_cl(cosmo, tracer_gal, tracer_gal, ls,
                            l_limber=1000)
    cl_ggn_b = ccl.angular_cl(cosmo, tracer_gal, tracer_gal, ls,
                              l_limber=1000, fkem_chi_min=1.0,
                              fkem_Nchi=100)

    ell_good = ls > 100

    # Check that, above ell, the non-Limber calculation does not
    # agree with Limber when using the default FKEM sampling params
    assert not np.all(np.fabs(cl_ggn/cl_gg-1)[ell_good] < 0.01)
    # Check that it works with custom ones.
    assert np.all(np.fabs(cl_ggn_b/cl_gg-1)[ell_good] < 0.01)


def test_fkem_warn_bad_params():
    # Simple NC tracer setup
    z = np.linspace(0, 2.0, 50)
    nz = z**2 * np.exp(-z)
    bz = np.ones_like(z)
    ells = np.array([10.0, 30.0, 100.0])
    cosmo = ccl.CosmologyVanillaLCDM()
    nc = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z, nz), bias=(z, bz)
    )

    # Nchi invalid (<=0) -> warning and defaulting
    with pytest.warns(CCLWarning, match="Nchi must be a positive integer"):
        cl = ccl.angular_cl(
            cosmo,
            nc,
            nc,
            ells,
            non_limber_integration_method="FKEM",
            l_limber=1000,
            fkem_Nchi=0,
        )
        assert np.all(np.isfinite(cl))

    # chi_min invalid (<=0) -> warning and defaulting
    with pytest.warns(CCLWarning, match="chi_min must be greater than zero"):
        cl = ccl.angular_cl(
            cosmo,
            nc,
            nc,
            ells,
            non_limber_integration_method="FKEM",
            l_limber=1000,
            fkem_chi_min=0.0,
        )
        assert np.all(np.isfinite(cl))

    # limber_max_error invalid (<=0) -> warning and defaulting
    with pytest.warns(CCLWarning,
                      match="limber_max_error must be greater than zero"):
        cl = ccl.angular_cl(
            cosmo,
            nc,
            nc,
            ells,
            non_limber_integration_method="FKEM",
            l_limber=1000,
            limber_max_error=0.0,
        )
        assert np.all(np.isfinite(cl))


def test_fkem_warn_mismatched_pk_types_fallback_to_limber():
    # If p_of_k_a and p_of_k_a_lin are of different types,
    # FKEM should warn and fall back
    z = np.linspace(0, 2.0, 50)
    nz = z**2 * np.exp(-z)
    bz = np.ones_like(z)
    ells = np.array([10.0, 30.0, 100.0])
    cosmo = ccl.CosmologyVanillaLCDM()
    nc = ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z, nz), bias=(z, bz)
    )

    pka_obj = ccl.Pk2D.from_function(pkfunc=lambda k, a: a / (1.0 + k))
    with pytest.warns(CCLWarning, match="p_of_k_a and "
                      "p_of_k_a_lin must be of the same type"):
        cl, meta = ccl.angular_cl(
            cosmo,
            nc,
            nc,
            ells,
            non_limber_integration_method="FKEM",
            l_limber=1000,
            p_of_k_a=pka_obj,
            p_of_k_a_lin=ccl.DEFAULT_POWER_SPECTRUM,  # string default
            return_meta=True,
        )
        # Should have fallen back to Limber for all ells
        assert np.all(np.isfinite(cl))
        assert meta["l_limber"] == -1


def test_fkem_multicomponent_tracer():
    # Smoke test to make sure multi-component tracers do not fail when
    # FKEM non-Limber is calculated.
    z = np.linspace(0.0, 2.0, 60)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.3) ** 2)
    bz = np.ones_like(z)
    mbz = 0.5 * np.ones_like(z)
    ells = np.array([2.0, 5.0, 10.0, 20.0])
    cosmo = ccl.CosmologyVanillaLCDM()

    nc = ccl.NumberCountsTracer(
        cosmo,
        has_rsd=True,
        dndz=(z, nz),
        bias=(z, bz),
        mag_bias=(z, mbz),
    )

    # gg auto test
    cl_gg = ccl.angular_cl(
        cosmo, nc, nc, ells,
        non_limber_integration_method="FKEM",
        l_limber=1000,
        fkem_Nchi=100,
        fkem_chi_min=1.0,
    )
    assert np.all(np.isfinite(cl_gg))

    # cross test with weak lensing
    lens = ccl.WeakLensingTracer(cosmo, dndz=(z, nz))
    cl_gk = ccl.angular_cl(
        cosmo, nc, lens, ells,
        non_limber_integration_method="FKEM",
        l_limber=1000,
        fkem_Nchi=100,
        fkem_chi_min=1.0,
    )
    assert np.all(np.isfinite(cl_gk))


def test_fkem_decomposed_matches_direct_number_counts_mag():
    z = np.linspace(0.01, 2.0, 200)
    nz = np.exp(-((z - 1.0) ** 2) / 0.1)
    ells = np.arange(2, 200)
    cosmo = ccl.CosmologyVanillaLCDM()

    ccl_kwargs = dict(
        l_limber=210,
        non_limber_integration_method="FKEM",
        fkem_Nchi=200,
        fkem_chi_min=1e-6,
    )

    tracer_den = ccl.NumberCountsTracer(
        cosmo,
        dndz=(z, nz),
        bias=(z, 1.5 * np.ones_like(z)),
        has_rsd=False,
        mag_bias=None,
    )
    tracer_mag = ccl.NumberCountsTracer(
        cosmo,
        dndz=(z, nz),
        bias=None,
        has_rsd=False,
        mag_bias=(z, 1.0 * np.ones_like(z)),
    )
    tracer_full = ccl.NumberCountsTracer(
        cosmo,
        dndz=(z, nz),
        bias=(z, 1.5 * np.ones_like(z)),
        has_rsd=False,
        mag_bias=(z, 1.0 * np.ones_like(z)),
    )

    cl_dd = ccl.angular_cl(cosmo, tracer_den, tracer_den, ells, **ccl_kwargs)
    cl_dM = ccl.angular_cl(cosmo, tracer_den, tracer_mag, ells, **ccl_kwargs)
    cl_MM = ccl.angular_cl(cosmo, tracer_mag, tracer_mag, ells, **ccl_kwargs)
    cl_decomposed = cl_dd + 2.0 * cl_dM + cl_MM

    cl_direct = ccl.angular_cl(cosmo, tracer_full, tracer_full, ells,
                               **ccl_kwargs)

    rel = np.abs(cl_direct / cl_decomposed - 1.0)
    assert np.all(np.isfinite(rel))
    assert np.max(rel) < 5e-3


def test_fkem_decomposed_matches_direct_weak_lensing_ia():
    z = np.linspace(0.01, 2.0, 200)
    nz = np.exp(-((z - 1.0) ** 2) / 0.1)
    ia_amp = 0.5 * np.ones_like(z)
    ells = np.arange(2, 200)
    cosmo = ccl.CosmologyVanillaLCDM()

    ccl_kwargs = dict(
        l_limber=210,
        non_limber_integration_method="FKEM",
        fkem_Nchi=200,
        fkem_chi_min=1e-6,
    )

    tracer_lens = ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, nz),
        has_shear=True,
        ia_bias=None,
    )
    tracer_ia = ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, nz),
        has_shear=False,
        ia_bias=(z, ia_amp),
        use_A_ia=False,
    )
    tracer_full = ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, nz),
        has_shear=True,
        ia_bias=(z, ia_amp),
        use_A_ia=False,
    )

    cl_gg = ccl.angular_cl(cosmo, tracer_lens, tracer_lens, ells,
                           **ccl_kwargs)
    cl_gi = ccl.angular_cl(cosmo, tracer_lens, tracer_ia, ells,
                           **ccl_kwargs)
    cl_ii = ccl.angular_cl(cosmo, tracer_ia, tracer_ia, ells, **ccl_kwargs)
    cl_decomposed = cl_gg + 2.0 * cl_gi + cl_ii

    cl_direct = ccl.angular_cl(cosmo, tracer_full, tracer_full, ells,
                               **ccl_kwargs)

    rel = np.abs(cl_direct / cl_decomposed - 1.0)
    assert np.all(np.isfinite(rel))
    assert np.max(rel) < 5e-3


def test_cells_mg():
    # Check that if we feed the non-linear matter power spectrum from a MG
    # cosmology into a Calculator and get Cells using MG tracers, we get the
    # same results.

    # set up a MG cosmology
    cosmo_MG = ccl.CosmologyVanillaLCDM(mg_parametrization=MuSigmaMG(
                                        mu_0=0.5, sigma_0=0.5),
                                        transfer_function="bbks",
                                        matter_power_spectrum="linear")
    cosmo_MG.compute_nonlin_power()
    pk2d = cosmo_MG.get_nonlin_power()

    # copy it into a calculator
    a, lk, pk = pk2d.get_spline_arrays()
    pk_nonlin = {"a": a, "k": np.exp(lk), "delta_matter:delta_matter": pk}
    cosmo_calc = ccl.CosmologyCalculator(
        Omega_c=0.25, Omega_b=0.05, h=0.67, n_s=0.96, sigma8=0.81,
        mg_parametrization=MuSigmaMG(mu_0=0.5, sigma_0=0.5),
        pk_nonlin=pk_nonlin)

    # get the Cells
    ell = np.geomspace(2, 2000, 128)
    tr_MG = ccl.CMBLensingTracer(cosmo_MG, z_source=1100.0)
    tr_calc = ccl.CMBLensingTracer(cosmo_calc, z_source=1100.0)

    cl0 = ccl.angular_cl(cosmo_MG, tr_MG, tr_MG, ell)
    cosmo_calc.compute_growth()
    cl1 = ccl.angular_cl(cosmo_calc, tr_calc, tr_calc, ell)
    assert np.all(np.fabs(1 - cl1 / cl0) < 1e-10)


ccl.gsl_params.reload()  # reset to the default parameters
