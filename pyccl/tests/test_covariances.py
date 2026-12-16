import numpy as np
import pytest
import pyccl as ccl


NCHI = 100
CHIMIN = 100.
CHIMAX = 1000.
COSMO = ccl.CosmologyVanillaLCDM(transfer_function='bbks')


def tkkaf(k1, k2, a, alpha=1., beta=1.):
    return 1./(k1**alpha*k2**beta)


def get_tk3d(alpha=1, beta=1):
    a_arr = np.linspace(0.1, 1., 10)
    k_arr = np.geomspace(1E-4, 1E3, 10)
    tkka_arr = np.array([tkkaf(k_arr[None, :],
                               k_arr[:, None], a,
                               alpha, beta)
                         for a in a_arr])
    return ccl.Tk3D(a_arr=a_arr, lk_arr=np.log(k_arr),
                    tkk_arr=np.log(tkka_arr),
                    is_logt=True)


def pred_covar(l1, l2, alpha=1., beta=1.,
               prefac=1./(4*np.pi), chi_power=6):
    lfac = 1/((l1+0.5)**alpha*(l2+0.5)**beta)
    xpn = alpha+beta-chi_power+1
    chifac = (CHIMAX**xpn-CHIMIN**xpn)/xpn
    return lfac*chifac*prefac


def cosmo_qagp_npanels(npanels):
    # Copy of COSMO that reads INTEGRATION_LIMBER_QAGP_NPANELS = npanels
    saved = ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS
    try:
        ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS = npanels
        return ccl.CosmologyVanillaLCDM(transfer_function='bbks')
    finally:
        ccl.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS = saved


def get_tracer():
    chis = np.linspace(CHIMIN, CHIMAX, NCHI)
    ws = np.ones(NCHI)
    t = ccl.Tracer()
    t.add_tracer(COSMO, kernel=(chis, ws))
    return t


@pytest.mark.parametrize("method", ["qagp", "qag_quad", "spline"])
def test_covariance_ignores_bessel_derivatives(method):
    tr = get_tracer()
    tsp = get_tk3d()
    ell = np.array([2.0, 20.0, 200.0])
    expected = ccl.angular_cl_cov_cNG(
        COSMO, tr, tr, ell=ell, t_of_kk_a=tsp, integration_method=method
    )
    chis = np.linspace(CHIMIN, CHIMAX, NCHI)
    for derivative in [1, 2]:
        tr.add_tracer(
            COSMO, kernel=(chis, np.ones(NCHI)), der_bessel=derivative
        )
    actual = ccl.angular_cl_cov_cNG(
        COSMO, tr, tr, ell=ell, t_of_kk_a=tsp, integration_method=method
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("alpha,beta,typ", [(3., 3., 'SSC'),
                                            (3., 2., 'SSC'),
                                            (2., 3., 'SSC'),
                                            (2., 2., 'SSC'),
                                            (3., 3., 'cNG'),
                                            (2., 2., 'cNG'),
                                            (1., 2., 'cNG'),
                                            (2., 1., 'cNG')])
def test_cov_NG_sanity(alpha, beta, typ):
    # Compares covariance against analytical prediction
    tsp = get_tk3d(alpha, beta)
    tr = get_tracer()
    ls = np.array([2., 20., 200.])

    if typ == 'cNG':
        cov_p = pred_covar(ls[None, :], ls[:, None], alpha, beta)

        def cov_f(ll, cosmo=COSMO, **kwargs):
            return ccl.angular_cl_cov_cNG(
                cosmo, tr, tr, ell=ll, t_of_kk_a=tsp,
                **kwargs)
    elif typ == 'SSC':
        a_s = np.linspace(0.1, 1., 1024)
        s2b = np.ones_like(a_s)
        cov_p = pred_covar(ls[None, :], ls[:, None], alpha, beta,
                           prefac=1., chi_power=4)

        def cov_f(ll, cosmo=COSMO, **kwargs):
            return ccl.angular_cl_cov_SSC(
                cosmo, tr, tr, ell=ll, t_of_kk_a=tsp,
                sigma2_B=(a_s, s2b), **kwargs)

    cov = cov_f(ls)
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # qagp on equal intervals in chi
    cov = cov_f(ls, integration_method='qagp')
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # qagp on INTEGRATION_LIMBER_QAGP_NPANELS = 16 equal intervals
    cov = cov_f(ls, cosmo=cosmo_qagp_npanels(16), integration_method='qagp')
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # Spline integration (fast but inaccurate)
    cov = cov_f(ls, integration_method='spline')
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 4E-2)

    # Different tracers
    cov = cov_f(ls, tracer3=tr, tracer4=tr)
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # Different ells
    cov = np.array([cov_f(ls, ell2=l)
                    for l in ls])
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # Different ells (transpose)
    cov = np.array([cov_f(l, ell2=ls)
                    for l in ls]).T
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)

    # All scalars
    cov = np.array([[cov_f(l1, ell2=l2)
                     for l1 in ls]
                    for l2 in ls])
    assert np.all(np.fabs(cov/cov_p-1).flatten() < 1E-5)


@pytest.mark.parametrize("typ", ['cNG', 'SSC'])
def test_cov_NG_default_method(typ):
    # The default integration method is 'qagp'
    cov_f = ccl.angular_cl_cov_cNG if typ == 'cNG' else ccl.angular_cl_cov_SSC
    tr = get_tracer()
    kwargs = dict(ell=np.array([2., 20., 200.]), t_of_kk_a=get_tk3d(2, 2))
    if typ == 'SSC':
        a_s = np.linspace(0.1, 1., 1024)
        kwargs['sigma2_B'] = (a_s, np.ones_like(a_s))
    cov = cov_f(COSMO, tr, tr, **kwargs)
    cov_qagp = cov_f(COSMO, tr, tr, integration_method='qagp', **kwargs)
    cov_qag = cov_f(COSMO, tr, tr, integration_method='qag_quad', **kwargs)
    assert np.array_equal(cov, cov_qagp)
    assert not np.array_equal(cov, cov_qag)


@pytest.mark.parametrize("typ", ['cNG', 'SSC'])
def test_cov_NG_errors(typ):
    if typ == 'cNG':
        cov_f = ccl.angular_cl_cov_cNG
    elif typ == 'SSC':
        cov_f = ccl.angular_cl_cov_SSC

    tsp = get_tk3d(1, 1)
    tr = get_tracer()
    ls = np.array([2., 20., 200.])

    with pytest.raises(ValueError):
        cov_f(COSMO, tr, tr, ell=ls, t_of_kk_a=tsp,
              integration_method='cag_cuad')

    # The valid numbers of qagp intervals are 1 to N_ITERATION - 1
    for npanels in (0, ccl.gsl_params.N_ITERATION):
        with pytest.raises(ccl.CCLError):
            cov_f(cosmo_qagp_npanels(npanels), tr, tr, ell=ls, t_of_kk_a=tsp,
                  integration_method='qagp')


def tophat_tracers(supports, plateau=0.0):
    # Tracers whose kernels, tabulated every 1 Mpc, are 1 on each support
    # (chi_min, chi_max) in Mpc and plateau outside it
    chi = np.linspace(10., 1500., 1491)
    tracers = []
    for chimin, chimax in supports:
        w = np.where((chi >= chimin) & (chi <= chimax), 1., plateau)
        t = ccl.Tracer()
        t.add_tracer(COSMO, kernel=(chi, w))
        tracers.append(t)
    return tracers


@pytest.mark.parametrize("typ", ['cNG', 'SSC'])
@pytest.mark.parametrize("method", ['qag_quad', 'qagp', 'spline'])
@pytest.mark.parametrize("plateau", [0.0, 4e-4])
@pytest.mark.parametrize("supports", [
    # All four supports disjoint
    [(100., 300.), (600., 1000.), (100., 300.), (600., 1000.)],
    # Each pair overlaps, the two pairs are disjoint
    [(100., 300.), (100., 300.), (600., 1000.), (600., 1000.)]])
def test_cov_NG_empty_support(typ, method, plateau, supports):
    # The covariance is zero when the four supports have no common point. A
    # plateau below the 5e-4 support cut leaves the kernels non-zero outside
    # their supports.
    tracers = tophat_tracers(supports, plateau)
    kwargs = dict(ell=np.array([2., 20., 200.]), t_of_kk_a=get_tk3d(1, 1),
                  tracer3=tracers[2], tracer4=tracers[3],
                  integration_method=method)
    if typ == 'cNG':
        cov = ccl.angular_cl_cov_cNG(COSMO, tracers[0], tracers[1], **kwargs)
    else:
        a_s = np.linspace(0.1, 1., 1024)
        cov = ccl.angular_cl_cov_SSC(COSMO, tracers[0], tracers[1],
                                     sigma2_B=(a_s, np.ones_like(a_s)),
                                     **kwargs)
    assert np.all(cov == 0)


@pytest.mark.parametrize("typ", ['cNG', 'SSC'])
@pytest.mark.parametrize("method", ['qag_quad', 'qagp'])
def test_cov_NG_narrow_overlap(typ, method):
    # Top-hat kernels on [100, 300] and [300, 600] Mpc. Tabulated every
    # 1 Mpc, their supports are [99, 301] and [299, 601] Mpc, and the
    # integrand is non-zero on the 2 Mpc they share. The method 'spline'
    # raises an error for this case and is not tested.
    from scipy.integrate import simpson

    alpha, beta = 2., 2.
    tr1, tr2 = tophat_tracers(((100., 300.), (300., 600.)))
    ls = np.array([2., 20., 200.])
    kwargs = dict(ell=ls, t_of_kk_a=get_tk3d(alpha, beta),
                  tracer3=tr1, tracer4=tr2, integration_method=method)
    if typ == 'cNG':
        cov = ccl.angular_cl_cov_cNG(COSMO, tr1, tr2, **kwargs)
        prefac, chi_power = 1./(4*np.pi), 6
    else:
        a_s = np.linspace(0.1, 1., 1024)
        cov = ccl.angular_cl_cov_SSC(COSMO, tr1, tr2,
                                     sigma2_B=(a_s, np.ones_like(a_s)),
                                     **kwargs)
        prefac, chi_power = 1., 4

    # Prediction of pred_covar with the product of the four kernels in the
    # integral over chi, by Simpson's rule
    chi = np.linspace(tr2.chi_min, tr1.chi_max, 2001)
    w4 = (tr1.get_kernel(chi)[0]*tr2.get_kernel(chi)[0])**2
    lfac = 1/((ls[None, :]+0.5)**alpha*(ls[:, None]+0.5)**beta)
    cov_p = lfac*prefac*simpson(w4*chi**(alpha+beta-chi_power), x=chi)
    assert np.all(np.fabs(cov/cov_p-1) < 1E-5)


def ssc_simpson(cosmo, tracers, tk3d, sigma2_B, ell1, ell2, nchi,
                chi_lo=1e-3):
    # Element (ell1, ell2) of the SSC covariance of four tracers by Simpson's
    # rule on nchi nodes uniform in ln(chi), without the integrators of
    # ccl_cls.c:
    #   int dln(chi) Delta_1 Delta_2 Delta_3 Delta_4
    #                T(k1, k2, a) s2B(a) / chi^3,
    # where k_i = (ell_i + 1/2) / chi, the first two tracers are evaluated
    # at ell1 and the last two at ell2, and Delta is the sum over the
    # components of a tracer of f_ell W(chi) T(k, a), divided by
    # (ell + 1/2)^2 when the Bessel derivative is -1. Derivatives other than
    # 0 and -1 are not supported. The variance s2B = sigma2_B (a, values) is
    # interpolated in a by an Akima spline, as in CCL. The integral starts at
    # chi_lo (in Mpc) when the support of the tracers starts below it.
    from scipy.integrate import simpson
    from scipy.interpolate import Akima1DInterpolator

    lnchi = np.linspace(np.log(max([t.chi_min for t in tracers] + [chi_lo])),
                        np.log(min(t.chi_max for t in tracers)), nchi)
    chi = np.exp(lnchi)
    a = ccl.scale_factor_of_chi(cosmo, chi)

    def delta(tracer, ell):
        out = np.zeros(nchi)
        components = zip(tracer.get_kernel(chi), tracer.get_f_ell(ell),
                         tracer.get_bessel_derivative())
        for i, (kernel, f_ell, der_bessel) in enumerate(components):
            assert der_bessel in (0, -1)
            transfer = np.array([
                tracer.get_transfer(np.log((ell + 0.5) / chi_j), a_j)[i]
                for chi_j, a_j in zip(chi, a)])
            out += kernel * f_ell * transfer * (ell + 0.5)**(2 * der_bessel)
        return out

    tkk = np.array([
        tk3d(np.array([ell1 + 0.5, ell2 + 0.5]) / chi_j, a_j)[0, 1]
        for chi_j, a_j in zip(chi, a)])
    integrand = (delta(tracers[0], ell1) * delta(tracers[1], ell1)
                 * delta(tracers[2], ell2) * delta(tracers[3], ell2)
                 * tkk * Akima1DInterpolator(*sigma2_B)(a) / chi**3)
    return simpson(integrand, x=lnchi)


def test_cov_SSC_qagp_accuracy():
    # Halo-model SSC of four lensing bins at a pair of multipoles where
    # qag_quad deviates from the reference by 5.4e-3
    cosmo = ccl.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96,
                          sigma8=0.8, transfer_function="eisenstein_hu",
                          matter_power_spectrum="halofit")
    z = np.linspace(0.0, 3.0, 512)
    tracers = [
        ccl.WeakLensingTracer(
            cosmo, dndz=(z, np.exp(-0.5 * ((z - z_bin) / 0.15)**2)))
        for z_bin in (0.5, 1.1, 0.8, 1.4)]
    mass_def = ccl.halos.MassDef200m
    hmc = ccl.halos.HMCalculator(
        mass_function=ccl.halos.MassFuncTinker08(mass_def=mass_def),
        halo_bias=ccl.halos.HaloBiasTinker10(mass_def=mass_def),
        mass_def=mass_def)
    prof = ccl.halos.HaloProfileNFW(
        mass_def=mass_def,
        concentration=ccl.halos.ConcentrationDuffy08(mass_def=mass_def))
    tk3d = ccl.halos.halomod_Tk3D_SSC(
        cosmo, hmc, prof, a_arr=np.linspace(0.2, 1.0, 40),
        lk_arr=np.linspace(np.log(1e-4), np.log(100), 128), use_log=False)
    fsky = 0.3
    sigma2_B = ccl.sigma2_B_disc(cosmo, fsky=fsky)
    ell1, ell2 = 993., 32.

    # The reference does not change with twice the nodes
    cov_ref = ssc_simpson(cosmo, tracers, tk3d, sigma2_B, ell1, ell2, 2049)
    cov_ref2 = ssc_simpson(cosmo, tracers, tk3d, sigma2_B, ell1, ell2, 4097)
    assert np.fabs(cov_ref / cov_ref2 - 1) < 1e-5

    cov = ccl.angular_cl_cov_SSC(
        cosmo, tracers[0], tracers[1], tracer3=tracers[2], tracer4=tracers[3],
        ell=ell1, ell2=ell2, t_of_kk_a=tk3d, sigma2_B=sigma2_B, fsky=fsky,
        integration_method='qagp')
    assert np.fabs(cov / cov_ref - 1) < 1e-4


def test_Sigma2B():
    # Check projected variance calculation against
    # explicit integration
    from scipy.special import jv
    from scipy.integrate import simpson

    fsky = 0.1
    # Default sampling
    a, s2b_a = ccl.sigma2_B_disc(COSMO, fsky=fsky)
    idx = (a > 0.5) & (a < 1)

    a_use = a[idx]
    # Input sampling
    s2b_b = ccl.sigma2_B_disc(COSMO, a_arr=a_use, fsky=fsky)
    # Scalar input sampling
    s2b_c = np.array([ccl.sigma2_B_disc(COSMO, a_arr=a, fsky=fsky)
                      for a in a_use])

    # Alternative calculation
    chis = ccl.comoving_radial_distance(COSMO, a_use)
    Rs = np.arccos(1-2*fsky)*chis

    def integrand(lk, a, R):
        k = np.exp(lk)
        x = k*R
        w = 2*jv(1, x)/x
        pk = ccl.linear_matter_power(COSMO, k, a)
        return w*w*k*k*pk/(2*np.pi)

    lk_arr = np.log(np.geomspace(1E-4, 1E1, 1024))
    s2b_d = np.array([simpson(integrand(lk_arr, a, R), x=lk_arr)
                      for a, R in zip(a_use, Rs)])

    assert np.all(np.fabs(s2b_b/s2b_a[idx]-1) < 1E-10)
    assert np.all(np.fabs(s2b_c/s2b_a[idx]-1) < 1E-10)
    assert np.all(np.fabs(s2b_d/s2b_a[idx]-1) < 1E-3)

    # Check calculation based on mask Cls against the disc calculation
    ell = np.arange(1000)
    theta = np.arccos(1-2*fsky)
    kR = (ell+0.5)*theta
    mask_wl = (ell+0.5)/(2*np.pi) * (2*jv(1, kR)/(kR))**2

    a_use = np.array([0.2, 0.5, 1.0])
    s2b_e = ccl.sigma2_B_from_mask(COSMO, a_arr=a_use, mask_wl=mask_wl)
    s2b_f = ccl.sigma2_B_disc(COSMO, a_arr=a_use, fsky=fsky)
    assert np.all(np.fabs(s2b_e/s2b_f-1) < 1E-3)

    # Test passing a_arr=None (smoke)
    a_s, s2b = ccl.sigma2_B_from_mask(COSMO, a_arr=None,
                                      mask_wl=mask_wl)
    a_cosmo = COSMO.get_pk_spline_a()
    assert np.all(a_s == a_cosmo)
    assert len(a_s) == len(s2b)


@pytest.mark.parametrize("typ", ['cNG', 'SSC'])
def test_cov_NG_index_order(typ):
    if typ == 'cNG':
        cov_f = ccl.angular_cl_cov_cNG
    elif typ == 'SSC':
        cov_f = ccl.angular_cl_cov_SSC

    tsp = get_tk3d(1, 1)
    tr = get_tracer()
    ls = np.array([2., 20., 200.])

    cov_i2i1 = cov_f(
        COSMO, tr, tr, ell=ls, t_of_kk_a=tsp,
        index_order='i2i1')
    cov_i1i2 = cov_f(
        COSMO, tr, tr, ell=ls, t_of_kk_a=tsp,
        index_order='i1i2')

    assert np.all(cov_i2i1 == cov_i1i2.T)

    with pytest.raises(ValueError):
        cov_f(
            COSMO, tr, tr, ell=ls, t_of_kk_a=tsp,
            index_order='i3i1')
