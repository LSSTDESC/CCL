import numpy as np
import pytest
import pyccl as ccl


def get_pk_new(mf, c, cosmo, a, k, get_1h, get_2h):
    mdef = ccl.halos.MassDef('vir', 'matter')
    if mf == 'shethtormen':
        hmf = ccl.halos.MassFuncSheth99(mass_def=mdef,
                                        mass_def_strict=False,
                                        use_delta_c_fit=True)
        hbf = ccl.halos.HaloBiasSheth99(mass_def=mdef,
                                        mass_def_strict=False)
    elif mf == 'tinker10':
        hmf = ccl.halos.MassFuncTinker10(mass_def=mdef,
                                         mass_def_strict=False)
        hbf = ccl.halos.HaloBiasTinker10(mass_def=mdef,
                                         mass_def_strict=False)

    if c == 'constant_concentration':
        cc = ccl.halos.ConcentrationConstant(4., mass_def=mdef)
    elif c == 'duffy2008':
        cc = ccl.halos.ConcentrationDuffy08(mass_def=mdef)
    elif c == 'bhattacharya2011':
        cc = ccl.halos.ConcentrationBhattacharya13(mass_def=mdef)
    prf = ccl.halos.HaloProfileNFW(mass_def=mdef, concentration=cc)
    hmc = ccl.halos.HMCalculator(mass_function=hmf, halo_bias=hbf,
                                 mass_def=mdef)
    return ccl.halos.halomod_power_spectrum(cosmo, hmc, k, a, prf,
                                            get_1h=get_1h,
                                            get_2h=get_2h)


@pytest.mark.parametrize('mf_c', [['shethtormen', 'bhattacharya2011'],
                                  ['shethtormen', 'duffy2008'],
                                  ['shethtormen', 'constant_concentration'],
                                  ['tinker10', 'constant_concentration']])
def test_halomodel_choices_smoke(mf_c):
    mf, c = mf_c
    cosmo = ccl.Cosmology(
        Omega_c=0.27, Omega_b=0.045, h=0.67, sigma8=0.8, n_s=0.96,
        transfer_function='bbks', matter_power_spectrum='linear')
    a = 0.8
    k = np.geomspace(1E-2, 1, 10)
    p1h = get_pk_new(mf, c, cosmo, a, k, True, False)
    p2h = get_pk_new(mf, c, cosmo, a, k, False, True)
    pt = get_pk_new(mf, c, cosmo, a, k, True, True)

    assert np.all(np.isfinite(p1h))
    assert np.all(np.isfinite(p2h))
    assert np.all(np.isfinite(pt))
    assert np.allclose(pt, p1h+p2h, atol=0)


@pytest.mark.parametrize("a", [0.5, 0.8, 1.])
def test_duffy08_cross_profile(a):
    """Tests that distinct Duffy08 profiles are correlated correctly."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="linear",
    )
    c1 = ccl.halos.ConcentrationDuffy08(fc_bar=1.)
    c2 = ccl.halos.ConcentrationDuffy08(fc_bar=0.8)

    p1 = ccl.halos.HaloProfileNFW(
        mass_def="200c", concentration=c1,
    )
    p2 = ccl.halos.HaloProfileNFW(
        mass_def="200c", concentration=c2,
    )

    k = np.geomspace(0.01, 100., 32)
    m = np.geomspace(1e10, 1e15, 16)

    u1 = p1.fourier(cosmo, k, m, a)
    u2 = p2.fourier(cosmo, k, m, a)

    p2pt = ccl.halos.Profile2pt()
    actual = p2pt.fourier_2pt(
        cosmo, k, m, a, p1, prof2=p2,
    )

    np.testing.assert_allclose(
        actual, u1 * u2, rtol=1e-12, atol=0,
    )


@pytest.mark.parametrize("get_1h,get_2h", [
    (True, False), (False, True), (True, True),
])
def test_duffy08_cross_power(get_1h, get_2h):
    """Tests that distinct Duffy08 profiles give correct cross power."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="bbks",
        matter_power_spectrum="linear",
    )
    c1 = ccl.halos.ConcentrationDuffy08(fc_bar=1.)
    c2 = ccl.halos.ConcentrationDuffy08(fc_bar=0.8)

    p1 = ccl.halos.HaloProfileNFW(
        mass_def="200c", concentration=c1,
    )
    p2 = ccl.halos.HaloProfileNFW(
        mass_def="200c", concentration=c2,
    )

    hmc = ccl.halos.HMCalculator(
        mass_def="200c",
        mass_function=ccl.halos.MassFuncTinker08(
            mass_def="200c",
        ),
        halo_bias=ccl.halos.HaloBiasTinker10(
            mass_def="200c",
        ),
    )

    class ReferenceProfile2pt(ccl.halos.Profile2pt):
        def fourier_2pt(self, cosmo, k, M, a, prof, *,
                        prof2=None, diag=True):
            """Returns the product without profile equality shortcuts."""
            if prof2 is None:
                prof2 = prof
            return (
                prof.fourier(cosmo, k, M, a)
                * prof2.fourier(cosmo, k, M, a)
            )

    k = np.geomspace(0.01, 100., 32)
    a = 0.8

    norm = (
        p1.get_normalization(cosmo, a, hmc=hmc)
        * p2.get_normalization(cosmo, a, hmc=hmc)
    )

    expected = np.zeros_like(k)

    if get_1h:
        expected += hmc.I_0_2(
            cosmo, k, a, p1, prof2=p2,
            prof_2pt=ReferenceProfile2pt(),
        )

    if get_2h:
        i11_1 = hmc.I_1_1(cosmo, k, a, p1)
        i11_2 = hmc.I_1_1(cosmo, k, a, p2)
        expected += (
            ccl.linear_matter_power(cosmo, k, a)
            * i11_1 * i11_2
        )

    expected /= norm

    actual = ccl.halos.halomod_power_spectrum(
        cosmo, hmc, k, a, p1, prof2=p2,
        get_1h=get_1h, get_2h=get_2h,
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-12, atol=0,
    )
