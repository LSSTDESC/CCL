from itertools import product

import numpy as np
import pytest
import pyccl as ccl


COSMO = ccl.Cosmology(
    Omega_c=0.27, Omega_b=0.045, h=0.67, sigma8=0.8, n_s=0.96,
    transfer_function='bbks', matter_power_spectrum='linear')
M200 = ccl.halos.MassDef200m
HMF = ccl.halos.MassFuncTinker10(mass_def=M200)
HBF = ccl.halos.HaloBiasTinker10(mass_def=M200)
CON = ccl.halos.ConcentrationDuffy08(mass_def=M200)
P1 = ccl.halos.HaloProfileNFW(mass_def=M200, concentration=CON,
                              fourier_analytic=True)
P2 = ccl.halos.HaloProfileHOD(mass_def=M200, concentration=CON)
P3 = ccl.halos.HaloProfilePressureGNFW(mass_def=M200)
P4 = P1
Pneg = ccl.halos.HaloProfilePressureGNFW(mass_def=M200, P0=-1)
PKC = ccl.halos.Profile2pt()
PKCH = ccl.halos.Profile2ptHOD()
KK = np.geomspace(1E-3, 10, 32)
MM = np.geomspace(1E11, 1E15, 16)
AA = 1.0
PSP = COSMO.get_nonlin_power()


def smoke_assert_tkk2h_real(func):
    sizes = [(0, 0),
             (2, 0),
             (0, 2),
             (2, 3),
             (1, 3),
             (3, 1)]
    shapes = [(),
              (2,),
              (2, 2,),
              (2, 3, 3),
              (1, 3, 3),
              (3, 1, 1)]
    for (sa, sk), sh in zip(sizes, shapes):
        if sk == 0:
            k = 0.1
        else:
            k = np.logspace(-2., 0., sk)
        if sa == 0:
            a = 1.
        else:
            a = np.linspace(0.5, 1., sa)
        p = func(k, a)
        assert np.shape(p) == sh
        assert np.all(np.isfinite(p))


@pytest.mark.parametrize('pars',
                         [{'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': P4,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P2,
                           'cv13': None, 'cv14': None, 'cv24': PKCH, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P2,
                           'cv13': PKC, 'cv14': None, 'cv24': PKCH, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P2, 'p4': P4,
                           'cv13': PKC, 'cv14': None, 'cv24': PKC, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P2, 'p4': P4,
                           'cv13': PKC, 'cv14': PKC, 'cv24': PKC, 'cv32':
                           PKCH, 'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P2, 'p4': P4,
                           'cv13': PKC, 'cv14': PKC, 'cv24': PKC, 'cv32':
                           PKCH, 'p_of_k_a': 'linear'},
                          {'p1': P1, 'p2': P2, 'p3': P2, 'p4': P4,
                           'cv13': PKC, 'cv14': PKC, 'cv24': PKC, 'cv32':
                           PKCH, 'p_of_k_a': 'nonlinear'},
                          {'p1': P1, 'p2': P2, 'p3': P2, 'p4': P4,
                           'cv13': PKC, 'cv14': PKC, 'cv24': PKC, 'cv32': PKCH,
                           'p_of_k_a': PSP},
                          ])
def test_tkk2h_22_smoke(pars):
    hmc = ccl.halos.HMCalculator(mass_function=HMF, halo_bias=HBF,
                                 mass_def=M200, nM=2)

    def f(k, a):
        return ccl.halos.halomod_trispectrum_2h_22(COSMO, hmc, k, a,
                                                   prof=pars['p1'],
                                                   prof2=pars['p2'],
                                                   prof3=pars['p3'],
                                                   prof4=pars['p4'],
                                                   prof13_2pt=pars['cv13'],
                                                   prof14_2pt=pars['cv14'],
                                                   prof24_2pt=pars['cv24'],
                                                   prof32_2pt=pars['cv32'],
                                                   p_of_k_a=pars['p_of_k_a'])
    smoke_assert_tkk2h_real(f)


@pytest.mark.parametrize('pars',
                         [{'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': P4,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': None, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': None, 'cv34': None,
                           'cv124': None, 'cv123': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': PKC, 'cv34': None,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': None, 'cv34': PKC,
                           'p_of_k_a': None},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': PKC, 'cv34': PKC,
                           'p_of_k_a': 'linear'},
                          {'p1': P1, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': PKC, 'cv34': PKC,
                           'p_of_k_a': 'nonlinear'},
                          # Test HOD: p1 and p2 must be HOD profiles
                          {'p1': P2, 'p2': P2, 'p3': P3, 'p4': P4,
                           'cv12': PKCH, 'cv34': PKC,
                           'p_of_k_a': PSP},
                          ])
def test_tkk2h_13_smoke(pars):
    hmc = ccl.halos.HMCalculator(mass_function=HMF, halo_bias=HBF,
                                 mass_def=M200, nM=2)

    def f(k, a):
        return ccl.halos.halomod_trispectrum_2h_13(COSMO, hmc, k, a,
                                                   prof=pars['p1'],
                                                   prof2=pars['p2'],
                                                   prof3=pars['p3'],
                                                   prof4=pars['p4'],
                                                   prof12_2pt=pars['cv12'],
                                                   prof34_2pt=pars['cv34'],
                                                   p_of_k_a=pars['p_of_k_a'])
    smoke_assert_tkk2h_real(f)


def test_Tk3D_2h():
    hmc = ccl.halos.HMCalculator(mass_function=HMF, halo_bias=HBF,
                                 mass_def=M200)
    k_arr = KK
    a_arr = np.array([0.1, 0.4, 0.7, 1.0])
    tkk_arr = ccl.halos.halomod_trispectrum_2h_22(COSMO, hmc, k_arr, a_arr,
                                                  P1, prof2=P2,
                                                  prof3=P3, prof4=P4,
                                                  prof13_2pt=PKC,
                                                  prof14_2pt=PKC,
                                                  prof24_2pt=PKC,
                                                  prof32_2pt=PKC,
                                                  p_of_k_a=None)

    tkk_arr += ccl.halos.halomod_trispectrum_2h_13(COSMO, hmc, k_arr, a_arr,
                                                   prof=P1, prof2=P2,
                                                   prof3=P3, prof4=P4,
                                                   prof12_2pt=None,
                                                   prof34_2pt=None,
                                                   p_of_k_a=None)

    # Input sampling
    tk3d = ccl.halos.halomod_Tk3D_2h(COSMO, hmc,
                                     P1, prof2=P2,
                                     prof3=P3, prof4=P4,
                                     prof13_2pt=PKC,
                                     prof14_2pt=PKC,
                                     prof24_2pt=PKC,
                                     prof32_2pt=PKC,
                                     prof12_2pt=PKC,
                                     prof34_2pt=PKC,
                                     p_of_k_a=None,
                                     lk_arr=np.log(k_arr),
                                     a_arr=a_arr,
                                     use_log=True)
    tkk_arr_2 = np.array([tk3d(k_arr, a) for a in a_arr])
    assert np.all(np.fabs((tkk_arr / tkk_arr_2 - 1)).flatten()
                  < 1E-4)

    # Standard sampling
    tk3d = ccl.halos.halomod_Tk3D_2h(COSMO, hmc,
                                     P1, prof2=P2,
                                     prof3=P3, prof4=P4,
                                     prof13_2pt=PKC,
                                     prof14_2pt=PKC,
                                     prof24_2pt=PKC,
                                     prof12_2pt=PKC,
                                     prof34_2pt=PKC,
                                     p_of_k_a=None,
                                     lk_arr=np.log(k_arr),
                                     use_log=True)
    tkk_arr_2 = np.array([tk3d(k_arr, a) for a in a_arr])
    assert np.all(np.fabs((tkk_arr / tkk_arr_2 - 1)).flatten()
                  < 1E-4)

    # Negative profile in logspace
    with pytest.warns(ccl.CCLWarning):
        ccl.halos.halomod_Tk3D_2h(COSMO, hmc, P3, prof2=Pneg, prof3=P3,
                                  prof4=P3, lk_arr=np.log(k_arr), a_arr=a_arr,
                                  use_log=True)


@pytest.mark.parametrize('pars',
                         # Wrong first profile
                         [{'p1': None, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          # Wrong other profiles
                          {'p1': P1, 'p2': PKC, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': PKC, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': PKC,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': P2, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          # Wrong 2pts
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': P2, 'cv14': P2, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': P2, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': P2, 'cv32':
                           None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           P2, 'p_of_k_a': None},
                          # Wrong p_of_k_a
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv13': None, 'cv14': None, 'cv24': None, 'cv32':
                           None, 'p_of_k_a': P2},
                          ])
def test_tkk2h_22_errors(pars):
    hmc = ccl.halos.HMCalculator(mass_function=HMF, halo_bias=HBF,
                                 mass_def=M200)
    k_arr = KK
    a_arr = np.array([0.1, 0.4, 0.7, 1.0])

    error = AttributeError if pars['p_of_k_a'] is None else TypeError
    with pytest.raises(error):
        ccl.halos.halomod_trispectrum_2h_22(COSMO, hmc, k_arr, a_arr,
                                            prof=pars['p1'], prof2=pars['p2'],
                                            prof3=pars['p3'],
                                            prof4=pars['p4'],
                                            prof13_2pt=pars['cv13'],
                                            prof14_2pt=pars['cv14'],
                                            prof24_2pt=pars['cv24'],
                                            prof32_2pt=pars['cv32'],
                                            p_of_k_a=pars['p_of_k_a'])


@pytest.mark.parametrize('pars',
                         # Wrong first profile
                         [{'p1': None, 'p2': None, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None, 'p_of_k_a': None},
                          # Wrong other profiles
                          {'p1': P1, 'p2': PKC, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': PKC, 'p4': None,
                           'cv12': None, 'cv34': None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': PKC,
                           'cv12': None, 'cv34': None, 'p_of_k_a': None},
                          # Wrong 2pts
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv12': PKCH, 'cv34': None, 'p_of_k_a': None},
                          {'p1': P1, 'p2': None, 'p3': P1, 'p4': None,
                           'cv12': None, 'cv34': PKCH, 'p_of_k_a': None},
                          # Wrong p_of_k_a
                          {'p1': P1, 'p2': None, 'p3': None, 'p4': None,
                           'cv12': None, 'cv34': None, 'p_of_k_a': P2},
                          ])
def test_tkk2h_13_errors(pars):
    hmc = ccl.halos.HMCalculator(mass_function=HMF, halo_bias=HBF,
                                 mass_def=M200)

    k_arr = KK
    a_arr = np.array([0.1, 0.4, 0.7, 1.0])

    if (pars['p_of_k_a'] is not None) or (pars['cv12'] is PKCH) or \
            (pars['cv34'] is PKCH):
        error = TypeError
    else:
        error = AttributeError
    with pytest.raises(error):
        ccl.halos.halomod_trispectrum_2h_13(COSMO, hmc, k_arr, a_arr,
                                            prof=pars['p1'],
                                            prof2=pars['p2'],
                                            prof3=pars['p3'],
                                            prof4=pars['p4'],
                                            prof12_2pt=pars['cv12'],
                                            prof34_2pt=pars['cv34'],
                                            p_of_k_a=pars['p_of_k_a'])


@pytest.mark.parametrize("concentrations", [
    (2., 4., 6., 8.),
    (2., 2., 6., 8.),
    (2., 4., 6., 6.),
    (2., 2., 2., 2.),
])
def test_tkk2h_13_permutations(concentrations):
    """Tests that the 2h13 trispectrum preserves permutation symmetry."""
    hmc = ccl.halos.HMCalculator(
        mass_function=HMF, halo_bias=HBF, mass_def=M200,
    )
    profiles = [
        ccl.halos.HaloProfileNFW(
            mass_def=M200,
            concentration=ccl.halos.ConcentrationConstant(
                c=c, mass_def=M200,
            ),
        )
        for c in concentrations
    ]

    def trispectrum(p1, p2, p3, p4):
        return ccl.halos.halomod_trispectrum_2h_13(
            COSMO, hmc, KK, 0.7, p1,
            prof2=p2, prof3=p3, prof4=p4,
        )

    reference = trispectrum(*profiles)

    for swap12, swap34, swap_pairs in product(
        (False, True), repeat=3,
    ):
        p1, p2, p3, p4 = profiles

        if swap12:
            p1, p2 = p2, p1
        if swap34:
            p3, p4 = p4, p3
        if swap_pairs:
            p1, p2, p3, p4 = p3, p4, p1, p2

        result = trispectrum(p1, p2, p3, p4)
        if swap_pairs:
            result = result.T

        np.testing.assert_allclose(
            result, reference, rtol=1e-10, atol=0.,
        )


@pytest.mark.parametrize("concentrations", [
    (2., 2., 2., 2.),
    (2., 4., 2., 4.),
    (2., 2., 4., 4.),
    (2., 4., 6., 6.),
    (2., 4., 6., 8.),
])
def test_tkk2h_13_reference(concentrations):
    """Tests that the 2h13 trispectrum matches its defining expression."""
    hmc = ccl.halos.HMCalculator(
        mass_function=HMF, halo_bias=HBF, mass_def=M200,
    )
    profiles = [
        ccl.halos.HaloProfileNFW(
            mass_def=M200,
            concentration=ccl.halos.ConcentrationConstant(
                c=c, mass_def=M200,
            ),
        )
        for c in concentrations
    ]
    p1, p2, p3, p4 = profiles
    k = KK
    a = 0.7

    pk = ccl.linear_matter_power(COSMO, k, a)
    i1, i2, i3, i4 = [
        hmc.I_1_1(COSMO, k, a, p) for p in profiles
    ]

    i234 = hmc.I_1_3(
        COSMO, k, a, p2, prof2=p3, prof3=p4, prof_2pt=PKC,
    )
    i134 = hmc.I_1_3(
        COSMO, k, a, p1, prof2=p3, prof3=p4, prof_2pt=PKC,
    )
    i124 = hmc.I_1_3(
        COSMO, k, a, p4, prof2=p1, prof3=p2, prof_2pt=PKC,
    ).T
    i123 = hmc.I_1_3(
        COSMO, k, a, p3, prof2=p1, prof3=p2, prof_2pt=PKC,
    ).T

    norm = np.prod([
        p.get_normalization(COSMO, a, hmc=hmc)
        for p in profiles
    ])

    expected = (
        pk[None, :] * (i1[None, :] * i234 + i2[None, :] * i134)
        + pk[:, None] * (i3[:, None] * i124 + i4[:, None] * i123)
    ) / norm

    actual = ccl.halos.halomod_trispectrum_2h_13(
        COSMO, hmc, k, a, p1,
        prof2=p2, prof3=p3, prof4=p4,
        prof12_2pt=PKC, prof34_2pt=PKC,
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=0.,
    )
