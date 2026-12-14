"""Tests for the Fedeli (2014) halo mass fractions."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf

import pyccl as ccl
from pyccl.baryons.fedeli14_bhm.mass_fractions import mass_fractions


@pytest.fixture(scope="module")
def cosmo():
    """Return a reference cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu"
    )


def _make_hmc(log10M_min=6, log10M_max=16, nM=512):
    """Return a halo model calculator."""
    return ccl.halos.HMCalculator(
        mass_function="Tinker08",
        halo_bias="Tinker10",
        mass_def="200m",
        log10M_min=log10M_min,
        log10M_max=log10M_max,
        nM=nM,
    )


@pytest.fixture(scope="module")
def hmc():
    """Return the reference halo model calculator."""
    return _make_hmc()


def test_dark_matter_fraction(cosmo, hmc):
    """Tests that the dark matter fraction is independent of halo mass."""
    _, _, f_dm = mass_fractions(cosmo, 1.0, hmc)
    M = np.geomspace(1e10, 1e15, 100)
    expected = 1 - cosmo["Omega_b"] / cosmo["Omega_m"]

    np.testing.assert_allclose(
        f_dm(M), expected, rtol=1e-12, atol=0
    )


def test_gas_fraction(cosmo, hmc):
    """Tests that the gas fraction follows the analytical prescription."""
    f_gas, _, _ = mass_fractions(cosmo, 1.0, hmc)
    m0 = 1e12 / cosmo["h"]
    f_b = cosmo["Omega_b"] / cosmo["Omega_m"]

    assert f_gas(m0 / 10) == 0
    assert f_gas(m0) == 0

    M = m0 * np.array([10, 100, 1000])
    expected = f_b * erf(np.array([1, 2, 3]) / 3)

    np.testing.assert_allclose(
        f_gas(M), expected, rtol=1e-12, atol=0
    )

    assert f_gas(m0 * 1e20) == pytest.approx(
        f_b, rel=1e-10, abs=0
    )


def test_stellar_fraction_shape(cosmo, hmc):
    """Tests that the stellar fraction follows the logarithmic Gaussian."""
    _, f_star, _ = mass_fractions(cosmo, 1.0, hmc)
    m0 = 5e12 / cosmo["h"]
    sigma = 1.2

    M = m0 * 10**np.array([-sigma, 0, sigma])
    expected = np.exp(-0.5 * np.array([1, 0, 1]))

    np.testing.assert_allclose(
        f_star(M) / f_star(m0), expected, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_stellar_normalization(cosmo, hmc, a):
    """Tests that adaptive quadrature recovers the stellar density."""
    rho_star = 7e8 * cosmo["h"]**2
    rho_m = (
        ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_m"] * cosmo["h"]**2
    )

    _, f_star, _ = mass_fractions(
        cosmo, a, hmc, rho_star=rho_star,
    )

    def integrand(logM):
        """Return the total halo mass density integrand."""
        M = 10**logM
        return M * hmc.mass_function(cosmo, M, a)

    # Use adaptive quadrature instead of native Simpson integration.
    mass_density = quad(
        integrand, 6, 16, epsabs=0, epsrel=1e-7,
    )[0]

    stellar_density = quad(
        lambda logM: integrand(logM) * f_star(10**logM),
        6, 16, epsabs=0, epsrel=1e-7,
    )[0]

    # Independently reconstruct the low mass correction.
    correction = (rho_m - mass_density) * f_star(1e6)

    np.testing.assert_allclose(
        stellar_density + correction, rho_star,
        rtol=1e-4, atol=0,
    )


def test_stellar_mass_sampling_stability(cosmo):
    """Tests that stellar normalization is stable with finer mass sampling."""
    _, f_star_coarse, _ = mass_fractions(
        cosmo, 1.0, _make_hmc(nM=512),
    )
    _, f_star_fine, _ = mass_fractions(
        cosmo, 1.0, _make_hmc(nM=2048),
    )

    M = np.geomspace(1e10, 1e15, 100)

    np.testing.assert_allclose(
        f_star_coarse(M), f_star_fine(M), rtol=1e-5, atol=0,
    )


def test_zero_stellar_density(cosmo, hmc):
    """Tests that zero stellar density produces zero stellar fractions."""
    _, f_star, _ = mass_fractions(
        cosmo, 1.0, hmc, rho_star=0
    )

    np.testing.assert_array_equal(
        f_star(np.geomspace(1e10, 1e15, 100)), 0
    )


def test_mass_fraction_shapes(cosmo, hmc):
    """Tests that mass fractions preserve scalar and array input shapes."""
    fractions = mass_fractions(cosmo, 1.0, hmc)

    for fraction in fractions:
        for M in (1e13, np.float64(1e13), np.array(1e13)):
            assert isinstance(fraction(M), np.float64)

        for shape in ((1,), (10,), (2, 3)):
            result = fraction(np.full(shape, 1e13))
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.float64
            assert result.shape == shape


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_stellar_mass_bounds_stability(cosmo, a):
    """Tests that stellar normalization is stable under wider mass bounds."""
    _, f_star, _ = mass_fractions(
        cosmo, a, _make_hmc(nM=1024),
    )
    _, f_star_extended, _ = mass_fractions(
        cosmo, a, _make_hmc(log10M_max=17, nM=1024),
    )

    M = np.geomspace(1e8, 1e16, 100)

    np.testing.assert_allclose(
        f_star(M), f_star_extended(M), rtol=1e-4, atol=0,
    )


@pytest.mark.parametrize("a", [0, -1, np.nan, np.inf])
def test_invalid_scale_factor(cosmo, hmc, a):
    """Tests that invalid scale factors are rejected."""
    with pytest.raises(ValueError, match="a must be"):
        mass_fractions(cosmo, a, hmc)


@pytest.mark.parametrize("M", [0, -1, np.nan, np.inf])
def test_invalid_halo_mass(cosmo, hmc, M):
    """Tests that invalid halo masses are rejected."""
    fractions = mass_fractions(cosmo, 1.0, hmc)

    for fraction in fractions:
        with pytest.raises(ValueError, match="Halo masses must be"):
            fraction(M)


@pytest.mark.parametrize("rho_star", [-1, np.nan, np.inf, 1e20])
def test_invalid_stellar_density(cosmo, hmc, rho_star):
    """Tests that unphysical stellar densities are rejected."""
    with pytest.raises(ValueError):
        mass_fractions(
            cosmo, 1.0, hmc, rho_star=rho_star
        )


@pytest.mark.parametrize("kwargs", [
    {"m0_star": 0},
    {"m0_gas": -1},
    {"sigma_star": 0},
    {"sigma_gas": np.nan},
])
def test_invalid_mass_parameters(cosmo, hmc, kwargs):
    """Tests that invalid mass fraction parameters are identified."""
    name = next(iter(kwargs))
    with pytest.raises(ValueError, match=rf"{name} must be"):
        mass_fractions(cosmo, 1.0, hmc, **kwargs)


def test_invalid_stellar_integral(cosmo, hmc, monkeypatch):
    """Tests that a vanishing stellar normalization integral is rejected."""
    monkeypatch.setattr(
        hmc, "integrate_over_massfunc", lambda *args: 0.0,
    )

    with pytest.raises(ValueError, match="Invalid stellar normalization"):
        mass_fractions(cosmo, 1.0, hmc)


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_hmc_stellar_normalization(cosmo, hmc, a):
    """Tests that native halo integration recovers the stellar density."""
    rho_star = 7e8 * cosmo["h"]**2

    _, f_star, _ = mass_fractions(
        cosmo, a, hmc, rho_star=rho_star,
    )

    density = hmc.integrate_over_massfunc(
        lambda M: M * f_star(M), cosmo, a,
    )

    np.testing.assert_allclose(
        density, rho_star, rtol=1e-12, atol=0,
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_evolving_stellar_density(cosmo, hmc, a):
    """Tests that stellar density callables use the given scale factor."""
    rho_ref = 7e8 * cosmo["h"]**2

    _, f_star_callable, _ = mass_fractions(
        cosmo, a, hmc,
        rho_star=lambda a: rho_ref * a**2,
    )

    _, f_star_scalar, _ = mass_fractions(
        cosmo, a, hmc,
        rho_star=rho_ref * a**2,
    )

    M = np.geomspace(1e8, 1e16, 100)

    np.testing.assert_allclose(
        f_star_callable(M),
        f_star_scalar(M),
        rtol=1e-14,
        atol=0,
    )


def test_invalid_callable_stellar_density(cosmo, hmc):
    """Tests that invalid densities returned by callables are rejected."""
    with pytest.raises(ValueError, match="rho_star must be"):
        mass_fractions(
            cosmo, 1.0, hmc,
            rho_star=lambda a: -1.0,
        )


def test_custom_mass_fraction_parameters(cosmo, hmc):
    """Tests that custom pivot masses and widths are respected."""
    m0_star = 2e12
    m0_gas = 3e12
    sigma_star = 0.8
    sigma_gas = 1.5

    f_gas, f_star, _ = mass_fractions(
        cosmo, 1.0, hmc,
        m0_star=m0_star,
        m0_gas=m0_gas,
        sigma_star=sigma_star,
        sigma_gas=sigma_gas,
    )

    f_b = cosmo["Omega_b"] / cosmo["Omega_m"]

    assert f_gas(m0_gas) == 0

    np.testing.assert_allclose(
        f_gas(m0_gas * 10**sigma_gas),
        f_b * erf(1),
        rtol=1e-12, atol=0,
    )

    np.testing.assert_allclose(
        f_star(m0_star * 10**sigma_star) / f_star(m0_star),
        np.exp(-0.5),
        rtol=1e-12, atol=0,
    )


def test_zero_baryon_density():
    """Tests that zero baryon density recovers pure dark matter."""
    cosmo = ccl.Cosmology(
        Omega_c=0.3,
        Omega_b=0.0,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="bbks",
    )

    f_gas, f_star, f_dm = mass_fractions(
        cosmo, 1.0, _make_hmc(), rho_star=0,
    )

    M = np.geomspace(1e8, 1e16, 100)

    np.testing.assert_array_equal(f_gas(M), 0)
    np.testing.assert_array_equal(f_star(M), 0)
    np.testing.assert_array_equal(f_dm(M), 1)


@pytest.mark.parametrize("a", [0.25, 1.0])
def test_massive_neutrino_normalization(a):
    """Tests that stellar normalization holds with massive neutrinos."""
    cosmo = ccl.CosmologyVanillaLCDM(
        m_nu=0.06,
        transfer_function="boltzmann_camb",
    )

    hmc = _make_hmc()
    rho_star = 7e8 * cosmo["h"]**2

    _, f_star, f_dm = mass_fractions(
        cosmo, a, hmc, rho_star=rho_star,
    )

    density = hmc.integrate_over_massfunc(
        lambda M: M * f_star(M), cosmo, a,
    )

    np.testing.assert_allclose(
        density, rho_star, rtol=1e-12, atol=0,
    )

    np.testing.assert_allclose(
        f_dm(1e14),
        1 - cosmo["Omega_b"] / cosmo["Omega_m"],
        rtol=1e-12, atol=0,
    )


@pytest.mark.parametrize("name", [
    "a", "m0_star", "m0_gas", "sigma_star", "sigma_gas", "rho_star",
])
@pytest.mark.parametrize("value", [
    np.array([1.0]), [1.0], np.ones(2), "invalid", 1 + 2j,
])
def test_invalid_scalar_parameters(cosmo, hmc, name, value):
    """Tests that nonscalar and nonnumeric parameters are rejected."""
    kwargs = {"a": 1.0}
    kwargs[name] = value

    with pytest.raises(ValueError, match=rf"{name} must be"):
        mass_fractions(cosmo, hmc=hmc, **kwargs)


@pytest.mark.parametrize("value", [
    None, np.array([1.0]), "invalid", 1 + 2j,
])
def test_invalid_callable_scalar_density(cosmo, hmc, value):
    """Tests that invalid scalar densities from callables are rejected."""
    with pytest.raises(ValueError, match="rho_star must be"):
        mass_fractions(cosmo, 1.0, hmc, rho_star=lambda a: value)


@pytest.mark.parametrize("scalar_type", [float, np.float64, np.array])
def test_valid_scalar_parameters(cosmo, hmc, scalar_type):
    """Tests that valid scalar representations give identical fractions."""
    params = {
        "a": 1.0,
        "m0_star": 5e12,
        "m0_gas": 1e12,
        "sigma_star": 1.2,
        "sigma_gas": 3.0,
        "rho_star": 1e8,
    }

    reference = mass_fractions(cosmo, hmc=hmc, **params)
    converted = mass_fractions(
        cosmo, hmc=hmc,
        **{name: scalar_type(value) for name, value in params.items()},
    )

    for expected, actual in zip(reference, converted):
        assert isinstance(actual(1e13), np.float64)
        np.testing.assert_array_equal(
            actual(np.geomspace(1e8, 1e16, 100)),
            expected(np.geomspace(1e8, 1e16, 100)),
        )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_stellar_lower_mass_bound_stability(cosmo, a):
    """Tests that stellar normalization is stable near the lower mass bound."""
    _, f_star, _ = mass_fractions(
        cosmo, a, _make_hmc(log10M_min=6, nM=2048),
    )
    _, f_star_truncated, _ = mass_fractions(
        cosmo, a, _make_hmc(log10M_min=6.5, nM=2048),
    )

    m0_star = 5e12 / cosmo["h"]

    np.testing.assert_allclose(
        f_star_truncated(m0_star),
        f_star(m0_star),
        rtol=1e-4,
        atol=0,
    )
