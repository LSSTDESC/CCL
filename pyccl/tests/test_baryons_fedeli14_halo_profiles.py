"""Tests for the Fedeli halo density profiles."""

import numpy as np
from scipy.special import dawsn
import pytest
from scipy.integrate import quad

import pyccl as ccl
from pyccl.baryons.fedeli14_bhm.halo_profiles import (
    GasHaloProfile,
    StellarHaloProfile,
)


@pytest.fixture(scope="module")
def cosmo():
    """Return the reference cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu"
    )


def fraction(M):
    """Return a constant halo mass fraction."""
    return np.full_like(np.asarray(M, dtype=float), 0.1)


@pytest.fixture(params=[
    (GasHaloProfile, {"f_gas": fraction}),
    (StellarHaloProfile, {"f_star": fraction}),
])
def profile(request):
    """Return a gas or stellar halo profile."""
    cls, kwargs = request.param
    return cls(mass_def="200m", **kwargs)


@pytest.mark.parametrize("M", [1e11, 1e13, 1e15])
@pytest.mark.parametrize("a", [0.5, 1.0])
def test_profile_mass_normalization(cosmo, profile, M, a):
    """Tests that the enclosed mass equals the component mass."""
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    def integrand(x):
        """Return the enclosed mass integrand."""
        return 4 * np.pi * R**3 * x**2 * profile.real(
            cosmo, x * R, M, a
        )

    mass, _ = quad(integrand, 0, 1, epsabs=0, epsrel=1e-8)

    np.testing.assert_allclose(mass, 0.1 * M, rtol=1e-7)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_stellar_alpha_normalization(cosmo, alpha):
    """Tests that stellar mass is conserved when alpha varies."""
    profile = StellarHaloProfile(
        mass_def="200m", f_star=fraction, alpha=alpha
    )

    M, a = 1e14, 0.7
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    def integrand(x):
        """Return the stellar mass integrand."""
        return 4 * np.pi * R**3 * x**2 * profile.real(
            cosmo, x * R, M, a
        )

    mass, _ = quad(integrand, 0, 1, epsabs=0, epsrel=1e-8)

    np.testing.assert_allclose(mass, 0.1 * M, rtol=1e-7)


@pytest.mark.parametrize("beta", [0.4, 2/3, 1.0, 1.5])
def test_gas_beta_normalization(cosmo, beta):
    """Tests that gas mass is conserved when beta varies."""
    profile = GasHaloProfile(
        mass_def="200m", f_gas=fraction, beta=beta
    )

    M, a = 1e14, 0.7
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    def integrand(x):
        """Return the bound gas mass integrand."""
        return 4 * np.pi * R**3 * x**2 * profile.real(
            cosmo, x * R, M, a
        )

    mass, _ = quad(integrand, 0, 1, epsabs=0, epsrel=1e-8)

    np.testing.assert_allclose(mass, 0.1 * M, rtol=1e-7)


def test_profile_truncation(cosmo, profile):
    """Tests that the density vanishes outside the halo radius."""
    M, a = 1e14, 0.7
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    rho = profile.real(cosmo, R * np.array([0.5, 1.1, 2.0]), M, a)

    assert rho[0] > 0
    np.testing.assert_array_equal(rho[1:], 0)


def test_profile_shapes(cosmo, profile):
    """Tests that scalar and array inputs return the expected shapes."""
    r = np.geomspace(1e-4, 1, 10)
    M = np.geomspace(1e12, 1e15, 4)

    assert np.ndim(profile.real(cosmo, r[0], M[0], 1)) == 0
    assert profile.real(cosmo, r, M[0], 1).shape == (10,)
    assert profile.real(cosmo, r[0], M, 1).shape == (4,)
    assert profile.real(cosmo, r, M, 1).shape == (4, 10)


def test_profile_zero_fraction(cosmo, profile):
    """Tests that a zero mass fraction gives zero density."""
    def zero_fraction(M):
        """Return a vanishing mass fraction."""
        return np.zeros_like(M, dtype=float)

    if isinstance(profile, GasHaloProfile):
        prof = GasHaloProfile(
            mass_def="200m", f_gas=zero_fraction
        )
    else:
        prof = StellarHaloProfile(
            mass_def="200m", f_star=zero_fraction
        )

    r = np.geomspace(1e-5, 10, 100)
    rho = prof.real(cosmo, r, 1e14, 1.0)

    np.testing.assert_array_equal(rho, 0)


@pytest.mark.parametrize("M", [1e11, 1e13, 1e15])
@pytest.mark.parametrize("a", [0.5, 1.0])
def test_profile_fourier_normalization(cosmo, profile, M, a):
    """Tests that the zero wavenumber profile equals the component mass."""
    result = profile.fourier(cosmo, 0.0, M, a)

    np.testing.assert_allclose(result, 0.1 * M, rtol=1e-8)


@pytest.mark.parametrize("cls, kwargs", [
    (GasHaloProfile, {"f_gas": fraction}),
    (GasHaloProfile, {"f_gas": fraction, "beta": 0.4}),
    (GasHaloProfile, {"f_gas": fraction, "beta": 1.5}),
    (GasHaloProfile, {"f_gas": fraction, "r_c": 0.01}),
    (GasHaloProfile, {"f_gas": fraction, "r_c": 0.2}),
    (StellarHaloProfile, {"f_star": fraction}),
    (StellarHaloProfile, {"f_star": fraction, "alpha": 0.5}),
    (StellarHaloProfile, {"f_star": fraction, "alpha": 2.0}),
])
def test_profile_fourier_reference(cosmo, cls, kwargs):
    """Tests that Fourier profiles agree with independent quadrature."""
    profile = cls(mass_def="200m", **kwargs)

    M, a = 1e14, 0.7
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    q = np.concatenate(([0.0], np.geomspace(1e-5, 1000, 50)))
    k = q / R

    def reference(qi):
        """Return the reference Fourier profile."""
        def integrand(x):
            """Return the spherical Fourier integrand."""
            return (
                4 * np.pi * R**3 * x**2
                * profile.real(cosmo, x * R, M, a)
                * np.sinc(qi * x / np.pi)
                / (0.1 * M)
            )

        return quad(
            integrand, 0, 1,
            epsabs=1e-11,
            epsrel=1e-10,
            limit=1000,
        )[0]

    expected = np.array([reference(qi) for qi in q])
    result = profile.fourier(cosmo, k, M, a) / (0.1 * M)

    np.testing.assert_allclose(
        result, expected, rtol=1e-6, atol=1e-8
    )


def test_profile_fourier_shapes(cosmo, profile):
    """Tests that Fourier profiles preserve scalar and array shapes."""
    k = np.geomspace(1e-4, 100, 10)
    M = np.geomspace(1e12, 1e15, 4)

    assert np.ndim(profile.fourier(cosmo, k[0], M[0], 1)) == 0
    assert profile.fourier(cosmo, k, M[0], 1).shape == (10,)
    assert profile.fourier(cosmo, k[0], M, 1).shape == (4,)
    assert profile.fourier(cosmo, k, M, 1).shape == (4, 10)


def test_profile_fourier_vectorization(cosmo, profile):
    """Tests that vectorized Fourier profiles agree with scalar calls."""
    k = np.geomspace(1e-4, 100, 10)
    M = np.geomspace(1e12, 1e15, 4)

    result = profile.fourier(cosmo, k, M, 0.7)

    expected = np.array([
        [profile.fourier(cosmo, ki, Mi, 0.7) for ki in k]
        for Mi in M
    ])

    np.testing.assert_allclose(
        result / M[:, None],
        expected / M[:, None],
        rtol=1e-7,
        atol=1e-9,
    )


def test_stellar_central_density(cosmo):
    """Tests that the stellar density diverges at the halo centre."""
    profile = StellarHaloProfile(
        mass_def="200m", f_star=fraction
    )

    assert np.isposinf(profile.real(cosmo, 0.0, 1e14, 1.0))


def test_stellar_zero_mass_central_density(cosmo):
    """Tests that zero stellar mass gives zero central density."""
    profile = StellarHaloProfile(
        mass_def="200m", f_star=lambda M: np.zeros_like(M)
    )

    assert profile.real(cosmo, 0.0, 1e14, 1.0) == 0


@pytest.mark.parametrize("cls, name", [
    (GasHaloProfile, "f_gas"),
    (StellarHaloProfile, "f_star"),
])
def test_zero_fraction_fourier(cosmo, cls, name):
    """Tests that zero component mass gives a zero Fourier profile."""
    profile = cls(
        mass_def="200m",
        **{name: lambda M: np.zeros_like(M)},
    )

    k = np.concatenate(([0.0], np.geomspace(1e-4, 100, 30)))
    M = np.geomspace(1e10, 1e15, 5)

    np.testing.assert_array_equal(
        profile.fourier(cosmo, k, M, 1.0), 0
    )


@pytest.mark.parametrize("cls, kwargs, parameter", [
    (GasHaloProfile, {"f_gas": fraction}, "beta"),
    (GasHaloProfile, {"f_gas": fraction}, "r_c"),
    (StellarHaloProfile, {"f_star": fraction}, "alpha"),
    (StellarHaloProfile, {"f_star": fraction}, "r_t"),
])
@pytest.mark.parametrize("value", [
    0, -1, np.nan, np.inf, -np.inf,
    [1.0], np.array([1.0]), np.array([[1.0]]),
    1 + 0j, 1 + 2j, None, "invalid",
])
def test_invalid_profile_parameter(cls, kwargs, parameter, value):
    """Tests that invalid profile parameters are rejected."""
    with pytest.raises(ValueError, match=parameter):
        cls(
            mass_def="200m",
            **kwargs,
            **{parameter: value},
        )


@pytest.mark.parametrize("cls, name", [
    (GasHaloProfile, "f_gas"),
    (StellarHaloProfile, "f_star"),
])
def test_invalid_fraction_callable(cls, name):
    """Tests that noncallable mass fractions are rejected."""
    with pytest.raises(TypeError, match=name):
        cls(mass_def="200m", **{name: 0.1})


@pytest.mark.parametrize("cls, name, parameter, value", [
    (GasHaloProfile, "f_gas", "beta", 1.0),
    (StellarHaloProfile, "f_star", "alpha", 2.0),
])
def test_profile_equality(cls, name, parameter, value):
    """Tests that profile equality includes fractions and parameters."""
    def make_fraction(value):
        """Construct a constant mass fraction function."""
        return lambda M: np.full_like(M, value, dtype=float)

    f1 = make_fraction(0.1)
    f2 = make_fraction(0.2)

    p1 = cls(mass_def="200m", **{name: f1})
    p2 = cls(mass_def="200m", **{name: f1})
    p3 = cls(mass_def="200m", **{name: f2})
    p4 = cls(
        mass_def="200m",
        **{name: f1, parameter: value},
    )

    assert p1 == p2
    assert hash(p1) == hash(p2)
    assert p1 != p3
    assert p1 != p4
    assert repr(p1) != repr(p3)


@pytest.mark.parametrize("cls, kwargs", [
    (GasHaloProfile, {
        "f_gas": fraction, "beta": 1.5, "r_c": 1e-4,
    }),
    (StellarHaloProfile, {
        "f_star": fraction, "r_t": 1e-4,
    }),
])
def test_concentrated_profile_normalization(cosmo, cls, kwargs):
    """Tests that concentrated profiles recover their component mass."""
    profile = cls(mass_def="200m", **kwargs)
    M = 1e14

    np.testing.assert_allclose(
        profile.fourier(cosmo, 0.0, M, 1.0),
        0.1 * M,
        rtol=1e-8,
        atol=0,
    )


@pytest.mark.parametrize("r_t", [1e-4, 1e-6, 1e-8, 1e-10])
def test_concentrated_stellar_profile(cosmo, r_t):
    """Tests that concentrated stellar profiles match Dawson's integral."""
    profile = StellarHaloProfile(
        mass_def="200m",
        f_star=fraction,
        r_t=r_t,
        alpha=2.0,
    )

    M = 1e14
    a = 1.0
    R = ccl.halos.MassDef200m.get_radius(cosmo, M, a) / a
    q = np.array([0, 0.1, 100, 8192, 15000, 1e5])
    t = q[1:] * r_t

    expected = np.r_[1.0, 2 * dawsn(t / 2) / t]
    actual = profile.fourier(cosmo, q / R, M, a) / (M * fraction(M))

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-10,
    )


@pytest.mark.parametrize(
    "rt", [1e-10, 1e-6, 0.03, 0.3, 1.0, 100, 1e6, 1e10],
)
def test_stellar_analytical_fourier(cosmo, rt):
    """Tests that the analytical stellar transform agrees with quadrature."""
    mass_def = ccl.halos.MassDef200m
    M = 1e14
    a = 1.0

    profile = StellarHaloProfile(
        mass_def=mass_def,
        f_star=lambda M: np.full_like(M, 0.02),
        r_t=rt,
        alpha=1.0,
    )

    R = mass_def.get_radius(cosmo, M, a) / a
    q = np.r_[0, np.geomspace(1e-8, 1e3, 40)]

    scale = min(rt, 1.0)
    upper = min(1 / scale, 50)

    def shape(x):
        """Return the radially weighted stellar density shape."""
        return x * np.exp(-x * scale / rt)

    norm = quad(
        shape, 0, upper,
        epsabs=1e-14, epsrel=1e-12,
    )[0]

    expected = np.array([
        quad(
            lambda x: shape(x) * np.sinc(qi * scale * x / np.pi),
            0, upper,
            epsabs=1e-14, epsrel=1e-12, limit=2000,
        )[0] / norm
        for qi in q
    ])

    actual = profile.fourier(cosmo, q / R, M, a) / (0.02 * M)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-12,
    )


def test_extended_stellar_profile(cosmo):
    """Tests that extended stellar profiles recover the analytical limit."""
    profile = StellarHaloProfile(
        mass_def="200m",
        f_star=fraction,
        r_t=1e10,
    )

    M, a = 1e14, 1.0
    R = profile.mass_def.get_radius(cosmo, M, a) / a

    q = np.r_[0, np.geomspace(1e-8, 1e3, 100)]

    expected = np.sinc(q / (2 * np.pi))**2
    actual = profile.fourier(cosmo, q / R, M, a) / (0.1 * M)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=1e-10,
    )


@pytest.mark.parametrize("norm", [0.0, -1.0, np.nan, np.inf])
def test_invalid_fourier_normalization(norm):
    """Tests that invalid Fourier normalizations are rejected."""
    from pyccl.baryons.fedeli14_bhm.halo_profiles import _fourier_integral

    with pytest.raises(RuntimeError, match="Invalid Fedeli profile"):
        _fourier_integral(np.array([0.0, 1.0]), lambda x: x, norm, 1.0)


@pytest.mark.parametrize("cls, kwargs, parameter", [
    (GasHaloProfile, {"f_gas": fraction}, "beta"),
    (GasHaloProfile, {"f_gas": fraction}, "r_c"),
    (StellarHaloProfile, {"f_star": fraction}, "alpha"),
    (StellarHaloProfile, {"f_star": fraction}, "r_t"),
])
@pytest.mark.parametrize("scalar_type", [
    float, np.float64, np.int64, np.array,
])
def test_profile_scalar_parameter(cls, kwargs, parameter, scalar_type):
    """Tests that equivalent scalar parameters give equivalent profiles."""
    reference = cls(
        mass_def="200m",
        **kwargs,
        **{parameter: 1.0},
    )
    converted = cls(
        mass_def="200m",
        **kwargs,
        **{parameter: scalar_type(1)},
    )

    assert type(getattr(converted, parameter)) is float
    assert converted == reference
    assert hash(converted) == hash(reference)
    assert repr(converted) == repr(reference)


@pytest.mark.parametrize("cls, kwargs", [
    (GasHaloProfile, {"f_gas": lambda M: np.zeros_like(M)}),
    (StellarHaloProfile, {"f_star": lambda M: np.zeros_like(M)}),
    (StellarHaloProfile, {
        "f_star": lambda M: np.zeros_like(M), "alpha": 2.0,
    }),
])
def test_zero_fraction_skips_integration(cosmo, monkeypatch, cls, kwargs):
    """Tests that zero component masses bypass Fourier integration."""
    def fail(*args, **kwargs):
        """Raise if numerical integration is attempted."""
        pytest.fail("Fourier integration should not be called.")

    monkeypatch.setattr(
        "pyccl.baryons.fedeli14_bhm.halo_profiles._fourier_integral",
        fail,
    )

    profile = cls(mass_def="200m", **kwargs)
    M = np.geomspace(1e10, 1e15, 5)
    k = np.geomspace(1e-4, 1e5, 30)

    np.testing.assert_array_equal(
        profile.fourier(cosmo, k, M, 1.0), 0,
    )


@pytest.mark.parametrize("cls, name, kwargs", [
    (GasHaloProfile, "f_gas", {}),
    (StellarHaloProfile, "f_star", {}),
    (StellarHaloProfile, "f_star", {"alpha": 2.0}),
])
def test_mixed_fraction_fourier(cosmo, cls, name, kwargs):
    """Tests that mixed zero and nonzero fractions give correct profiles."""
    def mixed_fraction(M):
        """Return a mass fraction with a sharp lower mass threshold."""
        return np.where(M >= 1e13, 0.1, 0.0)

    profile = cls(
        mass_def="200m",
        **{name: mixed_fraction},
        **kwargs,
    )
    reference = cls(
        mass_def="200m",
        **{name: fraction},
        **kwargs,
    )

    M = np.array([1e11, 1e12, 1e13, 1e14])
    k = np.r_[0, np.geomspace(1e-4, 100, 30)]

    actual = profile.fourier(cosmo, k, M, 1.0)
    expected = reference.fourier(cosmo, k, M[2:], 1.0)

    np.testing.assert_array_equal(actual[:2], 0)
    np.testing.assert_allclose(
        actual[2:] / M[2:, None],
        expected / M[2:, None],
        rtol=1e-7,
        atol=1e-9,
    )


@pytest.mark.parametrize("cls, kwargs, scale", [
    (GasHaloProfile, {"f_gas": fraction}, 0.05),
    (GasHaloProfile, {
        "f_gas": fraction, "beta": 1.5, "r_c": 0.01,
    }, 0.01),
    (StellarHaloProfile, {
        "f_star": fraction, "alpha": 2.0,
    }, 0.03),
])
def test_large_wavenumber_fourier(cosmo, cls, kwargs, scale):
    """Tests that large wavenumber transforms match composite quadrature."""
    from scipy.special import roots_legendre

    profile = cls(mass_def="200m", **kwargs)

    M = 1e14
    a = 1.0
    R = ccl.halos.MassDef200m.get_radius(cosmo, M, a) / a

    q = np.array([
        1000.0, 8191.0, 8192.0, 8193.0,
        15000.0, 30000.0, 100000.0,
    ])

    nodes, weights = roots_legendre(32)
    expected = []

    for qi in q:
        n_panels = int(np.ceil(max(qi / np.pi, 10 / scale)))
        edges = np.linspace(0, 1, n_panels + 1)
        mid = (edges[:-1] + edges[1:]) / 2
        half = np.diff(edges) / 2

        x = mid[:, None] + half[:, None] * nodes[None, :]
        w = half[:, None] * weights[None, :]

        if cls is GasHaloProfile:
            shape = x**2 * (
                1 + (x / profile.r_c)**2
            )**(-1.5 * profile.beta)
        else:
            shape = x * np.exp(-(x / profile.r_t)**profile.alpha)

        expected.append(
            np.sum(w * shape * np.sinc(qi * x / np.pi))
            / np.sum(w * shape)
        )

    actual = profile.fourier(cosmo, q / R, M, a) / (M * fraction(M))

    np.testing.assert_allclose(
        actual, expected, rtol=1e-7, atol=1e-9,
    )


@pytest.mark.parametrize("q", [np.nan, np.inf, -np.inf])
def test_nonfinite_fourier_wavenumber(q):
    """Tests that nonfinite numerical Fourier wavenumbers are rejected."""
    from pyccl.baryons.fedeli14_bhm.halo_profiles import _fourier_integral

    with pytest.raises(ValueError, match="wavenumbers must be finite"):
        _fourier_integral(np.array([0.0, q]), lambda x: x, 1 / 3, 1.0)


@pytest.mark.parametrize("r_c", [1e-4, 1e-6, 1e-8])
def test_concentrated_gas_profile(cosmo, r_c):
    """Tests that concentrated gas transforms satisfy the analytical bound."""
    from scipy.special import betainc, gamma, kv

    beta = 1.5
    nu = (3 * beta - 3) / 2

    profile = GasHaloProfile(
        mass_def="200m",
        f_gas=fraction,
        beta=beta,
        r_c=r_c,
    )

    M = 1e14
    a = 1.0
    R = ccl.halos.MassDef200m.get_radius(cosmo, M, a) / a

    q = np.array([0, 0.1, 100, 8192, 15000, 1e5])
    t = q[1:] * r_c

    expected = np.r_[
        1.0,
        2**(1 - nu) * t**nu * kv(nu, t) / gamma(nu),
    ]

    # Bound the effect of truncating the infinite density profile.
    missing_fraction = betainc(
        nu, 1.5, r_c**2 / (1 + r_c**2),
    )

    actual = profile.fourier(cosmo, q / R, M, a) / (M * fraction(M))

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=2 * missing_fraction + 1e-9,
    )


@pytest.mark.parametrize("n", [64, 128, 256, 512, 1024, 2048, 4096])
def test_quadrature_rule(n):
    """Tests that cached quadrature rules preserve nodes and weights."""
    from scipy.special import roots_legendre
    from pyccl.baryons.fedeli14_bhm.halo_profiles import _quadrature_rule

    x, w = _quadrature_rule(n)
    nodes, weights = roots_legendre(n)

    np.testing.assert_array_equal(x, (nodes + 1) / 2)
    np.testing.assert_array_equal(w, weights / 2)

    assert not x.flags.writeable
    assert not w.flags.writeable

    cached_x, cached_w = _quadrature_rule(n)

    assert cached_x is x
    assert cached_w is w


@pytest.mark.parametrize("result, message", [
    ((0.0, 0.0, {}, "Integration failed"), "integration failed"),
    ((np.nan, 0.0, {}), "did not converge"),
    ((0.0, np.nan, {}), "did not converge"),
    ((0.0, 1.0, {}), "did not converge"),
])
def test_adaptive_fourier_failure(monkeypatch, result, message):
    """Tests that adaptive Fourier integration failures are rejected."""
    from pyccl.baryons.fedeli14_bhm import halo_profiles

    monkeypatch.setattr(
        halo_profiles, "quad", lambda *args, **kwargs: result,
    )

    with pytest.raises(RuntimeError, match=message):
        halo_profiles._adaptive_fourier_integral(
            10000.0, lambda x: x, 1 / 3, 1.0,
        )
