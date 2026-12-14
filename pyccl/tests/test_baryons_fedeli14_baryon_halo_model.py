"""Tests for the Fedeli baryonic halo model."""

import numpy as np
import pytest

import pyccl as ccl

from pyccl.baryons.fedeli14_bhm.baryon_halo_model import (
    BaryonHaloModel,
    _BoundMatterProfile,
    _FedeliConcentration,
)
from pyccl.baryons.fedeli14_bhm.halo_profiles import (
    GasHaloProfile,
    StellarHaloProfile,
)
from pyccl.baryons.fedeli14_bhm.mass_fractions import (
    mass_fractions,
)


@pytest.fixture
def cosmo():
    """Return the reference cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.fixture
def concentration():
    """Return the reference concentration relation."""
    return ccl.halos.ConcentrationDuffy08(mass_def="200m")


@pytest.mark.parametrize("a", [0.5, 1.0])
@pytest.mark.parametrize("p0, theta", [
    (1.0, 0.0),
    (0.8, 0.0),
    (1.2, 0.0),
    (1.0, -0.1),
    (1.0, 0.1),
])
def test_concentration_modification(
    cosmo, concentration, a, p0, theta,
):
    """Tests that the concentration follows Fedeli's prescription."""
    M = np.geomspace(1e10, 1e16, 50)

    modified = _FedeliConcentration(
        concentration, p0=p0, theta=theta,
    )

    expected = (
        p0
        * (M * cosmo["h"] / 1e12)**theta
        * concentration(cosmo, M, a)
    )

    np.testing.assert_allclose(
        modified(cosmo, M, a),
        expected,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("p0", [0, -1, np.nan, np.inf])
def test_invalid_concentration_amplitude(concentration, p0):
    """Tests that invalid concentration amplitudes are rejected."""
    with pytest.raises(ValueError):
        _FedeliConcentration(concentration, p0=p0)


@pytest.mark.parametrize("theta", [np.nan, np.inf, -np.inf])
def test_invalid_concentration_slope(concentration, theta):
    """Tests that nonfinite concentration slopes are rejected."""
    with pytest.raises(ValueError):
        _FedeliConcentration(concentration, theta=theta)


@pytest.fixture
def bound_profile(cosmo, concentration):
    """Return the combined bound matter profile."""
    hmc = ccl.halos.HMCalculator(
        mass_function="Tinker08",
        halo_bias="Tinker10",
        mass_def="200m",
        log10M_min=6,
        log10M_max=16,
        nM=512,
    )
    fg, fs, fd = mass_fractions(cosmo, 1.0, hmc)

    prof_dm = ccl.halos.HaloProfileNFW(
        mass_def="200m",
        concentration=concentration,
    )
    prof_gas = GasHaloProfile(
        mass_def="200m", f_gas=fg,
    )
    prof_star = StellarHaloProfile(
        mass_def="200m", f_star=fs,
    )

    return _BoundMatterProfile(
        prof_dm, prof_gas, prof_star,
        f_dm=float(fd(1e12)),
    )


@pytest.mark.parametrize("space", ["real", "fourier"])
def test_bound_profile_sum(cosmo, bound_profile, space):
    """Tests that the bound profile equals the component sum."""
    M = np.geomspace(1e11, 1e15, 10)
    x = np.geomspace(1e-4, 10, 30)
    prof = bound_profile

    expected = (
        prof.f_dm * getattr(prof.prof_dm, space)(cosmo, x, M, 1.0)
        + getattr(prof.prof_gas, space)(cosmo, x, M, 1.0)
        + getattr(prof.prof_star, space)(cosmo, x, M, 1.0)
    )

    np.testing.assert_allclose(
        getattr(prof, space)(cosmo, x, M, 1.0),
        expected,
        rtol=1e-12,
        atol=0,
    )


def test_bound_profile_normalization(cosmo, bound_profile):
    """Tests that the large scale profile recovers the bound mass."""
    M = np.geomspace(1e10, 1e15, 30)
    prof = bound_profile

    expected = M * (
        prof.f_dm
        + prof.prof_gas.f_gas(M)
        + prof.prof_star.f_star(M)
    )

    np.testing.assert_allclose(
        prof.fourier(cosmo, 1e-5, M, 1.0),
        expected,
        rtol=1e-7,
        atol=0,
    )


def test_bound_profile_halo_integrals(cosmo, bound_profile):
    """Tests that the combined profile works with native halo integrals."""
    hmc = ccl.halos.HMCalculator(
        mass_function="Tinker08",
        halo_bias="Tinker10",
        mass_def="200m",
        log10M_min=8,
        log10M_max=16,
        nM=256,
    )

    k = np.geomspace(1e-4, 10, 30)
    prof = bound_profile

    i01 = hmc.I_0_1(cosmo, k, 1.0, prof)
    i11 = hmc.I_1_1(cosmo, k, 1.0, prof)
    i02 = hmc.I_0_2(
        cosmo, k, 1.0, prof,
        prof_2pt=ccl.halos.Profile2pt(),
    )

    for integral in [i01, i11, i02]:
        assert integral.shape == k.shape
        assert np.all(np.isfinite(integral))

    assert np.all(i02 >= 0)


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_dmo_normalization(cosmo, a):
    """Tests that the DMO spectrum has the correct matter normalization."""
    model = BaryonHaloModel()
    k = np.geomspace(1e-4, 100, 100)

    rho_m = (
        ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_m"] * cosmo["h"]**2
    )

    i02 = model.hmc.I_0_2(
        cosmo, k, a, model.prof_dmo,
        prof_2pt=ccl.halos.Profile2pt(),
    )

    i11 = model.hmc.I_1_1(
        cosmo, k, a, model.prof_dmo,
    )

    pk_lin = ccl.linear_matter_power(cosmo, k, a)
    expected = (i02 + pk_lin * i11**2) / rho_m**2

    np.testing.assert_allclose(
        model.pk_total_dmo(cosmo, k, a),
        expected,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_baryon_free_limit(a):
    """Tests that zero baryons recover the dark matter only spectrum."""
    # The Bardeen et al. (1986) transfer function supports zero baryons.
    cosmo = ccl.Cosmology(
        Omega_c=0.3,
        Omega_b=0.0,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="bbks",
    )

    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": 0.0},
    )

    k = np.geomspace(1e-4, 100, 100)

    np.testing.assert_allclose(
        model.boost(cosmo, k, a),
        1.0,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_mass_conservation(cosmo, a):
    """Tests that the component densities conserve total matter."""
    model = BaryonHaloModel()
    densities = model.densities(cosmo, a)

    total = (
        densities["dark_matter"]
        + densities["stars"]
        + densities["gas_bound"]
        + densities["gas_diffuse"]
    )

    np.testing.assert_allclose(
        total,
        densities["matter"],
        rtol=1e-12,
        atol=0,
    )

    np.testing.assert_allclose(
        densities["stars"],
        7e8 * cosmo["h"]**2,
        rtol=1e-12,
        atol=0,
    )

    assert all(value >= 0 for value in densities.values())


def test_bound_profile_zero_wavenumber(cosmo, bound_profile):
    """Tests that the zero wavenumber profile equals the bound mass."""
    M = np.geomspace(1e10, 1e15, 30)
    prof = bound_profile

    expected = M * (
        prof.f_dm
        + prof.prof_gas.f_gas(M)
        + prof.prof_star.f_star(M)
    )

    np.testing.assert_allclose(
        prof.fourier(cosmo, 0.0, M, 1.0),
        expected,
        rtol=1e-14,
        atol=0,
    )


def test_bound_profile_mixed_wavenumbers(cosmo, bound_profile):
    """Tests that zero and nonzero wavenumbers are evaluated together."""
    M = np.geomspace(1e10, 1e15, 10)
    k = np.array([0.0, 0.01, 0.1, 1.0, 10.0])
    prof = bound_profile

    result = prof.fourier(cosmo, k, M, 1.0)

    assert result.shape == (M.size, k.size)

    for i, ki in enumerate(k):
        np.testing.assert_allclose(
            result[:, i],
            prof.fourier(cosmo, ki, M, 1.0),
            rtol=1e-12,
            atol=0,
        )


@pytest.mark.parametrize("M", [1e12, np.array([1e12, 1e14])])
@pytest.mark.parametrize("k", [0.0, np.array([0.0, 1.0])])
def test_bound_profile_shapes(cosmo, bound_profile, M, k):
    """Tests that the combined profile preserves native output shapes."""
    result = bound_profile.fourier(cosmo, k, M, 1.0)

    assert np.shape(result) == np.shape(M) + np.shape(k)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_large_scale_bias_normalization(cosmo, a):
    """Tests that the derived diffuse gas bias restores unity matter bias."""
    model = BaryonHaloModel()

    densities = model.densities(cosmo, a)
    prof = model.halo_profiles(cosmo, a)
    bd = model.diffuse_bias(cosmo, a)

    i11 = model.hmc.I_1_1(cosmo, 0.0, a, prof)

    bias = (
        i11 + densities["gas_diffuse"] * bd
    ) / densities["matter"]

    np.testing.assert_allclose(
        bias, 1.0, rtol=1e-14, atol=0,
    )


@pytest.mark.parametrize("bd", [0.0, 0.6, 0.85, 1.0])
def test_fixed_diffuse_bias(cosmo, bd):
    """Tests that an explicitly supplied diffuse gas bias is preserved."""
    model = BaryonHaloModel(b_d=bd)

    assert model.diffuse_bias(cosmo, 1.0) == bd


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("bd", [None, 0.85])
def test_component_spectrum_sum(cosmo, a, bd):
    """Tests that the six component spectra recover the total spectrum."""
    model = BaryonHaloModel(b_d=bd)
    k = np.geomspace(1e-4, 100, 100)

    components = model.pk_components(cosmo, k, a)

    expected = sum(
        pk if first == second else 2 * pk
        for (first, second), pk in components.items()
    )

    np.testing.assert_allclose(
        model.pk_total(cosmo, k, a),
        expected,
        rtol=1e-10,
        atol=0,
    )


def test_component_spectrum_keys(cosmo):
    """Tests that all six unique component spectra are returned."""
    model = BaryonHaloModel()

    components = model.pk_components(cosmo, 0.1, 1.0)

    assert set(components) == {
        ("dark_matter", "dark_matter"),
        ("dark_matter", "gas"),
        ("dark_matter", "stars"),
        ("gas", "gas"),
        ("gas", "stars"),
        ("stars", "stars"),
    }


@pytest.mark.parametrize("k", [
    0.1,
    np.array([0.1]),
    np.geomspace(1e-4, 100, 30),
])
def test_component_spectrum_shapes(cosmo, k):
    """Tests that component spectra preserve the wavenumber shape."""
    model = BaryonHaloModel()

    components = model.pk_components(cosmo, k, 1.0)

    for (first, second), pk in components.items():
        assert np.shape(pk) == np.shape(k)
        assert np.all(np.isfinite(pk))

        if first == second:
            assert np.all(pk >= 0)


def test_component_spectra_without_stars(cosmo):
    """Tests that stellar spectra vanish for zero stellar density."""
    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": 0.0},
    )

    k = np.geomspace(1e-4, 100, 30)
    components = model.pk_components(cosmo, k, 1.0)

    for pair, pk in components.items():
        if "stars" in pair:
            np.testing.assert_array_equal(pk, 0.0)


def test_baryon_free_components():
    """Tests that only dark matter contributes without baryons."""
    cosmo = ccl.Cosmology(
        Omega_c=0.3,
        Omega_b=0.0,
        h=0.67,
        n_s=0.96,
        sigma8=0.81,
        transfer_function="bbks",
    )

    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": 0.0},
    )

    k = np.geomspace(1e-4, 100, 30)
    components = model.pk_components(cosmo, k, 1.0)

    for pair, pk in components.items():
        if pair == ("dark_matter", "dark_matter"):
            np.testing.assert_allclose(
                pk,
                model.pk_total_dmo(cosmo, k, 1.0),
                rtol=1e-12,
                atol=0,
            )
        else:
            np.testing.assert_array_equal(pk, 0.0)


def test_modified_concentration_component_sum(cosmo):
    """Tests that concentration changes preserve component equivalence."""
    model = BaryonHaloModel(p0=1.2, theta=-0.1)
    k = np.geomspace(1e-4, 100, 100)

    components = model.pk_components(cosmo, k, 1.0)

    expected = sum(
        pk if first == second else 2 * pk
        for (first, second), pk in components.items()
    )

    np.testing.assert_allclose(
        model.pk_total(cosmo, k, 1.0),
        expected,
        rtol=1e-10,
        atol=0,
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_mass_integration_convergence(cosmo, a):
    """Tests that the default mass grid agrees with a denser reference."""
    model = BaryonHaloModel()

    reference = BaryonHaloModel(
        hmc=ccl.halos.HMCalculator(
            mass_function="Tinker08",
            halo_bias="Tinker10",
            mass_def="200m",
            log10M_min=6,
            log10M_max=17,
            nM=2048,
        ),
    )

    k = np.geomspace(1e-4, 100, 150)

    pk = model.pk_total(cosmo, k, a)
    pk_ref = reference.pk_total(cosmo, k, a)

    dmo = model.pk_total_dmo(cosmo, k, a)
    dmo_ref = reference.pk_total_dmo(cosmo, k, a)

    np.testing.assert_allclose(
        pk, pk_ref, rtol=1e-4, atol=0,
    )

    np.testing.assert_allclose(
        dmo, dmo_ref, rtol=1e-4, atol=0,
    )

    np.testing.assert_allclose(
        pk / dmo, pk_ref / dmo_ref,
        rtol=1e-4, atol=0,
    )

    np.testing.assert_allclose(
        model.diffuse_bias(cosmo, a),
        reference.diffuse_bias(cosmo, a),
        rtol=1e-4, atol=0,
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 0.75, 1.0])
def test_evolving_stellar_density(cosmo, a):
    """Tests that the halo model supports evolving stellar densities."""
    rho_ref = 7e8 * cosmo["h"]**2

    model = BaryonHaloModel(
        mass_fraction_kwargs={
            "rho_star": lambda a: rho_ref * a**2,
        },
    )

    np.testing.assert_allclose(
        model.densities(cosmo, a)["stars"],
        rho_ref * a**2,
        rtol=1e-12,
        atol=0,
    )


def test_negative_derived_diffuse_bias(cosmo):
    """Tests that a negative derived diffuse gas bias is rejected."""
    rho_b = (
        ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_b"] * cosmo["h"]**2
    )

    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": 0.8 * rho_b},
    )

    assert model.densities(cosmo, 1.0)["gas_diffuse"] > 0

    with pytest.raises(ValueError, match="Derived diffuse gas bias"):
        model.diffuse_bias(cosmo, 1.0)


def test_zero_diffuse_density(cosmo):
    """Tests that inconsistent bias at zero diffuse density is rejected."""
    a = 1.0

    base = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": 0.0},
    )

    densities = base.densities(cosmo, a)
    rho_star = densities["gas_diffuse"]

    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": rho_star},
    )

    with pytest.raises(ValueError, match="Cannot normalize"):
        model.diffuse_bias(cosmo, a)


def test_prescribed_diffuse_bias(cosmo):
    """Tests that prescribed bias does not enforce unity matter bias."""
    rho_b = (
        ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_b"] * cosmo["h"]**2
    )

    model = BaryonHaloModel(
        b_d=0.85,
        mass_fraction_kwargs={"rho_star": 0.8 * rho_b},
    )

    assert model.diffuse_bias(cosmo, 1.0) == 0.85


def test_custom_concentration(cosmo):
    """Tests that a custom reference concentration is retained."""
    concentration = ccl.halos.ConcentrationDuffy08(mass_def="200m")
    model = BaryonHaloModel(concentration=concentration)

    M = np.geomspace(1e10, 1e15, 10)
    a = 0.8

    np.testing.assert_allclose(
        model.prof_dmo.concentration(cosmo, M, a),
        concentration(cosmo, M, a),
        rtol=1e-12,
        atol=0,
    )


def test_inconsistent_concentration_mass_definition():
    """Tests that incompatible concentration mass definitions are rejected."""
    concentration = ccl.halos.ConcentrationDuffy08(mass_def="200c")

    with pytest.raises(ValueError, match="Inconsistent concentration"):
        BaryonHaloModel(concentration=concentration)


@pytest.mark.parametrize("bd", [-1.0, np.nan, np.inf, -np.inf])
def test_invalid_diffuse_bias(bd):
    """Tests that invalid prescribed diffuse gas biases are rejected."""
    with pytest.raises(ValueError, match="b_d must be"):
        BaryonHaloModel(b_d=bd)


def test_inconsistent_gas_density(cosmo):
    """Tests that bound gas cannot exceed the available gas density."""
    model = BaryonHaloModel(
        mass_fraction_kwargs={"m0_gas": 1.0},
    )

    with pytest.raises(ValueError, match="Bound gas exceeds"):
        model.densities(cosmo, 1.0)


@pytest.mark.parametrize("a", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("b_d", [None, 0.0, 0.85])
def test_component_terms_reconstruction(cosmo, a, b_d):
    """Tests that individual terms reconstruct all component spectra."""
    bhm = BaryonHaloModel(b_d=b_d)
    k = np.geomspace(1e-4, 1e2, 64)

    components = bhm.pk_components(cosmo, k, a)
    separated = bhm.pk_components(
        cosmo, k, a, separate_terms=True,
    )

    assert separated.keys() == components.keys()

    for pair, terms in separated.items():
        assert set(terms) == {
            "1h", "2h", "diffuse", "diffuse_halo", "total",
        }

        reconstructed = (
            terms["1h"]
            + terms["2h"]
            + terms["diffuse"]
            + terms["diffuse_halo"]
        )

        np.testing.assert_allclose(
            reconstructed, components[pair],
            rtol=1e-12, atol=0,
        )

        np.testing.assert_array_equal(
            terms["total"], components[pair],
        )

        for term in terms.values():
            assert np.shape(term) == k.shape
            assert np.all(np.isfinite(term))

    total = sum(
        terms["total"] if first == second else 2 * terms["total"]
        for (first, second), terms in separated.items()
    )

    np.testing.assert_allclose(
        total, bhm.pk_total(cosmo, k, a),
        rtol=1e-12, atol=0,
    )


@pytest.mark.parametrize("b_d", [None, 0.0, 0.85])
def test_component_diffuse_terms(cosmo, b_d):
    """Tests that diffuse terms appear only in spectra involving gas."""
    bhm = BaryonHaloModel(b_d=b_d)
    k = np.geomspace(1e-4, 1e2, 64)

    separated = bhm.pk_components(
        cosmo, k, 1.0, separate_terms=True,
    )

    for pair, terms in separated.items():
        if pair != ("gas", "gas") or b_d == 0:
            np.testing.assert_array_equal(
                terms["diffuse"], np.zeros_like(k),
            )
        else:
            assert np.all(terms["diffuse"] > 0)

        if "gas" not in pair or b_d == 0:
            np.testing.assert_array_equal(
                terms["diffuse_halo"], np.zeros_like(k),
            )
        else:
            assert terms["diffuse_halo"][0] > 0


def test_component_terms_scalar_wavenumber(cosmo):
    """Tests that separated component terms support scalar wavenumbers."""
    bhm = BaryonHaloModel()

    scalar = bhm.pk_components(
        cosmo, 0.1, 1.0, separate_terms=True,
    )
    array = bhm.pk_components(
        cosmo, np.array([0.1]), 1.0, separate_terms=True,
    )

    for pair, terms in scalar.items():
        for name, value in terms.items():
            assert np.ndim(value) == 0

            np.testing.assert_allclose(
                value, array[pair][name][0],
                rtol=1e-12, atol=0,
            )


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_large_wavenumber_halo_model(alpha):
    """Tests that the halo model converges at large wavenumbers."""
    cosmo = ccl.Cosmology(
        Omega_c=0.10,
        Omega_b=0.05,
        h=0.67,
        n_s=0.96,
        sigma8=0.8,
        transfer_function="eisenstein_hu",
    )

    hmc = ccl.halos.HMCalculator(
        mass_function="Tinker08",
        halo_bias="Tinker10",
        mass_def="200m",
        log10M_min=6,
        log10M_max=17,
        nM=512,
    )

    model = BaryonHaloModel(hmc=hmc, alpha=alpha)

    k = np.geomspace(1e-4, 1e3, 128)
    a = 1.0

    total = model.pk_total(cosmo, k, a)
    dmo = model.pk_total_dmo(cosmo, k, a)
    components = model.pk_components(cosmo, k, a)

    reconstructed = sum(
        value if i == j else 2 * value
        for (i, j), value in components.items()
    )

    assert np.all(np.isfinite(total))
    assert np.all(np.isfinite(dmo))
    assert np.all(total > 0)
    assert np.all(dmo > 0)

    np.testing.assert_allclose(
        reconstructed, total, rtol=1e-10, atol=0,
    )


@pytest.mark.parametrize("name", [
    "p0", "beta", "r_c", "alpha", "r_t",
])
@pytest.mark.parametrize("value", [
    0, -1, np.nan, np.inf, [1.0], 1 + 0j, None,
])
def test_invalid_positive_model_parameter(name, value):
    """Tests that invalid positive model parameters are rejected."""
    with pytest.raises(ValueError, match=name):
        BaryonHaloModel(**{name: value})


@pytest.mark.parametrize("name", ["theta", "b_d"])
@pytest.mark.parametrize("value", [
    np.nan, np.inf, [1.0], 1 + 0j,
])
def test_invalid_scalar_model_parameter(name, value):
    """Tests that invalid scalar model parameters are rejected."""
    with pytest.raises(ValueError, match=name):
        BaryonHaloModel(**{name: value})


@pytest.mark.parametrize("name", [
    "m0_star", "m0_gas", "sigma_star", "sigma_gas",
])
@pytest.mark.parametrize("value", [
    0, -1, np.nan, np.inf, [1.0], 1 + 0j,
])
def test_invalid_mass_fraction_parameter(name, value):
    """Tests that invalid mass fraction parameters are rejected."""
    with pytest.raises(ValueError, match=name):
        BaryonHaloModel(mass_fraction_kwargs={name: value})


@pytest.mark.parametrize("name", ["sigma_star", "sigma_gas"])
def test_missing_mass_fraction_width(name):
    """Tests that mass fraction widths cannot be None."""
    with pytest.raises(ValueError, match=name):
        BaryonHaloModel(mass_fraction_kwargs={name: None})


@pytest.mark.parametrize("value", [
    -1, np.nan, np.inf, [1.0], 1 + 0j,
])
def test_invalid_static_stellar_density(value):
    """Tests that invalid static stellar densities are rejected."""
    with pytest.raises(ValueError, match="rho_star"):
        BaryonHaloModel(mass_fraction_kwargs={"rho_star": value})


def test_unknown_mass_fraction_parameter():
    """Tests that unknown mass fraction parameters are rejected."""
    with pytest.raises(TypeError, match="typo"):
        BaryonHaloModel(mass_fraction_kwargs={"typo": 3})


def test_default_mass_fraction_parameters():
    """Tests that cosmology dependent defaults remain supported."""
    params = {
        "rho_star": None,
        "m0_star": None,
        "m0_gas": None,
    }

    model = BaryonHaloModel(mass_fraction_kwargs=params)

    assert model.mass_fraction_kwargs == params


def test_callable_stellar_density_initialization():
    """Tests that callable stellar densities are evaluated lazily."""
    def rho_star(a):
        """Return the stellar density when evaluated."""
        pytest.fail("Stellar density evaluated during initialization.")

    model = BaryonHaloModel(
        mass_fraction_kwargs={"rho_star": rho_star},
    )

    assert model.mass_fraction_kwargs["rho_star"] is rho_star


def test_model_parameter_scalar_types():
    """Tests that static model parameters are normalized to floats."""
    params = {
        "m0_star": np.float64(5e12),
        "m0_gas": np.array(1e12),
        "sigma_star": np.float64(1.2),
        "sigma_gas": np.int64(3),
        "rho_star": np.int64(0),
    }

    model = BaryonHaloModel(
        beta=np.float64(2 / 3),
        r_c=np.array(0.05),
        alpha=np.int64(1),
        r_t=np.float64(0.03),
        b_d=np.float64(0),
        mass_fraction_kwargs=params,
    )

    for name in ("beta", "r_c", "alpha", "r_t", "b_d"):
        assert type(getattr(model, name)) is float

    for name, value in model.mass_fraction_kwargs.items():
        assert type(value) is float
        assert value == params[name]

    assert model.mass_fraction_kwargs is not params


def test_private_concentration_name():
    """Tests that the Fedeli concentration uses a private model name."""
    from pyccl.halos.concentration import Concentration
    from pyccl.baryons.fedeli14_bhm.baryon_halo_model import (
        _FedeliConcentration,
    )

    with pytest.raises(KeyError, match="Invalid model Fedeli14"):
        Concentration.from_name("Fedeli14")

    assert Concentration.from_name("_Fedeli14") is _FedeliConcentration
