"""Tests for the public Fedeli baryonic correction interface."""

import numpy as np
import pytest

import pyccl as ccl
from pyccl.baryons.fedeli14_bhm.baryon_halo_model import BaryonHaloModel


@pytest.fixture(scope="module")
def cosmo():
    """Return the reference cosmology."""
    return ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )


@pytest.mark.parametrize("a", [0.25, 0.5, 1.0])
def test_boost_factor(cosmo, a):
    """Tests that the public boost agrees with the underlying halo model."""
    k = np.geomspace(1e-4, 100, 32)

    baryons = ccl.BaryonsFedeli14(a_off=None, a_on=None)
    model = BaryonHaloModel()

    np.testing.assert_allclose(
        baryons.boost_factor(cosmo, k, a),
        model.boost(cosmo, k, a),
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    "k,a,shape",
    [
        (0.1, 1.0, ()),
        ([0.1, 1.0], 1.0, (2,)),
        (0.1, [0.5, 0.75, 1.0], (3,)),
        ([0.1, 1.0], [0.5, 0.75, 1.0], (3, 2)),
    ],
)
def test_boost_shape(cosmo, k, a, shape):
    """Tests that the boost preserves the expected input dimensions."""
    baryons = ccl.BaryonsFedeli14()
    boost = baryons.boost_factor(cosmo, k, a)

    assert np.shape(boost) == shape


def test_named_class():
    """Tests that the Fedeli model is registered as a named class."""
    assert ccl.Baryons.from_name("Fedeli14") is ccl.BaryonsFedeli14


def test_equality():
    """Tests that equality and hashing depend on model parameters."""
    first = ccl.BaryonsFedeli14()
    second = ccl.BaryonsFedeli14()
    third = ccl.BaryonsFedeli14(p0=1.2)

    assert first == second
    assert hash(first) == hash(second)
    assert first != third


def test_update_parameters(cosmo):
    """Tests that updated parameters reproduce a newly constructed model."""
    k = np.geomspace(1e-4, 100, 32)

    baryons = ccl.BaryonsFedeli14()
    baryons.update_parameters(p0=1.2, theta=-0.1)

    reference = ccl.BaryonsFedeli14(p0=1.2, theta=-0.1)

    assert baryons == reference
    assert hash(baryons) == hash(reference)

    np.testing.assert_allclose(
        baryons.boost_factor(cosmo, k, 1.0),
        reference.boost_factor(cosmo, k, 1.0),
        rtol=1e-12,
        atol=0,
    )


def test_reset_parameters():
    """Tests that optional parameters can be reset to their defaults."""
    baryons = ccl.BaryonsFedeli14(b_d=0.85, rho_star=1e8)
    baryons.update_parameters(b_d=None, rho_star=None)

    assert baryons == ccl.BaryonsFedeli14()


@pytest.mark.parametrize("name,value", [
    ("p0", -1),
    ("theta", np.nan),
    ("beta", -1),
    ("r_c", 0),
    ("alpha", np.nan),
    ("r_t", -5),
    ("b_d", -1),
    ("rho_star", -1),
    ("m0_star", 0),
    ("sigma_star", -1),
    ("m0_gas", -1),
    ("sigma_gas", np.inf),
])
def test_invalid_model_parameter(name, value):
    """Tests that invalid physical parameters fail at initialization."""
    with pytest.raises(ValueError, match=name):
        ccl.BaryonsFedeli14(**{name: value})


@pytest.mark.parametrize("name,value", [
    ("p0", -1),
    ("theta", np.nan),
    ("beta", -1),
    ("r_c", 0),
    ("alpha", np.nan),
    ("r_t", -5),
    ("b_d", -1),
    ("rho_star", -1),
    ("m0_star", 0),
    ("sigma_star", -1),
    ("m0_gas", -1),
    ("sigma_gas", np.inf),
])
def test_invalid_update(cosmo, name, value):
    """Tests that an invalid update leaves the model unchanged."""
    baryons = ccl.BaryonsFedeli14()
    original_model = baryons._model
    original_repr = repr(baryons)
    original_hash = hash(baryons)

    k = np.geomspace(1e-3, 100, 16)
    expected = baryons.boost_factor(cosmo, k, 1.0)

    params = {"p0": 1.2, "theta": -0.1}
    params[name] = value

    with pytest.raises(ValueError, match=name):
        baryons.update_parameters(**params)

    assert baryons == ccl.BaryonsFedeli14()
    assert baryons._model is original_model
    assert repr(baryons) == original_repr
    assert hash(baryons) == original_hash

    np.testing.assert_array_equal(
        baryons.boost_factor(cosmo, k, 1.0),
        expected,
    )


def test_unknown_parameter():
    """Tests that unknown model parameters are rejected."""
    baryons = ccl.BaryonsFedeli14()

    with pytest.raises(TypeError):
        baryons.update_parameters(unknown=1)


@pytest.mark.parametrize("is_logp", [True, False])
def test_include_baryonic_effects(cosmo, is_logp):
    """Tests that the correction multiplies the input power spectrum."""
    a = np.linspace(0.5, 1.0, 5)
    lk = np.linspace(np.log(1e-4), np.log(100), 32)
    k = np.exp(lk)

    values = np.array([
        ccl.linear_matter_power(cosmo, k, ai)
        for ai in a
    ])

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.log(values) if is_logp else values,
        is_logp=is_logp,
        extrap_order_lok=1,
        extrap_order_hik=2,
    )

    baryons = ccl.BaryonsFedeli14()
    corrected = baryons.include_baryonic_effects(cosmo, pk)

    a_out, lk_out, values_out = corrected.get_spline_arrays()

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)

    np.testing.assert_allclose(
        values_out,
        values * baryons.boost_factor(cosmo, k, a),
        rtol=1e-12,
        atol=0,
    )

    np.testing.assert_allclose(
        pk.get_spline_arrays()[2],
        values,
        rtol=1e-12,
        atol=0,
    )

    assert corrected.psp.is_log == pk.psp.is_log
    assert corrected.extrap_order_lok == pk.extrap_order_lok
    assert corrected.extrap_order_hik == pk.extrap_order_hik


@pytest.mark.parametrize("a", [0.01, 0.1, 0.2])
def test_high_redshift_limit(cosmo, a, monkeypatch):
    """Tests that the high redshift limit is unity without evaluation."""
    baryons = ccl.BaryonsFedeli14()

    def fail(*args):
        """Fail if the halo model is evaluated."""
        pytest.fail("Halo model evaluated outside its applicability range.")

    monkeypatch.setattr(baryons._model, "boost", fail)

    k = np.geomspace(1e-4, 100, 32)

    np.testing.assert_array_equal(
        baryons.boost_factor(cosmo, k, a),
        np.ones_like(k),
    )


@pytest.mark.parametrize("a", [0.5, 0.75, 1.0])
def test_low_redshift_limit(cosmo, a):
    """Tests that the transition preserves the low redshift prediction."""
    baryons = ccl.BaryonsFedeli14()
    model = BaryonHaloModel()

    k = np.geomspace(1e-4, 100, 32)

    np.testing.assert_allclose(
        baryons.boost_factor(cosmo, k, a),
        model.boost(cosmo, k, a),
        rtol=1e-12,
        atol=0,
    )


def test_transition_midpoint(cosmo):
    """Tests that the transition midpoint has half the raw correction."""
    baryons = ccl.BaryonsFedeli14(a_off=0.2, a_on=0.5)
    model = BaryonHaloModel()

    k = np.geomspace(1e-4, 100, 32)
    a = 0.35

    expected = 1 + 0.5 * (model.boost(cosmo, k, a) - 1)

    np.testing.assert_allclose(
        baryons.boost_factor(cosmo, k, a),
        expected,
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize(
    "a_off,a_on",
    [
        (None, 0.5),
        (0.2, None),
        (0.0, 0.5),
        (-0.1, 0.5),
        (0.5, 0.2),
        (0.5, 0.5),
        (0.2, 1.1),
        (np.nan, 0.5),
        (0.2, np.inf),
    ],
)
def test_invalid_transition(a_off, a_on):
    """Tests that invalid transition limits are rejected."""
    with pytest.raises(ValueError):
        ccl.BaryonsFedeli14(a_off=a_off, a_on=a_on)


def test_update_transition():
    """Tests that the redshift transition can be updated and disabled."""
    baryons = ccl.BaryonsFedeli14()

    baryons.update_parameters(a_off=0.3, a_on=0.6)

    assert baryons == ccl.BaryonsFedeli14(
        a_off=0.3, a_on=0.6,
    )

    baryons.update_parameters(a_off=None, a_on=None)

    assert baryons == ccl.BaryonsFedeli14(
        a_off=None, a_on=None,
    )


@pytest.mark.parametrize("name", ["n_k", "n_a"])
@pytest.mark.parametrize("value", [0, 3, -1, 4.5, True, np.nan])
def test_invalid_grid(name, value):
    """Tests that invalid interpolation grid sizes are rejected."""
    with pytest.raises(ValueError):
        ccl.BaryonsFedeli14(**{name: value})


def test_update_grid():
    """Tests that interpolation grid settings can be updated."""
    baryons = ccl.BaryonsFedeli14()
    baryons.update_parameters(n_k=256, n_a=32)

    reference = ccl.BaryonsFedeli14(n_k=256, n_a=32)

    assert baryons == reference
    assert hash(baryons) == hash(reference)

    baryons.update_parameters(n_k=None, n_a=None)

    assert baryons == ccl.BaryonsFedeli14(
        n_k=None, n_a=None,
    )


def test_direct_boost_grid_independence(cosmo):
    """Tests that interpolation settings do not affect the direct boost."""
    k = np.geomspace(1e-4, 100, 32)
    a = [0.25, 0.5, 1.0]

    first = ccl.BaryonsFedeli14()
    second = ccl.BaryonsFedeli14(n_k=32, n_a=8)

    np.testing.assert_array_equal(
        first.boost_factor(cosmo, k, a),
        second.boost_factor(cosmo, k, a),
    )


@pytest.mark.parametrize("is_logp", [True, False])
def test_interpolated_correction(cosmo, is_logp):
    """Tests that the default interpolation meets the accuracy target."""
    a = np.array([0.01, 0.1, 0.2, 0.25, 0.5, 0.75, 1.0])
    lk = np.linspace(np.log(5e-5), np.log(1000), 256)
    values = np.ones((a.size, lk.size))

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.log(values) if is_logp else values,
        is_logp=is_logp,
    )

    baryons = ccl.BaryonsFedeli14()
    direct = ccl.BaryonsFedeli14(n_k=None, n_a=None)

    corrected = baryons.include_baryonic_effects(cosmo, pk)
    reference = direct.include_baryonic_effects(cosmo, pk)

    a_out, lk_out, actual = corrected.get_spline_arrays()
    expected = reference.get_spline_arrays()[2]

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-3, atol=0,
    )

    np.testing.assert_array_equal(
        actual[a <= 0.2], values[a <= 0.2],
    )


def test_reduced_scale_factor_grid(cosmo):
    """Tests that reduced scale factor sampling preserves the output grid."""
    a = np.linspace(0.01, 1.0, 32)
    lk = np.linspace(np.log(1e-4), np.log(100), 64)
    values = np.ones((a.size, lk.size))

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.log(values),
        is_logp=True,
    )

    baryons = ccl.BaryonsFedeli14(n_k=32, n_a=8)
    corrected = baryons.include_baryonic_effects(cosmo, pk)

    a_out, lk_out, actual = corrected.get_spline_arrays()

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)

    assert np.all(np.isfinite(actual))
    assert np.all(actual > 0)

    np.testing.assert_array_equal(
        actual[a <= 0.2], values[a <= 0.2],
    )


def test_cosmology_integration():
    """Tests that Fedeli corrections integrate with the cosmology API."""
    params = {
        "Omega_c": 0.25,
        "Omega_b": 0.05,
        "h": 0.7,
        "sigma8": 0.8,
        "n_s": 0.96,
        "transfer_function": "eisenstein_hu",
        "matter_power_spectrum": "halofit",
    }

    baryons = ccl.BaryonsFedeli14()

    cosmo_dmo = ccl.Cosmology(**params)
    cosmo_bary = ccl.Cosmology(
        **params, baryonic_effects=baryons,
    )

    k = np.geomspace(5e-5, 1000, 64)

    for a in [0.1, 0.199, 0.201, 0.35, 0.501, 0.85, 1.0]:
        linear_dmo = ccl.linear_matter_power(cosmo_dmo, k, a)
        linear_bary = ccl.linear_matter_power(cosmo_bary, k, a)

        np.testing.assert_allclose(
            linear_bary, linear_dmo, rtol=1e-12, atol=0,
        )

        actual = (
            ccl.nonlin_matter_power(cosmo_bary, k, a)
            / ccl.nonlin_matter_power(cosmo_dmo, k, a)
        )

        expected = baryons.boost_factor(cosmo_dmo, k, a)

        np.testing.assert_allclose(
            actual, expected, rtol=1e-3, atol=0,
        )


@pytest.mark.parametrize("a", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_factor(cosmo, a):
    """Tests that invalid scale factors are rejected."""
    model = ccl.BaryonsFedeli14()

    with pytest.raises(ValueError, match="Scale factors must be"):
        model.boost_factor(cosmo, 1.0, a)


@pytest.mark.parametrize("k", [0.0, -1.0, np.nan, np.inf])
def test_invalid_wavenumber(cosmo, k):
    """Tests that invalid wavenumbers are rejected."""
    model = ccl.BaryonsFedeli14()

    with pytest.raises(ValueError, match="Wavenumbers must be"):
        model.boost_factor(cosmo, k, 1.0)


def test_reduced_grid_without_transition(cosmo):
    """Tests that grid reduction works without a redshift transition."""
    a = np.linspace(0.5, 1.0, 12)
    lk = np.linspace(np.log(1e-3), np.log(10.0), 32)

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.ones((a.size, lk.size)),
        is_logp=False,
    )

    model = ccl.BaryonsFedeli14(
        a_off=None,
        a_on=None,
        n_k=None,
        n_a=8,
    )

    corrected = model.include_baryonic_effects(cosmo, pk)
    a_out, lk_out, values = corrected.get_spline_arrays()

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)

    reference = model.boost_factor(cosmo, np.exp(lk), a[[0, -1]])

    np.testing.assert_allclose(
        values[[0, -1]], reference, rtol=1e-10, atol=0,
    )


def test_reduced_grid_fallback(cosmo):
    """Tests that grid reduction retains the original grid when necessary."""
    a = np.array([0.1, 0.3, 0.6, 0.8, 1.0])
    lk = np.linspace(np.log(1e-3), np.log(10.0), 16)

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.ones((a.size, lk.size)),
        is_logp=False,
    )

    model = ccl.BaryonsFedeli14(n_k=None, n_a=4)
    corrected = model.include_baryonic_effects(cosmo, pk)

    a_out, lk_out, values = corrected.get_spline_arrays()

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)

    np.testing.assert_allclose(
        values,
        model.boost_factor(cosmo, np.exp(lk), a),
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("integer_type", [np.int32, np.int64])
def test_grid_integer_normalization(integer_type):
    """Tests that grid sizes have consistent types and hashes."""
    first = ccl.BaryonsFedeli14(n_k=32, n_a=16)
    second = ccl.BaryonsFedeli14(
        n_k=integer_type(32),
        n_a=integer_type(16),
    )

    assert type(second.n_k) is int
    assert type(second.n_a) is int
    assert first == second
    assert repr(first) == repr(second)
    assert hash(first) == hash(second)


def test_grid_integer_update():
    """Tests that updated grid sizes are normalized to Python integers."""
    baryons = ccl.BaryonsFedeli14()
    baryons.update_parameters(
        n_k=np.int64(32),
        n_a=np.int64(16),
    )

    expected = ccl.BaryonsFedeli14(n_k=32, n_a=16)

    assert type(baryons.n_k) is int
    assert type(baryons.n_a) is int
    assert baryons == expected
    assert repr(baryons) == repr(expected)
    assert hash(baryons) == hash(expected)


@pytest.mark.parametrize("offset", [-1e-9, -1e-12, 1e-12, 1e-9])
def test_near_coincident_interior_knots(cosmo, offset):
    """Tests that nearly coincident interior knots remain stable."""
    a = np.linspace(0.1, 1.0, 91)
    lk = np.linspace(np.log(1e-4), np.log(100), 64)

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.ones((a.size, lk.size)),
        is_logp=False,
    )

    reference = ccl.BaryonsFedeli14(
        a_off=0.2,
        a_on=0.5,
        n_k=None,
        n_a=10,
    )

    model = ccl.BaryonsFedeli14(
        a_off=0.2 + offset,
        a_on=0.5 + offset,
        n_k=None,
        n_a=10,
    )

    expected = reference.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()[2]

    actual = model.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()[2]

    np.testing.assert_allclose(
        actual, expected, rtol=1e-7, atol=0,
    )


@pytest.mark.parametrize("exact,perturbed", [
    ((0.1, 0.5), (0.1 + 1e-12, 0.5)),
    ((0.2, 1.0), (0.2, 1.0 - 1e-12)),
])
def test_near_coincident_endpoint_knots(cosmo, exact, perturbed):
    """Tests that nearly coincident endpoint knots remain stable."""
    a = np.linspace(0.1, 1.0, 91)
    lk = np.linspace(np.log(1e-4), np.log(100), 64)

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.ones((a.size, lk.size)),
        is_logp=False,
    )

    reference = ccl.BaryonsFedeli14(
        a_off=exact[0],
        a_on=exact[1],
        n_k=None,
        n_a=10,
    )

    model = ccl.BaryonsFedeli14(
        a_off=perturbed[0],
        a_on=perturbed[1],
        n_k=None,
        n_a=10,
    )

    expected = reference.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()[2]

    actual = model.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()[2]

    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=0,
    )


@pytest.mark.parametrize("width", [1e-2, 1e-6, 1e-12])
@pytest.mark.parametrize("n_k", [None, 128])
def test_narrow_transition_fallback(cosmo, width, n_k):
    """Tests that narrow transitions retain the original scale grid."""
    a = np.linspace(0.1, 1.0, 91)
    lk = np.linspace(np.log(1e-4), np.log(100), 256)

    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.ones((a.size, lk.size)),
        is_logp=False,
    )

    reference = ccl.BaryonsFedeli14(
        a_off=0.35,
        a_on=0.35 + width,
        n_k=n_k,
        n_a=None,
    )

    model = ccl.BaryonsFedeli14(
        a_off=0.35,
        a_on=0.35 + width,
        n_k=n_k,
        n_a=10,
    )

    expected = reference.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()[2]

    a_out, lk_out, actual = model.include_baryonic_effects(
        cosmo, pk,
    ).get_spline_arrays()

    np.testing.assert_array_equal(a_out, a)
    np.testing.assert_array_equal(lk_out, lk)

    assert np.all(np.isfinite(actual))
    assert np.all(actual > 0)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-12, atol=0,
    )
