"""Regression tests for the HMCode 2020 baryonic feedback model."""

import numpy as np
import pytest

import pyccl as ccl


@pytest.fixture(scope="module")
def models():
    kwargs = dict(
        transfer_function="boltzmann_camb",
        matter_power_spectrum="camb",
    )
    dmo = ccl.CosmologyVanillaLCDM(
        **kwargs,
        extra_parameters={"camb": {"halofit_version": "mead2020"}},
    )
    feedback = ccl.CosmologyVanillaLCDM(
        **kwargs,
        extra_parameters={
            "camb": {
                "halofit_version": "mead2020_feedback",
                "HMCode_logT_AGN": 7.8,
            }
        },
    )
    return dmo, feedback


@pytest.mark.parametrize("k,a", [
    (1., 1.),
    (np.geomspace(0.01, 5., 16), 1.),
    (1., np.array([0.5, 0.8, 1.])),
    (np.geomspace(0.01, 5., 16), np.array([0.5, 0.8, 1.])),
])
def test_mead20_boost(models, k, a):
    dmo, feedback = models
    bar = ccl.BaryonsMead20()

    expected = (
        feedback.nonlin_matter_power(k, a)
        / dmo.nonlin_matter_power(k, a)
    )
    actual = bar.boost_factor(dmo, k, a)

    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("is_logp", [False, True])
def test_mead20_include_baryons(models, is_logp):
    dmo, feedback = models
    bar = ccl.BaryonsMead20()

    a, lk, pk = dmo.get_nonlin_power().get_spline_arrays()

    # Check that the supplied baseline is used, rather than replaced.
    pk_input = ccl.Pk2D(
        a_arr=a,
        lk_arr=lk,
        pk_arr=np.log(2 * pk) if is_logp else 2 * pk,
        is_logp=is_logp,
    )

    actual = bar.include_baryonic_effects(dmo, pk_input)
    expected = 2 * feedback.nonlin_matter_power(np.exp(lk), a)

    assert bool(actual.psp.is_log) == is_logp
    np.testing.assert_allclose(
        actual(np.exp(lk), a), expected, rtol=1e-10)


def test_mead20_in_cosmology():
    bar = ccl.BaryonsMead20()
    kwargs = dict(
        transfer_function="boltzmann_camb",
        matter_power_spectrum="halofit",
    )
    dmo = ccl.CosmologyVanillaLCDM(**kwargs)
    cosmo = ccl.CosmologyVanillaLCDM(
        **kwargs, baryonic_effects=bar)

    pk = dmo.get_nonlin_power()
    expected = bar.include_baryonic_effects(dmo, pk)
    actual = cosmo.get_nonlin_power()

    a, lk, _ = pk.get_spline_arrays()
    np.testing.assert_allclose(
        actual(np.exp(lk), a),
        expected(np.exp(lk), a),
        rtol=1e-10,
    )


def test_mead20_rejects_double_feedback(models):
    _, feedback = models
    bar = ccl.BaryonsMead20()

    with pytest.raises(ValueError, match="already enabled"):
        bar.include_baryonic_effects(
            feedback, feedback.get_nonlin_power())


def test_mead20_out_of_range(models):
    dmo, _ = models
    bar = ccl.BaryonsMead20()

    with pytest.raises(ValueError, match="outside the CAMB grid"):
        bar.boost_factor(dmo, 1000., 1.)


def test_mead20_constant_extrapolation(models):
    dmo, feedback = models
    bar = ccl.BaryonsMead20(k_out_of_range="constant")

    pk = dmo.get_nonlin_power()
    k = np.exp([pk.psp.lkmin, pk.psp.lkmax])
    a = np.array([0.5, 1.])

    expected = (
        feedback.nonlin_matter_power(k, a)
        / dmo.nonlin_matter_power(k, a)
    )

    actual = bar.boost_factor(
        dmo, np.array([k[0] / 10, k[1] * 100]), a)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


def test_mead20_invalid_policy():
    with pytest.raises(ValueError, match="Invalid k_out_of_range"):
        ccl.BaryonsMead20(k_out_of_range="invalid")


def test_mead20_feedback_strength(models):
    dmo, _ = models
    k = np.geomspace(0.1, 5., 32)

    b1 = ccl.BaryonsMead20(HMCode_logT_AGN=7.6)
    b2 = ccl.BaryonsMead20(HMCode_logT_AGN=8.0)

    f1 = b1.boost_factor(dmo, k, 1.)
    f2 = b2.boost_factor(dmo, k, 1.)

    assert not np.allclose(f1, f2, rtol=1e-3, atol=0)


def test_mead20_non_camb_baseline():
    bar = ccl.BaryonsMead20(k_out_of_range="constant")
    kwargs = dict(transfer_function="bbks")

    dmo = ccl.CosmologyVanillaLCDM(**kwargs)
    cosmo = ccl.CosmologyVanillaLCDM(
        **kwargs, baryonic_effects=bar)

    pk = dmo.get_nonlin_power()
    a, lk, _ = pk.get_spline_arrays()
    k = np.exp(lk)

    expected = bar.include_baryonic_effects(dmo, pk)(k, a)
    actual = cosmo.nonlin_matter_power(k, a)

    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=0)
