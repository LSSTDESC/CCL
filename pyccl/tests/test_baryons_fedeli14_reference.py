"""Independent numerical validation of the Fedeli halo model.

The reference uses native CCL cosmological inputs but independently
evaluates the mass fractions, radial Fourier transforms, mass integrals
and component power spectra.
"""

from itertools import combinations_with_replacement

import numpy as np
import pytest
from scipy.integrate import quad_vec, simpson
from scipy.special import erf

import pyccl as ccl
from pyccl.baryons.fedeli14_bhm.baryon_halo_model import (
    BaryonHaloModel,
)


def _reference_spectra(
    cosmo, k, a, bd=None, p0=1.0, theta=0.0, n_mass=512,
):
    """Calculate independent density weighted component spectra."""
    logM = np.linspace(6, 16, n_mass)
    M = 10**logM

    mf = ccl.halos.MassFuncTinker08(mass_def="200m")
    hb = ccl.halos.HaloBiasTinker10(mass_def="200m")
    concentration = ccl.halos.ConcentrationDuffy08(
        mass_def="200m",
    )

    n = mf(cosmo, M, a)
    b = hb(cosmo, M, a)

    rho_m = (
        ccl.physical_constants.RHO_CRITICAL
        * cosmo["Omega_m"] * cosmo["h"]**2
    )
    fb = cosmo["Omega_b"] / cosmo["Omega_m"]
    rho_star = 7e8 * cosmo["h"]**2

    # Independent low mass corrections.
    n0 = (
        rho_m - simpson(n * M, x=logM)
    ) / M[0]

    nb0 = (
        rho_m - simpson(n * b * M, x=logM)
    ) / M[0]

    def integrate(values, bias=False):
        """Integrate with the appropriate low mass correction."""
        weights = n * b if bias else n
        correction = nb0 if bias else n0

        return (
            simpson(weights * values, x=logM, axis=-1)
            + correction * values[..., 0]
        )

    # Independent mass fractions.
    fg = fb * np.maximum(
        erf(np.log10(M * cosmo["h"] / 1e12) / 3),
        0,
    )

    stellar_shape = np.exp(
        -0.5
        * (np.log10(M * cosmo["h"] / 5e12) / 1.2)**2
    )

    fs = (
        rho_star * stellar_shape
        / integrate(M * stellar_shape)
    )

    fd = 1 - fb

    rho_gas_bound = integrate(M * fg)
    rho_diffuse = fb * rho_m - rho_star - rho_gas_bound

    # Independent comoving equivalent halo radius.
    rho_background = ccl.rho_x(
        cosmo, a, "matter", is_comoving=True,
    )
    R = (3 * M / (4 * np.pi * 200 * rho_background))**(1/3)

    c_dmo = concentration(cosmo, M, a)
    c_dm = (
        p0
        * (M * cosmo["h"] / 1e12)**theta
        * c_dmo
    )

    q = k[:, None] * R[None, :]

    def transform(shape):
        """Evaluate a normalized radial Fourier transform."""
        norm = quad_vec(
            shape, 0, 1,
            epsabs=1e-12,
            epsrel=1e-10,
        )[0]

        integral = quad_vec(
            lambda x: shape(x) * np.sinc(q * x / np.pi),
            0, 1,
            epsabs=1e-12,
            epsrel=1e-10,
        )[0]

        return integral / norm

    # Radial mass integrands, including the volume element.
    y_dm = transform(
        lambda x: x / (1 + c_dm * x)**2,
    )

    y_dmo = transform(
        lambda x: x / (1 + c_dmo * x)**2,
    )

    y_gas = transform(
        lambda x: x**2 / (1 + (x / 0.05)**2),
    )

    y_star = transform(
        lambda x: x * np.exp(-x / 0.03),
    )

    profiles = {
        "dark_matter": M * fd * y_dm,
        "gas": M * fg * y_gas,
        "stars": M * fs * y_star,
    }

    if bd is None:
        bound_bias = integrate(
            M * (fd + fg + fs), bias=True,
        )
        bd = (rho_m - bound_bias) / rho_diffuse

    H = {
        name: integrate(u, bias=True)
        for name, u in profiles.items()
    }

    diffuse = rho_diffuse * bd
    H_total = dict(H)
    H_total["gas"] = H["gas"] + diffuse

    pk_lin = ccl.linear_matter_power(cosmo, k, a)

    components = {}
    terms = {}

    for first, second in combinations_with_replacement(
        profiles, 2,
    ):
        p1h = integrate(
            profiles[first] * profiles[second],
        )

        p2h = pk_lin * H_total[first] * H_total[second]

        components[first, second] = (
            p1h + p2h
        ) / rho_m**2

        # Independent decomposition of the component spectra.
        pair = first, second
        zero = np.zeros_like(k)

        terms[pair] = {
            "1h": p1h / rho_m**2,
            "2h": pk_lin * H[first] * H[second] / rho_m**2,
            "diffuse": zero.copy(),
            "diffuse_halo": zero.copy(),
            "total": components[pair],
        }

        if pair == ("gas", "gas"):
            terms[pair]["diffuse"] = (
                pk_lin * diffuse**2 / rho_m**2
            )
            terms[pair]["diffuse_halo"] = (
                2 * pk_lin * diffuse * H["gas"] / rho_m**2
            )
        elif "gas" in pair:
            other = second if first == "gas" else first
            terms[pair]["diffuse_halo"] = (
                pk_lin * diffuse * H[other] / rho_m**2
            )

    total = sum(
        pk if first == second else 2 * pk
        for (first, second), pk in components.items()
    )

    u_dmo = M * y_dmo

    dmo = (
        integrate(u_dmo**2)
        + pk_lin * integrate(u_dmo, bias=True)**2
    ) / rho_m**2

    return total, dmo, components, bd, terms


@pytest.mark.parametrize("a", [0.25, 1.0])
@pytest.mark.parametrize("bd, p0, theta", [
    (None, 1.0, 0.0),
    (0.85, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (None, 1.2, -0.1),
])
def test_independent_spectra(a, bd, p0, theta):
    """Tests that the spectra agree with independent numerical integrals."""
    cosmo = ccl.CosmologyVanillaLCDM(
        transfer_function="eisenstein_hu",
    )

    k = np.array([1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0])

    model = BaryonHaloModel(
        b_d=bd,
        p0=p0,
        theta=theta,
    )

    total, dmo, components, bias, terms = _reference_spectra(
        cosmo, k, a, bd=bd, p0=p0, theta=theta,
    )

    np.testing.assert_allclose(
        model.pk_total(cosmo, k, a),
        total, rtol=1e-8, atol=0,
    )

    np.testing.assert_allclose(
        model.pk_total_dmo(cosmo, k, a),
        dmo, rtol=1e-8, atol=0,
    )

    np.testing.assert_allclose(
        model.boost(cosmo, k, a),
        total / dmo, rtol=1e-8, atol=0,
    )

    np.testing.assert_allclose(
        model.diffuse_bias(cosmo, a),
        bias, rtol=1e-8, atol=0,
    )

    separated = model.pk_components(
        cosmo, k, a, separate_terms=True,
    )

    for pair, expected_terms in terms.items():
        for name, expected in expected_terms.items():
            np.testing.assert_allclose(
                separated[pair][name],
                expected,
                rtol=1e-8,
                atol=0,
                err_msg=f"{pair}: {name}",
            )

    actual = model.pk_components(cosmo, k, a)

    for pair, expected in components.items():
        np.testing.assert_allclose(
            actual[pair], expected,
            rtol=1e-8, atol=0,
        )


@pytest.mark.parametrize("a", [0.25, 1.0])
def test_massive_neutrino_spectra(a):
    """Tests that spectra agree with the reference for massive neutrinos."""
    cosmo = ccl.CosmologyVanillaLCDM(
        m_nu=0.06,
        transfer_function="boltzmann_camb",
    )

    model = BaryonHaloModel()
    k = np.array([1e-4, 1e-2, 0.1, 1, 10, 100])

    total, dmo, components, bd, terms = _reference_spectra(
        cosmo, k, a,
    )

    np.testing.assert_allclose(
        model.pk_total(cosmo, k, a), total, rtol=1e-8, atol=0,
    )
    np.testing.assert_allclose(
        model.pk_total_dmo(cosmo, k, a), dmo, rtol=1e-8, atol=0,
    )
    np.testing.assert_allclose(
        model.boost(cosmo, k, a), total / dmo, rtol=1e-8, atol=0,
    )
    np.testing.assert_allclose(
        model.diffuse_bias(cosmo, a), bd, rtol=1e-8, atol=0,
    )

    separated = model.pk_components(
        cosmo, k, a, separate_terms=True,
    )

    for pair, expected_terms in terms.items():
        for name, expected in expected_terms.items():
            np.testing.assert_allclose(
                separated[pair][name],
                expected,
                rtol=1e-8,
                atol=0,
                err_msg=f"{pair}: {name}",
            )

    actual = model.pk_components(cosmo, k, a)

    for pair, expected in components.items():
        np.testing.assert_allclose(
            actual[pair], expected, rtol=1e-8, atol=0,
        )
