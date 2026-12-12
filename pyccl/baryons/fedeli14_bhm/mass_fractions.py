"""Halo mass fractions following Fedeli (2014)."""

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf

from ... import physical_constants as const
from ...cosmology import Cosmology
from ...halos.halo_model import HMCalculator


MassFraction = Callable[[ArrayLike], np.float64 | NDArray[np.float64]]


def mass_fractions(
    cosmo: Cosmology,
    a: float,
    hmc: HMCalculator,
    *,
    rho_star: float | Callable[[float], float] | None = None,
    m0_star: float | None = None,
    sigma_star: float = 1.2,
    m0_gas: float | None = None,
    sigma_gas: float = 3.0,
) -> tuple[MassFraction, MassFraction, MassFraction]:
    r"""Compute halo mass fractions following `Fedeli (2014)
    <https://arxiv.org/abs/1401.2997>`_ (Eqs. 3.1--3.3).

    Fractions refer to equivalent dark matter only halo masses and
    need not sum to unity. The gas fraction excludes diffuse gas.
    The stellar fraction is normalized to the comoving cosmic
    stellar density.

    Args:
        cosmo: Cosmology object.
        a: Scale factor.
        hmc: Halo model calculator.
        rho_star: Comoving stellar density in
            :math:`M_\odot\,\mathrm{Mpc}^{-3}`, or a function of
            scale factor. Defaults to
            :math:`7\times10^8 h^2 M_\odot\,\mathrm{Mpc}^{-3}`.
            This constant density is illustrative and unsuitable
            for extrapolation to high redshift.
        m0_star: Stellar pivot mass in :math:`M_\odot`.
            Defaults to :math:`5\times10^{12}h^{-1}M_\odot`.
        sigma_star: Stellar fraction width in
            :math:`\log_{10}(M/M_{0,\star})`.
        m0_gas: Minimum bound gas halo mass in :math:`M_\odot`.
            Defaults to :math:`10^{12}h^{-1}M_\odot`.
        sigma_gas: Gas fraction width in
            :math:`\log_{10}(M/M_{0,\mathrm{g}})`.

    Returns:
        Bound gas, stellar and dark matter mass fraction functions,
        respectively, accepting scalar or array masses in
        :math:`M_\odot`.

    Raises:
        ValueError: If parameters or stellar normalization are invalid.
    """
    if not np.isfinite(a) or a <= 0:
        raise ValueError("a must be positive and finite.")

    h = cosmo["h"]
    f_b = cosmo["Omega_b"] / cosmo["Omega_m"]

    rho_star = 7e8 * h ** 2 if rho_star is None else rho_star
    if callable(rho_star):
        rho_star = rho_star(a)
    m0_star = 5e12 / h if m0_star is None else m0_star
    m0_gas = 1e12 / h if m0_gas is None else m0_gas

    params = [m0_star, m0_gas, sigma_star, sigma_gas]
    if not np.all(np.isfinite(params)) or np.any(np.array(params) <= 0):
        raise ValueError("Mass scales and widths must be positive and finite.")
    if not np.isfinite(rho_star) or rho_star < 0:
        raise ValueError("rho_star must be non-negative and finite.")

    rho_b = const.RHO_CRITICAL * cosmo["Omega_b"] * h**2
    if rho_star > rho_b:
        raise ValueError("Stellar density cannot exceed baryon density.")

    def validate_mass(M: ArrayLike) -> NDArray[np.float64]:
        """Validate positive and finite halo masses."""
        M = np.asarray(M, dtype=float)
        if np.any(~np.isfinite(M)) or np.any(M <= 0):
            raise ValueError("Halo masses must be positive and finite.")
        return M

    def stellar_shape(
        M: NDArray[np.float64],
    ) -> np.float64 | NDArray[np.float64]:
        """Return the unnormalized stellar mass fraction."""
        return np.exp(-0.5 * (np.log10(M / m0_star) / sigma_star)**2)

    if rho_star == 0:
        amplitude = 0.0
    else:
        integral = hmc.integrate_over_massfunc(
            lambda M: M * stellar_shape(M), cosmo, a,
        )

        if not np.isfinite(integral) or integral <= 0:
            raise ValueError("Invalid stellar normalization integral.")

        amplitude = rho_star / integral

    def f_gas(M: ArrayLike) -> np.float64 | NDArray[np.float64]:
        """Return the bound gas mass fraction."""
        M = validate_mass(M)
        return f_b * np.maximum(
            erf(np.log10(M / m0_gas) / sigma_gas), 0.0
        )

    def f_star(M: ArrayLike) -> np.float64 | NDArray[np.float64]:
        """Return the stellar mass fraction."""
        return amplitude * stellar_shape(validate_mass(M))

    def f_dm(M: ArrayLike) -> NDArray[np.float64]:
        """Return the dark matter mass fraction."""
        return np.full_like(validate_mass(M), 1 - f_b)

    return f_gas, f_star, f_dm
