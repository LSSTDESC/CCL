"""Halo mass fractions.

Following `Fedeli (2014) <https://arxiv.org/abs/1401.2997>`_
(Eqs. 3.1--3.3).
"""

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf

from pyccl import physical_constants as const
from pyccl.cosmology import Cosmology
from pyccl.halos.halo_model import HMCalculator
from pyccl.baryons.fedeli14_bhm._validation import _validate_scalar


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
    r"""Compute halo mass fractions.

    Fractions refer to equivalent dark matter only halo masses and
    need not sum to unity. The gas fraction excludes diffuse gas.
    The stellar fraction is normalized to the comoving cosmic
    stellar density following Eqs. (2.4) and (3.3) of Fedeli (2014).
    The numerical integration uses the mass grid and unresolved
    low mass correction of the CCL halo model calculator.
    The normalization can therefore depend on the lower mass
    integration bound, particularly for broad stellar mass fraction
    distributions and at high redshift. Users should check mass
    bound stability for their chosen model parameters.

    Args:
        cosmo: :class:`~pyccl.cosmology.Cosmology` object.
        a: Cosmic scale factor of the FLRW metric.
        hmc: Halo model calculator.
        rho_star: Comoving stellar density in
            :math:`M_\odot\,\mathrm{Mpc}^{-3}`. Can be given
            as a function of scale factor. Will be set to
            :math:`7\times10^8 h^2 M_\odot\,\mathrm{Mpc}^{-3}`
            if not specified.
            This constant density is illustrative and unsuitable
            for extrapolation to high redshift.
        m0_star: Stellar pivot mass in :math:`M_\odot`.
            Will be set to :math:`5\times10^{12}h^{-1}M_\odot`
            if unspecified.
        sigma_star: Stellar fraction width in
            :math:`\log_{10}(M/M_{0,\star})`.
        m0_gas: Minimum bound gas halo mass in :math:`M_\odot`.
            Will be set to :math:`10^{12}h^{-1}M_\odot`
            if unspecified.
        sigma_gas: Gas fraction width in
            :math:`\log_{10}(M/M_{0,\mathrm{g}})`.

    Returns:
        Tuple containing the bound gas, stellar and dark matter
        mass fraction functions, respectively, accepting scalar
        or array masses in
        :math:`M_\odot`.

    Raises:
        ValueError: If model parameters are not finite real scalars,
            the scale factor, mass scales or widths are non-positive,
            the stellar density is
            negative, non-finite or exceeds the baryon density,
            or the stellar normalization integral is non-positive
            or non-finite. The returned functions also raise
            ValueError for non-positive or non-finite halo masses.
    """
    a = _validate_scalar(a, "a")
    if a <= 0:
        raise ValueError(f"a must be positive. Got {a}.")

    h = cosmo["h"]
    f_b = cosmo["Omega_b"] / cosmo["Omega_m"]

    rho_star = 7e8 * h ** 2 if rho_star is None else rho_star
    if callable(rho_star):
        rho_star = rho_star(a)
    m0_star = 5e12 / h if m0_star is None else m0_star
    m0_gas = 1e12 / h if m0_gas is None else m0_gas

    m0_star = _validate_scalar(m0_star, "m0_star")
    m0_gas = _validate_scalar(m0_gas, "m0_gas")
    sigma_star = _validate_scalar(sigma_star, "sigma_star")
    sigma_gas = _validate_scalar(sigma_gas, "sigma_gas")
    rho_star = _validate_scalar(rho_star, "rho_star")

    params = {
        "m0_star": m0_star,
        "m0_gas": m0_gas,
        "sigma_star": sigma_star,
        "sigma_gas": sigma_gas,
    }
    for name, value in params.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive. Got {value}.")

    if rho_star < 0:
        raise ValueError(
            f"rho_star must be non-negative. Got {rho_star}."
        )

    rho_b = const.RHO_CRITICAL * cosmo["Omega_b"] * h**2
    if rho_star > rho_b:
        raise ValueError(
            "Stellar density cannot exceed baryon density. "
            f"rho_star = {rho_star}, rho_b = {rho_b}."
        )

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

    def f_dm(M: ArrayLike) -> np.float64 | NDArray[np.float64]:
        """Return the dark matter mass fraction."""
        M = validate_mass(M)
        if M.ndim == 0:
            return np.float64(1 - f_b)
        return np.full_like(M, 1 - f_b)

    return f_gas, f_star, f_dm
