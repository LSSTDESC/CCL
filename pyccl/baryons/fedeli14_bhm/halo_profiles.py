"""Halo density profiles following
`Fedeli (2014) <https://arxiv.org/abs/1401.2997>`_.
"""

from typing import Callable

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import gamma, gammainc, hyp2f1, roots_legendre

from pyccl.cosmology import Cosmology
from pyccl.halos.massdef import MassDef
from pyccl.halos.profiles import HaloProfile
from pyccl.baryons.fedeli14_bhm.mass_fractions import MassFraction
from pyccl.baryons.fedeli14_bhm._validation import _validate_scalar


@lru_cache(maxsize=7)
def _quadrature_rule(
    n: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return cached Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = roots_legendre(n)
    x = (x + 1) / 2
    w = w / 2

    x.setflags(write=False)
    w.setflags(write=False)

    return x, w


def _adaptive_fourier_integral(
    q: float,
    amplitude: Callable[[ArrayLike], float | NDArray[np.float64]],
    norm: float,
    scale: float,
) -> float:
    """Evaluate a normalized spherical Fourier transform adaptively.

    Radial integration intervals resolve the characteristic density
    scale. Oscillatory quadrature resolves the sine kernel at large
    wavenumbers.

    Args:
        q: Dimensionless wavenumber.
        amplitude: Radial density shape weighted by one power of radius.
        norm: Integral of the radially weighted density shape.
        scale: Characteristic radius relative to the halo radius.

    Returns:
        Normalized Fourier profile.

    Raises:
        RuntimeError: If numerical integration fails to converge.
    """
    q = abs(q)

    if q == 0:
        return 1.0

    edges = [0.0]
    edge = min(scale, 1.0)

    while edge < 1.0:
        edges.append(edge)
        edge *= 10

    edges.append(1.0)

    total = 0.0
    error = 0.0
    epsabs = 1e-12 / (len(edges) - 1)

    for lo, hi in zip(edges[:-1], edges[1:]):
        if q < 1:
            result = quad(
                lambda x: x * amplitude(x) * np.sinc(q * x / np.pi),
                lo, hi,
                epsabs=epsabs * norm,
                epsrel=1e-10,
                full_output=True,
            )
            normalization = norm
        else:
            result = quad(
                amplitude,
                lo, hi,
                weight="sin",
                wvar=q,
                epsabs=epsabs * q * norm,
                epsrel=1e-10,
                full_output=True,
            )
            normalization = q * norm

        if len(result) != 3:
            raise RuntimeError("Adaptive Fourier integration failed.")

        total += result[0] / normalization
        error += abs(result[1]) / normalization

    if (
        not np.isfinite(total)
        or not np.isfinite(error)
        or error > 1e-9
    ):
        raise RuntimeError("Adaptive Fourier integration did not converge.")

    return total


def _fourier_integral(
    q: ArrayLike,
    amplitude: Callable[[ArrayLike], float | NDArray[np.float64]],
    norm: float | np.float64,
    scale: float,
) -> NDArray[np.float64]:
    r"""Evaluate a normalized spherical Fourier integral.

    .. math::
        y(q) =
        \frac{\int_0^1 \mathrm{d}x\,s(x)j_0(qx)}
        {\int_0^1 \mathrm{d}x\,s(x)}.

    The integral is evaluated using Gauss-Legendre quadrature
    with progressively increasing order from 64 to 4096 nodes.
    Each order must recover the analytical normalization before
    the Fourier integral is evaluated. Individual wavenumbers
    are accepted when successive estimates agree within the
    numerical tolerances and satisfy the resolution criterion
    :math:`|q| \leq 2n`, where :math:`n` is the quadrature order.
    This heuristic criterion guards against insufficient
    resolution of the oscillatory kernel. Unresolved integrals
    are evaluated using adaptive quadrature over radial intervals
    that resolve the characteristic density scale.

    Args:
        q: Dimensionless wavenumbers :math:`q=kR_\Delta`.
        amplitude: Dimensionless density profile weighted by one
            power of radius, :math:`s(x)/x`.
        norm: Analytical normalization integral of :math:`s(x)`.
        scale: Characteristic radius relative to the halo radius.

    Returns:
        Dimensionless Fourier profile with the shape of ``q``.

    Raises:
        ValueError: If wavenumbers are not finite.
        RuntimeError: If normalization or convergence fails.
    """
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid Fedeli profile normalization.")

    q = np.asarray(q, dtype=float)

    if not np.all(np.isfinite(q)):
        raise ValueError("Fourier wavenumbers must be finite.")

    qflat = q.ravel()

    result = np.empty_like(qflat)
    previous = np.full_like(qflat, np.nan)
    pending = np.flatnonzero(np.abs(qflat) <= 8192)
    adaptive = np.flatnonzero(np.abs(qflat) > 8192)

    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        if pending.size == 0:
            break
        x, w = _quadrature_rule(n)
        weights = w * x * amplitude(x) / norm

        # Verify the analytical normalization before integration.
        if not np.isclose(
            np.sum(weights), 1.0, rtol=1e-8, atol=0,
        ):
            continue

        # Evaluate in batches to limit memory usage.
        for i in range(0, pending.size, 256):
            idx = pending[i:i + 256]
            result[idx] = np.sinc(
                qflat[idx, None] * x[None, :] / np.pi
            ) @ weights

        # Guard against undersampling of the oscillatory kernel.
        resolved = np.abs(qflat[pending]) <= 2 * n

        # Compare successive valid quadrature estimates.
        converged = np.isclose(
            result[pending], previous[pending],
            rtol=1e-7, atol=1e-9,
        )

        # Retain wavenumbers requiring further refinement.
        pending = pending[~(resolved & converged)]

        previous[pending] = result[pending]

    # Evaluate unresolved integrals using adaptive quadrature.
    for idx in np.concatenate((adaptive, pending)):
        result[idx] = _adaptive_fourier_integral(
            qflat[idx], amplitude, norm, scale,
        )

    return result.reshape(q.shape)


class GasHaloProfile(HaloProfile):
    r"""Gas density profile.

    Implements Eq. (4.8) from Fedeli (2014).

    .. math::
        \rho_{\rm g}(r) =
        \frac{\rho_0}{[1+(r/R_c)^2]^{3\beta/2}},

    where :math:`R_c=r_c R_\Delta` is the comoving core radius.
    The profile is truncated at the comoving halo radius
    :math:`R_\Delta` and normalized to the bound gas mass
    :math:`M f_{\rm g}(M)`.

    The real space profile has units of
    :math:`M_\odot\,\mathrm{Mpc}^{-3}` and the Fourier profile
    has units of :math:`M_\odot`.

    Args:
        mass_def: Halo mass definition.
        f_gas: Bound gas mass fraction as a function of equivalent
            dark matter only halo mass in :math:`M_\odot`.
            Must support array inputs and outputs.
        beta: Gas profile slope parameter.
        r_c: Core radius in units of the halo radius.

    Raises:
        TypeError: If the mass fraction is not callable.
        ValueError: If profile parameters are not positive,
            finite real scalars.
    """

    __repr_attrs__ = __eq_attrs__ = (
        "mass_def", "f_gas", "beta", "r_c", "precision_fftlog",
    )

    def __init__(
        self,
        *,
        mass_def: MassDef | str,
        f_gas: MassFraction,
        beta: float = 2/3,
        r_c: float = 0.05,
    ) -> None:
        """Initialize the gas density profile."""
        if not callable(f_gas):
            raise TypeError("f_gas must be callable.")
        beta = _validate_scalar(beta, "beta")
        if beta <= 0:
            raise ValueError(
                f"beta must be positive. Got {beta}."
            )
        r_c = _validate_scalar(r_c, "r_c")
        if r_c <= 0:
            raise ValueError(
                f"r_c must be positive. Got {r_c}."
            )

        self.f_gas = f_gas
        self.beta = beta
        self.r_c = r_c

        super().__init__(mass_def=mass_def)

    def _normalization(self) -> np.float64:
        """Return the dimensionless gas normalization integral."""
        return hyp2f1(
            1.5, 1.5 * self.beta, 2.5, -1 / self.r_c**2
        ) / 3

    def _real(
        self,
        cosmo: Cosmology,
        r: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the comoving gas density profile."""
        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a) / a
        x = r_use[None, :] / R[:, None]

        integral = self._normalization()

        norm = M_use * self.f_gas(M_use) / (
            4 * np.pi * R**3 * integral
        )

        prof = norm[:, None] * (
            1 + (x / self.r_c)**2
        )**(-1.5 * self.beta)

        prof[x > 1] = 0

        if np.ndim(r) == 0:
            prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0:
            prof = np.squeeze(prof, axis=0)

        return prof

    def _fourier(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the Fourier transform of the bound gas profile."""
        k_use = np.atleast_1d(k)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a) / a
        q = R[:, None] * k_use[None, :]

        def amplitude(x: ArrayLike) -> float | NDArray[np.float64]:
            """Return the gas sine transform amplitude."""
            return x * (1 + (x / self.r_c)**2)**(-1.5 * self.beta)

        component_mass = M_use * self.f_gas(M_use)
        active = component_mass != 0
        prof = np.zeros_like(q)

        if np.any(active):
            prof[active] = (
                _fourier_integral(
                    q[active], amplitude,
                    self._normalization(), self.r_c,
                )
                * component_mass[active, None]
            )

        if np.ndim(k) == 0:
            prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0:
            prof = np.squeeze(prof, axis=0)

        return prof


class StellarHaloProfile(HaloProfile):
    r"""Stellar density profile.

    Implements Eq. (4.11) from Fedeli (2014).

    .. math::
        \rho_\star(r) =
        \frac{\rho_t}{r/R_t}
        \exp\left[-(r/R_t)^\alpha\right],

    where :math:`R_t=r_t R_\Delta` is the comoving stellar scale
    radius. The profile is truncated at the comoving halo radius
    :math:`R_\Delta` and normalized to the stellar mass
    :math:`M f_\star(M)`.

    The real space profile has units of
    :math:`M_\odot\,\mathrm{Mpc}^{-3}` and the Fourier profile
    has units of :math:`M_\odot`.

    Args:
        mass_def: Halo mass definition.
        f_star: Stellar mass fraction as a function of equivalent
            dark matter only halo mass in :math:`M_\odot`.
            Must support array inputs and outputs.
        r_t: Stellar scale radius in units of the halo radius.
        alpha: Exponential shape parameter.

    Raises:
        TypeError: If the mass fraction is not callable.
        ValueError: If profile parameters are not positive,
            finite real scalars.
    """

    __repr_attrs__ = __eq_attrs__ = (
        "mass_def", "f_star", "r_t", "alpha", "precision_fftlog",
    )

    def __init__(
        self,
        *,
        mass_def: MassDef | str,
        f_star: MassFraction,
        r_t: float = 0.03,
        alpha: float = 1.0,
    ) -> None:
        """Initialize the stellar density profile."""
        if not callable(f_star):
            raise TypeError("f_star must be callable.")
        r_t = _validate_scalar(r_t, "r_t")
        if r_t <= 0:
            raise ValueError(
                f"r_t must be positive. Got {r_t}."
            )
        alpha = _validate_scalar(alpha, "alpha")
        if alpha <= 0:
            raise ValueError(
                f"alpha must be positive. Got {alpha}."
            )

        self.f_star = f_star
        self.r_t = r_t
        self.alpha = alpha

        super().__init__(mass_def=mass_def)

    def _normalization(self) -> np.float64:
        """Return the dimensionless stellar normalization integral."""
        return (
            self.r_t**2
            * gamma(2 / self.alpha)
            * gammainc(2 / self.alpha, self.r_t**(-self.alpha))
            / self.alpha
        )

    def _real(
        self,
        cosmo: Cosmology,
        r: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the comoving stellar density profile."""
        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a) / a
        x = r_use[None, :] / R[:, None]

        norm = M_use * self.f_star(M_use) / (
            4 * np.pi * R**3 * self._normalization()
        )

        numerator = norm[:, None] * np.exp(
            -(x / self.r_t)**self.alpha
        )

        prof = np.divide(
            numerator, x,
            out=np.zeros_like(numerator),
            where=x != 0,
        )

        prof[(x == 0) & (norm[:, None] > 0)] = np.inf
        prof[x > 1] = 0

        if np.ndim(r) == 0:
            prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0:
            prof = np.squeeze(prof, axis=0)

        return prof

    def _fourier(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the Fourier transform of the stellar profile."""
        k_use = np.atleast_1d(k)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a) / a
        q = R[:, None] * k_use[None, :]

        component_mass = M_use * self.f_star(M_use)
        active = component_mass != 0
        prof = np.zeros_like(q)
        q_active = q[active]

        # Exact Fourier transform of the truncated exponential profile.
        if np.any(active) and self.alpha == 1:
            lam = 1 / self.r_t
            norm = gammainc(2, lam)
            q2 = q_active**2

            # Avoid cancellation in 1 - sinc(q) at small q.
            sinc_diff = np.where(
                np.abs(q_active) < 1e-2,
                q2 * (1/6 - q2/120 + q2**2/5040),
                1 - np.sinc(q_active / np.pi),
            )

            numerator = norm + np.exp(-lam) * (
                2 * np.sin(q_active / 2)**2 + lam * sinc_diff
            )

            prof[active] = numerator / (
                (1 + (q_active * self.r_t)**2) * norm
            )
        elif np.any(active):
            def amplitude(
                x: ArrayLike,
            ) -> float | NDArray[np.float64]:
                """Return the stellar sine transform amplitude."""
                return np.exp(-(x / self.r_t)**self.alpha)

            prof[active] = _fourier_integral(
                q_active, amplitude,
                self._normalization(), self.r_t,
            )

        prof *= component_mass[:, None]

        if np.ndim(k) == 0:
            prof = np.squeeze(prof, axis=-1)
        if np.ndim(M) == 0:
            prof = np.squeeze(prof, axis=0)

        return prof
