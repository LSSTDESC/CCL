"""Baryonic corrections following `Fedeli (2014)
<https://arxiv.org/abs/1401.2997>`_.
"""

from __future__ import annotations

__all__ = ("BaryonsFedeli14",)

from numbers import Integral
from typing import TYPE_CHECKING, Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyccl import Pk2D
from pyccl.baryons.baryons_base import Baryons


if TYPE_CHECKING:
    from pyccl.cosmology import Cosmology
    from pyccl.halos import HMCalculator
    from pyccl.halos.concentration import Concentration
    from pyccl.baryons.fedeli14_bhm.baryon_halo_model import BaryonHaloModel


class BaryonsFedeli14(Baryons):
    r"""Baryonic correction following Fedeli (2014).

    The implementation follows `Fedeli (2014)
    <https://arxiv.org/abs/1401.2997>`_.

    The correction is the ratio of baryonic to dark matter only
    halo model power spectra,

    .. math::
        f_{\rm Fedeli14}(k,a) = \frac{P_{\rm bary}(k,a)}{P_{\rm DMO}(k,a)}.

    The model includes dark matter, bound gas, stars and diffuse
    gas. By default, the diffuse gas bias enforces unity large
    scale two halo matter bias, extending the original prescription.

    The correction transitions smoothly to unity at high redshift.
    This transition is phenomenological and does not describe
    the physical evolution of the baryonic components.

    Massive neutrinos are included in the total matter density
    without modelling their clustering separately.

    Args:
        hmc: :class:`~pyccl.halos.halo_model.HMCalculator` object.
            If unspecified, uses the underlying halo model default.
        concentration: Reference dark matter only
            :class:`~pyccl.halos.concentration.Concentration` relation.
            If unspecified, uses the underlying halo model default.
        p0: Concentration modification amplitude.
        theta: Mass dependence of the concentration modification.
        beta: Gas profile slope.
        r_c: Gas core radius in units of the halo radius.
        alpha: Stellar profile shape parameter.
        r_t: Stellar scale radius in units of the halo radius.
        b_d: Diffuse gas bias. If ``None``, enforce unity large
            scale two halo matter bias.
        rho_star: Comoving stellar density in
            :math:`M_\odot\,\mathrm{Mpc}^{-3}`, or a function of
            scale factor returning the density in the same units.
            If unspecified, uses the mass fraction model default.
            The default constant density is illustrative and unsuitable
            for extrapolation to high redshift.
        m0_star: Stellar pivot mass in :math:`M_\odot`.
            If unspecified, uses the mass fraction model default.
        sigma_star: Stellar fraction width in logarithmic mass.
        m0_gas: Minimum bound gas halo mass in :math:`M_\odot`.
            If unspecified, uses the mass fraction model default.
        sigma_gas: Gas fraction width in logarithmic mass.
        a_off: Scale factor below which the correction is unity.
        a_on: Scale factor above which the full correction applies.
            Set both transition limits to ``None`` to disable it.
        n_k: Number of logarithmic wavenumber samples.
            If ``None``, retain the original power spectrum grid.
        n_a: Number of scale factor samples before including
            transition boundaries. If ``None``, retain the
            original scale factor grid. The original grid is also
            retained if the transition is narrower than the reduced
            grid spacing or the reduced grid offers no size reduction.

    See :class:`BaryonHaloModel` and :func:`mass_fractions`
    for the underlying model defaults.

    Reducing the sampling resolution may affect interpolation
    accuracy. The corrected power spectrum may also deviate
    slightly from unity correction between high redshift grid nodes.

    Raises:
        ValueError: If the underlying halo model parameters are invalid,
            only one transition limit is specified, the transition limits
            do not satisfy ``0 < a_off < a_on <= 1``, or either sampling
            resolution is neither ``None`` nor an integer of at least four.
    """

    name = "Fedeli14"

    __repr_attrs__ = __eq_attrs__ = (
        "hmc", "concentration", "p0", "theta",
        "beta", "r_c", "alpha", "r_t", "b_d",
        "rho_star", "m0_star", "sigma_star",
        "m0_gas", "sigma_gas", "a_off", "a_on",
        "n_k", "n_a",
    )

    def __init__(
        self,
        *,
        hmc: HMCalculator | None = None,
        concentration: Concentration | None = None,
        p0: float = 1.0,
        theta: float = 0.0,
        beta: float = 2/3,
        r_c: float = 0.05,
        alpha: float = 1.0,
        r_t: float = 0.03,
        b_d: float | None = None,
        rho_star: float | Callable[[float], float] | None = None,
        m0_star: float | None = None,
        sigma_star: float = 1.2,
        m0_gas: float | None = None,
        sigma_gas: float = 3.0,
        a_off: float | None = 0.2,
        a_on: float | None = 0.5,
        n_k: int | np.integer | None = 128,
        n_a: int | np.integer | None = None,
    ) -> None:
        """Initialize the Fedeli baryonic correction model."""
        self.hmc = hmc
        self.concentration = concentration
        self.p0 = p0
        self.theta = theta
        self.beta = beta
        self.r_c = r_c
        self.alpha = alpha
        self.r_t = r_t
        self.b_d = b_d
        self.rho_star = rho_star
        self.m0_star = m0_star
        self.sigma_star = sigma_star
        self.m0_gas = m0_gas
        self.sigma_gas = sigma_gas

        if (a_off is None) != (a_on is None):
            raise ValueError("Specify both transition limits or neither.")

        if a_off is not None and not (
            np.isfinite(a_off) and np.isfinite(a_on)
            and 0 < a_off < a_on <= 1
        ):
            raise ValueError("Require 0 < a_off < a_on <= 1.")

        self.a_off = a_off
        self.a_on = a_on

        for name, value in (("n_k", n_k), ("n_a", n_a)):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 4
            ):
                raise ValueError(
                    f"{name} must be None or an integer >= 4. "
                    f"Got {value}."
                )

        self.n_k = None if n_k is None else int(n_k)
        self.n_a = None if n_a is None else int(n_a)

        self._model = self._make_model()

    def _make_model(self) -> BaryonHaloModel:
        """Construct the underlying baryonic halo model."""
        # Defer the import to avoid circular dependencies.
        from pyccl.baryons.fedeli14_bhm.baryon_halo_model import (
            BaryonHaloModel,
        )

        return BaryonHaloModel(
            hmc=self.hmc,
            concentration=self.concentration,
            p0=self.p0,
            theta=self.theta,
            beta=self.beta,
            r_c=self.r_c,
            alpha=self.alpha,
            r_t=self.r_t,
            b_d=self.b_d,
            mass_fraction_kwargs={
                "rho_star": self.rho_star,
                "m0_star": self.m0_star,
                "sigma_star": self.sigma_star,
                "m0_gas": self.m0_gas,
                "sigma_gas": self.sigma_gas,
            },
        )

    def boost_factor(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: ArrayLike,
    ) -> NDArray[np.float64]:
        r"""Return the baryonic correction factor.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            k: Positive comoving wavenumbers in
                :math:`\mathrm{Mpc}^{-1}`.
            a: Positive cosmic scale factors of the FLRW metric.

        Returns:
            Dimensionless correction with shape ``(n_a, n_k)``.
            Axes corresponding to scalar inputs are removed.

        Raises:
            ValueError: If wavenumbers or scale factors are not
                positive and finite.
        """
        a_use = np.atleast_1d(a)
        k_use = np.atleast_1d(k)

        if np.any(~np.isfinite(a_use)) or np.any(a_use <= 0):
            raise ValueError("Scale factors must be positive and finite.")

        if np.any(~np.isfinite(k_use)) or np.any(k_use <= 0):
            raise ValueError("Wavenumbers must be positive and finite.")

        boost = np.ones((a_use.size, k_use.size))

        for i, ai in enumerate(a_use):
            if self.a_off is not None and ai <= self.a_off:
                continue

            raw = self._model.boost(cosmo, k_use, ai)

            if self.a_on is not None and ai < self.a_on:
                x = (ai - self.a_off) / (self.a_on - self.a_off)
                weight = x**3 * (10 - 15*x + 6*x**2)
                raw = 1 + weight * (raw - 1)

            boost[i] = raw

        if np.ndim(k) == 0:
            boost = np.squeeze(boost, axis=-1)
        if np.ndim(a) == 0:
            boost = np.squeeze(boost, axis=0)

        return boost

    def update_parameters(
        self,
        **kwargs: (
            HMCalculator | Concentration | float | int
            | np.integer | Callable[[float], float] | None
        ),
    ) -> None:
        """Update the baryonic model parameters.

        Unspecified parameters retain their current values.

        Args:
            **kwargs: Model parameter names and their new values.

        Raises:
            TypeError: If an unknown parameter is supplied.
            ValueError: If the updated parameters are invalid.
        """
        params = {
            name: getattr(self, name)
            for name in self.__eq_attrs__
        }

        unknown = kwargs.keys() - params.keys()
        if unknown:
            raise TypeError(f"Unknown parameters: {sorted(unknown)}")

        params.update(kwargs)
        updated = type(self)(**params)

        for name in params:
            setattr(self, name, getattr(updated, name))

        self._model = updated._model

    def _include_baryonic_effects(
        self, cosmo: Cosmology, pk: Pk2D,
    ) -> Pk2D:
        """Apply the baryonic correction to a power spectrum."""
        a_arr, lk_arr, pk_arr = pk.get_spline_arrays()
        lk_sample = lk_arr
        a_sample = a_arr

        if self.n_k is not None and self.n_k < lk_arr.size:
            lk_sample = np.linspace(
                lk_arr[0], lk_arr[-1], self.n_k,
            )

        if self.n_a is not None and self.n_a < a_arr.size:
            a_sample = np.linspace(
                a_arr[0], a_arr[-1], self.n_a,
            )

            if self.a_off is not None:
                spacing = a_sample[1] - a_sample[0]
                tolerance = 1e-8

                if self.a_on - self.a_off < spacing:
                    # Retain the original grid for narrow transitions.
                    a_sample = a_arr
                else:
                    boundaries = [
                        ai for ai in (self.a_off, self.a_on)
                        if a_arr[0] + tolerance < ai
                        < a_arr[-1] - tolerance
                    ]

                    # Avoid nearly coincident spline knots.
                    interior = a_sample[1:-1]
                    for boundary in boundaries:
                        interior = interior[
                            np.abs(interior - boundary) > tolerance
                        ]

                    a_sample = np.unique(np.concatenate([
                        a_sample[:1], interior, boundaries,
                        a_sample[-1:],
                    ]))

            if a_sample.size >= a_arr.size:
                a_sample = a_arr

        boost = self.boost_factor(
            cosmo, np.exp(lk_sample), a_sample,
        )

        if (
            not np.array_equal(lk_sample, lk_arr)
            or not np.array_equal(a_sample, a_arr)
        ):
            interpolator = Pk2D(
                a_arr=a_sample,
                lk_arr=lk_sample,
                pk_arr=np.log(boost),
                is_logp=True,
            )

            boost = interpolator(np.exp(lk_arr), a_arr, cosmo)

        if self.a_off is not None:
            boost[a_arr <= self.a_off] = 1.0

        pk_arr = pk_arr * boost

        if pk.psp.is_log:
            np.log(pk_arr, out=pk_arr)

        return Pk2D(
            a_arr=a_arr,
            lk_arr=lk_arr,
            pk_arr=pk_arr,
            is_logp=pk.psp.is_log,
            extrap_order_lok=pk.extrap_order_lok,
            extrap_order_hik=pk.extrap_order_hik,
        )
