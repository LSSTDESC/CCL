"""HMCode 2020 baryonic feedback model."""

__all__ = ("BaryonsMead20",)

import numpy as np

from ..cosmology import Cosmology
from ..pk2d import Pk2D
from .baryons_base import Baryons


class BaryonsMead20(Baryons):
    """Baryonic feedback model of
    `Mead et al. (2021) <https://arxiv.org/abs/2009.01858>`_,
    using HMCode 2020 through CAMB.

    The multiplicative correction is the ratio of the HMCode
    feedback and dark-matter-only nonlinear matter power spectra,
    computed using identical cosmological and numerical parameters.

    Applying this correction to a different dark-matter-only
    prescription constitutes a multiplicative approximation.
    The input power spectrum must not already include baryonic feedback.

    Args:
        HMCode_logT_AGN (:obj:`float`): Base-10 logarithm of the AGN
            feedback temperature in Kelvin. Defaults to 7.8.
        k_out_of_range (:obj:`str`): Behaviour outside the internal
            CAMB wavenumber grid. Either 'raise' (default) or
            'constant', which extends the boost using its boundary
            values. The latter is an extrapolation prescription,
            not a calibrated HMCode prediction.
    """
    name = "Mead20"
    __repr_attrs__ = __eq_attrs__ = (
        "HMCode_logT_AGN", "k_out_of_range")

    def __init__(self, HMCode_logT_AGN=7.8, k_out_of_range="raise"):
        if k_out_of_range not in ("raise", "constant"):
            raise ValueError(
                f"Invalid k_out_of_range={k_out_of_range!r}. "
                "Choose 'raise' or 'constant'."
            )

        self.HMCode_logT_AGN = HMCode_logT_AGN
        self.k_out_of_range = k_out_of_range

    def _make_cosmology(self, cosmo, feedback):
        """Construct a matched CAMB cosmology without attached baryons."""

        kwargs = cosmo.to_dict()
        extra = dict(kwargs.get("extra_parameters") or {})
        camb = dict(extra.get("camb") or {})

        camb["halofit_version"] = (
            "mead2020_feedback" if feedback else "mead2020")
        if feedback:
            camb["HMCode_logT_AGN"] = self.HMCode_logT_AGN
        else:
            camb.pop("HMCode_logT_AGN", None)

        extra["camb"] = camb
        kwargs.update(
            transfer_function="boltzmann_camb",
            matter_power_spectrum="camb",
            baryonic_effects=None,
            extra_parameters=extra,
        )
        return Cosmology(**kwargs)

    def boost_factor(self, cosmo, k, a):
        """Return the HMCode baryonic feedback correction.

        Args:
            cosmo (:class:`~pyccl.cosmology.Cosmology`):
                Cosmological parameters.
            k (:obj:`float` or `array`): Wavenumber in Mpc^-1.
            a (:obj:`float` or `array`): Scale factor.

        Returns:
            :obj:`float` or `array`: Multiplicative correction.
        """
        dmo = self._make_cosmology(cosmo, feedback=False)
        feedback = self._make_cosmology(cosmo, feedback=True)

        pk_dmo = dmo.get_nonlin_power()
        pk_feedback = feedback.get_nonlin_power()

        kmin = np.exp(max(pk_dmo.psp.lkmin, pk_feedback.psp.lkmin))
        kmax = np.exp(min(pk_dmo.psp.lkmax, pk_feedback.psp.lkmax))

        k_use = np.asarray(k, dtype=float)
        if np.any(~np.isfinite(k_use)) or np.any(k_use <= 0):
            raise ValueError("Wavenumbers must be finite and positive.")

        outside = (
            (k_use < kmin * (1 - 1e-8))
            | (k_use > kmax * (1 + 1e-8))
        )
        if self.k_out_of_range == "raise" and np.any(outside):
            raise ValueError(
                f"Requested wavenumbers [{k_use.min():.6g}, "
                f"{k_use.max():.6g}] Mpc^-1 are outside the CAMB grid "
                f"[{kmin:.6g}, {kmax:.6g}] Mpc^-1. "
                "Set k_out_of_range='constant' to extend the boost "
                "using its boundary values."
            )

        k_use = np.clip(k_use, kmin, kmax)

        p_dmo = dmo.nonlin_matter_power(k_use, a)
        p_feedback = feedback.nonlin_matter_power(k_use, a)
        boost = p_feedback / p_dmo

        if np.any(~np.isfinite(boost)) or np.any(boost <= 0):
            raise ValueError("Invalid HMCode baryonic boost.")

        return boost

    def _include_baryonic_effects(self, cosmo, pk):
        if cosmo.baryons is not None and cosmo.baryons is not self:
            raise ValueError("Do not combine multiple baryonic models.")

        if cosmo.matter_power_spectrum_type == "camb":
            from camb.nonlinear import Halofit

            extra = cosmo.to_dict().get("extra_parameters") or {}
            camb = extra.get("camb") or {}
            model = Halofit(
                halofit_version=camb.get("halofit_version", "mead"))

            if model.halofit_version == "mead2020_feedback":
                raise ValueError("CAMB HMCode feedback is already enabled.")

        a_arr, lk_arr, pk_arr = pk.get_spline_arrays()
        pk_arr *= self.boost_factor(cosmo, np.exp(lk_arr), a_arr)

        if pk.psp.is_log:
            pk_arr = np.log(pk_arr)

        return Pk2D(
            a_arr=a_arr,
            lk_arr=lk_arr,
            pk_arr=pk_arr,
            is_logp=pk.psp.is_log,
            extrap_order_lok=pk.extrap_order_lok,
            extrap_order_hik=pk.extrap_order_hik,
        )
