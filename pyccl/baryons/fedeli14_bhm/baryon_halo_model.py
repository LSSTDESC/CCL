"""Baryonic halo model following
`Fedeli (2014) <https://arxiv.org/abs/1401.2997>`_.
"""

from typing import Callable, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyccl import physical_constants as const
from pyccl.cosmology import Cosmology
from pyccl.power import linear_matter_power
from pyccl.halos import (
    HMCalculator,
    halomod_power_spectrum,
)
from pyccl.halos.concentration import (
    Concentration,
    ConcentrationDuffy08,
)
from pyccl.halos.massdef import MassDef
from pyccl.halos.profiles import HaloProfile, HaloProfileNFW

from pyccl.baryons.fedeli14_bhm._validation import _validate_scalar
from pyccl.baryons.fedeli14_bhm.halo_profiles import (
    GasHaloProfile, StellarHaloProfile,
)
from pyccl.baryons.fedeli14_bhm.mass_fractions import (
    MassFraction, mass_fractions,
)


MassFractions = tuple[MassFraction, MassFraction, MassFraction]
Spectrum = float | np.float64 | NDArray[np.float64]
ComponentSpectra = dict[tuple[str, str], Spectrum]
ComponentTerms = dict[tuple[str, str], dict[str, Spectrum]]


class _FedeliConcentration(Concentration):
    r"""Modify the dark matter concentration relation.

    Following Eq. (4.2) of Fedeli (2014), the concentration is

    .. math::
        c_{\rm dm}(M,a) =
        p_0 \left(\frac{M}{M_0}\right)^\theta
        c_{\rm DMO}(M,a),

    where :math:`M_0=10^{12}h^{-1}M_\odot`.

    Args:
        concentration: Reference dark matter only concentration relation.
        p0: Concentration modification amplitude.
        theta: Mass dependence of the concentration modification.

    Raises:
        ValueError: If p0 is not positive and finite or theta
            is not finite.
    """

    name = "_Fedeli14"

    __repr_attrs__ = __eq_attrs__ = (
        "mass_def", "concentration", "p0", "theta",
    )

    def __init__(
        self,
        concentration: Concentration,
        *,
        p0: float = 1.0,
        theta: float = 0.0,
    ) -> None:
        """Initialize the modified concentration relation."""
        p0 = _validate_scalar(p0, "p0")
        theta = _validate_scalar(theta, "theta")

        if p0 <= 0:
            raise ValueError(
                f"p0 must be positive and finite but has value {p0}."
            )
        self.concentration = concentration
        self.p0 = p0
        self.theta = theta

        super().__init__(mass_def=concentration.mass_def)

    def _check_mass_def_strict(self, mass_def: MassDef) -> bool:
        """Check whether the mass definition is incompatible."""
        return mass_def != self.concentration.mass_def

    def _concentration(
        self,
        cosmo: Cosmology,
        M: NDArray[np.float64],
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the modified dark matter concentration."""
        pivot = 1e12 / cosmo["h"]
        return (
            self.p0
            * (M / pivot)**self.theta
            * self.concentration(cosmo, M, a)
        )


class _BoundMatterProfile(HaloProfile):
    """Combined profile of matter bound to haloes.

    The dark matter profile is weighted by its mass fraction.
    The gas and stellar profiles include their respective mass
    fractions. Diffuse gas is excluded.

    Args:
        prof_dm: Dark matter profile normalized to halo mass.
        prof_gas: Bound gas profile.
        prof_star: Stellar profile.
        f_dm: Constant dark matter mass fraction.
    """

    __repr_attrs__ = __eq_attrs__ = (
        "mass_def", "prof_dm", "prof_gas", "prof_star",
        "f_dm", "precision_fftlog",
    )

    def __init__(
        self,
        prof_dm: HaloProfileNFW,
        prof_gas: GasHaloProfile,
        prof_star: StellarHaloProfile,
        *,
        f_dm: float,
    ) -> None:
        """Initialize the combined bound matter profile."""
        self.prof_dm = prof_dm
        self.prof_gas = prof_gas
        self.prof_star = prof_star
        self.f_dm = f_dm

        super().__init__(mass_def=prof_dm.mass_def)

    def _real(
        self,
        cosmo: Cosmology,
        r: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> Spectrum:
        """Evaluate the comoving bound matter density profile."""
        return (
            self.f_dm * self.prof_dm.real(cosmo, r, M, a)
            + self.prof_gas.real(cosmo, r, M, a)
            + self.prof_star.real(cosmo, r, M, a)
        )

    def _fourier(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        M: ArrayLike,
        a: float,
    ) -> NDArray[np.float64]:
        """Evaluate the Fourier transform of the bound matter profile."""
        k_use = np.atleast_1d(k)
        M_use = np.atleast_1d(M)

        result = np.empty((M_use.size, k_use.size))
        zero = k_use == 0
        nonzero = ~zero

        if np.any(nonzero):
            kn = k_use[nonzero]
            result[:, nonzero] = (
                self.f_dm * self.prof_dm.fourier(cosmo, kn, M_use, a)
                + self.prof_gas.fourier(cosmo, kn, M_use, a)
                + self.prof_star.fourier(cosmo, kn, M_use, a)
            )

        if np.any(zero):
            mass = M_use * (
                self.f_dm
                + self.prof_gas.f_gas(M_use)
                + self.prof_star.f_star(M_use)
            )
            result[:, zero] = mass[:, None]

        if np.ndim(k) == 0:
            result = np.squeeze(result, axis=-1)
        if np.ndim(M) == 0:
            result = np.squeeze(result, axis=0)

        return result


class BaryonHaloModel:
    r"""Baryonic halo model.

    The implementation follows
    `Fedeli (2014) <https://arxiv.org/abs/1401.2997>`_.

    Matter is separated into dark matter, bound gas, stars and
    diffuse gas. Halo masses refer to equivalent dark matter
    only haloes.

    The total matter power spectrum is

    .. math::
        P_{\rm m}(k,a) =
        \frac{
            I_2^0(k,a)
            + P_{\rm L}(k,a)
            [I_1^1(k,a)+b_{\rm d}\bar{\rho}_{\rm d}]^2
        }{\bar{\rho}_{\rm m}^2},

    where :math:`P_{\rm L}` is the linear matter power spectrum,
    :math:`\bar{\rho}_{\rm m}` is the comoving matter density and
    :math:`\bar{\rho}_{\rm d}` is the comoving diffuse gas density.
    The bound matter integrals are

    .. math::
        I_2^0(k,a) =
        \int \mathrm{d}M\,n(M,a)u_{\rm h}^2(k,M,a),

        I_1^1(k,a) =
        \int \mathrm{d}M\,n(M,a)b(M,a)u_{\rm h}(k,M,a),

    where :math:`n` is the halo mass function per unit mass,
    :math:`b` is the linear halo bias and :math:`u_{\rm h}`
    is the combined bound matter Fourier profile.

    By default, the diffuse gas bias enforces unity matter bias
    in the large scale limit of the two halo term.
    For nonzero diffuse gas density, the required bias is

    .. math::
        b_{\rm d}(a) =
        \frac{\bar{\rho}_{\rm m}-I_1^1(0,a)}
        {\bar{\rho}_{\rm d}(a)}.

    This is an extension of Fedeli's prescription.
    Negative diffuse biases are not supported.

    The model follows the total matter density normalization of
    :class:`~pyccl.halos.halo_model.HMCalculator`,
    including massive neutrinos in :math:`\Omega_{\rm m}`
    without modelling their clustering separately.

    Args:
        hmc: :class:`~pyccl.halos.halo_model.HMCalculator` object.
            If unspecified, uses the Tinker08 mass
            function, Tinker10 halo bias and 200m mass definition,
            with 512 mass samples between
            :math:`10^6` and :math:`10^{16}\,M_\odot`.
        concentration: Reference dark matter only
            :class:`~pyccl.halos.concentration.Concentration` relation.
            Uses Duffy08 if unspecified.
        p0: Concentration modification amplitude.
        theta: Mass dependence of the concentration modification.
        beta: Gas profile slope.
        r_c: Gas core radius in units of the halo radius.
        alpha: Stellar profile shape parameter.
        r_t: Stellar scale radius in units of the halo radius.
        b_d: Diffuse gas bias. If ``None``, enforce unity large
            scale two halo matter bias.
        mass_fraction_kwargs: Parameters passed to
            :func:`mass_fractions`.

    Raises:
        ValueError: If the concentration mass definition differs
            from that of the halo model calculator or model parameters
            are outside their allowed ranges or are not finite real
            scalars.
        TypeError: If mass_fraction_kwargs contains unknown parameters.
    """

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
        mass_fraction_kwargs: dict[
            str, float | Callable[[float], float] | None
        ] | None = None,
    ) -> None:
        """Initialize the baryonic halo model."""
        self.hmc = hmc if hmc is not None else HMCalculator(
            mass_function="Tinker08",
            halo_bias="Tinker10",
            mass_def="200m",
            log10M_min=6,
            log10M_max=16,
            nM=512,
        )

        self.mass_def = self.hmc.mass_def

        if concentration is None:
            concentration = ConcentrationDuffy08(
                mass_def=self.mass_def,
            )

        if concentration.mass_def != self.mass_def:
            raise ValueError(
                "Inconsistent concentration mass definition: "
                f"{concentration.mass_def} != {self.mass_def}."
            )

        if b_d is not None:
            b_d = _validate_scalar(b_d, "b_d")
            if b_d < 0:
                raise ValueError(
                    f"b_d must be non-negative. Got {b_d}."
                )

        self.b_d = b_d

        for name, value in {
            "beta": beta,
            "r_c": r_c,
            "alpha": alpha,
            "r_t": r_t,
        }.items():
            value = _validate_scalar(value, name)
            if value <= 0:
                raise ValueError(
                    f"{name} must be positive. Got {value}."
                )
            setattr(self, name, value)

        self.mass_fraction_kwargs = (
            {} if mass_fraction_kwargs is None
            else dict(mass_fraction_kwargs)
        )

        for name, value in self.mass_fraction_kwargs.items():
            if name not in {
                "rho_star", "m0_star", "sigma_star",
                "m0_gas", "sigma_gas",
            }:
                raise TypeError(
                    f"Unknown mass fraction parameter: {name}."
                )

            if value is None and name in {
                "rho_star", "m0_star", "m0_gas",
            }:
                continue

            if name == "rho_star" and callable(value):
                continue

            value = _validate_scalar(value, name)

            if name == "rho_star":
                if value < 0:
                    raise ValueError(
                        f"{name} must be non-negative. Got {value}."
                    )
            elif value <= 0:
                raise ValueError(
                    f"{name} must be positive. Got {value}."
                )

            self.mass_fraction_kwargs[name] = value

        self.prof_dmo = HaloProfileNFW(
            mass_def=self.mass_def,
            concentration=concentration,
        )

        self.prof_dm = HaloProfileNFW(
            mass_def=self.mass_def,
            concentration=_FedeliConcentration(
                concentration, p0=p0, theta=theta,
            ),
        )

    def mass_fractions(
        self, cosmo: Cosmology, a: float,
    ) -> MassFractions:
        r"""Return the component mass fraction functions.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Bound gas, stellar and dark matter mass fraction functions,
            respectively, accepting halo masses in :math:`M_\odot`.
        """
        return mass_fractions(
            cosmo,
            a,
            self.hmc,
            **self.mass_fraction_kwargs,
        )

    def _densities(
        self,
        cosmo: Cosmology,
        a: float,
        fractions: MassFractions,
    ) -> dict[str, float | np.float64]:
        """Calculate comoving component densities."""
        fg, fs, fd = fractions

        rho_m = const.RHO_CRITICAL * cosmo["Omega_m"] * cosmo["h"]**2
        rho_b = rho_m * cosmo["Omega_b"] / cosmo["Omega_m"]

        rho_star = self.hmc.integrate_over_massfunc(
            lambda M: M * fs(M), cosmo, a,
        )

        rho_gas_bound = self.hmc.integrate_over_massfunc(
            lambda M: M * fg(M), cosmo, a,
        )

        rho_dm = rho_m * float(fd(1e12))
        rho_gas = rho_b - rho_star
        rho_gas_diffuse = rho_gas - rho_gas_bound

        if rho_gas_diffuse < -1e-12 * rho_m:
            raise ValueError(
                "Bound gas exceeds the total gas density: "
                f"{rho_gas_bound} > {rho_gas}."
            )

        rho_gas_diffuse = max(rho_gas_diffuse, 0.0)

        return {
            "matter": rho_m,
            "dark_matter": rho_dm,
            "stars": rho_star,
            "gas": rho_gas,
            "gas_bound": rho_gas_bound,
            "gas_diffuse": rho_gas_diffuse,
        }

    def densities(
        self, cosmo: Cosmology, a: float,
    ) -> dict[str, float | np.float64]:
        r"""Return the comoving component densities.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Densities in units of
            :math:`M_\odot\,\mathrm{Mpc}^{-3}`, with keys ``matter``,
            ``dark_matter``, ``stars``, ``gas``, ``gas_bound`` and
            ``gas_diffuse``. The total gas density includes both
            bound and diffuse gas.
        """
        fractions = self.mass_fractions(cosmo, a)
        return self._densities(cosmo, a, fractions)

    def _halo_profile(
        self, fractions: MassFractions,
    ) -> _BoundMatterProfile:
        """Construct the combined bound matter profile."""
        fg, fs, fd = fractions

        prof_gas = GasHaloProfile(
            mass_def=self.mass_def,
            f_gas=fg,
            beta=self.beta,
            r_c=self.r_c,
        )

        prof_star = StellarHaloProfile(
            mass_def=self.mass_def,
            f_star=fs,
            alpha=self.alpha,
            r_t=self.r_t,
        )

        return _BoundMatterProfile(
            self.prof_dm,
            prof_gas,
            prof_star,
            f_dm=float(fd(1e12)),
        )

    def halo_profiles(
        self, cosmo: Cosmology, a: float,
    ) -> _BoundMatterProfile:
        """Return the combined bound matter profile.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Combined profile of dark matter, bound gas and stars,
            with mass fractions evaluated at the supplied scale factor.
        """
        return self._halo_profile(self.mass_fractions(cosmo, a))

    def _diffuse_bias(
        self,
        cosmo: Cosmology,
        a: float,
        prof: _BoundMatterProfile,
        densities: dict[str, float | np.float64],
    ) -> float | np.float64:
        """Return the prescribed or derived diffuse gas bias."""
        if self.b_d is not None:
            return self.b_d

        rho_m = densities["matter"]
        rho_diffuse = densities["gas_diffuse"]

        i11 = self.hmc.I_1_1(cosmo, 0.0, a, prof)

        if rho_diffuse <= 1e-12 * rho_m:
            if not np.isclose(i11 / rho_m, 1, rtol=1e-8, atol=0):
                raise ValueError("Cannot normalize the total matter bias.")
            return 0.0

        b_d = (rho_m - i11) / rho_diffuse

        if not np.isfinite(b_d) or b_d < 0:
            raise ValueError(
                "Derived diffuse gas bias must be non-negative and finite. "
                f"Got {b_d}."
            )

        return b_d

    def diffuse_bias(
        self, cosmo: Cosmology, a: float,
    ) -> float | np.float64:
        """Return the prescribed or derived diffuse gas bias.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Dimensionless diffuse gas bias.

        Raises:
            ValueError: If the component densities are inconsistent
                or the requested bias normalization cannot be achieved.
        """
        fractions = self.mass_fractions(cosmo, a)
        densities = self._densities(cosmo, a, fractions)
        prof = self._halo_profile(fractions)

        return self._diffuse_bias(cosmo, a, prof, densities)

    def pk_total(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
    ) -> Spectrum:
        r"""Return the total baryonic matter power spectrum.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            k: Positive comoving wavenumbers
                in units of :math:`\mathrm{Mpc}^{-1}`.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Total matter power spectrum in
            units of :math:`\mathrm{Mpc}^3`, with the shape of ``k``.
        """
        fractions = self.mass_fractions(cosmo, a)
        densities = self._densities(cosmo, a, fractions)
        prof = self._halo_profile(fractions)

        rho_m = densities["matter"]
        rho_diffuse = densities["gas_diffuse"]
        bd = self._diffuse_bias(cosmo, a, prof, densities)

        self.hmc._get_ingredients(cosmo, a, get_bf=True)

        # Avoid repeated Fourier integrations for the two halo integrals.
        uk = prof.fourier(cosmo, k, self.hmc._mass, a).T

        i02 = self.hmc._integrate_over_mf(uk**2)
        i11 = self.hmc._integrate_over_mbf(uk)

        pk_lin = linear_matter_power(cosmo, k, a)

        pk_1h = i02 / rho_m**2
        pk_2h = pk_lin * ((i11 + rho_diffuse * bd) / rho_m)**2

        return pk_1h + pk_2h

    @overload
    def pk_components(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
        *,
        separate_terms: Literal[False] = False,
    ) -> ComponentSpectra:
        ...

    @overload
    def pk_components(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
        *,
        separate_terms: Literal[True],
    ) -> ComponentTerms:
        ...

    @overload
    def pk_components(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
        *,
        separate_terms: bool,
    ) -> ComponentSpectra | ComponentTerms:
        ...

    def pk_components(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
        *,
        separate_terms: bool = False,
    ) -> ComponentSpectra | ComponentTerms:
        r"""Return density weighted component power spectra.

        The density weighted spectra are defined as

        .. math::
            \widetilde{P}_{ij} =
            \frac{\bar{\rho}_i\bar{\rho}_j}
            {\bar{\rho}_{\rm m}^2}P_{ij}.

        The gas component :math:`\bar{\rho}_{\rm g}` includes
        bound and diffuse gas.
        Cross spectra must be counted twice when reconstructing
        the total matter power spectrum.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            k: Positive comoving wavenumbers in
                :math:`\mathrm{Mpc}^{-1}`.
            a: Cosmic scale factor of the FLRW metric.
            separate_terms: Return individual power spectrum contributions.

        Returns:
            Six component spectra in :math:`\mathrm{Mpc}^3`, keyed
            by pairs of ``dark_matter``, ``gas`` and ``stars``.
            Each spectrum has the shape of ``k``.
            If ``separate_terms`` is ``True``, each pair contains
            ``1h``, ``2h``, ``diffuse``, ``diffuse_halo`` and
            ``total`` contributions. The ``2h`` term includes only
            bound matter. The diffuse contribution is zero except
            for the gas auto spectrum. The diffuse halo contribution
            is zero for pairs without a gas component.
        """
        fractions = self.mass_fractions(cosmo, a)
        densities = self._densities(cosmo, a, fractions)
        prof = self._halo_profile(fractions)

        rho_m = densities["matter"]
        rho_diffuse = densities["gas_diffuse"]
        bd = self._diffuse_bias(cosmo, a, prof, densities)

        self.hmc._get_ingredients(cosmo, a, get_bf=True)
        M = self.hmc._mass

        profiles = {
            "dark_matter": (
                prof.f_dm * prof.prof_dm.fourier(cosmo, k, M, a).T
            ),
            "gas": prof.prof_gas.fourier(cosmo, k, M, a).T,
            "stars": prof.prof_star.fourier(cosmo, k, M, a).T,
        }

        i11 = {
            name: self.hmc._integrate_over_mbf(uk)
            for name, uk in profiles.items()
        }

        diffuse = rho_diffuse * bd
        i11_total = dict(i11)
        i11_total["gas"] = i11["gas"] + diffuse

        pk_lin = linear_matter_power(cosmo, k, a)

        spectra = {}
        names = tuple(profiles)

        for i, first in enumerate(names):
            for second in names[i:]:
                pk_1h = self.hmc._integrate_over_mf(
                    profiles[first] * profiles[second]
                )
                pk_2h = (
                    pk_lin * i11_total[first] * i11_total[second]
                )

                total = (pk_1h + pk_2h) / rho_m**2

                if separate_terms:
                    d_first = diffuse if first == "gas" else 0.0
                    d_second = diffuse if second == "gas" else 0.0

                    spectra[first, second] = {
                        "1h": pk_1h / rho_m**2,
                        "2h": (
                            pk_lin * i11[first] * i11[second]
                            / rho_m**2
                        ),
                        "diffuse": (
                            pk_lin * d_first * d_second
                            / rho_m**2
                        ),
                        "diffuse_halo": (
                            pk_lin * (
                                i11[first] * d_second
                                + i11[second] * d_first
                            ) / rho_m**2
                        ),
                        "total": total,
                    }
                else:
                    spectra[first, second] = total

        return spectra

    def pk_total_dmo(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
    ) -> Spectrum:
        r"""Return the reference dark matter only power spectrum.

        The full halo mass follows a Navarro-Frenk-White profile with the
        unmodified concentration relation.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            k: Positive comoving wavenumbers in
                :math:`\mathrm{Mpc}^{-1}`.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Power spectrum in :math:`\mathrm{Mpc}^3` with the
            shape of ``k``.
        """
        return halomod_power_spectrum(
            cosmo, self.hmc, k, a, self.prof_dmo,
        )

    def boost(
        self,
        cosmo: Cosmology,
        k: ArrayLike,
        a: float,
    ) -> Spectrum:
        r"""Return the ratio of baryonic to dark matter only power.

        Args:
            cosmo: :class:`~pyccl.cosmology.Cosmology` object.
            k: Positive comoving wavenumbers in
                :math:`\mathrm{Mpc}^{-1}`.
            a: Cosmic scale factor of the FLRW metric.

        Returns:
            Dimensionless baryonic boost with the shape of ``k``.
        """
        return (
            self.pk_total(cosmo, k, a)
            / self.pk_total_dmo(cosmo, k, a)
        )
