__all__ = ("HaloProfileHODZacharegkas25",)

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, expit

from .hod import HaloProfileHOD


class HaloProfileHODZacharegkas25(HaloProfileHOD):
    """ HOD profile in which the galaxy occupation follows from a
    stellar-to-halo mass relation (SHMR), as in `Zacharegkas et al. 2025
    <https://arxiv.org/abs/2506.22367>`_ (Z25 below).

    The sample contains all galaxies above a stellar-mass threshold
    :math:`M_\\star^{t_1}` or, if an upper threshold is given, galaxies
    with :math:`M_\\star^{t_1}\\leq M_\\star<M_\\star^{t_2}`.

    The mean SHMR has the form of `Behroozi et al. 2013
    <https://arxiv.org/abs/1207.6105>`_ (Eq. 1 of Z25):

    .. math::
       \\log_{10}M_\\star(M)=\\log_{10}(\\epsilon M_1)+
       f\\left[\\log_{10}(M/M_1)\\right]-f(0),

    .. math::
       f(x)=-\\log_{10}\\left(10^{\\alpha x}+1\\right)+
       \\delta\\,\\frac{\\left[\\log_{10}(1+e^x)\\right]^\\gamma}
       {1+\\exp(10^{-x})}.

    For a threshold :math:`M_\\star^t`, the mean numbers of centrals
    and satellites are (Eqs. 2 and 5-7 of Z25):

    .. math::
       \\bar{N}_c(M|M_\\star^t)=\\frac{1}{2}\\left[1+{\\rm erf}
       \\left(\\frac{\\log_{10}M_\\star(M)-\\log_{10}M_\\star^t}
       {\\sigma_{\\log M_\\star}}\\right)\\right],

    .. math::
       \\bar{N}_s(M|M_\\star^t)=f_{\\rm sat}\\,
       \\Theta(M-\\kappa M_{\\rm min})
       \\left(\\frac{M-\\kappa M_{\\rm min}}{M_{\\rm sat}}
       \\right)^{\\alpha_{\\rm sat}}
       \\exp\\left(-\\frac{M_{\\rm cut}}{M}\\right),

    .. math::
       \\frac{M_{\\rm sat}}{10^{12}M_\\odot}=B_{\\rm sat}
       \\left(\\frac{M_{\\rm min}}{10^{12}M_\\odot}
       \\right)^{\\beta_{\\rm sat}},\\hspace{12pt}
       \\frac{M_{\\rm cut}}{10^{12}M_\\odot}=B_{\\rm cut}
       \\left(\\frac{M_{\\rm min}}{10^{12}M_\\odot}
       \\right)^{\\beta_{\\rm cut}},

    where :math:`M_{\\rm min}` is the halo mass at which the mean SHMR
    equals the threshold, :math:`M_\\star(M_{\\rm min})=M_\\star^t`.
    For a stellar-mass bin, both occupations are the difference between
    those of the two thresholds (Eqs. 3-4 of Z25).

    Everything else is inherited from
    :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`. In particular,
    with ``ns_independent=True`` (the default here) the galaxy profile is

    .. math::
       \\langle n_g(r)|M,a\\rangle=f_c(a)\\,\\bar{N}_c(M)+
       \\bar{N}_s(M)\\,u_{\\rm sat}(r|M,a),

    where :math:`f_c` plays the role of the central completeness
    :math:`f_{\\rm cen}` of Z25, and :math:`u_{\\rm sat}` is the truncated
    NFW profile of :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`.
    The ratio of satellite to dark-matter concentrations used in Z25,
    :math:`c_{\\rm sat}/c_{\\rm dm}`, corresponds to :math:`1/\\beta_g`.
    With ``ns_independent=True``,
    :class:`~pyccl.halos.profiles_2pt.Profile2ptHOD` gives the
    one-halo second moment of Eq. 19 of Z25.

    Only :math:`f_c`, :math:`\\beta_g` and :math:`\\beta_{\\rm max}`
    depend on scale factor (linearly around ``a_pivot``, as in
    :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`). The SHMR and
    satellite parameters are constant, as in Z25, where they are fit
    separately for each lens bin.

    .. note:: Z25 uses :math:`M_{200c}` and halo masses in
        :math:`M_\\odot` (no :math:`h`). Parameter values taken from that
        work assume this mass definition. The default SHMR parameters
        are the constraints quoted in the Z25 abstract. The default
        stellar-mass threshold and satellite parameters are not.

    Args:
        mass_def (:class:`~pyccl.halos.massdef.MassDef` or :obj:`str`):
            inherited parameter, see
            :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`.
        concentration (:class:`~pyccl.halos.halo_model_base.Concentration`):
            inherited parameter, see
            :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`.
        log10Mstar_min (:obj:`float`): lower stellar-mass threshold
            :math:`\\log_{10}(M_\\star^{t_1}/M_\\odot)`.
        log10Mstar_max (:obj:`float`): upper stellar-mass
            threshold :math:`\\log_{10}(M_\\star^{t_2}/M_\\odot)`. ``np.inf``
            indicates a threshold sample.
        siglog10Mstar (:obj:`float`): width of the central occupation,
            :math:`\\sigma_{\\log M_\\star}`.
        log10M1_shmr (:obj:`float`): SHMR characteristic halo mass,
            :math:`\\log_{10}(M_1/M_\\odot)`.
        log10eps_shmr (:obj:`float`): SHMR normalization,
            :math:`\\log_{10}\\epsilon`.
        alpha_shmr (:obj:`float`): SHMR parameter :math:`\\alpha`
            (minus the low-mass slope).
        gamma_shmr (:obj:`float`): SHMR parameter :math:`\\gamma`.
        delta_shmr (:obj:`float`): SHMR parameter :math:`\\delta`.
        alpha_sat (:obj:`float`): satellite power-law slope
            :math:`\\alpha_{\\rm sat}`.
        kappa (:obj:`float`): satellite cutoff :math:`\\kappa`, in units
            of :math:`M_{\\rm min}`.
        B_sat (:obj:`float`): normalization :math:`B_{\\rm sat}` of
            :math:`M_{\\rm sat}`.
        beta_sat (:obj:`float`): slope :math:`\\beta_{\\rm sat}` of
            :math:`M_{\\rm sat}`.
        B_cut (:obj:`float`): normalization :math:`B_{\\rm cut}` of
            :math:`M_{\\rm cut}`.
        beta_cut (:obj:`float`): slope :math:`\\beta_{\\rm cut}` of
            :math:`M_{\\rm cut}`.
        fsat (:obj:`float`): satellite completeness :math:`f_{\\rm sat}`.
        fc_0, fc_p, bg_0, bg_p, bmax_0, bmax_p, a_pivot (:obj:`float`):
            inherited parameters, see
            :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`. Here
            :math:`f_c` is :math:`f_{\\rm cen}` in Z25.
        ns_independent (:obj:`bool`): inherited parameter, see
            :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`. Note that
            the default here is ``True``.
        is_number_counts (:obj:`bool`): inherited parameter, see
            :class:`~pyccl.halos.profiles.hod.HaloProfileHOD`.
    """
    # Parameters added by this class. The parent class handles the others.
    _z25_params = (
        "log10Mstar_min", "log10Mstar_max", "siglog10Mstar",
        "log10M1_shmr", "log10eps_shmr", "alpha_shmr", "gamma_shmr",
        "delta_shmr", "alpha_sat", "kappa", "B_sat", "beta_sat", "B_cut",
        "beta_cut", "fsat")
    __repr_attrs__ = __eq_attrs__ = _z25_params + (
        "fc_0", "fc_p", "bg_0", "bg_p", "bmax_0", "bmax_p", "a_pivot",
        "_is_number_counts", "ns_independent", "mass_def", "concentration",
        "precision_fftlog",)

    # log10(M/Msun) range searched when inverting the SHMR.
    # Intentionally broad, but may be tuned in future iterations.
    _log10M_search = (6., 18.)

    def __init__(self, *, mass_def, concentration,
                 log10Mstar_min=10.8, log10Mstar_max=np.inf,
                 siglog10Mstar=0.3,
                 log10M1_shmr=11.506, log10eps_shmr=-1.632,
                 alpha_shmr=-1.638, gamma_shmr=0.596, delta_shmr=3.810,
                 alpha_sat=1., kappa=1., B_sat=10., beta_sat=1.,
                 B_cut=1., beta_cut=0., fsat=1.,
                 fc_0=1., fc_p=0., bg_0=1., bg_p=0., bmax_0=1., bmax_p=0.,
                 a_pivot=1., ns_independent=True, is_number_counts=True):
        # np.inf indicates a threshold sample, as in Z25.
        params = locals()
        for name in self._z25_params:
            setattr(self, name, params[name])
        self._check_Mstar_bounds()
        super().__init__(mass_def=mass_def, concentration=concentration,
                         fc_0=fc_0, fc_p=fc_p, bg_0=bg_0, bg_p=bg_p,
                         bmax_0=bmax_0, bmax_p=bmax_p, a_pivot=a_pivot,
                         ns_independent=ns_independent,
                         is_number_counts=is_number_counts)

    def update_parameters(self, *, log10Mstar_min=None, log10Mstar_max=None,
                          siglog10Mstar=None, log10M1_shmr=None,
                          log10eps_shmr=None, alpha_shmr=None,
                          gamma_shmr=None, delta_shmr=None,
                          alpha_sat=None, kappa=None, B_sat=None,
                          beta_sat=None, B_cut=None, beta_cut=None,
                          fsat=None, fc_0=None, fc_p=None,
                          bg_0=None, bg_p=None, bmax_0=None, bmax_p=None,
                          a_pivot=None, ns_independent=None):
        """ Update any of the parameters associated with this profile.
        Any parameter set to ``None`` won't be updated. To remove the upper
        stellar-mass threshold, pass ``log10Mstar_max=numpy.inf``.
        See the class documentation for the parameters added here, and
        :class:`~pyccl.halos.profiles.hod.HaloProfileHOD` for the
        inherited ones.
        """
        params = locals()
        new = {n: params[n] for n in self._z25_params
               if params[n] is not None}
        for name, value in new.items():
            setattr(self, name, value)
        self._check_Mstar_bounds()
        super().update_parameters(fc_0=fc_0, fc_p=fc_p, bg_0=bg_0,
                                  bg_p=bg_p, bmax_0=bmax_0, bmax_p=bmax_p,
                                  a_pivot=a_pivot,
                                  ns_independent=ns_independent)

    def _check_Mstar_bounds(self):
        if not self.log10Mstar_max > self.log10Mstar_min:
            raise ValueError("log10Mstar_max must be larger than "
                             "log10Mstar_min.")

    def _log10fSHMR(self, log10Mh):
        # Mean SHMR, Eq. 1 of Z25.
        # Originally from Behroozi et al. 2013, Eq. 3.
        def f(x):
            # f(x) in Eq. 1 of Z25
            ff = -np.log10(10.**(self.alpha_shmr * x) + 1.)
            ff += (self.delta_shmr
                   * (np.log10(1. + np.exp(x)))**self.gamma_shmr
                   * expit(-10.**(-x)))  # expit(x) = 1/(1+exp(-x))
            return ff

        x = log10Mh - self.log10M1_shmr
        return self.log10eps_shmr + self.log10M1_shmr + f(x) - f(0.)

    def _log10Mmin(self, log10Mstar):
        # Halo mass at which the mean SHMR equals log10Mstar.
        def diff(log10M):
            return self._log10fSHMR(log10M) - log10Mstar

        lo, hi = self._log10M_search
        # Clever way to make sure the search range
        # encompasses the proposed mass.
        if diff(lo) * diff(hi) > 0:
            raise ValueError(
                f"Stellar mass threshold log10Mstar={log10Mstar} is not "
                f"reached by the SHMR for halo masses between 1e{lo:g} "
                f"and 1e{hi:g} Msun.")
        # Use Brent's method to find the root of diff(log10M) = 0.
        # see halos/concentration/ishiyama21.py for a similar implementation.
        inv = brentq(diff, lo, hi)
        if not np.isfinite(inv):
            raise ValueError(
                f"Stellar mass threshold log10Mstar={log10Mstar} "
                f"root finding is not converged for halo masses "
                f"between 1e{lo:g} and 1e{hi:g} Msun.")
        return inv

    def _Nc(self, M, a):
        # Number of centrals (without f_c, which the parent class applies).
        # There is no a-dependence in the SHMR of Z25.

        # Eq. 2 of Z25
        def Nc_Mt(M, log10Mstar):
            # No galaxies above an infinite threshold (no upper bound).
            if np.isposinf(log10Mstar):
                return 0.0
            x = ((self._log10fSHMR(np.log10(M)) - log10Mstar)
                 / self.siglog10Mstar)
            return 0.5 * (1 + erf(x))

        # Eq. 3 of Z25
        return Nc_Mt(M, self.log10Mstar_min) - Nc_Mt(M, self.log10Mstar_max)

    def _Ns(self, M, a):
        # Number of satellites (with f_sat).
        # There is no a-dependence in the SHMR of Z25.

        # Eq. 5-7 of Z25
        def Ns_Mt(M, log10Mstar):
            # No galaxies above an infinite threshold (no upper bound).
            if np.isposinf(log10Mstar):
                return 0.0
            Mmin = 10.**self._log10Mmin(log10Mstar)
            # Eq. 6 of Z25.
            Msat = 1e12 * self.B_sat * (Mmin / 1e12)**self.beta_sat
            # Eq. 7 of Z25.
            Mcut = 1e12 * self.B_cut * (Mmin / 1e12)**self.beta_cut
            dM = M - self.kappa * Mmin
            return (np.heaviside(dM, 1) * (np.fabs(dM) / Msat)**self.alpha_sat
                    * np.exp(-Mcut / M))

        return self.fsat * (Ns_Mt(M, self.log10Mstar_min)
                            - Ns_Mt(M, self.log10Mstar_max))
