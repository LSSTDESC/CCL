__all__ = ("halomod_mean_profile_1pt", "halomod_bias_1pt",)

import numpy as np


def _Ix1(func, cosmo, hmc, k, a, prof):
    # I_X_1 dispatcher for internal use
    """
    Args:
        cosmo (:class:`~pyccl.cosmology.Cosmology`): a Cosmology object.
        hmc (:class:`~pyccl.halos.halo_model.HMCalculator`): a halo model
            calculator.
        k (:obj:`float` or `array`): comoving wavenumber in
            :math:`{\\rm Mpc}^{-1}`.
        a (:obj:`float` or `array`): scale factor.
        prof (:class:`~pyccl.halos.profiles.profile_base.HaloProfile`): halo
            profile.

    Returns:
        (:obj:`float` or `array`): normalized integral values evaluated at each
        combination of ``k`` and ``a``. The shape of the output will
        be ``(N_a, N_k)`` where ``N_k`` and ``N_a`` are the sizes of
        ``k`` and ``a`` respectively. If ``k`` or ``a`` are scalars, the
        corresponding dimension will be squeezed out on output.
    """
    func = getattr(hmc, func)

    a_use = np.atleast_1d(a).astype(float)
    k_use = np.atleast_1d(k).astype(float)

    na = len(a_use)
    nk = len(k_use)
    out = np.zeros([na, nk])
    for ia, aa in enumerate(a_use):
        i11 = func(cosmo, k_use, aa, prof)
        norm = prof.get_normalization(cosmo, aa, hmc=hmc)
        out[ia] = i11 / norm

    if np.ndim(a) == 0:
        out = np.squeeze(out, axis=0)
    if np.ndim(k) == 0:
        out = np.squeeze(out, axis=-1)
    return out


def halomod_mean_profile_1pt(cosmo, hmc, k, a, prof):
    r""" Returns the normalized mean halo profile.

    .. math::
        \widetilde{I}^0_1(k,a|u) =
        \frac{1}{\mathcal{N}_u(a)}
        \int \mathrm{d}M\,n(M,a)\,\langle u(k,a|M)\rangle,

    where :math:`n(M,a)` is the halo mass function,
    :math:`\langle u(k,a|M)\rangle` is the Fourier-space halo
    profile as a function of wavenumber, scale factor and halo mass,
    and :math:`\mathcal{N}_u(a)` is the profile-dependent normalization
    returned by
    :meth:`~pyccl.halos.profiles.profile_base.HaloProfile.get_normalization`.

    The returned quantity already includes the profile normalization
    and should not be divided by it again.
    """
    return _Ix1("I_0_1", cosmo, hmc, k, a, prof)


def halomod_bias_1pt(cosmo, hmc, k, a, prof):
    r""" Returns the normalized, bias-weighted mean halo profile.

    .. math::
        \widetilde{I}^1_1(k,a|u) =
        \frac{1}{\mathcal{N}_u(a)}
        \int \mathrm{d}M\,n(M,a)\,b(M,a)\,
        \langle u(k,a|M)\rangle,

    where :math:`n(M,a)` is the halo mass function,
    :math:`b(M,a)` is the halo bias,
    :math:`\langle u(k,a|M)\rangle` is the Fourier-space halo
    profile as a function of wavenumber, scale factor and halo mass,
    and :math:`\mathcal{N}_u(a)` is the profile-dependent normalization
    returned by
    :meth:`~pyccl.halos.profiles.profile_base.HaloProfile.get_normalization`.

    The returned quantity already includes the profile normalization
    and should not be divided by it again.
    """
    return _Ix1("I_1_1", cosmo, hmc, k, a, prof)


halomod_mean_profile_1pt.__doc__ += _Ix1.__doc__
halomod_bias_1pt.__doc__ += _Ix1.__doc__
