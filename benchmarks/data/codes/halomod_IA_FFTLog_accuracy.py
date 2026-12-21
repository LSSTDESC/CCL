"""Generate and validate one-halo intrinsic alignment benchmarks.

Computes the GI and II angular power spectra using high-resolution
Simpson integration of the satellite intrinsic shear profile and
validates the FFTLog implementation against this reference.

The minimum satellite shear radius is 0.06 / h in comoving Mpc,
following the prescription of Fortuna et al. (2021).

Run with --write to regenerate the benchmark data after successful
validation. By default, the existing benchmark data remain unchanged.
"""

import argparse
from pathlib import Path

import numpy as np
import pyccl as ccl


DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "IA_halomodel_Cell_test.txt"
)

N_R = 8192
N_JN = 40000
N_M = 128
N_K = 256
N_A = 32
LMAX = 6
BATCH_SIZE = 4

GI_RTOL = 0.01
II_RTOL = 0.02


class BatchedSatelliteShearHOD(ccl.halos.SatelliteShearHOD):
    """Evaluate satellite Fourier profiles in batches of halo masses."""

    def _usat_fourier(self, cosmo, k, M, a):
        if np.ndim(M) == 0:
            return super()._usat_fourier(cosmo, k, M, a)

        M = np.asarray(M)
        parent = super()._usat_fourier

        return np.concatenate([
            parent(cosmo, k, M[i:i + BATCH_SIZE], a)
            for i in range(0, len(M), BATCH_SIZE)
        ], axis=0)


def compute_spectra(cosmo, ell, method):
    """Compute the one-halo GI and II angular power spectra."""
    cm = ccl.halos.ConcentrationDuffy08(mass_def="200m")
    nm = ccl.halos.MassFuncTinker08(mass_def="200m")
    bm = ccl.halos.HaloBiasTinker10(mass_def="200m")

    hmc = ccl.halos.HMCalculator(
        mass_function=nm,
        halo_bias=bm,
        mass_def="200m",
        nM=N_M,
    )

    profile_class = (
        BatchedSatelliteShearHOD
        if method == "simpson"
        else ccl.halos.SatelliteShearHOD
    )

    prof = profile_class(
        concentration=cm,
        mass_def="200m",
        integration_method=method,
        lmax=LMAX,
    )

    prof.update_parameters(N_r=N_R, N_jn=N_JN)

    nfw = ccl.halos.HaloProfileNFW(
        concentration=cm,
        mass_def="200m",
        truncated=True,
        fourier_analytic=True,
    )

    k = np.geomspace(1e-3, 1e3, N_K)
    a = np.linspace(0.1, 1., N_A)

    pk_gi = ccl.halos.halomod_Pk2D(
        cosmo, hmc, nfw,
        prof2=prof,
        get_2h=False,
        lk_arr=np.log(k),
        a_arr=a,
    )

    pk_ii = ccl.halos.halomod_Pk2D(
        cosmo, hmc, prof,
        get_2h=False,
        lk_arr=np.log(k),
        a_arr=a,
    )

    z = np.linspace(0., 3., 256)
    z0 = 0.1
    pz = (z / z0)**2 * np.exp(-z / z0) / (2 * z0)

    ia = ccl.WeakLensingTracer(
        cosmo,
        dndz=(z, pz),
        has_shear=False,
        ia_bias=(z, np.ones_like(z)),
        use_A_ia=False,
    )

    wl = ccl.WeakLensingTracer(cosmo, dndz=(z, pz))

    gi = ccl.angular_cl(cosmo, wl, ia, ell, p_of_k_a=pk_gi)
    ii = ccl.angular_cl(cosmo, ia, ia, ell, p_of_k_a=pk_ii)

    return gi, ii


def validate(name, actual, reference, rtol):
    """Validate FFTLog against the Simpson reference."""
    residual = np.abs(actual / reference - 1)

    print(f"{name}:")
    print(f"  Median error: {100 * np.median(residual):.6f}%")
    print(f"  Maximum error: {100 * np.max(residual):.6f}%")
    print(f"  Tolerance: {100 * rtol:.2f}%")

    np.testing.assert_allclose(
        actual, reference, rtol=rtol, atol=0.,
    )


def main():
    """Generate, validate and optionally save the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Overwrite the benchmark after successful validation.",
    )
    args = parser.parse_args()

    cosmo = ccl.Cosmology(
        Omega_c=0.27,
        Omega_b=0.045,
        h=0.67,
        sigma8=0.83,
        n_s=0.96,
    )

    ell = np.unique(np.geomspace(2, 10000, 256).astype(int))

    print("Computing Simpson reference...", flush=True)
    gi_ref, ii_ref = compute_spectra(cosmo, ell, "simpson")

    print("Computing FFTLog spectra...", flush=True)
    gi_fft, ii_fft = compute_spectra(cosmo, ell, "FFTLog")

    validate("GI", gi_fft, gi_ref, GI_RTOL)
    validate("II", ii_fft, ii_ref, II_RTOL)

    data = np.column_stack((ell, gi_ref, ii_ref))
    assert np.all(np.isfinite(data))

    if args.write:
        np.savetxt(DATA_PATH, data, delimiter=",")
        print(f"Saved {DATA_PATH}")
    else:
        print("Validation passed. Benchmark file unchanged.")


if __name__ == "__main__":
    main()
