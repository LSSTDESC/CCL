from pathlib import Path
import time

import numpy as np
import pyccl as ccl


DATA_PATH = Path(__file__).resolve().parent / "data" / "dNdzs.npz"
GALAXY_BIAS = np.array([
    1.376695, 1.451179, 1.528404,
    1.607983, 1.689579, 1.772899,
    1.857700, 1.943754, 2.030887,
    2.118943,
])


def sparse_multipoles():
    """Return the default 128-point sparse multipole grid."""
    return np.unique(np.geomspace(2, 2000, 128).astype(int)).astype(float)


def load_redshift_distributions(data_path=DATA_PATH):
    """Load shear and clustering redshift distributions from dNdzs.npz."""
    with np.load(data_path) as dndz_file:
        z_s = dndz_file["z_sh"].copy()
        dndz_s = dndz_file["dNdz_sh"].T.copy()
        z_g = dndz_file["z_cl"].copy()
        dndz_g = dndz_file["dNdz_cl"].T.copy()
    return z_g, dndz_g, z_s, dndz_s


def setup_cosmology():
    """Initialize the CLASS VanillaLCDM cosmology and nonlinear P(k)."""
    t0 = time.perf_counter()
    cosmo = ccl.CosmologyVanillaLCDM(transfer_function="boltzmann_class")
    cosmo.compute_nonlin_power()
    init_seconds = time.perf_counter() - t0
    return cosmo, init_seconds


def evaluate_spectra(
    cosmo,
    ls,
    dndz_data=None,
    limber_integration_method=None,
):
    """Construct tracers and compute all 120 upper-triangle angular C_ells."""
    ls = np.asarray(ls, dtype=float)
    nl = len(ls)
    if dndz_data is None:
        z_g, dndz_g, z_s, dndz_s = load_redshift_distributions()
    else:
        z_g, dndz_g, z_s, dndz_s = dndz_data
    nt = len(dndz_s) + len(dndz_g)
    nx = (nt * (nt + 1)) // 2

    t_tracers0 = time.perf_counter()
    t_g = [
        ccl.NumberCountsTracer(
            cosmo,
            has_rsd=True,
            dndz=(z_g, ng),
            bias=(z_g, np.full(len(z_g), b)),
        )
        for ng, b in zip(dndz_g, GALAXY_BIAS)
    ]
    t_s = [ccl.WeakLensingTracer(cosmo, dndz=(z_s, ns)) for ns in dndz_s]
    t_all = t_g + t_s
    tracers_seconds = time.perf_counter() - t_tracers0

    cls = np.zeros((nx, nl), dtype=float)
    ind1, ind2 = np.triu_indices(nt)
    cl_kwargs = {}
    if limber_integration_method is not None:
        cl_kwargs["limber_integration_method"] = limber_integration_method

    t_cl0 = time.perf_counter()
    for ix, (i1, i2) in enumerate(zip(ind1, ind2)):
        cls[ix, :] = ccl.angular_cl(
            cosmo, t_all[i1], t_all[i2], ls, **cl_kwargs
        )
    angular_cl_seconds = time.perf_counter() - t_cl0

    return {
        "ls": ls,
        "cls": cls,
        "tracers_seconds": tracers_seconds,
        "angular_cl_seconds": angular_cl_seconds,
        "workload_seconds": tracers_seconds + angular_cl_seconds,
    }


def run_timing_workload(ls=None, limber_integration_method=None):
    """Run cosmology setup plus tracer and angular_cl timing phases."""
    if ls is None:
        ls = sparse_multipoles()
    dndz_data = load_redshift_distributions()
    cosmo, init_seconds = setup_cosmology()
    result = evaluate_spectra(
        cosmo,
        ls,
        dndz_data=dndz_data,
        limber_integration_method=limber_integration_method,
    )
    result["init_seconds"] = init_seconds
    result["total_seconds"] = init_seconds + result["workload_seconds"]
    return result


def test_timing():
    result = run_timing_workload()
    t_seconds = result["workload_seconds"]
    print(
        f"CLASS initialization: {result['init_seconds']:.3f} s; "
        f"tracer construction: {result['tracers_seconds']:.3f} s; "
        f"angular_cl: {result['angular_cl_seconds']:.3f} s; "
        f"tracers + angular_cl: {t_seconds:.3f} s"
    )
    assert t_seconds < 3.0


if __name__ == "__main__":
    test_timing()
