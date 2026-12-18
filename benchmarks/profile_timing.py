"""Dense angular-spectrum timing and numerical equivalence benchmark.

Runs the 15-tracer (10 RSD galaxy + 5 weak-lensing, 120 upper-triangle pairs)
angular power spectrum workload from ``benchmarks/test_timing.py`` over a
dense integer multipole grid (default ``2 <= ell < 10000``), reporting
phase-separated timings and optionally saving or comparing ``C_ell`` arrays.
With both tolerances at zero, comparison requires exact numeric equality,
which treats signed zeros as equal. The separate SHA-256 digests fingerprint
the contiguous float64 bytes and can distinguish signed zeros.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


MULTIPOLES = range(2, 10000)
MARKER = "CCL_TIMING_WORKLOAD_COMPLETED"
METHODS = ("default", "qagp", "qag_quad", "spline")


def _positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer."
        ) from None
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def _ell_max_int(value):
    number = _positive_int(value)
    if number <= MULTIPOLES.start:
        raise argparse.ArgumentTypeError(
            f"--ell-max must be greater than {MULTIPOLES.start}."
        )
    return number


def _nonnegative_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Expected a non-negative float."
        ) from None
    if number < 0.0:
        raise argparse.ArgumentTypeError("Expected a non-negative float.")
    return number


def build_parser():
    """Construct the CLI parser for profile_timing.py."""
    parser = argparse.ArgumentParser(description=__doc__)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument(
        "--sparse",
        action="store_true",
        help="Use the 128-point sparse geometric grid from test_timing.py",
    )
    grid.add_argument(
        "--ell-max",
        type=_ell_max_int,
        default=None,
        help="Exclusive upper bound for integer multipoles [2, ell_max)",
    )
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        help="Number of tracer + angular_cl repetitions (default: 1)",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="default",
        help="Limber integration method (default uses pyccl's default)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Save ls and cls to an .npz file distinct from --compare",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare computed cls against a saved .npz reference",
    )
    parser.add_argument(
        "--rtol",
        type=_nonnegative_float,
        default=0.0,
        help="Relative tolerance for --compare (default: 0.0)",
    )
    parser.add_argument(
        "--atol",
        type=_nonnegative_float,
        default=0.0,
        help="Absolute tolerance for --compare (default: 0.0)",
    )
    return parser


def _cls_sha256(np_mod, cls):
    contiguous = np_mod.ascontiguousarray(cls, dtype=np_mod.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _summarize_series(values):
    if len(values) == 1:
        return {"median": values[0], "min": values[0], "max": values[0]}
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _compare_spectra(np_mod, ls, cls, ref_path, rtol, atol):
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference file not found: {ref_path}")
    with np_mod.load(ref_path) as ref:
        ref_ls = ref["ls"]
        ref_cls = ref["cls"]
    if ls.shape != ref_ls.shape or not np_mod.array_equal(ls, ref_ls):
        raise ValueError(
            f"Multipole grid mismatch vs {ref_path}: "
            f"got shape {ls.shape}, expected {ref_ls.shape}."
        )
    if cls.shape != ref_cls.shape:
        raise ValueError(
            f"Spectrum array shape mismatch vs {ref_path}: "
            f"got {cls.shape}, expected {ref_cls.shape}."
        )
    exact_value_match = bool(np_mod.array_equal(cls, ref_cls))
    abs_diff = np_mod.abs(cls - ref_cls)
    max_abs_diff = float(np_mod.max(abs_diff)) if cls.size else 0.0
    denom = np_mod.where(ref_cls != 0.0, np_mod.abs(ref_cls), 1.0)
    rel_diff = np_mod.where(
        abs_diff == 0.0, 0.0, abs_diff / denom
    )
    max_rel_diff = float(np_mod.max(rel_diff)) if cls.size else 0.0
    within_tol = bool(
        exact_value_match
        or np_mod.allclose(cls, ref_cls, rtol=rtol, atol=atol, equal_nan=False)
    )
    return {
        "reference": str(ref_path),
        "exact_value_match": exact_value_match,
        "within_tolerance": within_tol,
        "rtol": rtol,
        "atol": atol,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "reference_sha256": _cls_sha256(np_mod, ref_cls),
    }


def main(argv=None):
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.save is not None and not str(args.save).endswith(".npz"):
        args.save = Path(f"{args.save}.npz")
    if args.save is not None and args.compare is not None:
        same_path = args.save.resolve() == args.compare.resolve()
        if not same_path:
            try:
                same_path = args.save.samefile(args.compare)
            except FileNotFoundError:
                pass
        if same_path:
            parser.error("--save and --compare must point to different files")

    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent
    for entry in (str(bench_dir), str(repo_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    import numpy as np
    from test_timing import (
        evaluate_spectra,
        load_redshift_distributions,
        setup_cosmology,
        sparse_multipoles,
    )

    if args.sparse:
        ls = sparse_multipoles()
    else:
        stop = args.ell_max if args.ell_max is not None else MULTIPOLES.stop
        ls = np.arange(MULTIPOLES.start, stop, MULTIPOLES.step, dtype=float)

    method = None if args.method == "default" else args.method
    dndz_data = load_redshift_distributions()
    cosmo, init_seconds = setup_cosmology()

    tracers_runs = []
    cl_runs = []
    workload_runs = []
    first_cls = None
    first_digest = None

    for rep in range(args.repeat):
        run_res = evaluate_spectra(
            cosmo,
            ls,
            dndz_data=dndz_data,
            limber_integration_method=method,
        )
        tracers_runs.append(run_res["tracers_seconds"])
        cl_runs.append(run_res["angular_cl_seconds"])
        workload_runs.append(run_res["workload_seconds"])
        digest = _cls_sha256(np, run_res["cls"])
        if first_cls is None:
            first_cls = run_res["cls"]
            first_digest = digest
        elif digest != first_digest:
            raise RuntimeError(
                f"Non-deterministic C_ell output on repetition {rep + 1}: "
                f"{digest} != {first_digest}"
            )

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save, ls=ls, cls=first_cls)

    comparison = None
    if args.compare is not None:
        comparison = _compare_spectra(
            np, ls, first_cls, args.compare, args.rtol, args.atol
        )

    summary = {
        "method": args.method,
        "repeat": args.repeat,
        "multipoles": {
            "count": int(len(ls)),
            "min": float(ls[0]),
            "max": float(ls[-1]),
        },
        "spectra_shape": list(first_cls.shape),
        "spectra_values": int(first_cls.size),
        "cls_sha256": first_digest,
        "init_seconds": init_seconds,
        "tracers_seconds": _summarize_series(tracers_runs),
        "angular_cl_seconds": _summarize_series(cl_runs),
        "workload_seconds": _summarize_series(workload_runs),
    }
    if args.save is not None:
        summary["saved_to"] = str(args.save)
    if comparison is not None:
        summary["comparison"] = comparison

    print(json.dumps(summary, indent=2), flush=True)
    if comparison is not None and not comparison["within_tolerance"]:
        print(
            "Comparison FAILED: "
            f"max_abs_diff={comparison['max_abs_diff']:.3e}, "
            f"max_rel_diff={comparison['max_rel_diff']:.3e}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    median_workload = summary["workload_seconds"]["median"]
    print(MARKER, median_workload, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
