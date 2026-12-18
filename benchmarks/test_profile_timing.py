"""Tests for benchmarks/profile_timing.py and test_timing helpers."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


BENCH_DIR = Path(__file__).resolve().parent
TIMING_SPEC = importlib.util.spec_from_file_location(
    "test_timing", BENCH_DIR / "test_timing.py"
)
timing_mod = importlib.util.module_from_spec(TIMING_SPEC)
TIMING_SPEC.loader.exec_module(timing_mod)

PROFILE_SPEC = importlib.util.spec_from_file_location(
    "profile_timing", BENCH_DIR / "profile_timing.py"
)
profile_mod = importlib.util.module_from_spec(PROFILE_SPEC)
PROFILE_SPEC.loader.exec_module(profile_mod)


def test_load_redshift_distributions_independent_of_cwd(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    z_g, dndz_g, z_s, dndz_s = timing_mod.load_redshift_distributions()
    assert len(dndz_g) == 10
    assert len(dndz_s) == 5
    assert z_g.ndim == 1 and z_s.ndim == 1


def test_profile_timing_cli_validation():
    parser = profile_mod.build_parser()
    for bad_argv in (
        ["--ell-max", "2"],
        ["--repeat", "0"],
        ["--rtol", "-0.1"],
        ["--sparse", "--ell-max", "10"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_argv)


@pytest.mark.parametrize(
    "alias", ["same-path", "suffix", "symlink", "hardlink"]
)
def test_save_cannot_overwrite_reference(tmp_path, capsys, alias):
    ref_file = tmp_path / "ref_cls.npz"
    original = b"reference data"
    ref_file.write_bytes(original)
    save_file = ref_file
    if alias == "suffix":
        save_file = ref_file.with_suffix("")
    elif alias == "symlink":
        save_file = tmp_path / "symlink.npz"
        save_file.symlink_to(ref_file)
    elif alias == "hardlink":
        save_file = tmp_path / "hardlink.npz"
        save_file.hardlink_to(ref_file)

    with pytest.raises(SystemExit) as exc:
        profile_mod.main([
            "--save", str(save_file), "--compare", str(ref_file),
        ])

    assert exc.value.code == 2
    assert "must point to different files" in capsys.readouterr().err
    assert ref_file.read_bytes() == original


def test_profile_timing_save_cli(tmp_path, capsys):
    ref_file = tmp_path / "ref_cls.npz"
    rc = profile_mod.main([
        "--ell-max", "6",
        "--repeat", "2",
        "--save", str(ref_file.with_suffix("")),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert profile_mod.MARKER in out
    summary = json.loads(out.split(profile_mod.MARKER)[0].strip())
    assert summary["multipoles"] == {"count": 4, "min": 2.0, "max": 5.0}
    assert summary["spectra_values"] == 480
    assert summary["repeat"] == 2
    assert summary["saved_to"] == str(ref_file)
    with np.load(ref_file) as saved:
        np.testing.assert_array_equal(saved["ls"], np.arange(2.0, 6.0))
        assert saved["cls"].shape == (120, 4)
        assert np.isfinite(saved["cls"]).all()


def test_profile_timing_save_and_compare_mismatch(tmp_path, capsys):
    ref_file = tmp_path / "ref_cls.npz"
    save_file = tmp_path / "new_cls.npz"
    np.savez(ref_file, ls=np.arange(2.0, 6.0), cls=np.full((120, 4), 1e6))
    original = ref_file.read_bytes()

    rc = profile_mod.main([
        "--ell-max", "6",
        "--save", str(save_file),
        "--compare", str(ref_file),
    ])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Comparison FAILED" in captured.err
    assert profile_mod.MARKER not in captured.out
    assert save_file.is_file()
    assert ref_file.read_bytes() == original


@pytest.mark.parametrize(
    "value,rtol,exact_match,within_tolerance",
    [
        (1.0, 0.0, True, True),
        (1.0 + 1e-12, 0.0, False, False),
        (1.0 + 1e-12, 1e-9, False, True),
    ],
    ids=["exact-match", "mismatch", "within-relative-tolerance"],
)
def test_compare_spectra(tmp_path, value, rtol, exact_match, within_tolerance):
    ref_file = tmp_path / "ref_cls.npz"
    ls = np.array([2.0])
    np.savez(ref_file, ls=ls, cls=np.array([[1.0]]))

    comparison = profile_mod._compare_spectra(
        np, ls, np.array([[value]]), ref_file, rtol=rtol, atol=0.0
    )

    assert comparison["exact_value_match"] is exact_match
    assert comparison["within_tolerance"] is within_tolerance
    assert comparison["max_abs_diff"] == abs(value - 1.0)


def test_compare_treats_signed_zeros_as_equal(tmp_path):
    ref_file = tmp_path / "signed_zero_cls.npz"
    ls = np.array([2.0])
    cls = np.array([[0.0]])
    np.savez(ref_file, ls=ls, cls=np.array([[-0.0]]))

    comparison = profile_mod._compare_spectra(
        np, ls, cls, ref_file, rtol=0.0, atol=0.0
    )

    assert comparison["exact_value_match"] is True
    assert comparison["within_tolerance"] is True
    assert comparison["reference_sha256"] != profile_mod._cls_sha256(np, cls)
