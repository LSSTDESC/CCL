"""Tests for scripts/profile_ccl.py and check_ccl CLI selection options."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "profile_ccl.py"

_SPEC = importlib.util.spec_from_file_location("profile_ccl", SCRIPT_PATH)
prof = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prof)


def _find_check_ccl():
    for subdir in ("relwithdebinfo", "release", "debug"):
        candidate = ROOT / "build" / subdir / "check_ccl"
        if candidate.is_file():
            return candidate
    return None


def _make_fake_build(tmp_path, platform_name):
    root = tmp_path / "repo"
    build = root / "build" / "relwithdebinfo"
    (build / "pyccl").mkdir(parents=True)
    (root / "pyccl").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    lib_name = "libccl.dylib" if platform_name == "darwin" else "libccl.so"

    (build / "check_ccl").write_bytes(b"fake-check-ccl")
    if platform_name == "darwin":
        (build / "libccl.3.3.6.dylib").write_bytes(b"fake-libccl")
        (build / lib_name).symlink_to("libccl.3.3.6.dylib")
    else:
        (build / "libccl.so.3.3.6").write_bytes(b"fake-libccl")
        (build / lib_name).symlink_to("libccl.so.3.3.6")
    (build / "pyccl" / "_ccllib.so").write_bytes(b"fake-ccllib")
    (root / "pyccl" / "__init__.py").write_text("")
    (root / "pyccl" / "_ccllib.so").symlink_to(
        Path("..") / "build" / "relwithdebinfo" / "pyccl" / "_ccllib.so"
    )
    compile_commands = [
        {
            "directory": str(build),
            "file": str(root / "src" / "ccl_cls.c"),
            "command": (
                "clang -O3 -DNDEBUG -g -fno-omit-frame-pointer "
                "-c src/ccl_cls.c"
            ),
        }
    ]
    (build / "compile_commands.json").write_text(json.dumps(compile_commands))
    if platform_name == "darwin":
        for dsym in (
            "libccl.3.3.6.dylib.dSYM",
            "check_ccl.dSYM",
            "pyccl/_ccllib.so.dSYM",
        ):
            (build / dsym).mkdir(parents=True)
    return root, build


def test_positive_integer_and_time_limit_parsing():
    assert prof.positive_integer("4") == 4
    for bad in ("0", "-2", "1.5", "abc", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            prof.positive_integer(bad)

    assert prof.parse_time_limit_seconds("500ms") == pytest.approx(0.5)
    assert prof.parse_time_limit_seconds("30s") == pytest.approx(30.0)
    assert prof.parse_time_limit_seconds("10m") == pytest.approx(600.0)
    assert prof.parse_time_limit_seconds("2h") == pytest.approx(7200.0)
    for bad in ("0s", "-5s", "10", "5d", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            prof.parse_time_limit_seconds(bad)

    for good in ("fp", "lbr", "dwarf", "dwarf,8192", "dwarf,16384"):
        assert prof.perf_call_graph(good) == good
    for bad in ("", "dwarf,0", "dwarf,-8", "fp,8192", "bad"):
        with pytest.raises(argparse.ArgumentTypeError):
            prof.perf_call_graph(bad)
    assert prof.resolve_perf_freq("dwarf,8192", None) == 500
    assert prof.resolve_perf_freq("dwarf,8192", 999) == 999
    assert prof.resolve_perf_freq("fp", None) is None
    assert prof.resolve_perf_freq("fp", 1000) == 1000


@pytest.mark.parametrize(
    "contents,expected_error",
    [(None, "Missing compilation database"), ("[]", "No src/ entries")],
)
def test_verify_rejects_missing_or_empty_compile_commands(
    tmp_path, contents, expected_error
):
    root, build = _make_fake_build(tmp_path, sys.platform)
    launcher = root / "scripts" / "profile_ccl.py"
    launcher.parent.mkdir()
    launcher.write_bytes(SCRIPT_PATH.read_bytes())
    compile_db = build / "compile_commands.json"
    if contents is None:
        compile_db.unlink()
    else:
        compile_db.write_text(contents)

    process = subprocess.run(
        [sys.executable, str(launcher), "verify"],
        capture_output=True, text=True, check=False,
    )

    assert process.returncode == 1
    assert expected_error in process.stderr


def test_c_test_rejects_bad_identifier_before_build():
    args = argparse.Namespace(
        test="--bad",
        threads=2,
        repeat=1,
        time_limit="30s",
        event=None,
        no_build=False,
        open_trace=False,
        no_archive=False,
    )
    with patch.object(prof, "ensure_profile_build") as mock_build:
        with pytest.raises(RuntimeError, match="suite:test"):
            prof.profile_c_test(args)
        mock_build.assert_not_called()


@pytest.mark.parametrize("open_trace", [False, True])
def test_macos_xctrace_c_test_recording(tmp_path, capsys, open_trace):
    root, build = _make_fake_build(tmp_path, "darwin")
    results = root / ".profiles"
    calls = []

    def fake_run(command, **kwargs):
        cmd = [str(part) for part in command]
        calls.append(cmd)
        if "--list" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="f2d:constant\nf2d:pk\n"
            )
        if "record" in cmd:
            out_path = Path(cmd[cmd.index("--target-stdout") + 1])
            out_path.write_text(
                "TEST 1/2 f2d:constant [OK]\n"
                "TEST 2/2 f2d:constant [OK]\n"
                "RESULTS: 2 tests (2 ok, 0 failed, 0 skipped) ran in 1.2 ms\n"
            )
        return subprocess.CompletedProcess(cmd, 0)

    args = prof.build_parser().parse_args([
        "c-test", "--test", "f2d:constant", "--threads", "3", "--repeat", "2",
        "--time-limit", "30s", *(["--open"] if open_trace else []),
    ])
    with (
        patch.multiple(prof, ROOT=root, BUILD=build, RESULTS=results),
        patch.object(prof.sys, "platform", "darwin"),
        patch.object(prof, "detect_profiler", return_value=("xctrace", "xc")),
        patch.object(prof, "ensure_profile_build"),
        patch.object(prof, "run", side_effect=fake_run),
    ):
        prof.profile_c_test(args)

    record_cmd = next(cmd for cmd in calls if "record" in cmd)
    assert "OMP_NUM_THREADS=3" in record_cmd
    assert "OMP_DYNAMIC=FALSE" in record_cmd
    assert record_cmd[-4:] == ["--test", "f2d:constant", "--repeat", "2"]
    meta_files = list(results.glob("*/metadata.json"))
    assert len(meta_files) == 1
    run_dir = meta_files[0].parent
    trace_path = str(run_dir / "profile.trace")
    assert f"Trace saved: {trace_path}" in capsys.readouterr().out
    opened = [cmd for cmd in calls if cmd[0] == "open"]
    if open_trace:
        assert opened == [["open", "-a", "Instruments", trace_path]]
    else:
        assert not opened
    meta = json.loads(meta_files[0].read_text())
    assert meta["profiler"] == "xctrace"
    assert meta["threads"] == 3
    assert meta["repeat"] == 2
    assert meta["call_graph"] is None
    assert meta["freq"] is None
    assert (run_dir / "symbols" / "check_ccl.dSYM").is_dir()
    assert (run_dir / "symbols" / "libccl.3.3.6.dylib.dSYM").is_dir()


def test_linux_perf_c_test_and_permission_hint(tmp_path, capsys):
    root, build = _make_fake_build(tmp_path, "linux")
    results = root / ".profiles"
    perf_calls = []
    fail_perf = False

    def fake_run(command, **kwargs):
        cmd = [str(part) for part in command]
        if "--list" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="f2d:pk\n")
        return subprocess.CompletedProcess(cmd, 0)

    def fake_subproc_run(command, **kwargs):
        cmd = [str(part) for part in command]
        if cmd and cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="")
        if "buildid-cache" in cmd:
            bid_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        perf_calls.append(cmd)
        stdout_handle = kwargs["stdout"]
        if fail_perf:
            stdout_handle.write(
                "Error: Access to performance monitoring limited by "
                "perf_event_paranoid.\n"
            )
            stdout_handle.flush()
            return subprocess.CompletedProcess(cmd, 255)
        stdout_handle.write(
            "TEST 1/1 f2d:pk [OK]\n"
            "RESULTS: 1 tests (1 ok, 0 failed, 0 skipped) ran in 0.8 ms\n"
        )
        stdout_handle.flush()
        perf_out = Path(cmd[cmd.index("-o") + 1])
        perf_out.write_bytes(b"perf-data")
        return subprocess.CompletedProcess(cmd, 0)

    bid_calls = []
    args = argparse.Namespace(
        test="f2d:pk",
        threads=2,
        repeat=1,
        time_limit="1m",
        event="cpu-clock",
        call_graph="dwarf,8192",
        freq=None,
        no_build=True,
        open_trace=False,
        no_archive=False,
    )
    with (
        patch.multiple(prof, ROOT=root, BUILD=build, RESULTS=results),
        patch.object(prof.sys, "platform", "linux"),
        patch.object(
            prof, "detect_profiler", return_value=("perf", "/usr/bin/perf")
        ),
        patch.object(prof, "ensure_profile_build"),
        patch.object(prof, "run", side_effect=fake_run),
        patch.object(prof.subprocess, "run", side_effect=fake_subproc_run),
    ):
        prof.profile_c_test(args)
        assert "--call-graph" in perf_calls[0]
        assert "dwarf,8192" in perf_calls[0]
        assert "-F" in perf_calls[0] and "500" in perf_calls[0]
        assert "-e" in perf_calls[0] and "cpu-clock" in perf_calls[0]
        run_dir = Path(perf_calls[0][perf_calls[0].index("-o") + 1]).parent
        assert len(bid_calls) == 2
        archived = {Path(c[c.index("--add") + 1]) for c in bid_calls}
        assert archived == {
            (build / "check_ccl").resolve(),
            (build / "libccl.so.3.3.6").resolve(),
        }
        for c in bid_calls:
            assert c[c.index("--buildid-dir") + 1] == str(run_dir / "symbols")
        expected_dir = run_dir / "symbols"
        assert f"--buildid-dir {expected_dir}" in capsys.readouterr().out

        args.call_graph = "fp"
        args.freq = None
        args.no_archive = True
        prof.profile_c_test(args)
        assert "fp" in perf_calls[1]
        assert "-F" not in perf_calls[1]
        run_dir = Path(perf_calls[1][perf_calls[1].index("-o") + 1]).parent
        assert not (run_dir / "symbols").exists()
        assert (run_dir / "compile_commands.json").is_file()
        meta = json.loads((run_dir / "metadata.json").read_text())
        assert meta["archive_symbols"] is False
        assert "--buildid-dir" not in capsys.readouterr().out

        fail_perf = True
        with pytest.raises(RuntimeError, match="perf_event_paranoid"):
            prof.profile_c_test(args)


@pytest.mark.parametrize("scenario", ["success", "exception", "wrong-build"])
def test_exec_python_in_process_records_status(tmp_path, scenario):
    root = tmp_path / "repo"
    launcher = root / "scripts" / "profile_ccl.py"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(SCRIPT_PATH.read_bytes())

    package = root / "pyccl"
    package.mkdir()
    (package / "__init__.py").write_text("")
    built = root / "build" / "relwithdebinfo" / "pyccl"
    built.mkdir(parents=True)
    # An importable Python module exercises the same resolved-path check.
    built_module = built / "_ccllib.py"
    built_module.write_text("")
    (built / "_ccllib.so").symlink_to(built_module)
    imported = package / "_ccllib.py"
    if scenario == "wrong-build":
        imported.write_text("")
    else:
        imported.symlink_to(built_module)

    target = tmp_path / "job.py"
    shadow = target.parent / "pyccl"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("raise RuntimeError('shadowed')\n")
    target.write_text(
        "import sys\n"
        "from pyccl import _ccllib\n"
        "print('ARGS:', sys.argv[1:])\n"
        + ("raise ValueError('boom')\n" if scenario == "exception" else "")
    )
    status = tmp_path / "status.json"
    process = subprocess.run(
        [sys.executable, str(launcher), "_exec-python", "--status-file",
         str(status), "--", str(target), "--flag", "7"],
        capture_output=True, text=True, check=False,
    )
    payload = json.loads(status.read_text())
    assert process.returncode == payload["exit_code"]
    if scenario == "success":
        assert payload == {"exit_code": 0}
        assert "ARGS: ['--flag', '7']" in process.stdout
    elif scenario == "exception":
        assert payload["exit_code"] == 1
        assert "ValueError: boom" in payload["error"]
    else:
        assert payload["exit_code"] == 1
        assert "Python loaded _ccllib from" in payload["error"]
        assert "ARGS:" not in process.stdout


@pytest.mark.parametrize(
    "platform_name,profiler", [("darwin", "xctrace"), ("linux", "perf")]
)
@pytest.mark.parametrize("no_archive", [False, True])
def test_python_recording_checks_exit_status(
    tmp_path, platform_name, profiler, no_archive
):
    root, build = _make_fake_build(tmp_path, platform_name)
    results = root / ".profiles"
    script = root / "sample_work.py"
    script.write_text("print('done')\n")
    exit_payload = {"exit_code": 0}

    bid_calls = []

    def fake_run(command, **kwargs):
        cmd = [str(part) for part in command]
        if "buildid-cache" in cmd:
            bid_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "record" in cmd:
            assert "_exec-python" in cmd
            assert cmd[-2:] == ["sample_work.py", "--fast"]
            if profiler == "xctrace":
                out_path = Path(cmd[cmd.index("--target-stdout") + 1])
                out_path.write_text("done\n")
            else:
                kwargs["stdout"].write("done\n")
            if exit_payload is not None:
                status_idx = cmd.index("--status-file") + 1
                Path(cmd[status_idx]).write_text(json.dumps(exit_payload))
        return subprocess.CompletedProcess(cmd, 0)

    args = prof.build_parser().parse_args([
        "python", "--threads", "4", "--time-limit", "2m", "--no-build",
        *(["--no-archive"] if no_archive else []),
        "--", "sample_work.py", "--fast",
    ])
    with (
        patch.multiple(prof, ROOT=root, BUILD=build, RESULTS=results),
        patch.object(prof.sys, "platform", platform_name),
        patch.object(prof, "detect_profiler", return_value=(profiler, "tool")),
        patch.object(prof, "ensure_profile_build"),
        patch.object(prof, "run", side_effect=fake_run),
        patch.object(prof, "git_provenance", return_value={}),
        patch.object(prof.subprocess, "run", side_effect=fake_run),
    ):
        prof.profile_python(args)
        run_dir, = results.iterdir()
        symbols = run_dir / "symbols"
        if no_archive:
            assert not symbols.exists()
            assert not bid_calls
        elif profiler == "xctrace":
            assert (symbols / "_ccllib.so.dSYM").is_dir()
        else:
            binary = (build / "pyccl" / "_ccllib.so").resolve()
            assert len(bid_calls) == 1
            assert bid_calls[0][bid_calls[0].index("--buildid-dir") + 1] == (
                str(symbols)
            )
            assert Path(bid_calls[0][bid_calls[0].index("--add") + 1]) == (
                binary
            )
        assert (run_dir / "compile_commands.json").is_file()
        exit_payload = {"exit_code": 1, "error": "RuntimeError: bad"}
        with pytest.raises(RuntimeError, match="exited with status"):
            prof.profile_python(args)
        exit_payload = None
        with pytest.raises(RuntimeError, match="did not finish"):
            prof.profile_python(args)


def test_check_ccl_cli_options():
    check_ccl = _find_check_ccl()
    if check_ccl is None:
        pytest.skip("check_ccl binary not built in build/")

    listed = subprocess.run(
        [str(check_ccl), "--list"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    ids = listed.stdout.splitlines()
    assert "f2d:constant" in ids

    repeated = subprocess.run(
        [str(check_ccl), "--test", "f2d:constant", "--repeat", "2"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "RESULTS: 2 tests (2 ok, 0 failed, 0 skipped)" in repeated.stdout

    invalid = subprocess.run(
        [str(check_ccl), "--test", "nonexistent:test"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2


def test_check_ccl_repeat_failure_status(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler not found")

    source = tmp_path / "fail.c"
    source.write_text(
        '#define CTEST_MAIN\n'
        '#include "ctest.h"\n'
        'CTEST(example, failure) { ASSERT_TRUE(0); }\n'
        'int main(int argc, const char *argv[]) {\n'
        '    return ctest_main(argc, argv);\n'
        '}\n'
    )
    executable = tmp_path / "check_ccl"
    subprocess.run(
        [cc, "-I", str(ROOT / "benchmarks"), str(source), "-o",
         str(executable), "-lm"],
        capture_output=True, text=True, check=True,
    )
    repeated = subprocess.run(
        [str(executable), "--test", "example:failure", "--repeat", "256"],
        capture_output=True, text=True, check=False,
    )

    assert repeated.returncode == 1
    summary = "RESULTS: 256 tests (0 ok, 256 failed, 0 skipped)"
    assert summary in repeated.stdout
