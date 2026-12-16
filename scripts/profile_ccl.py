"""Record native C and Python profiles against build/relwithdebinfo.

Uses ``make use-profile`` to build CCL with ``RelWithDebInfo`` flags
(``-O3 -DNDEBUG -g -fno-omit-frame-pointer``) and switch ``pyccl`` symlinks,
then records a sampling profile into ``.profiles/<run>/`` using Apple
Instruments (``xcrun xctrace``) on macOS or ``perf record`` on Linux.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "relwithdebinfo"
RESULTS = ROOT / ".profiles"

_DURATION_RE = re.compile(r"^([1-9][0-9]*)(ms|s|m|h)$")
_CALL_GRAPH_RE = re.compile(r"^(fp|lbr|dwarf(,[1-9][0-9]*)?)$")
_CTEST_SUMMARY_RE = re.compile(
    r"RESULTS: (\d+) tests \((\d+) ok, (\d+) failed, (\d+) skipped\)"
)
DEFAULT_PERF_CALL_GRAPH = "dwarf,8192"
DEFAULT_PERF_DWARF_FREQ = 500


def run(command, **kwargs):
    """Print and execute *command* from ``ROOT``."""
    print("+", shlex.join(map(str, command)), flush=True)
    kwargs.setdefault("cwd", ROOT)
    kwargs.setdefault("check", True)
    return subprocess.run([str(part) for part in command], **kwargs)


def positive_integer(value):
    """Parse a positive integer CLI argument."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Enter a positive integer."
        ) from None
    if number < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return number


def parse_time_limit_seconds(value):
    """Validate an xctrace-style duration (e.g. 30s, 10m) and return secs."""
    match = _DURATION_RE.match(value.strip())
    if not match:
        raise argparse.ArgumentTypeError(
            "Expected duration like '500ms', '30s', '10m', or '1h'."
        )
    amount = int(match.group(1))
    unit = match.group(2)
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    return amount * scale


def perf_call_graph(value):
    """Validate a Linux perf --call-graph mode (fp, lbr, dwarf[,bytes])."""
    cleaned = value.strip()
    if not _CALL_GRAPH_RE.match(cleaned):
        raise argparse.ArgumentTypeError(
            "Expected 'fp', 'lbr', 'dwarf', or 'dwarf,<bytes>' "
            "(e.g. 'dwarf,8192')."
        )
    return cleaned


def resolve_perf_freq(call_graph, freq):
    """Return effective perf -F frequency (defaults to 500 Hz for dwarf)."""
    if freq is not None:
        return freq
    if call_graph.startswith("dwarf"):
        return DEFAULT_PERF_DWARF_FREQ
    return None


def shared_lib_name():
    """Return the platform shared library filename built by CMake."""
    return "libccl.dylib" if sys.platform == "darwin" else "libccl.so"


def sha256_file(path):
    """Compute the hex SHA-256 digest of *path*."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance():
    """Return current HEAD commit SHA and working-tree dirtiness."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"head": head, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "dirty": None}


def verify_compile_commands():
    """Require compile_commands.json and verify its RelWithDebInfo flags."""
    compile_db = BUILD / "compile_commands.json"
    if not compile_db.is_file():
        raise RuntimeError(
            f"Missing compilation database: {compile_db}. "
            "Configure the profiling build with Ninja or Unix Makefiles "
            "and run 'make use-profile'."
        )
    entries = json.loads(compile_db.read_text())
    src_prefix = str((ROOT / "src").resolve()) + os.sep
    checked = 0
    for entry in entries:
        src_file = str(Path(entry["file"]).resolve())
        if not src_file.startswith(src_prefix):
            continue
        checked += 1
        flags = shlex.split(entry["command"])
        for required in ("-O3", "-g", "-fno-omit-frame-pointer"):
            if required not in flags:
                raise RuntimeError(
                    f"Missing {required} in {entry['file']}; "
                    f"reconfigure {BUILD}."
                )
        if "-fomit-frame-pointer" in flags:
            raise RuntimeError(
                f"Conflicting -fomit-frame-pointer in {entry['file']}."
            )
    if checked == 0:
        raise RuntimeError(
            f"No src/ entries found in {compile_db}."
        )


def verify_profile_build():
    """Verify build/relwithdebinfo artifacts and active pyccl symlink."""
    check_bin = BUILD / "check_ccl"
    ccl_lib = BUILD / shared_lib_name()
    built_ext = BUILD / "pyccl" / "_ccllib.so"
    for artifact in (check_bin, ccl_lib, built_ext):
        if not artifact.is_file():
            raise RuntimeError(
                f"Missing profiling build artifact: {artifact}. "
                "Run 'make use-profile' first."
            )

    active_ext = ROOT / "pyccl" / "_ccllib.so"
    if (
        not active_ext.exists()
        or active_ext.resolve() != built_ext.resolve()
    ):
        raise RuntimeError(
            f"{active_ext} does not point to {built_ext}. "
            "Run 'make use-profile' to activate the profiling build."
        )

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    verify_compile_commands()
    verify_profile_import()


def verify_profile_import():
    """Verify that this interpreter loaded the profiling build of pyccl."""
    import pyccl
    from pyccl import _ccllib

    built_ext = (BUILD / "pyccl" / "_ccllib.so").resolve()
    expected_init = (ROOT / "pyccl" / "__init__.py").resolve()
    if Path(pyccl.__file__).resolve() != expected_init:
        raise RuntimeError(
            f"Python imported pyccl from {pyccl.__file__}, "
            f"expected {expected_init}."
        )
    if Path(_ccllib.__file__).resolve() != built_ext:
        raise RuntimeError(
            f"Python loaded _ccllib from {_ccllib.__file__}, "
            f"expected {built_ext}."
        )

    print(
        f"Verified profiling build: {pyccl.__file__} -> "
        f"{Path(_ccllib.__file__).resolve()}",
        flush=True,
    )


def ensure_profile_build(skip_build=False):
    """Build and activate build/relwithdebinfo unless *skip_build* is set."""
    if not skip_build:
        make_bin = shutil.which("make")
        if not make_bin:
            raise RuntimeError("Missing 'make' executable on PATH.")
        run([make_bin, "use-profile", f"PYTHON={sys.executable}"])
    verify_profile_build()


def detect_profiler():
    """Return ('xctrace', path) on macOS or ('perf', path) on Linux."""
    if sys.platform == "darwin":
        xcrun = shutil.which("xcrun")
        if not xcrun:
            raise RuntimeError(
                "Missing 'xcrun' on PATH; install Xcode Command Line Tools."
            )
        return "xctrace", xcrun
    if sys.platform.startswith("linux"):
        perf = shutil.which("perf")
        if not perf:
            raise RuntimeError(
                "Missing 'perf' on PATH; install linux-tools for your kernel."
            )
        return "perf", perf
    raise RuntimeError(
        f"Unsupported platform {sys.platform!r}; "
        "supported platforms are macOS (xctrace) and Linux (perf)."
    )


def archive_build_context(folder, binaries, no_archive, perf_bin=None):
    """Save the compile database and, unless disabled, CCL debug artifacts."""
    compile_db = BUILD / "compile_commands.json"
    shutil.copy2(compile_db, folder / "compile_commands.json")
    if no_archive:
        return

    symbols = folder / "symbols"
    if sys.platform == "darwin":
        symbols.mkdir(exist_ok=True)
        for binary in binaries:
            resolved_bin = Path(binary).resolve()
            bundle = Path(f"{resolved_bin}.dSYM")
            if not bundle.is_dir():
                raise RuntimeError(
                    f"Missing dSYM bundle {bundle}; rebuild with "
                    "'make use-profile'."
                )
            shutil.copytree(bundle, symbols / bundle.name)
    else:
        symbols.mkdir(exist_ok=True)
        perf = perf_bin or shutil.which("perf") or "perf"
        for binary in binaries:
            resolved = Path(binary).resolve()
            completed = subprocess.run(
                [
                    perf,
                    "--buildid-dir",
                    str(symbols),
                    "buildid-cache",
                    "--add",
                    str(resolved),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                details = (completed.stderr or completed.stdout).strip()
                raise RuntimeError(
                    f"Failed to archive build-id symbols for {resolved}: "
                    f"{details}. Rebuild with 'make use-profile' or pass "
                    "'--no-archive'."
                )


def record_with_xctrace(xcrun, folder, target, overrides, time_limit):
    """Record *target* with Apple Instruments Time Profiler."""
    trace = folder / "profile.trace"
    output_file = folder / "target-output.txt"
    command = [
        xcrun,
        "xctrace",
        "record",
        "--template",
        "Time Profiler",
        "--no-prompt",
        "--output",
        str(trace),
        "--time-limit",
        time_limit,
        "--target-stdout",
        str(output_file),
    ]
    for key, value in overrides.items():
        command.extend(["--env", f"{key}={value}"])
    command.extend(["--launch", "--", *map(str, target)])
    run(command, env={**os.environ, **overrides})
    return trace


def record_with_perf(
    perf,
    folder,
    target,
    overrides,
    time_limit,
    event,
    call_graph=DEFAULT_PERF_CALL_GRAPH,
    freq=None,
):
    """Record *target* with Linux perf using the selected call-graph mode."""
    perf_data = folder / "perf.data"
    output_file = folder / "target-output.txt"
    timeout_s = parse_time_limit_seconds(time_limit)
    eff_freq = resolve_perf_freq(call_graph, freq)
    command = [perf, "record", "--call-graph", call_graph]
    if eff_freq is not None:
        command.extend(["-F", str(eff_freq)])
    if event:
        command.extend(["-e", event])
    command.extend(["-o", str(perf_data), "--", *map(str, target)])
    print("+", shlex.join(command), flush=True)
    with output_file.open("w", encoding="utf-8") as log_handle:
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env={**os.environ, **overrides},
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Profiling exceeded time limit ({time_limit}); "
                f"inspect {folder}."
            ) from exc
    if completed.returncode != 0:
        details = output_file.read_text(errors="replace")
        hints = []
        if (
            "perf_event_paranoid" in details
            or "Permission denied" in details
            or "not supported" in details
        ):
            hints.append(
                "check /proc/sys/kernel/perf_event_paranoid "
                "or retry with '--event cpu-clock'"
            )
        if call_graph.startswith("dwarf") and (
            "dwarf" in details.lower() or "call-graph" in details.lower()
        ):
            hints.append("retry with '--call-graph fp'")
        hint = f" Hint: {'; '.join(hints)}." if hints else ""
        raise RuntimeError(
            f"perf record exited with code {completed.returncode}; "
            f"see {output_file}.{hint}"
        )
    return perf_data


def report_recording(profiler, artifact_path, open_trace):
    """Print the recording path and optionally open it in Instruments."""
    if profiler == "xctrace":
        print(f"Trace saved: {artifact_path}", flush=True)
        if open_trace:
            run(["open", "-a", "Instruments", artifact_path])
    else:
        command = ["perf"]
        symbols = artifact_path.parent / "symbols"
        if symbols.is_dir():
            command.extend(["--buildid-dir", str(symbols)])
        command.extend(["report", "-i", str(artifact_path)])
        print(
            f"Profile saved: {artifact_path}\n"
            f"Inspect with: {shlex.join(command)}",
            flush=True,
        )


def record_workload(args, backend, folder, target, binaries, details):
    """Archive the run context and record a prepared workload command."""
    profiler, profiler_bin = backend
    overrides = {
        "OMP_NUM_THREADS": str(args.threads),
        "OMP_DYNAMIC": "FALSE",
    }
    call_graph = getattr(args, "call_graph", DEFAULT_PERF_CALL_GRAPH)
    freq = getattr(args, "freq", None)
    eff_freq = (
        resolve_perf_freq(call_graph, freq) if profiler == "perf" else None
    )
    metadata = {
        "profiler": profiler,
        "platform": sys.platform,
        "git": git_provenance(),
        "threads": args.threads,
        "time_limit": args.time_limit,
        "event": args.event if profiler == "perf" else None,
        "call_graph": call_graph if profiler == "perf" else None,
        "freq": eff_freq,
        "python": sys.executable,
        "cwd": str(ROOT),
        "environment": overrides,
        "command": target,
        "archive_symbols": not args.no_archive,
        "binary_sha256": {
            name: sha256_file(path) for name, path in binaries.items()
        },
        **details,
    }
    (folder / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    archive_build_context(
        folder,
        binaries.values(),
        args.no_archive,
        perf_bin=profiler_bin if profiler == "perf" else None,
    )

    print(f"Results: {folder}", flush=True)
    if profiler == "xctrace":
        return record_with_xctrace(
            profiler_bin, folder, target, overrides, args.time_limit
        )
    return record_with_perf(
        profiler_bin, folder, target, overrides, args.time_limit, args.event,
        call_graph=call_graph, freq=freq,
    )


def profile_c_test(args):
    """Build (if needed) and profile a single C test in check_ccl."""
    if not args.test or args.test.startswith("-"):
        raise RuntimeError(
            "Specify an exact suite:test ID, not command-line options."
        )
    parse_time_limit_seconds(args.time_limit)
    backend = detect_profiler()
    ensure_profile_build(skip_build=args.no_build)

    check_bin = BUILD / "check_ccl"
    available = run(
        [check_bin, "--list"], capture_output=True, text=True
    ).stdout.splitlines()
    if args.test not in available:
        raise RuntimeError(
            f"Unknown C test {args.test!r}; run 'make list-c' for valid IDs."
        )

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(
        tempfile.mkdtemp(
            prefix=f"{stamp}-c-{args.threads}t-", dir=RESULTS
        )
    )
    target = [
        str(check_bin), "--test", args.test, "--repeat", str(args.repeat)
    ]
    lib_name = shared_lib_name()
    artifact = record_workload(
        args, backend, folder, target,
        {lib_name: BUILD / lib_name, "check_ccl": check_bin},
        {
            "kind": "c-test",
            "test": args.test,
            "repeat": args.repeat,
            "note": (
                "Native stacks; includes process startup and per-repetition "
                "setup/teardown (repetitions > 1 run warm in-process)."
            ),
        },
    )

    output_file = folder / "target-output.txt"
    output = (
        output_file.read_text(errors="replace")
        if output_file.is_file()
        else ""
    )
    summaries = _CTEST_SUMMARY_RE.findall(output)
    if not summaries:
        raise RuntimeError(
            f"C test did not finish (crash or time limit); inspect {folder}."
        )
    total, passed, failed, skipped = map(int, summaries[-1])
    outcome = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
    }
    (folder / "test-status.json").write_text(
        json.dumps(outcome, indent=2) + "\n"
    )
    if total != args.repeat:
        raise RuntimeError(
            f"Expected {args.repeat} test run(s), got {total}; "
            f"inspect {folder}."
        )
    if failed or skipped or passed != args.repeat:
        raise RuntimeError(
            f"C test failed or was skipped ({outcome}); inspect {folder}."
        )
    print("Test outcome:", outcome, flush=True)
    report_recording(backend[0], artifact, args.open_trace)


def normalize_python_target(raw_target):
    """Strip an optional leading '--' and validate the target script path."""
    items = list(raw_target or [])
    if items and items[0] == "--":
        items = items[1:]
    if not items:
        raise RuntimeError(
            "Provide a Python script to profile after '--', e.g. "
            "'scripts/profile_ccl.py python -- benchmarks/test_timing.py'."
        )
    script = Path(items[0])
    resolved = script if script.is_absolute() else (ROOT / script)
    if not resolved.is_file():
        raise RuntimeError(f"Python script not found: {items[0]}")
    return items[0], items[1:], resolved


def exec_python_in_process(args):
    """Verify pyccl, run the Python script, and record its exit code."""
    script_arg, script_args, resolved = normalize_python_target(args.target)
    status_path = Path(args.status_file)
    script_dir = str(resolved.resolve().parent)
    sys.path[:0] = list(dict.fromkeys((str(ROOT), script_dir)))
    sys.argv = [script_arg, *script_args]
    exit_code = 0
    error_text = None
    try:
        verify_profile_import()
        runpy.run_path(str(resolved), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            print(exc.code, flush=True)
            exit_code = 1
    except BaseException as exc:  # noqa: B036
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        exit_code = 1
        error_text = f"{type(exc).__name__}: {exc}"
    payload = {"exit_code": exit_code}
    if error_text is not None:
        payload["error"] = error_text
    status_path.write_text(json.dumps(payload, indent=2) + "\n")
    return exit_code


def profile_python(args):
    """Build (if needed) and profile a Python script using pyccl."""
    script_arg, script_args, _ = normalize_python_target(args.target)
    parse_time_limit_seconds(args.time_limit)
    backend = detect_profiler()
    ensure_profile_build(skip_build=args.no_build)

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(script_arg).stem).strip("-")
    label = stem or "python"
    folder = Path(
        tempfile.mkdtemp(
            prefix=f"{stamp}-{label}-{args.threads}t-", dir=RESULTS
        )
    )
    status_file = folder / "exit-status.json"
    built_ext = (BUILD / "pyccl" / "_ccllib.so").resolve()
    user_command = [sys.executable, "-u", script_arg, *script_args]
    launch_target = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "_exec-python",
        "--status-file",
        str(status_file),
        "--",
        script_arg,
        *script_args,
    ]

    artifact = record_workload(
        args, backend, folder, launch_target,
        {"pyccl/_ccllib.so": built_ext},
        {
            "kind": "python",
            "script": script_arg,
            "script_args": script_args,
            "command": user_command,
            "note": (
                "Native stacks; includes Python startup, import verification, "
                "and workload."
            ),
        },
    )
    if not status_file.is_file():
        raise RuntimeError(
            "Python workload did not finish (crash or time limit); "
            f"inspect {folder}."
        )
    status = json.loads(status_file.read_text())
    if status.get("exit_code", 1) != 0:
        raise RuntimeError(
            f"Python workload exited with status {status}; "
            f"see {folder / 'target-output.txt'}."
        )

    print(
        f"Python workload completed; output in {folder / 'target-output.txt'}",
        flush=True,
    )
    report_recording(backend[0], artifact, args.open_trace)


def add_recording_options(parser):
    """Add options shared by the C and Python recording commands."""
    parser.add_argument("--threads", type=positive_integer, default=2)
    parser.add_argument(
        "--time-limit",
        default="10m",
        help="Recording time cap, e.g. 30s or 10m",
    )
    parser.add_argument(
        "--event",
        default=None,
        help="Optional Linux perf event (e.g. cpu-clock)",
    )
    parser.add_argument(
        "--call-graph",
        type=perf_call_graph,
        default=DEFAULT_PERF_CALL_GRAPH,
        help=(
            "Linux perf call-graph unwinding mode: 'dwarf,8192' (default, "
            "unwinds through conda-forge GSL), 'fp', or 'lbr'"
        ),
    )
    parser.add_argument(
        "--freq",
        type=positive_integer,
        default=None,
        help=(
            "Linux perf sampling frequency in Hz (-F); defaults to "
            f"{DEFAULT_PERF_DWARF_FREQ} for dwarf"
        ),
    )
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument(
        "--open", dest="open_trace", action="store_true",
        help="Open the saved trace in Instruments on macOS",
    )
    parser.add_argument(
        "--no-archive", action="store_true",
        help="Skip copying CCL binaries or debug symbols to the run directory",
    )


def build_parser():
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="Build profile and list C test IDs")
    list_cmd.add_argument("--no-build", action="store_true")

    sub.add_parser("verify", help="Verify active build/relwithdebinfo setup")

    c_cmd = sub.add_parser("c-test", help="Profile a single check_ccl test")
    c_cmd.add_argument("--test", required=True, help="Exact suite:test ID")
    c_cmd.add_argument("--repeat", type=positive_integer, default=1)
    add_recording_options(c_cmd)

    py_cmd = sub.add_parser("python", help="Profile a Python script")
    add_recording_options(py_cmd)
    py_cmd.add_argument(
        "target",
        nargs=argparse.REMAINDER,
        help="Script path and arguments (pass after '--')",
    )

    exec_cmd = sub.add_parser("_exec-python")
    exec_cmd.add_argument("--status-file", required=True)
    exec_cmd.add_argument("target", nargs=argparse.REMAINDER)

    return parser


def main(argv=None):
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if args.command == "_exec-python":
        return exec_python_in_process(args)
    if args.command == "verify":
        verify_profile_build()
        return 0
    if args.command == "list":
        ensure_profile_build(skip_build=args.no_build)
        run([BUILD / "check_ccl", "--list"])
        return 0
    if args.command == "c-test":
        profile_c_test(args)
        return 0
    if args.command == "python":
        profile_python(args)
        return 0
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.CalledProcessError) as err:
        print(f"CCL profiling failed: {err}", file=sys.stderr)
        sys.exit(1)
