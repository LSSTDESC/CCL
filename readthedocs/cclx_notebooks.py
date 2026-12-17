"""Execute and render the CCLX example notebooks in the CCL documentation.

The notebooks live in a separate repository, https://github.com/LSSTDESC/CCLX,
and are committed without outputs. At documentation build time this module

1. shallow-clones CCLX (``CCLX_REF``, default ``master``) into a temporary
   directory;
2. executes every notebook with the ``pyccl`` installed in the build
   environment, in parallel, from the CCLX checkout (so that helper modules
   and data files shipped with CCLX are found);
3. writes the executed notebooks into ``notebooks/`` under URL-friendly names,
   with a warning box at the top of any notebook that failed;
4. writes ``notebooks/index.rst``: a toctree grouped by topic and a table of
   execution results.

Sphinx renders the executed notebooks with myst-nb (``nb_execution_mode =
"off"`` in ``conf.py``: execution is done here, not by myst-nb, so that it can
run in parallel and report failures per notebook).

A notebook that fails is still rendered, with the outputs up to the failing
cell and the traceback, and the build carries on unless
``CCL_DOCS_NB_STRICT=1``.

Environment variables:

``CCL_DOCS_NOTEBOOKS=0``
    Skip the notebooks (offline or fast local builds). A placeholder page
    pointing to CCLX is written instead.
``CCL_DOCS_NB_EXECUTE=0``
    Do not execute; render whatever outputs are stored in CCLX.
``CCL_DOCS_NB_SKIP``
    Comma-separated CCLX notebook file names not to execute (default:
    ``DEFAULT_SKIP``; set it to an empty string to execute everything).
    Skipped notebooks are rendered with whatever outputs CCLX stores.
``CCL_DOCS_NB_TIMEOUT``
    Per-cell timeout in seconds (default 600).
``CCL_DOCS_NB_JOBS``
    Number of notebooks executed concurrently (default: number of CPUs).
``CCL_DOCS_NB_STRICT=1``
    Fail the build if a notebook fails to execute.
``CCLX_REF``
    Branch, tag or commit of CCLX to use. Pin it to a commit for
    reproducible documentation.
``CCLX_REPO``
    Repository URL or local path (default: the GitHub repository).

``notebooks/`` is generated and ignored by git.
"""
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

CCLX_URL = "https://github.com/LSSTDESC/CCLX"

# Topic sections, in the reading order suggested by the CCLX README. Each
# entry is a notebook file name in CCLX. Notebooks found in CCLX but not
# listed here are added to a final "Other examples" section, so new
# notebooks appear without editing this file.
SECTIONS = [
    ("Getting started", [
        "Distance Calculations Example.ipynb",
        "Power spectrum example.ipynb",
        "Reading-writing-Cosmology-objects.ipynb",
        "CalculatorMode.ipynb",
    ]),
    ("Matter power spectrum", [
        "PerturbationTheoryPk.ipynb",
        "Halo-model-Pk.ipynb",
        "Cosmological_Emulator.ipynb",
        "Baryons Modules.ipynb",
        "Baryons_halo_model_power_spectrum.ipynb",
    ]),
    ("Angular power spectra and correlation functions", [
        "CellsCorrelations.ipynb",
        "Angular cross-correlations.ipynb",
        "GeneralizedTracers.ipynb",
        "generate_dv_nonlimber.ipynb",
        "generate_dv_PT_nonlimber.ipynb",
        "LSST_SRD_Redshift_Distributions_and_Binning.ipynb",
    ]),
    ("Halo model and clusters", [
        "Halo-mass-function-example.ipynb",
        "Halo profiles.ipynb",
        "Halo model for IA.ipynb",
    ]),
    ("Beyond wCDM", [
        "MG_mu_sigma_examples.ipynb",
        "MG_mu_Sigma_with_z_dependence_only.ipynb",
        "MG_mu_Sigma_with_z_and_k_dependences.ipynb",
    ]),
    ("Inference", [
        "MCMC Likelihood Analysis.ipynb",
    ]),
]

# Display titles where the notebook's own first heading is missing or not
# descriptive. A notebook without a level-1 heading also gets this title
# (or one derived from its file name) inserted as its first cell, because
# Sphinx needs a title to link a page from a toctree.
TITLES = {
    "Cosmological_Emulator.ipynb": "Cosmological emulators",
    "MG_mu_sigma_examples.ipynb": "Modified gravity: mu-Sigma examples",
    "MG_mu_Sigma_with_z_dependence_only.ipynb":
        "Modified gravity: mu-Sigma with z dependence only",
    "generate_dv_nonlimber.ipynb": "Non-Limber data vector",
    "generate_dv_PT_nonlimber.ipynb":
        "Non-Limber data vector with perturbation-theory bias",
}

# Notebooks not executed unless CCL_DOCS_NB_SKIP is set (possibly to ""):
# the MCMC example alone takes ~5 min, a third of the Read the Docs build
# time limit.
DEFAULT_SKIP = ["MCMC Likelihood Analysis.ipynb"]

INTRO = """\
These notebooks come from the `CCLX <{url}>`_ repository{ref_text}. {how}
To run them yourself, clone CCLX and open them with a recent ``pyccl``; some
need optional dependencies (CLASS, CAMB, isitgr, FAST-PT, velocileptors,
baccoemu, dark_emulator), listed in ``readthedocs/requirements.txt``.
"""
HOW_EXECUTED = """\
They were executed with ``pyccl`` {version} when this documentation was
built."""
HOW_STORED = """\
They are shown with the outputs stored in that repository (not executed for
this build)."""

STATUS_TEXT = {"ok": "executed", "failed": "**failed**",
               "skipped": "not executed", "stored": "stored outputs"}


def _slug(name):
    stem = name[:-len(".ipynb")]
    return re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower()


def _title(text, char):
    return f"{text}\n{char * len(text)}\n"


def _log(msg):
    print(f"[cclx_notebooks] {msg}", file=sys.stderr, flush=True)


def _clone(dest, repo, ref):
    cmd = ["git", "clone", "--quiet", "--depth", "1"]
    if ref and not re.fullmatch(r"[0-9a-f]{7,40}", ref):
        cmd += ["--branch", ref]
    subprocess.run(cmd + [repo, dest], check=True)
    if ref and re.fullmatch(r"[0-9a-f]{7,40}", ref):
        # A commit cannot be passed to --branch: fetch it explicitly.
        subprocess.run(["git", "-C", dest, "fetch", "--quiet", "--depth",
                        "1", "origin", ref], check=True)
        subprocess.run(["git", "-C", dest, "checkout", "--quiet", ref],
                       check=True)
    out = subprocess.run(["git", "-C", dest, "rev-parse", "--short", "HEAD"],
                         check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _markdown_cell(nb, source, cell_id):
    cell = {"cell_type": "markdown", "metadata": {}, "source": source}
    if (nb.get("nbformat", 4), nb.get("nbformat_minor", 0)) >= (4, 5):
        cell["id"] = cell_id
    return cell


def _has_h1(nb):
    return any(line.startswith("# ")
               for cell in nb.get("cells", [])
               if cell.get("cell_type") == "markdown"
               for line in "".join(cell.get("source", "")).splitlines())


def _error_summary(text):
    """Last ``SomeError: message`` line of a traceback, without colours."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", ln).strip()
             for ln in text.splitlines()]
    errs = [ln for ln in lines
            if re.match(r"[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b", ln)]
    return errs[-1] if errs else next((ln for ln in reversed(lines) if ln),
                                      "")


def _kernel_pyccl_version(cwd):
    """Version of the pyccl the notebook kernels will import.

    Run in a subprocess from outside the CCL tree: in this process pyccl may
    be the uncompiled source tree or mocked (see conf.py).
    """
    try:
        out = subprocess.run(
            [sys.executable, "-c", "import pyccl; print(pyccl.__version__)"],
            cwd=cwd, check=True, capture_output=True, text=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        _log(f"pyccl is not importable by the notebooks ({exc}).")
        return "(not importable)"


def _execute(path, timeout):
    """Execute the notebook at ``path`` in its own directory.

    Returns ``(notebook_dict, error_message_or_None, seconds)``.
    """
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    # Force the build environment's kernel: the CCLX notebooks declare
    # heterogeneous kernelspecs (e.g. a named conda environment).
    client = NotebookClient(
        nb, timeout=timeout, kernel_name="python3",
        resources={"metadata": {"path": os.path.dirname(path)}})
    start = time.monotonic()
    error = None
    try:
        client.execute()
    except (CellExecutionError, CellTimeoutError) as exc:
        error = _error_summary(str(exc)) or type(exc).__name__
    except Exception as exc:  # kernel died, missing kernel, ...
        error = f"{type(exc).__name__}: {exc}"
    return json.loads(nbformat.writes(nb)), error, time.monotonic() - start


def _execute_all(clone_dir, names, jobs, timeout):
    """Execute ``names`` concurrently. Returns {name: (nb, error, secs)}."""
    results = {}
    # Share the CPUs between concurrent kernels: CCL (OpenMP) and NumPy
    # (BLAS) would otherwise each start one thread per CPU. The kernels
    # inherit this environment.
    threads = str(max(1, (os.cpu_count() or 1) // jobs))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, threads)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_execute, os.path.join(clone_dir, name),
                               timeout): name for name in names}
        for fut in concurrent.futures.as_completed(futures):
            name = futures[fut]
            nb, error, secs = fut.result()
            results[name] = (nb, error, secs)
            _log(f"{'FAILED' if error else 'ok':>6} {secs:6.1f} s  {name}"
                 + (f"  ({error})" if error else ""))
    return results


def _write_notebook(nb, dst, title, error):
    """Write ``nb``, adding a title cell and a failure warning if needed."""
    head = []
    if not _has_h1(nb):
        head.append(_markdown_cell(nb, [f"# {title}"], "cclx-docs-title"))
    if error:
        msg = error.replace("`", "'")
        head.append(_markdown_cell(nb, [
            "```{warning}\n",
            "This notebook failed to execute with the CCL version documented "
            "here; outputs stop at the failing cell.\n\n",
            f"``{msg}``\n",
            "```"], "cclx-docs-failure"))
    if head:
        # Keep an existing H1 first so that it remains the page title.
        first_md = next((i for i, c in enumerate(nb["cells"])
                         if c["cell_type"] == "markdown"), None)
        at = 0
        if _has_h1(nb) and first_md is not None and "".join(
                nb["cells"][first_md]["source"]).lstrip().startswith("# "):
            at = first_md + 1
        nb["cells"][at:at] = head
    with open(dst, "w") as f:
        json.dump(nb, f)


def _write_placeholder(nb_dir, reason):
    with open(os.path.join(nb_dir, "index.rst"), "w") as f:
        f.write(_title("Example notebooks", "*"))
        f.write(f"\nThe example notebooks are maintained in the `CCLX <"
                f"{CCLX_URL}>`_ repository. ({reason})\n")


def setup_notebooks(docs_dir):
    """Fetch and execute CCLX, generate ``notebooks/``.

    Never raises, unless ``CCL_DOCS_NB_STRICT=1`` and a notebook failed.
    """
    nb_dir = os.path.join(docs_dir, "notebooks")
    if os.path.isdir(nb_dir):
        shutil.rmtree(nb_dir)
    os.makedirs(nb_dir)

    if os.environ.get("CCL_DOCS_NOTEBOOKS", "1") == "0":
        _write_placeholder(nb_dir, "Not rendered in this build.")
        return

    repo = os.environ.get("CCLX_REPO", CCLX_URL + ".git")
    ref = os.environ.get("CCLX_REF", "master")
    with tempfile.TemporaryDirectory() as tmp:
        clone_dir = os.path.join(tmp, "CCLX")
        try:
            sha = _clone(clone_dir, repo, ref)
        except (OSError, subprocess.CalledProcessError) as exc:
            _log(f"could not fetch CCLX ({exc}); notebooks not rendered.")
            _write_placeholder(nb_dir, "They could not be fetched for this "
                                       "build.")
            return
        failed = _generate(clone_dir, nb_dir, ref, sha)
    if failed and os.environ.get("CCL_DOCS_NB_STRICT", "0") == "1":
        raise RuntimeError("CCLX notebooks failed to execute: "
                           + ", ".join(failed))


def _generate(clone_dir, nb_dir, ref, sha):
    """Write ``nb_dir``; return the names of notebooks that failed."""
    available = sorted(f for f in os.listdir(clone_dir)
                       if f.endswith(".ipynb"))
    listed = [nb for _, nbs in SECTIONS for nb in nbs]
    missing = [nb for nb in listed if nb not in available]
    if missing:
        _log("listed in SECTIONS but absent from CCLX: " + ", ".join(missing))
    extra = [nb for nb in available if nb not in listed]
    sections = SECTIONS + ([("Other examples", extra)] if extra else [])

    execute = os.environ.get("CCL_DOCS_NB_EXECUTE", "1") != "0"
    skip = {s.strip() for s in os.environ.get(
        "CCL_DOCS_NB_SKIP", ",".join(DEFAULT_SKIP)).split(",") if s.strip()}
    results = {}
    version = "(unknown version)"
    if execute:
        version = _kernel_pyccl_version(clone_dir)
        jobs = int(os.environ.get("CCL_DOCS_NB_JOBS", os.cpu_count() or 1))
        timeout = int(os.environ.get("CCL_DOCS_NB_TIMEOUT", "600"))
        to_run = [nb for nb in available if nb not in skip]
        _log(f"executing {len(to_run)} notebooks from CCLX {ref} ({sha}) "
             f"with {jobs} jobs.")
        start = time.monotonic()
        results = _execute_all(clone_dir, to_run, jobs, timeout)
        _log(f"execution done in {time.monotonic() - start:.0f} s.")

    ref_text = f" (``{ref}``, commit `{sha} <{CCLX_URL}/tree/{sha}>`_)"
    how = HOW_EXECUTED.format(version=version) if execute else HOW_STORED
    lines = [_title("Example notebooks", "*"), "",
             INTRO.format(url=CCLX_URL, ref_text=ref_text, how=how)]
    status_rows = []
    for title, nbs in sections:
        nbs = [nb for nb in nbs if nb in available]
        if not nbs:
            continue
        lines += ["", _title(title, "="), ".. toctree::",
                  "   :maxdepth: 1", ""]
        for nb in nbs:
            slug = _slug(nb)
            title = TITLES.get(nb, nb[:-len(".ipynb")].replace("_", " "))
            if nb in results:
                content, error, secs = results[nb]
                status = "failed" if error else "ok"
            else:
                with open(os.path.join(clone_dir, nb)) as f:
                    content = json.load(f)
                error, secs = None, None
                status = "skipped" if execute else "stored"
            _write_notebook(content, os.path.join(nb_dir, slug + ".ipynb"),
                            title, error)
            lines.append(f"   {title} <{slug}>" if nb in TITLES
                         else f"   {slug}")
            status_rows.append((slug, status, secs, error))

    if execute:
        lines += ["", _title("Execution report", "="),
                  ".. list-table::", "   :header-rows: 1", "",
                  "   * - Notebook", "     - Status", "     - Time (s)",
                  "     - Error"]
        for slug, status, secs, error in status_rows:
            lines += [f"   * - :doc:`{slug}`",
                      f"     - {STATUS_TEXT[status]}",
                      f"     - {secs:.0f}" if secs is not None else
                      "     -",
                      f"     - ``{error.replace('`', chr(39))}``" if error
                      else "     -"]
    with open(os.path.join(nb_dir, "index.rst"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return [s for s, status, _, _ in status_rows if status == "failed"]
