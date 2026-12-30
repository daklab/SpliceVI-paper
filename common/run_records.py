"""The record a job writes next to its outputs: what is needed to rerun it and get the same result."""
import atexit
import datetime
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys

from common.config import REPOSITORY_ROOT


def git_commit(path: str) -> str | None:
    """The commit of the git repository holding `path`, with "+dirty" when tracked files have uncommitted changes."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    git = shutil.which("git")
    if git is None:
        return None

    # posix_spawn rather than fork (absolute executable, close_fds=False): a fork stops OpenBLAS's thread pools,
    # and a later multithreaded LU in scipy (sklearn's TruncatedSVD, PCA) then waits forever
    run = dict(capture_output=True, text=True, close_fds=False)
    try:
        commit = subprocess.run([git, "-C", folder, "rev-parse", "HEAD"], check=True, **run).stdout.strip()
        changes = subprocess.run([git, "-C", folder, "status", "--porcelain", "--untracked-files=no"],
                                 **run).stdout.strip()
        return commit + ("+dirty" if changes else "")
    except (OSError, subprocess.CalledProcessError):
        return None


# Packages whose installed versions are recorded (distribution names), whether or not the script imports them
RECORDED_PACKAGES = ("scvi-tools", "torch", "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "anndata",
                     "mudata", "h5py", "umap-learn", "pyyaml")
_OPEN_RECORDS = []        # records of this process, completed when it exits
_FAILURE = []             # the uncaught exception of this process, if any


def cpu_description() -> dict:
    """The CPU model and whether it has the AVX-512 instructions. Results can differ in the last digits between CPUs
    with and without them, so this is what decides whether a rerun reproduces a table exactly."""
    model, flags = None, ""

    # The first CPU's model name and its flags, from /proc/cpuinfo (Linux)
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name") and model is None:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags"):
                    flags = line
                    break
    except OSError:
        pass

    return dict(model=model or platform.processor() or platform.machine(),
                avx512="avx512f" in flags.split() if flags else None)


def package_versions() -> dict:
    """Python's version and the installed version of each recorded package (None when it is not installed)."""
    versions = {"python": platform.python_version()}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def splicevi_location() -> str | None:
    """Where the splicevi package that this process imports lives (found without importing it)."""
    try:
        spec = importlib.util.find_spec("splicevi")
    except (ImportError, ValueError):
        return None
    return os.path.dirname(spec.origin) if spec and spec.origin else None


def _remember_failure(exception_type, exception, traceback) -> None:
    """Note an uncaught exception for the records, then report it as Python normally does."""
    _FAILURE.append(exception_type.__name__)
    sys.__excepthook__(exception_type, exception, traceback)


def _complete_records() -> None:
    """At exit, add the finish time and the outcome to every record this process wrote."""
    finished = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    for path, record in _OPEN_RECORDS:
        record.update(finished=finished, outcome=f"failed ({_FAILURE[0]})" if _FAILURE else "completed")
        with open(path, "w") as handle:
            json.dump(record, handle, indent=2, default=str)


def write_run_record(out_dir: str, arguments: dict, file_name: str = "run_info.json", **extra) -> str:
    """Write <out_dir>/<file_name>: the script and its arguments, where and when it ran (node, CPU model and AVX-512),
    the code commits of this repository and of SpliceVI, and the installed versions of the main packages. Written when
    a job starts, and completed with the finish time and the outcome when the script exits. A record without a finish
    time belongs to a job that was killed (for example at its time limit). Extra keyword arguments are added as they
    are. file_name names the file when several jobs write to one folder (for example one record per dataset or per
    step). Returns the file's path."""
    splicevi = splicevi_location()
    record = dict(
        # the script and its arguments
        script=os.path.abspath(sys.argv[0]),
        argv=sys.argv,
        arguments=arguments,
        # when and where it ran
        started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        finished=None,
        outcome=None,
        node=platform.node(),
        cpu=cpu_description(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        # the code and package versions
        repository_commit=git_commit(REPOSITORY_ROOT),
        splicevi_location=splicevi,
        splicevi_commit=git_commit(splicevi) if splicevi else None,
        versions=package_versions(),
        **extra)

    # Write it now, and complete it when the process exits
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, file_name)
    with open(path, "w") as handle:
        json.dump(record, handle, indent=2, default=str)
    if not _OPEN_RECORDS:
        sys.excepthook = _remember_failure
        atexit.register(_complete_records)
    _OPEN_RECORDS.append((path, record))
    return path
