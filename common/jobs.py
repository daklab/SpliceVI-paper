"""Runs the pipeline's jobs, as config/paths.yaml (`scheduler`) says: on SLURM, each job submitted with sbatch and
waiting for the jobs it needs, or one after another on this machine.

A job is a shell command run from the repository root, with the resources it needs. Every job writes its log to
<run>/logs/<step>/<job name>.out (with the SLURM job id on SLURM), so a run keeps its logs next to its outputs.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass, field

from common.config import REPOSITORY_ROOT
from common.messages import log

TAG = "JOBS"

# Put after an environment line that activates a conda environment. conda activate replaces the previous environment's
# entry of PATH where it stands, so a folder that the submitting shell put on PATH outside conda (another environment's
# bin) stays in front of it, and that environment's python runs instead.
CONDA_ENVIRONMENT_FIRST = 'export PATH="${CONDA_PREFIX}/bin:${PATH}"'


@dataclass
class Job:
    """One job of the pipeline.

    name          unique within the run, e.g. "latent_noise_ceiling__TMS"
    step          the pipeline step, which names the log folder: data | train | models | evaluate | figures | ledger
    command       the shell command, run from the repository root
    needs         names of the jobs whose outputs it reads
    cpus, memory_gb, time    the resources to request (time as H:MM:SS)
    gpu           whether it needs a GPU
    gpu_type      the GPU type to request, when the job needs that kind of GPU: a name of paths.yaml
                  scheduler.gpu_types (such as "b6k"), which gives the SLURM GPU type ("" = any GPU)
    cpu_type      the CPU type to run it on, when its results depend on it: a name of paths.yaml scheduler.cpu_types
                  (such as "v4"), which gives the SLURM feature ("" = any node), or the name of a partition of
                  scheduler.partitions (such as "io"), which then sends the job there
    environments  entries of paths.yaml `environments` to set up, in order (e.g. ["python", "r_deseq2"])
    threads       the number of threads of the numerical libraries, when the original job set it
    partition     a partition of paths.yaml `scheduler.partitions` to use instead of the one chosen by resources
    """
    name: str
    step: str
    command: str
    needs: list = field(default_factory=list)
    cpus: int = 1
    memory_gb: int = 4
    time: str = "1:00:00"
    gpu: bool = False
    gpu_type: str | None = None
    cpu_type: str | None = None
    environments: list = field(default_factory=lambda: ["python"])
    threads: int | None = None
    partition: str | None = None


def shell_line(job: Job, environments: dict) -> str:
    """The full shell line of a job: its environments, the repository root, PYTHONPATH, thread limits, its command."""
    parts = []
    for name in job.environments:
        parts.append(environments[name])
        if "conda activate" in environments[name]:
            parts.append(CONDA_ENVIRONMENT_FIRST)
    parts.append(f"cd {shlex.quote(REPOSITORY_ROOT)}")
    parts.append(f"export PYTHONPATH={shlex.quote(REPOSITORY_ROOT)}")
    if job.threads is not None:
        parts.append("export " + " ".join(f"{name}={job.threads}"
                                          for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")))
    parts.append(job.command)
    return " && ".join(parts)


class Runner:
    """Runs jobs in the order they are given (every job after the jobs it needs), on SLURM or on this machine."""

    def __init__(self, config: dict, run_folder: str, dry_run: bool = False):
        self.scheduler = config["paths"]["scheduler"]
        self.environments = config["paths"]["environments"]
        self.run_folder = run_folder
        self.dry_run = dry_run
        self.submitted = {}   # job name -> SLURM job id (or the job name, on this machine)

    def log_file(self, job: Job, with_slurm_id: bool) -> str:
        """Where the job's log is written."""
        folder = os.path.join(self.run_folder, "logs", job.step)
        if not self.dry_run:
            os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, f"{job.name}_%j.out" if with_slurm_id else f"{job.name}.out")

    def run(self, jobs: list) -> None:
        """Runs every job, each after the jobs it needs."""
        names = [job.name for job in jobs]
        assert len(names) == len(set(names)), "job names must be unique"

        for job in jobs:
            missing = [need for need in job.needs if need not in self.submitted]
            assert not missing, f"{job.name} needs jobs that do not come before it: {missing}"

            if self.scheduler["mode"] == "slurm":
                self.submitted[job.name] = self.submit_slurm(job)
            else:
                self.run_here(job)
                self.submitted[job.name] = job.name

    def hardware_name(self, table: str, name: str) -> str:
        """What this cluster calls a CPU or GPU type of the original runs (paths.yaml scheduler.<table>; "" = any)."""
        names = self.scheduler.get(table, {})
        if name not in names:
            raise SystemExit(f"config/paths.yaml scheduler.{table} has no entry {name!r}: add it, with \"\" to run on "
                             "any node (config/paths.template.yaml)")
        return names[name] or ""

    def sbatch_arguments(self, job: Job) -> list:
        """The sbatch options of a job: partition, resources, CPU type, excluded GPU nodes, dependencies, log file."""
        partitions = self.scheduler["partitions"]
        cpu_is_partition = job.cpu_type in partitions
        if job.partition:
            partition = partitions[job.partition]
        elif job.gpu:
            partition = partitions["gpu"]
        elif cpu_is_partition:
            partition = partitions[job.cpu_type]
        else:
            large = job.memory_gb > self.scheduler["large_memory_gb"]
            partition = partitions["large_memory"] if large else partitions["cpu"]

        arguments = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes",
                     f"--job-name={job.name}",
                     f"--partition={partition}",
                     f"--cpus-per-task={job.cpus}",
                     f"--mem={job.memory_gb}G",
                     f"--time={job.time}",
                     f"--output={self.log_file(job, with_slurm_id=True)}"]

        # The GPU (of the asked type), the GPU nodes the job cannot use, and the CPU type. The job names a GPU or CPU
        # type of the original runs; paths.yaml scheduler.gpu_types / cpu_types give what this cluster calls it
        if job.gpu:
            gpu_type = self.hardware_name("gpu_types", job.gpu_type) if job.gpu_type else ""
            excluded = self.scheduler["exclude_gpu_nodes"]
            exclude = excluded["default"] if gpu_type else excluded.get(job.environments[0], excluded["default"])
            gres = f"gpu:{gpu_type}:1" if gpu_type else "gpu:1"
            arguments += [f"--gres={gres}", f"--exclude={exclude}"]
        if job.cpu_type and not cpu_is_partition:
            constraint = self.hardware_name("cpu_types", job.cpu_type)
            if constraint:
                arguments.append(f"--constraint={constraint}")

        # Wait for the jobs it needs
        if job.needs:
            arguments.append("--dependency=afterok:" + ":".join(str(self.submitted[need]) for need in job.needs))
        return arguments

    def submit_slurm(self, job: Job) -> str:
        """Submits one job with sbatch and returns its job id."""
        wrapped = f"bash -c {shlex.quote(shell_line(job, self.environments))}"
        arguments = self.sbatch_arguments(job) + ["--wrap", wrapped]
        if self.dry_run:
            print(" ".join(shlex.quote(argument) for argument in arguments))
            return f"<{job.name}>"

        job_id = subprocess.run(arguments, capture_output=True, text=True, check=True).stdout.strip()
        log(TAG, f"{job.name}: SLURM job {job_id}")
        return job_id

    def run_here(self, job: Job) -> None:
        """Runs one job on this machine and stops the run if it fails."""
        line = shell_line(job, self.environments)
        if self.dry_run:
            print(line)
            return

        log(TAG, f"{job.name}: running")
        with open(self.log_file(job, with_slurm_id=False), "w") as handle:
            finished = subprocess.run(["bash", "-c", line], stdout=handle, stderr=subprocess.STDOUT)
        if finished.returncode != 0:
            raise SystemExit(f"[{TAG}] {job.name} failed (see {self.log_file(job, with_slurm_id=False)})")
