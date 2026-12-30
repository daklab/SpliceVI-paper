"""The pipeline's job catalog: the job files of pipeline/jobs/, expanded into one Job per SLURM job, with every
placeholder filled in from the configuration.

A job file is a YAML list of job entries, for example (pipeline/jobs/evaluate_latents.yaml):

    - name: latent_noise_ceiling__{dataset}   # unique; the variables of `for` in braces after "__" (a need can name
                                              # all the entry's jobs by the part before "__", latent_noise_ceiling)
      step: evaluate                          # data | train | models | evaluate | figures | ledger
      for:                                    # optional: one job per value; several keys give one job per
        dataset|folder: [TMS|tms, AB|allen]   # combination, "a|b": ["x|y", ...] sets two variables together
      needs: [build_allen, build_tms]         # jobs whose outputs it reads (by name, before or after expansion)
      command: python evaluate/latents/latent_noise_ceiling.py --dataset {dataset} --model_dir {model:{folder}/1} ...
      cpus: 4
      memory_gb: {by: dataset, TMS: 71, AB: 80}             # every resource field may be given per value of a
      time: {by: dataset, TMS: "2:00:00", AB: "5:00:00"}    # `for` variable, as here
      cpu: "{setting:evaluation.latents.depth.cpu.noise_ceiling.{dataset}}"   # CPU type (a SLURM feature or a
                                                                              # partition name)
      environments: [python]

Other entries also set gpu, gpu_type (e.g. b6k), threads and provides (the model keys a training or linking job writes,
config/saved_models.yaml, e.g. ['{group}/{replicate}']).

Placeholders are filled in the name, command, needs, cpu and provides fields, and in a `for` value given as one
placeholder (the LeafCutter pairs of {setting:evaluation.pseudobulk.leafcutter_full_cpu}):

    {run} {run_id}           the run's folder and id
    {paths.<key>}            a value of config/paths.yaml, e.g. {paths.data.model_ready_splicing}
    {setting:<key>}          a value of config/settings.yaml (a list is joined with spaces), the key written with
                             dots, a key holding dots in brackets (evaluation.psi_prior.cpu.null_splits.TMS.[0.02].3)
    {model:<key>}            a saved or trained model's folder in the run (config/saved_models.yaml); the job then
                             also needs the job that provides that model
    {<variable>}             a variable of `for`
"""
from __future__ import annotations

import glob
import itertools
import os
import re

import yaml

from common.config import REPOSITORY_ROOT, run_directory
from common.jobs import Job

JOB_FOLDER = os.path.join(REPOSITORY_ROOT, "pipeline", "jobs")
PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
JOB_FIELDS = ("cpus", "gpu", "gpu_type", "environments", "threads", "partition")


def read_entries(folder: str = JOB_FOLDER) -> list:
    """Every job entry of the job files, in file order."""
    entries = []
    for path in sorted(glob.glob(os.path.join(folder, "*.yaml"))):
        with open(path) as handle:
            entries += [dict(entry, source=os.path.basename(path)) for entry in yaml.safe_load(handle) or []]
    return entries


def key_parts(dotted: str) -> list:
    """The parts of a dotted key. A part in brackets is one key even if it holds dots, e.g. a.[0.02].b."""
    return [part.strip("[]") for part in re.findall(r"\[[^\]]*\]|[^.]+", dotted)]


def nested(mapping, dotted: str):
    """The value at a dotted key of nested dictionaries and lists. A part that is a number also matches an integer key
    (YAML reads keys such as 1: as integers) or indexes a list."""
    value = mapping
    for part in key_parts(dotted):
        if isinstance(value, list):
            value = value[int(part)]
        else:
            value = value[part] if part in value or not part.isdigit() else value[int(part)]
    return value


def as_text(value) -> str:
    """A configuration value as it is written into a command (lists joined with spaces)."""
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value)
    return str(value)


class Resolver:
    """Fills in the placeholders of one run."""

    def __init__(self, config: dict, run_id: str, model_folders: dict):
        self.config, self.run_id, self.model_folders = config, run_id, model_folders
        self.run = run_directory(config, run_id)

    def value(self, key: str, variables: dict):
        """The value of one placeholder (raises KeyError for an unknown one)."""
        if key in variables:
            return variables[key]
        if key == "run":
            return self.run
        if key == "run_id":
            return self.run_id
        if key.startswith("paths."):
            return nested(self.config["paths"], key[len("paths."):])
        if key.startswith("setting:"):
            return nested(self.config["settings"], self.fill(key[len("setting:"):], variables))
        if key.startswith("model:"):
            return os.path.join(self.run, self.model_folders[self.fill(key[len("model:"):], variables)])
        raise KeyError(key)

    def fill(self, text: str, variables: dict) -> str:
        """A text with every placeholder replaced (innermost first, so placeholders can be nested)."""
        while PLACEHOLDER.search(text):
            text = PLACEHOLDER.sub(lambda match: as_text(self.value(match.group(1), variables)), text)
        return text


def job_variables(entry: dict, resolver: Resolver) -> list:
    """The values of an entry's `for` variables: one dictionary per job (one empty dictionary without `for`)."""
    axes = []
    for key, values in (entry.get("for") or {}).items():
        if isinstance(values, str):
            values = resolver.value(values.strip("{}"), {})
        names = key.split("|")
        axes.append([dict(zip(names, str(value).split("|"))) for value in values])
    return [dict(item for binding in combination for item in binding.items())
            for combination in itertools.product(*axes)]


def per_variable(value, variables: dict):
    """A field value, or its value for this job when it is given per value of a `for` variable
    ({by: <variable>, <value>: ..., ...})."""
    return value[variables[value["by"]]] if isinstance(value, dict) else value


def models_of(command: str, resolver: Resolver, variables: dict) -> set:
    """The model keys a command reads ({model:<key>} placeholders, `for` variables filled in)."""
    keys = re.findall(r"\{model:([^{}]*(?:\{[^{}]+\}[^{}]*)*)\}", command)
    return {resolver.fill(key, variables) for key in keys}


def expand(entry: dict, resolver: Resolver) -> list:
    """The jobs of one entry as (base name, Job, models read, models provided): the base name (the entry's name) lets a
    need name all the entry's jobs, and the model keys tell the runner which job provides each model a job reads."""
    jobs = []
    for variables in job_variables(entry, resolver):
        cpu = resolver.fill(str(entry["cpu"]), variables) if entry.get("cpu") else None
        job = Job(name=resolver.fill(entry["name"], variables), step=entry["step"],
                  command=resolver.fill(" ".join(entry["command"].split()), variables),
                  needs=[resolver.fill(need, variables) for need in entry.get("needs", [])],
                  memory_gb=int(per_variable(entry.get("memory_gb", 4), variables)),
                  time=str(per_variable(entry.get("time", "1:00:00"), variables)),
                  cpu_type=cpu if cpu not in ("", "None", "none") else None,
                  **{field: per_variable(entry[field], variables) for field in JOB_FIELDS if field in entry})
        provides = {resolver.fill(key, variables) for key in entry.get("provides", [])}
        base = entry["name"].split("__{")[0]   # the name without its `for` part, which a need can name
        jobs.append((base, job, models_of(entry["command"], resolver, variables), provides))
    return jobs
