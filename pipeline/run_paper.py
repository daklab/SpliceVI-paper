"""Runs the reproduction pipeline, or the part of it that some figures and ledger areas need.

The jobs are listed in pipeline/jobs/*.yaml (pipeline/catalog.py) and the run groups in pipeline/groups.yaml. A run
selects targets (figures and ledger areas, by group or by name), takes every job those targets need, directly or
through other jobs, and submits them in dependency order with common/jobs.py (SLURM or this machine, as
config/paths.yaml scheduler.mode says).

The models come either from the saved models (--models saved, the default: the original models, linked into the run by
the job link_saved_models) or from training in the run (--models train: the train step's jobs).

--steps keeps only the selected jobs of some pipeline steps and drops their needs on jobs of other steps, for a run
folder that already holds those steps' inputs: with --steps figures ledger, a folder holding the deposited tables of
the Zenodo record rebuilds the figures and the ledger without any other job (and without --resume).

Usage:
    export PYTHONPATH=$PWD
    python pipeline/run_paper.py --run_id <run> --groups atlas_latents --dry_run
    python pipeline/run_paper.py --run_id <run> --targets figure_2 "ledger:within_type"
    python pipeline/run_paper.py --run_id <run> --groups all --steps figures ledger
    python pipeline/run_paper.py --list
"""
import argparse
import os
from collections import defaultdict

import yaml

from common.config import REPOSITORY_ROOT, load_config
from common.jobs import Job, Runner
from common.messages import log
from pipeline.catalog import Resolver, expand, read_entries

TAG = "RUN PAPER"
STEPS = ["data", "train", "models", "evaluate", "figures", "ledger"]
READING_STEPS = {"figures", "ledger"}   # steps that only read a run's tables and write their own folders
GROUP_FILE = os.path.join(REPOSITORY_ROOT, "pipeline", "groups.yaml")
MODEL_FILE = os.path.join(REPOSITORY_ROOT, "config", "saved_models.yaml")


def read_yaml(path: str) -> dict:
    """A YAML file."""
    with open(path) as handle:
        return yaml.safe_load(handle)


def build_catalog(config: dict, run_id: str, models_from: str) -> tuple:
    """Every expanded job by name, the jobs of each base name, and the job that provides each model."""
    models = read_yaml(MODEL_FILE)["models"]
    resolver = Resolver(config, run_id, {key: spec["folder"] for key, spec in models.items()})

    jobs, by_base, model_reads, provider = {}, defaultdict(list), {}, {}
    for entry in read_entries():
        # The models come from the saved models or from training, never both
        if entry["step"] == ("train" if models_from == "saved" else "models"):
            continue
        for base, job, reads, provides in expand(entry, resolver):
            assert job.name not in jobs, f"job name used twice: {job.name}"
            jobs[job.name], model_reads[job.name] = job, reads
            by_base[base].append(job.name)
            provider.update({key: job.name for key in provides})
    return jobs, by_base, model_reads, provider


def resolve_needs(jobs: dict, by_base: dict, model_reads: dict, provider: dict) -> None:
    """Turns every need into expanded job names, and adds the job that provides each model a job reads."""
    for job in jobs.values():
        needs = []
        for need in job.needs:
            names = [need] if need in jobs else by_base.get(need)
            assert names, f"{job.name} needs {need}, which is no job"
            needs += names
        for key in sorted(model_reads[job.name]):
            if key not in provider:
                raise SystemExit(f"[{TAG}] {job.name} reads model {key}, which no job provides (with --models train "
                                 "every model needs a training job in pipeline/jobs)")
            needs.append(provider[key])
        job.needs = sorted(set(needs) - {job.name})


def expanded(names: list, jobs: dict, by_base: dict, provider: dict) -> list:
    """Job names, an entry's name replaced by all its jobs (one per value of `for`) and model:<key> by the job that
    provides the model."""
    found = []
    for name in names:
        if name.startswith("model:"):
            found.append(provider[name.split(":", 1)[1]])
            continue
        if name not in jobs and name not in by_base:
            raise SystemExit(f"[{TAG}] no job or target named {name} (bash run_paper.sh --list shows the groups)")
        found += [name] if name in jobs else by_base[name]
    return found


def target_jobs(targets: list, groups: dict, jobs: dict, by_base: dict, provider: dict) -> tuple:
    """The jobs that the targets name, and the ledger areas among them (targets "ledger:<area>")."""
    named, areas = [], []
    for target in targets:
        if target.startswith("ledger:"):
            area = target.split(":", 1)[1]
            if area not in groups["ledger_areas"]:
                raise SystemExit(f"[{TAG}] unknown ledger area {area} (pipeline/groups.yaml ledger_areas)")
            areas.append(area)
            named += expanded(groups["ledger_areas"][area], jobs, by_base, provider)
        else:
            named += expanded([target], jobs, by_base, provider)
    return named, areas


def closure(named: list, jobs: dict) -> list:
    """Every job the named jobs need, directly or not, in an order where each job comes after the jobs it needs."""
    ordered, seen = [], set()

    def visit(name):
        """Depth-first: the jobs a job needs, then the job."""
        if name in seen:
            return
        seen.add(name)
        for need in jobs[name].needs:
            visit(need)
        ordered.append(name)

    for name in named:
        visit(name)
    return ordered


def ledger_job(areas: list, needs: list) -> Job:
    """The job that builds the ledger of the selected areas and compares it with the repository's ledger."""
    command = ("python ledger/build_ledger.py --run_id {run_id} --areas " + " ".join(areas) +
               " && python ledger/compare_ledgers.py --run_ledger {run}/ledger/results_ledger.tsv --only_built")
    return Job(name="ledger", step="ledger", command=command, needs=needs, memory_gb=8, time="1:00:00")


def only_steps(selected: list, steps: list) -> list:
    """The selected jobs of the given steps, each with its needs on jobs of other steps dropped (their outputs are
    expected in the run folder already)."""
    kept = [job for job in selected if job.step in steps]
    names = {job.name for job in kept}
    for job in kept:
        job.needs = [need for need in job.needs if need in names]
    return kept


def parse_arguments():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run_id", help="the run (its folder is <output_root>/<run_id>)")
    parser.add_argument("--groups", nargs="*", default=[], help="run groups of pipeline/groups.yaml")
    parser.add_argument("--targets", nargs="*", default=[], help="figure jobs or ledger areas (ledger:<area>)")
    parser.add_argument("--models", choices=["saved", "train"], default="saved",
                        help="link the saved models (default) or train them in the run")
    parser.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS,
                        help="run only the jobs of these pipeline steps, without the jobs of other steps they need "
                             "(default: every step)")
    parser.add_argument("--dry_run", action="store_true", help="print the jobs, submit nothing")
    parser.add_argument("--resume", action="store_true",
                        help="submit into a run folder that already exists (by default an existing run is refused)")
    parser.add_argument("--list", action="store_true", help="list the groups and targets")
    arguments = parser.parse_args()
    if not arguments.list and not (arguments.run_id and (arguments.groups or arguments.targets)):
        parser.error("give --run_id and --groups or --targets (or --list)")
    return arguments


def main():
    """Selects the jobs of the targets and runs them."""
    arguments = parse_arguments()
    config, groups = load_config(), read_yaml(GROUP_FILE)
    if arguments.list:
        for name, group in groups["groups"].items():
            print(f"{name}: {group['description']}\n    targets: {', '.join(group['targets'])}")
        return

    # The catalog of the run, with every need resolved
    jobs, by_base, model_reads, provider = build_catalog(config, arguments.run_id, arguments.models)
    resolve_needs(jobs, by_base, model_reads, provider)

    # The jobs of the targets, and the ledger of the selected areas
    unknown = sorted(set(arguments.groups) - set(groups["groups"]))
    if unknown:
        raise SystemExit(f"[{TAG}] unknown groups {unknown} (bash run_paper.sh --list shows the groups)")
    targets = [target for group in arguments.groups for target in groups["groups"][group]["targets"]]
    named, areas = target_jobs(targets + arguments.targets, groups, jobs, by_base, provider)
    areas = list(dict.fromkeys(areas))   # an area named by two groups is built once
    selected = [jobs[name] for name in closure(named, jobs)]
    if areas:
        area_jobs = [name for area in areas for name in groups["ledger_areas"][area]]
        ledger = ledger_job(areas, sorted(set(expanded(area_jobs, jobs, by_base, provider))))
        ledger.command = Resolver(config, arguments.run_id, {}).fill(ledger.command, {})
        selected.append(ledger)

    # Only the jobs of the selected steps (by default every step)
    selected = only_steps(selected, arguments.steps)
    steps = "" if arguments.steps == STEPS else f"; steps {', '.join(arguments.steps)}"
    log(TAG, f"{len(selected)} jobs ({', '.join(arguments.groups + arguments.targets)}{steps})")

    # A run folder that exists already belongs to an earlier run: refuse it unless asked, so a typo cannot resubmit.
    # Figures and the ledger only read a run, so a selection of those steps alone may use an existing folder.
    run_folder = os.path.join(config["paths"]["output_root"], arguments.run_id)
    reads_only = set(arguments.steps) <= READING_STEPS
    if os.path.exists(run_folder) and not (arguments.resume or arguments.dry_run or reads_only):
        raise SystemExit(f"[{TAG}] {run_folder} exists: choose another --run_id, or pass --resume to add to it")
    Runner(config, run_folder, arguments.dry_run).run(selected)

    # Where the comparison with the repository's ledger is (the last line of the ledger job's log)
    if any(job.name == "ledger" for job in selected) and not arguments.dry_run:
        log_folder = os.path.join(run_folder, "logs", "ledger")
        if config["paths"]["scheduler"]["mode"] == "local":
            with open(os.path.join(log_folder, "ledger.out")) as handle:
                log(TAG, f"ledger: {handle.read().strip().splitlines()[-1]} ({log_folder}/ledger.out)")
        else:
            log(TAG, f"when the ledger job ends, its last line compares the run with the repository's ledger: "
                     f"{log_folder}/ledger_<job id>.out")


if __name__ == "__main__":
    main()
